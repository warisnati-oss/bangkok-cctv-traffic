"""Step 5: clean the camera metadata (cctv_info.csv).

1. Apply manual corrections from data/manual/camera_corrections.csv
   (a value is replaced only if it still equals old_value).
2. Generic cleaning:
   - collapse whitespace
   - English placeholders ("connect BMAcctv") and "0" -> empty
   - strip system-code prefixes from Thai names ("TF-KS-01-", "TF2-JJ-V81-", "BR-05-01-")
   - a detail that only repeats the location -> empty (no direction info)
   - tidy English details: capitalise first letter, drop trailing "."
3. Add columns: has_system_code, road, camera_type, site_id,
   district_en / district_th (point-in-polygon on scraped OSM district boundaries),
   surroundings from scraped OSM places: nearest_rail_m / nearest_rail_name
   (BTS/MRT/ARL/Red Line) and counts within 500 m (n_rail_500m, n_school_500m,
   n_university_500m, n_hospital_500m, n_mall_500m, n_market_500m, n_ferry_pier_500m)
4. Drop ip_address.

Input:  dataset/cctv_dataset/cctv_info.csv, data/manual/camera_corrections.csv,
        data/external/bangkok_districts.geojson (from src/scrape/scrape_districts.py),
        data/external/osm_poi.parquet (from src/scrape/scrape_poi.py)
Output: data/processed/cameras_clean.{parquet,csv}
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import STRtree
from shapely.geometry import Point, shape

PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "dataset" / "cctv_dataset" / "cctv_info.csv"
CORRECTIONS = PROJECT / "data" / "manual" / "camera_corrections.csv"
DISTRICTS = PROJECT / "data" / "external" / "bangkok_districts.geojson"
POI = PROJECT / "data" / "external" / "osm_poi.parquet"
OUT_DIR = PROJECT / "data" / "processed"

TEXT_COLS = ["location", "location_detail", "location_en", "location_detail_en"]
PLACEHOLDERS = {"connect BMAcctv", "0"}
SYSTEM_CODE = r"^[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+-"   # e.g. TF-KS-01-, TF2-JJ-S66-02-, BR-05-01-
ROAD_ALIASES = {"Ratchapruek Road": "Ratchaphruek Road"}  # same road, two spellings
SITE_RADIUS_M = 100  # cameras closer than this are the same site (same-site pairs are <= 51 m apart)
POI_RADIUS_M = 500
POI_COUNTS = {"rail_transit": "n_rail_500m", "school": "n_school_500m", "university": "n_university_500m",
              "hospital": "n_hospital_500m", "mall": "n_mall_500m", "market": "n_market_500m",
              "ferry_pier": "n_ferry_pier_500m"}


def apply_corrections(df: pd.DataFrame, corrections: pd.DataFrame) -> pd.DataFrame:
    df = df.set_index("camera_id")
    for c in corrections.itertuples():
        current = df.at[c.camera_id, c.field]
        current = "" if pd.isna(current) else current
        if current != c.old_value:
            raise ValueError(f"camera {c.camera_id} {c.field}: expected {c.old_value!r}, found {current!r}")
        df.at[c.camera_id, c.field] = c.new_value or np.nan
    return df.reset_index()


def clean_text(df: pd.DataFrame) -> pd.DataFrame:
    for col in TEXT_COLS:
        s = df[col].str.replace(r"\s+", " ", regex=True).str.strip()
        df[col] = s.where(~s.isin(PLACEHOLDERS) & (s != ""))

    df["has_system_code"] = df["location"].str.contains(SYSTEM_CODE, regex=True)
    df["location"] = df["location"].str.replace(SYSTEM_CODE, "", regex=True)

    for loc, detail in [("location", "location_detail"), ("location_en", "location_detail_en")]:
        df.loc[df[detail] == df[loc], detail] = np.nan

    en = df["location_detail_en"].str.rstrip(".")
    df["location_detail_en"] = en.str[:1].str.upper() + en.str[1:]
    return df


def extract_road(name: str) -> str | float:
    """'... on Ratchadaphisek Road' / '(Lat Phrao Road side)' / 'Tanao Road' -> road name."""
    if pd.isna(name):
        return np.nan
    for pattern in [r"\bon (.+? Road)", r"\((.+? Road) side\)", r", (.+? Road)$", r"^(.+? Road)$"]:
        m = pd.Series([name]).str.extract(pattern)[0][0]
        if pd.notna(m):
            return m
    return np.nan


def camera_type(row) -> str:
    th, en = row["location"], str(row["location_en"])
    if "สะพานลอย" in th or en.startswith("Footbridge"):
        return "footbridge"
    if th.startswith(("แยก", "ทางแยก", "จุดตัด")) or "Intersection" in en or "Junction" in en:
        return "intersection"
    return "roadside"


def distance_matrix_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1 = np.radians(np.asarray(lat1))[:, None], np.radians(np.asarray(lon1))[:, None]
    lat2, lon2 = np.radians(np.asarray(lat2)), np.radians(np.asarray(lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6_371_000 * 2 * np.arcsin(np.sqrt(a))


def assign_sites(df: pd.DataFrame) -> pd.Series:
    """Group cameras within SITE_RADIUS_M of each other (single linkage)."""
    near = distance_matrix_m(df["latitude"], df["longitude"], df["latitude"], df["longitude"]) < SITE_RADIUS_M

    site = -np.ones(len(df), dtype=int)
    next_id = 0
    for i in range(len(df)):
        if site[i] >= 0:
            continue
        stack = [i]
        while stack:
            j = stack.pop()
            if site[j] < 0:
                site[j] = next_id
                stack.extend(np.flatnonzero(near[j] & (site < 0)))
        next_id += 1
    return pd.Series(site + 1, index=df.index)


def assign_districts(df: pd.DataFrame) -> pd.DataFrame:
    features = json.loads(DISTRICTS.read_text())["features"]
    polygons = [shape(f["geometry"]) for f in features]
    tree = STRtree(polygons)
    names = []
    for lon, lat in zip(df["longitude"], df["latitude"]):
        hits = tree.query(Point(lon, lat), predicate="within")
        if len(hits) != 1:
            raise ValueError(f"point ({lat}, {lon}) is in {len(hits)} districts")
        props = features[hits[0]]["properties"]
        names.append((props["district_en"], props["district_th"]))
    return pd.DataFrame(names, columns=["district_en", "district_th"], index=df.index)


def surroundings(df: pd.DataFrame) -> pd.DataFrame:
    poi = pd.read_parquet(POI)
    out = pd.DataFrame(index=df.index)
    for category, col in POI_COUNTS.items():
        p = poi[poi["category"] == category]
        dist = distance_matrix_m(df["latitude"], df["longitude"], p["lat"], p["lon"])
        out[col] = (dist <= POI_RADIUS_M).sum(axis=1)
        if category == "rail_transit":
            nearest = dist.argmin(axis=1)
            out["nearest_rail_m"] = dist[np.arange(len(df)), nearest].round(0)
            out["nearest_rail_name"] = p["name_en"].fillna(p["name_th"]).values[nearest]
    return out


def main():
    raw = pd.read_csv(RAW)
    corrections = pd.read_csv(CORRECTIONS, dtype={"old_value": str, "new_value": str}).fillna("")

    df = apply_corrections(raw, corrections)
    df = clean_text(df)
    df["road"] = df["location_en"].map(extract_road).replace(ROAD_ALIASES)
    df["camera_type"] = df.apply(camera_type, axis=1)
    df = df.sort_values("camera_id").reset_index(drop=True)
    df["site_id"] = assign_sites(df)
    df[["district_en", "district_th"]] = assign_districts(df)
    df = df.join(surroundings(df))

    df = df.rename(columns={"location": "location_th", "location_detail": "location_detail_th"})
    df = df[["camera_id", "site_id", "location_en", "location_detail_en", "location_th",
             "location_detail_th", "road", "district_en", "district_th", "camera_type", "has_system_code",
             "latitude", "longitude", "image_count",
             "nearest_rail_m", "nearest_rail_name", *POI_COUNTS.values()]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_DIR / "cameras_clean.parquet", index=False)
    df.to_csv(OUT_DIR / "cameras_clean.csv", index=False, encoding="utf-8-sig")

    multi = df.groupby("site_id").filter(lambda g: len(g) > 1)
    print(f"{len(df)} cameras, {len(corrections)} corrections applied")
    print(f"sites: {df['site_id'].nunique()} ({multi['site_id'].nunique()} with >1 camera)")
    print("camera_type:", df["camera_type"].value_counts().to_dict())
    print("has_system_code:", int(df["has_system_code"].sum()))
    print(f"road found: {df['road'].notna().sum()}/100")
    print(f"districts: {df['district_en'].nunique()} of 50 have cameras;",
          "top:", df["district_en"].value_counts().head(5).to_dict())
    print(f"nearest rail station: median {df['nearest_rail_m'].median():.0f} m, "
          f"{(df['nearest_rail_m'] <= POI_RADIUS_M).sum()} cameras within {POI_RADIUS_M} m")
    print("mean places within 500 m:", df[list(POI_COUNTS.values())].mean().round(1).to_dict())
    print("missing location_en:", int(df["location_en"].isna().sum()),
          "| missing location_detail_en:", int(df["location_detail_en"].isna().sum()))
    print(f"saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
