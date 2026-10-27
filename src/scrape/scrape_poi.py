"""Web scraping source 3: transit stations and points of interest from OpenStreetMap.

Downloads, in a box around all cameras, rail/BRT stations, ferry piers, bus
terminals, schools, universities, hospitals, malls and markets, classifies
them, removes duplicates and saves one row per place.

Classification (OSM tagging in Bangkok is inconsistent):
    rail_transit   railway=station/halt that is BTS, MRT, Airport Rail Link,
                   Red Line or monorail (station=subway/light_rail/monorail,
                   or network/operator names one of these)
    srt_rail       other railway=station/halt with train=yes (State Railway)
    brt            network=BRT
    ferry_pier     amenity=ferry_terminal or ferry=yes
    bus_terminal   amenity=bus_station
    school, university (incl. college), hospital, market (amenity=marketplace),
    mall (shop=mall)
Duplicates: the same station is often mapped twice (railway=station node and
public_transport=station area); places in the same category with the same
name within 400 m are merged.

Output:
    data/external/raw/osm_poi.json     raw Overpass response
    data/external/osm_poi.{parquet,csv}

Data (c) OpenStreetMap contributors, ODbL 1.0.
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT / "data" / "external" / "raw"
OUT = PROJECT / "data" / "external" / "osm_poi"

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
HEADERS = {"User-Agent": "dsde-student-project/1.0 (Chulalongkorn 2110531 course project)"}
BBOX = "13.66,100.36,13.86,100.67"   # cameras span 13.698-13.824 N, 100.395-100.630 E, plus ~3 km margin
QUERY = f"""
[out:json][timeout:180];
(
  nwr["railway"~"^(station|halt)$"]({BBOX});
  nwr["public_transport"="station"]({BBOX});
  nwr["amenity"~"^(school|college|university|hospital|marketplace|ferry_terminal|bus_station)$"]({BBOX});
  nwr["shop"="mall"]({BBOX});
);
out center tags;
"""
URBAN_RAIL = re.compile(r"BTS|MRT|Metropolitan|ARL|Airport Rail|สายสีแดง|Red Line|SRT Red|Sukhumvit|Silom|"
                        r"Gold Line|monorail|รถไฟฟ้า", re.I)
DEDUP_RADIUS_M = 400


def fetch(attempts_per_server: int = 3) -> dict:
    for url in OVERPASS_URLS:
        for attempt in range(1, attempts_per_server + 1):
            try:
                resp = requests.post(url, data={"data": QUERY}, headers=HEADERS, timeout=200)
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as e:
                print(f"{url} attempt {attempt}: {e}")
                time.sleep(10 * attempt)
    raise RuntimeError("all Overpass servers failed")


def classify(t: dict) -> str | None:
    if t.get("amenity") == "ferry_terminal" or t.get("ferry") == "yes":
        return "ferry_pier"
    if t.get("amenity") == "bus_station":
        return "bus_terminal"
    if t.get("network") == "BRT":
        return "brt"
    is_rail = t.get("railway") in ("station", "halt") or t.get("public_transport") == "station"
    names = " ".join(t.get(k, "") for k in ("network", "operator", "name", "name:en"))
    if is_rail and (t.get("station") in ("subway", "light_rail", "monorail")
                    or any(t.get(k) == "yes" for k in ("subway", "light_rail", "monorail"))
                    or URBAN_RAIL.search(names)):
        return "rail_transit"
    if is_rail and (t.get("train") == "yes" or t.get("railway") in ("station", "halt")):
        return "srt_rail"
    if t.get("amenity") in ("university", "college"):
        return "university"
    if t.get("amenity") == "school":
        return "school"
    if t.get("amenity") == "hospital":
        return "hospital"
    if t.get("amenity") == "marketplace":
        return "market"
    if t.get("shop") == "mall":
        return "mall"
    return None


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6_371_000 * 2 * np.arcsin(np.sqrt(a))


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Within a category, drop a place if an earlier one has the same name and is < 400 m away."""
    keep = []
    for _, g in df.groupby(["category", "name_key"], dropna=False, sort=False):
        if g["name_key"].isna().all():          # unnamed: cannot tell duplicates apart, keep all
            keep.extend(g.index)
            continue
        kept = []
        for i, row in g.iterrows():
            if all(haversine_m(row.lat, row.lon, g.at[j, "lat"], g.at[j, "lon"]) > DEDUP_RADIUS_M for j in kept):
                kept.append(i)
        keep.extend(kept)
    return df.loc[sorted(keep)]


def main():
    data = fetch()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "osm_poi.json").write_text(json.dumps(data, ensure_ascii=False))

    rows = []
    for e in data["elements"]:
        t = e.get("tags", {})
        cat = classify(t)
        lat = e.get("lat", e.get("center", {}).get("lat"))
        lon = e.get("lon", e.get("center", {}).get("lon"))
        if cat is None or lat is None:
            continue
        rows.append({"category": cat, "name_th": t.get("name"), "name_en": t.get("name:en"),
                     "lat": lat, "lon": lon, "osm_type": e["type"], "osm_id": e["id"]})
    df = pd.DataFrame(rows)
    df["name_key"] = (df["name_en"].fillna(df["name_th"]).str.lower()
                      .str.replace(r"\b(station|bts|mrt|arl|pier|ท่าเรือ|สถานี)\b", "", regex=True)
                      .str.replace(r"[^\w]", "", regex=True).replace("", np.nan))
    before = len(df)
    df = dedupe(df).drop(columns="name_key").reset_index(drop=True)

    df.to_parquet(OUT.with_suffix(".parquet"), index=False)
    df.to_csv(OUT.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    print(f"{len(data['elements'])} OSM elements -> {before} classified -> {len(df)} after de-duplication")
    print(df["category"].value_counts().to_string())
    print(f"saved to {OUT.parent}")


if __name__ == "__main__":
    main()
