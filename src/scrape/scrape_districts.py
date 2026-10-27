"""Web scraping source 1: Bangkok district boundaries from OpenStreetMap (Overpass API).

Downloads the 50 Bangkok districts (khet, OSM admin_level=6 inside
ISO 3166-2 TH-10), assembles each boundary relation into a polygon and
saves them as GeoJSON.

Output:
    data/external/raw/osm_bangkok_districts.json    raw Overpass response
    data/external/bangkok_districts.geojson         one polygon per district

Data (c) OpenStreetMap contributors, ODbL 1.0.
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from shapely.geometry import LineString, MultiPolygon, mapping
from shapely.ops import polygonize, unary_union

PROJECT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT / "data" / "external" / "raw"
OUT = PROJECT / "data" / "external" / "bangkok_districts.geojson"

OVERPASS_URLS = [  # public servers are often busy (502/504), so retry and fall back to a mirror
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
HEADERS = {"User-Agent": "dsde-student-project/1.0 (Chulalongkorn 2110531 course project)"}
QUERY = """
[out:json][timeout:180];
area["ISO3166-2"="TH-10"][admin_level=4]->.bkk;
rel(area.bkk)["boundary"="administrative"]["admin_level"="6"];
out geom;
"""
EXPECTED_DISTRICTS = 50


def fetch(attempts_per_server: int = 3) -> tuple[dict, str]:
    for url in OVERPASS_URLS:
        for attempt in range(1, attempts_per_server + 1):
            try:
                resp = requests.post(url, data={"data": QUERY}, headers=HEADERS, timeout=300)
                resp.raise_for_status()
                return resp.json(), url
            except requests.RequestException as e:
                print(f"{url} attempt {attempt}: {e}")
                time.sleep(10 * attempt)
    raise RuntimeError("all Overpass servers failed")


def relation_to_polygon(rel: dict):
    """Join the relation's outer ways into polygon(s), minus inner ways (holes)."""
    def rings(role):
        lines = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
                 for m in rel["members"]
                 if m["type"] == "way" and m.get("role", "outer") == role and "geometry" in m]
        return unary_union(list(polygonize(unary_union(lines)))) if lines else None

    outer, inner = rings("outer"), rings("inner")
    if outer is None or outer.is_empty:
        raise ValueError(f"relation {rel['id']} has no closed outer boundary")
    return outer.difference(inner) if inner is not None else outer


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    data, source_url = fetch()
    (RAW_DIR / "osm_bangkok_districts.json").write_text(json.dumps(data, ensure_ascii=False))

    features = []
    for rel in data["elements"]:
        tags = rel["tags"]
        geom = relation_to_polygon(rel)
        if not isinstance(geom, MultiPolygon):
            geom = MultiPolygon([geom])
        features.append({
            "type": "Feature",
            "properties": {
                "osm_id": rel["id"],
                "district_th": tags.get("name"),
                "district_en": tags.get("name:en", "").removesuffix(" District"),
                "area_km2": round(geom.area * (111.32 ** 2) * 0.9716, 2),  # deg² -> km² at ~13.75°N
            },
            "geometry": mapping(geom),
        })

    assert len(features) == EXPECTED_DISTRICTS, f"expected {EXPECTED_DISTRICTS} districts, got {len(features)}"
    OUT.write_text(json.dumps({
        "type": "FeatureCollection",
        "metadata": {"source": source_url, "license": "ODbL 1.0, (c) OpenStreetMap contributors",
                     "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "features": sorted(features, key=lambda f: f["properties"]["district_en"]),
    }, ensure_ascii=False))

    total = sum(f["properties"]["area_km2"] for f in features)
    print(f"{len(features)} districts, total area {total:.0f} km² (official Bangkok: ~1,569 km²)")
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
