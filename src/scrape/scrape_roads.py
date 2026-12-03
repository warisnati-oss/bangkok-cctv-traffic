"""Web scraping source 1c: the main road network around the cameras from OpenStreetMap (Overpass API).

Downloads every way tagged highway=motorway/trunk/primary/secondary/tertiary (and their *_link ramps) inside
the cameras' bounding box plus a 2 km margin, and splits each way into node-to-node edges with their length.
Used by analysis I to build the road graph between cameras (which cameras are next to each other by road).

Output:
    data/external/raw/osm_roads.json        raw Overpass response
    data/external/osm_road_nodes.parquet    one row per OSM node: node_id, latitude, longitude
    data/external/osm_road_edges.parquet    one row per consecutive node pair of a way: u, v, length_m, way_id,
                                            highway, name, name_en, ref, oneway, bridge, layer

Data (c) OpenStreetMap contributors, ODbL 1.0.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT / "data" / "external" / "raw"
OUT_DIR = PROJECT / "data" / "external"
CAMERAS = PROJECT / "data" / "processed" / "cameras_clean.parquet"

OVERPASS_URLS = [  # public servers are often busy (502/504), so retry and fall back to a mirror
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
HEADERS = {"User-Agent": "dsde-student-project/1.0 (Chulalongkorn 2110531 course project)"}
HIGHWAYS = "motorway|trunk|primary|secondary|tertiary|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"
MARGIN_DEG = 0.02  # ~2 km


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(a))


def fetch(query: str, attempts_per_server: int = 3) -> tuple[dict, str]:
    for url in OVERPASS_URLS:
        for attempt in range(1, attempts_per_server + 1):
            try:
                resp = requests.post(url, data={"data": query}, headers=HEADERS, timeout=300)
                resp.raise_for_status()
                return resp.json(), url
            except requests.RequestException as e:
                print(f"{url} attempt {attempt}: {e}")
                time.sleep(10 * attempt)
    raise RuntimeError("all Overpass servers failed")


def main():
    cams = pd.read_parquet(CAMERAS, columns=["latitude", "longitude"])
    s, w = cams.latitude.min() - MARGIN_DEG, cams.longitude.min() - MARGIN_DEG
    n, e = cams.latitude.max() + MARGIN_DEG, cams.longitude.max() + MARGIN_DEG
    query = f"""
[out:json][timeout:180];
way["highway"~"^({HIGHWAYS})$"]({s:.4f},{w:.4f},{n:.4f},{e:.4f});
out body;
>;
out skel qt;
"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    data, source_url = fetch(query)
    (RAW_DIR / "osm_roads.json").write_text(json.dumps(data, ensure_ascii=False))

    nodes = pd.DataFrame([(el["id"], el["lat"], el["lon"]) for el in data["elements"] if el["type"] == "node"],
                         columns=["node_id", "latitude", "longitude"]).drop_duplicates("node_id")
    rows = []
    for el in data["elements"]:
        if el["type"] != "way":
            continue
        t = el.get("tags", {})
        ow = t.get("oneway", "no")
        oneway = ow in ("yes", "1", "true", "-1") or t["highway"].startswith("motorway")
        nd = el["nodes"][::-1] if ow == "-1" else el["nodes"]  # -1 = drawn against the driving direction
        for u, v in zip(nd[:-1], nd[1:]):
            rows.append((u, v, el["id"], t["highway"], t.get("name"), t.get("name:en"), t.get("ref"), oneway,
                         t.get("bridge") is not None, int(t.get("layer", 0)) if t.get("layer", "0").lstrip("-").isdigit() else 0))
    edges = pd.DataFrame(rows, columns=["u", "v", "way_id", "highway", "name", "name_en", "ref", "oneway", "bridge", "layer"])
    xy = nodes.set_index("node_id")
    edges["length_m"] = haversine_m(xy.loc[edges.u, "latitude"].values, xy.loc[edges.u, "longitude"].values,
                                    xy.loc[edges.v, "latitude"].values, xy.loc[edges.v, "longitude"].values).round(1)

    assert len(edges) > 1000 and edges["length_m"].gt(0).mean() > 0.99, "road network looks too small or broken"
    nodes.to_parquet(OUT_DIR / "osm_road_nodes.parquet", index=False)
    edges.to_parquet(OUT_DIR / "osm_road_edges.parquet", index=False)
    print(f"source {source_url}: {edges.way_id.nunique():,} ways, {len(edges):,} edges, {len(nodes):,} nodes, "
          f"{edges.length_m.sum() / 1000:,.0f} km of road")
    print(edges.groupby("highway").length_m.sum().div(1000).round(0).sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
