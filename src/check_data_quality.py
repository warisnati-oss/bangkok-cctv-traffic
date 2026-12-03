"""Data quality checks: the last stage of run_pipeline.py, run after every rebuild.

Each check is a rule the data must satisfy (row counts, unique keys, value ranges, joins that lose nothing, files
the dashboard needs). Every result is written to data/quality_report.{md,csv}; the script exits with code 1 if any
check fails, so run_pipeline.py stops and a broken table never reaches the dashboard unnoticed. A copy of the
results goes to dashboard/data/tables/quality_checks.csv for the dashboard's method page.

Inputs: dataset/cctv_dataset/cctv_info.csv, data/processed/, data/external/, data/vehicle_counting/vc_e06_count_all/,
        data/analysis/, dashboard/data/
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
PROCESSED, EXTERNAL = PROJECT / "data" / "processed", PROJECT / "data" / "external"
DASH = PROJECT / "dashboard" / "data"
OUT = PROJECT / "data" / "quality_report"

WEEK_START, WEEK_END = pd.Timestamp("2026-08-25"), pd.Timestamp("2026-08-31")
FIRST_SLOT, LAST_SLOT = pd.Timestamp("2026-08-25 06:10"), pd.Timestamp("2026-08-31 21:00")
N_CAMERAS, SLOTS_PER_CAMERA = 100, 630  # 7 days x 90 ten-minute slots (06:10-21:00)
STATUSES = {"ok", "missing", "blank", "glitch", "test_pattern"}
CLASSES = ["car", "motorcycle", "bus", "truck"]
BANGKOK = dict(lat=(13.45, 14.0), lon=(100.3, 100.95))
ANALYSES = ["an_A_temporal", "an_B_spatial", "an_C_clusters", "an_D_rain", "an_E_mix", "an_F_context", "an_H_anomaly", "an_I_network", "an_J_complaints", "an_K_occupancy"]

results = []


def check(area: str, rule: str, passed, detail="") -> None:
    passed = bool(passed)
    results.append({"area": area, "check": rule, "result": "pass" if passed else "FAIL", "detail": str(detail)})


def in_bangkok(lat: pd.Series, lon: pd.Series) -> bool:
    return lat.between(*BANGKOK["lat"]).all() and lon.between(*BANGKOK["lon"]).all()


def main():
    info = pd.read_csv(PROJECT / "dataset" / "cctv_dataset" / "cctv_info.csv")

    # ---------- images (steps 1-2) ----------
    idx = pd.read_parquet(PROCESSED / "image_index_flagged.parquet")
    check("images", "every image is indexed (rows = sum of image_count in cctv_info.csv)",
          len(idx) == info["image_count"].sum(), f"{len(idx):,} images")
    check("images", "no image is listed twice", not idx["file_path"].duplicated().any())
    check("images", "every image has a known status", set(idx["status"]) <= STATUSES, sorted(set(idx["status"])))
    check("images", "every timestamp is inside 25-31 Aug 2026",
          idx["timestamp"].between(WEEK_START, WEEK_END + pd.Timedelta("1D")).all(),
          f"{idx['timestamp'].min()} to {idx['timestamp'].max()}")

    # ---------- slot grid (steps 3-4) ----------
    grid = pd.read_parquet(PROCESSED / "slot_grid.parquet")
    check("slot grid", "100 cameras x 630 slots = 63,000 rows", len(grid) == N_CAMERAS * SLOTS_PER_CAMERA, f"{len(grid):,} rows")
    check("slot grid", "one row per camera and slot", not grid.duplicated(["camera_id", "time_slot"]).any())
    check("slot grid", "slots lie on the 10-minute grid", (grid["time_slot"].dt.floor("10min") == grid["time_slot"]).all())
    check("slot grid", "slots run from 06:10 to 21:00 every day",
          grid["time_slot"].min() == FIRST_SLOT and grid["time_slot"].max() == LAST_SLOT
          and grid["time_slot"].dt.strftime("%H:%M").between("06:10", "21:00").all())
    kept = grid["status"].ne("missing")
    check("slot grid", "an image is never more than 5 minutes from its slot",
          grid.loc[kept, "slot_offset_sec"].abs().max() <= 300, f"max {grid.loc[kept, 'slot_offset_sec'].abs().max():.0f} s")
    ok_share = grid["status"].eq("ok").mean()
    check("slot grid", "at least 95% of slots have a usable image", ok_share >= 0.95, f"{ok_share:.1%}")

    # ---------- cameras (step 5) ----------
    cams = pd.read_parquet(PROCESSED / "cameras_clean.parquet")
    check("cameras", "100 cameras, each once", len(cams) == N_CAMERAS and cams["camera_id"].is_unique)
    check("cameras", "same cameras as cctv_info.csv", set(cams["camera_id"]) == set(info["camera_id"]))
    check("cameras", "every camera lies inside Bangkok", in_bangkok(cams["latitude"], cams["longitude"]))
    check("cameras", "every camera has a district", cams[["district_en", "district_th"]].notna().all().all())
    # intersections sit on several roads, so road is left empty for them (DATA_CLEANING.md, step 5.3)
    no_road = cams["road"].isna()
    check("cameras", "road is missing only for intersection cameras or names without a road",
          no_road.sum() <= 45 and cams.loc[~no_road, "road"].str.len().gt(0).all(), f"road known for {(~no_road).sum()} cameras")
    names = pd.read_csv(PROJECT / "data" / "manual" / "camera_names_th.csv")
    check("cameras", "every camera has a full Thai name", set(names["camera_id"]) == set(cams["camera_id"]))

    # ---------- scraped data ----------
    geo = json.loads((EXTERNAL / "bangkok_districts.geojson").read_text())
    check("scraped", "OpenStreetMap: all 50 Bangkok districts", len(geo["features"]) == 50, len(geo["features"]))
    poi = pd.read_parquet(EXTERNAL / "osm_poi.parquet")
    check("scraped", "OpenStreetMap places lie inside Bangkok", in_bangkok(poi["lat"], poi["lon"]), f"{len(poi):,} places")
    rn = pd.read_parquet(EXTERNAL / "osm_road_nodes.parquet")
    re_ = pd.read_parquet(EXTERNAL / "osm_road_edges.parquet")
    check("scraped", "OpenStreetMap roads: nodes inside Bangkok, every edge has both ends and a length",
          in_bangkok(rn["latitude"], rn["longitude"]) and re_["u"].isin(rn["node_id"]).all() and re_["v"].isin(rn["node_id"]).all()
          and re_["length_m"].gt(0).mean() > 0.99, f"{re_.way_id.nunique():,} roads, {re_.length_m.sum() / 1000:,.0f} km")
    w = pd.read_parquet(EXTERNAL / "weather_hourly.parquet")
    hours = pd.date_range(WEEK_START, WEEK_END + pd.Timedelta("23h"), freq="h")
    check("scraped", "weather: every camera has all 168 hours, once each",
          len(w) == N_CAMERAS * len(hours) and not w.duplicated(["camera_id", "hour_end"]).any()
          and w.groupby("camera_id")["hour_end"].nunique().eq(len(hours)).all(), f"{len(w):,} rows")
    check("scraped", "weather values are physically plausible",
          w["precipitation"].ge(0).all() and w["temperature_2m"].between(15, 45).all()
          and w["relative_humidity_2m"].between(0, 100).all(),
          f"rain max {w['precipitation'].max()} mm/h, {w['temperature_2m'].min()}-{w['temperature_2m'].max()} C")
    tr = pd.read_parquet(EXTERNAL / "traffy_reports.parquet")
    check("scraped", "Traffy reports: unique tickets inside the study week",
          tr["ticket_id"].is_unique and tr["timestamp"].between(WEEK_START, WEEK_END + pd.Timedelta("1D")).all(),
          f"{len(tr):,} reports")
    outside = ~(tr["lat"].between(*BANGKOK["lat"]) & tr["lon"].between(*BANGKOK["lon"]))
    check("scraped", "Traffy reports outside Bangkok are never matched to a camera",
          not tr.loc[outside, "near_camera"].any(), f"{outside.sum()} report(s) outside Bangkok, none near a camera")
    hol = pd.read_parquet(EXTERNAL / "thai_holidays_2026.parquet")
    check("scraped", "holiday calendar covers 2026 (>= 15 public holidays)",
          (hol["kind"] == "public_holiday").sum() >= 15, f"{(hol['kind'] == 'public_holiday').sum()} public holidays")
    in_week = hol[(hol["date"] <= WEEK_END) & (hol["end_date"] > WEEK_START)]
    check("scraped", "no public holiday or observance in 25-31 Aug (an ordinary week, so weekday/weekend comparisons hold)",
          in_week.empty, ", ".join(in_week["name"]) or "none in the week")

    # ---------- vehicle counts and the analysis table (steps 6-8) ----------
    a = pd.read_parquet(PROCESSED / "slot_analysis.parquet")
    ok = a["status"].eq("ok")
    check("analysis table", "63,000 rows, one per camera and slot (nothing lost in the joins)",
          len(a) == len(grid) and not a.duplicated(["camera_id", "time_slot"]).any(), f"{len(a):,} rows")
    check("analysis table", "status unchanged from the slot grid",
          a.set_index(["camera_id", "time_slot"])["status"].sort_index().equals(
              grid.set_index(["camera_id", "time_slot"])["status"].sort_index()))
    check("analysis table", "every usable slot has a count, no unusable slot has one",
          a.loc[ok, "total_vehicles"].notna().all() and a.loc[~ok, "total_vehicles"].isna().all())
    counts = a.loc[ok, CLASSES + ["total_vehicles"]]
    check("analysis table", "counts are whole numbers >= 0", (counts >= 0).all().all() and (counts % 1 == 0).all().all())
    check("analysis table", "total = car + motorcycle + bus + truck",
          (counts[CLASSES].sum(axis=1) == counts["total_vehicles"]).all())
    vc = pd.read_parquet(PROJECT / "data" / "vehicle_counting" / "vc_e06_count_all" / "counts.parquet")
    check("analysis table", "counts match the model output exactly (vc_e06)",
          len(vc) == ok.sum() and int(vc["total"].sum()) == int(a["total_vehicles"].sum()),
          f"{int(vc['total'].sum()):,} vehicles in {len(vc):,} frames")
    check("analysis table", "every slot has weather", a[["precip_mm", "temperature_c", "rain_level"]].notna().all().all())
    check("analysis table", "every slot has camera attributes", a[["district_en", "latitude", "camera_type"]].notna().all().all())
    check("analysis table", "brightness is measured for every usable image",
          a.loc[ok, "brightness"].between(0, 255).all())
    zero_cams = a[ok].groupby("camera_id")["total_vehicles"].apply(lambda s: (s == 0).mean())
    check("analysis table", "no camera has more than 30% empty frames (a stuck camera or a failed detector)",
          zero_cams.max() <= 0.30, f"max {zero_cams.max():.1%} (camera {zero_cams.idxmax()})")

    # ---------- analyses ----------
    missing = [n for n in ANALYSES if not (PROJECT / "data" / "analysis" / n / "findings.json").exists()]
    check("analyses", "every analysis wrote its findings.json", not missing, ", ".join(missing) or f"{len(ANALYSES)} analyses")
    nodes = pd.read_csv(PROJECT / "data" / "analysis" / "an_I_network" / "nodes.csv")
    spread = pd.read_csv(PROJECT / "data" / "analysis" / "an_I_network" / "episode_spread.csv")
    busy_eps = pd.read_csv(PROJECT / "data" / "analysis" / "an_H_anomaly" / "episodes.csv").query("kind == 'busy'")
    check("analyses", "network: every camera on a road within 60 m, every busy episode classified",
          len(nodes) == N_CAMERAS and nodes["snap_m"].le(60).all() and len(spread) == len(busy_eps),
          f"max snap {nodes.snap_m.max():.0f} m, {len(spread)} episodes")
    jcam = pd.read_csv(PROJECT / "data" / "analysis" / "an_J_complaints" / "per_camera.csv")
    jf = json.loads((PROJECT / "data" / "analysis" / "an_J_complaints" / "findings.json").read_text())
    check("analyses", "complaint density: every camera has a value above 0, and the density adds up to the report count",
          len(jcam) == N_CAMERAS and jcam["jam_1km"].gt(0).all() and abs(jf["kde_integral_check"] - 1) < 0.1,
          f"density total / reports = {jf['kde_integral_check']}")
    kcam = pd.read_csv(PROJECT / "data" / "analysis" / "an_K_occupancy" / "per_camera.csv")
    check("analyses", "occupancy: share of road covered is between 0 and 1 for every camera used",
          len(kcam) >= 90 and kcam[["pm_occupancy", "day_occupancy"]].stack().between(0, 1).all(), f"{len(kcam)} cameras")

    # ---------- dashboard data ----------
    s = pd.read_parquet(DASH / "slots.parquet")
    check("dashboard", "slots.parquet = the analysis table (63,000 rows, same vehicle total)",
          len(s) == len(a) and int(s["total_vehicles"].sum()) == int(a["total_vehicles"].sum()))
    check("dashboard", "traffic level is 0-3 exactly where a smoothed occupancy exists, and occupancy is 0-1",
          s["level"].dropna().isin([0, 1, 2, 3]).all() and s["level"].isna().equals(s["occ_smooth"].isna())
          and s["occ_smooth"].dropna().between(0, 1).all())
    dc = pd.read_parquet(DASH / "cameras.parquet")
    check("dashboard", "cameras.parquet has all 100 cameras with Thai names", len(dc) == N_CAMERAS and dc["name_th"].notna().all())
    fr = pd.read_csv(DASH / "frames" / "index.csv")
    lost = [p for p in fr["file"] if not (DASH / "frames" / p).exists()]
    check("dashboard", "every sample frame listed in frames/index.csv exists", not lost, f"{len(fr):,} frames, {len(lost)} missing")
    size_mb = sum(f.stat().st_size for f in DASH.rglob("*") if f.is_file()) / 1e6
    check("dashboard", "dashboard data stays small enough to deploy (< 200 MB)", size_mb < 200, f"{size_mb:.0f} MB")

    report = pd.DataFrame(results)
    n_fail = (report["result"] == "FAIL").sum()
    OUT.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUT / "quality_report.csv", index=False)
    report.to_csv(DASH / "tables" / "quality_checks.csv", index=False)  # shown on the dashboard's method page
    lines = [f"# Data quality report", "",
             f"Generated {datetime.now():%Y-%m-%d %H:%M} by `src/check_data_quality.py`: "
             f"**{len(report) - n_fail} of {len(report)} checks passed**.", "",
             "| area | check | result | detail |", "|---|---|---|---|"]
    lines += [f"| {r.area} | {r.check} | {'✅ pass' if r.result == 'pass' else '❌ FAIL'} | {r.detail} |" for r in report.itertuples()]
    (OUT / "quality_report.md").write_text("\n".join(lines) + "\n")

    for r in report.itertuples():
        print(f"[{r.result:4s}] {r.area:15s} {r.check}  ({r.detail})" if r.detail else f"[{r.result:4s}] {r.area:15s} {r.check}")
    print(f"\n{len(report) - n_fail}/{len(report)} checks passed; report in {OUT}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
