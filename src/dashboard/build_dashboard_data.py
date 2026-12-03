"""Pack everything the dashboard needs into dsde_project/dashboard/data/ (small, deployable).

The dashboard never reads the 1.6 GB image set or runs a model: it reads these files.
    slots.parquet        63,000 camera x 10-min slots: status, counts per class, relative index, weather,
                         traffic level (see below)
    cameras.parquet      100 cameras: location, district, road, type, surroundings, cluster (an_C),
                         mean count, morning/evening rush, motorcycle share, anomaly episodes (an_H)
    districts.geojson    Bangkok district boundaries (OpenStreetMap)
    traffy.parquet       citizen traffic-jam / flooding reports (time, place, category)
    tables/*.csv|json    results of analyses A-F and H-J, vehicle-counting evaluation and count checks (vc_e07),
                         sizes of the scraped data; check_data_quality.py adds quality_checks.csv afterwards
    method/              one night frame from the visual count check (vc_e07), for the method page
    frames/              sample frames for every camera, every day, at 08:00, 12:00, 17:20 and 20:00
                         (nearest usable frame within 30 min), native size, with the counting
                         model's boxes drawn (score >= 0.40)
    anomalies/           the 12 strongest "unusually busy" episodes: peak frame + same time another day

Traffic level (map, overview, camera page): how full the road is (occupancy, vc_e12: share of the camera's road
area covered by vehicle footprints), smoothed over 30 minutes (centred, >= 2 usable frames of 3, so an unusable frame between two usable ones still gets
a level) and compared with
THAT camera's own week of smoothed values:
    0 light       below the camera's 33rd percentile
    1 normal      33rd-80th percentile
    2 busy        80th-95th percentile
    3 very busy   top 5% of the camera's week
Occupancy measures road covered, not speed, so "very busy" is not proof of a standstill. occ_rel = occupancy / the
camera's mean occupancy (for the overview curve and grid). (vc_e13 tried one city-wide set of cuts; not used.)

Run with: myenv-macos/bin/python dsde_project/src/dashboard/build_dashboard_data.py
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT / "data" / "processed"
ANALYSIS = PROJECT / "data" / "analysis"
VC = PROJECT / "data" / "vehicle_counting"
DATASET = PROJECT / "dataset" / "cctv_dataset"
OUT = PROJECT / "dashboard" / "data"
CLASSES = ["car", "motorcycle", "bus", "truck"]
BOX_COLORS = {"car": (42, 120, 214), "motorcycle": (235, 104, 52), "bus": (27, 175, 122), "truck": (237, 161, 0)}
SAMPLE_TIMES, SAMPLE_MAX_GAP_MIN = ["08:00", "12:00", "17:20", "20:00"], 30
THRESHOLD = 0.40


def draw(path: Path, boxes: pd.DataFrame, scale: int = 2) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img = img.resize((img.width * scale, img.height * scale), Image.BICUBIC)
    d = ImageDraw.Draw(img)
    for b in boxes.itertuples():
        d.rectangle([b.x1 * scale, b.y1 * scale, b.x2 * scale, b.y2 * scale], outline=BOX_COLORS[b.label], width=2)
    return img


OCC_CAMERA, OCC_TARGETS = 1132, [0.10, 0.20, 0.40]  # one view, three fullness levels (road area IoU with vc_e09 0.85)


def occupancy_examples(frames: pd.DataFrame, dets: pd.DataFrame):
    """method/occ_*.jpg: the same camera at about 10 / 20 / 40% road covered. Blue = road area (vc_e12),
    orange = road cells covered by the lower half of a vehicle box, as occupancy counts them."""
    GW, GH = 64, 36  # occupancy grid of vc_e09/vc_e12
    mask = np.load(VC / "vc_e12_road_segmentation" / "results" / "road_masks_seg.npz")[str(OCC_CAMERA)]
    f = frames[(frames["camera_id"] == OCC_CAMERA) & (frames["light_period"] == "day")]
    rows = []
    for k, target in enumerate(OCC_TARGETS):
        r = f.loc[(f["occupancy_seg"] - target).abs().idxmin()]
        img = Image.open(DATASET / r["file_path"]).convert("RGB")
        w, h = img.size
        cover = np.zeros((GH, GW), bool)
        for b in dets[(dets["camera_id"] == OCC_CAMERA) & (dets["time_slot"] == r["time_slot"])].itertuples():
            r0, r1 = int((b.y1 + b.y2) / 2 / h * GH), int(np.ceil(b.y2 / h * GH))
            c0, c1 = int(b.x1 / w * GW), int(np.ceil(b.x2 / w * GW))
            cover[r0:max(r1, r0 + 1), c0:max(c1, c0 + 1)] = True
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
        cw, ch = w / GW, h / GH
        for (gy, gx), fill in [(rc, (60, 120, 230, 70)) for rc in zip(*np.nonzero(mask & ~cover))] + \
                              [(rc, (240, 140, 40, 150)) for rc in zip(*np.nonzero(mask & cover))]:
            d.rectangle([gx * cw, gy * ch, (gx + 1) * cw - 1, (gy + 1) * ch - 1], fill=fill)
        Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB").resize((480, round(480 * h / w))) \
            .save(OUT / "method" / f"occ_{k}.jpg", quality=85)
        rows.append({"file": f"occ_{k}.jpg", "occupancy": round(float(r["occupancy_seg"]), 3),
                     "vehicles": int(r["total_vehicles"]), "time_slot": r["time_slot"]})
    pd.DataFrame(rows).to_csv(OUT / "method" / "occupancy_examples.csv", index=False)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for sub in ["tables", "frames", "anomalies"]:
        (OUT / sub).mkdir(parents=True)

    a = pd.read_parquet(PROCESSED / "slot_analysis.parquet")
    ok = a["status"] == "ok"
    a["rel"] = a["total_vehicles"] / a["camera_id"].map(a.loc[ok].groupby("camera_id")["total_vehicles"].mean())
    a = a.sort_values(["camera_id", "time_slot"]).reset_index(drop=True)
    ok = a["status"] == "ok"
    occ = pd.read_parquet(VC / "vc_e12_road_segmentation" / "results" / "occupancy_seg.parquet")
    a = a.merge(occ[["camera_id", "time_slot", "occupancy_seg"]], on=["camera_id", "time_slot"], how="left")
    assert a.loc[ok, "occupancy_seg"].notna().all(), "usable frame without occupancy"
    a.loc[~ok, "occupancy_seg"] = np.nan
    a["occ_rel"] = a["occupancy_seg"] / a["camera_id"].map(a.groupby("camera_id")["occupancy_seg"].mean())
    by_day = a.groupby(["camera_id", a["time_slot"].dt.date])
    a["smooth"] = by_day["total_vehicles"].transform(lambda v: v.rolling(3, center=True, min_periods=2).mean())
    a["occ_smooth"] = by_day["occupancy_seg"].transform(lambda v: v.rolling(3, center=True, min_periods=2).mean())
    # a missing or white frame keeps a level when the frames 10 min before and after are usable (min_periods=2);
    # thresholds still come from usable frames only
    a.loc[~ok, "smooth"] = np.nan
    q = a[ok].groupby("camera_id")["occ_smooth"].quantile([0.33, 0.80, 0.95]).unstack()
    q.columns = ["p33", "p80", "p95"]
    a = a.join(q, on="camera_id")
    a["level"] = np.select([a["occ_smooth"] >= a["p95"], a["occ_smooth"] >= a["p80"], a["occ_smooth"] >= a["p33"]],
                           [3, 2, 1], 0).astype(float)
    a.loc[a["occ_smooth"].isna(), "level"] = np.nan
    slots = a[["camera_id", "time_slot", "status", "light_period", "is_weekend", "rain_level", "precip_mm", "smooth",
               "occ_smooth", "occ_rel", "level",
               "temperature_c", *CLASSES, "total_vehicles", "rel"]].copy()
    slots.to_parquet(OUT / "slots.parquet", index=False)

    cams = pd.read_parquet(PROCESSED / "cameras_clean.parquet")
    b = pd.read_csv(ANALYSIS / "an_B_spatial" / "per_camera.csv")[["camera_id", "mean_count", "am_rel", "pm_rel"]]
    cl = pd.read_csv(ANALYSIS / "an_C_clusters" / "members.csv")[["camera_id", "cluster"]]
    mix = pd.read_csv(ANALYSIS / "an_E_mix" / "share_per_camera.csv")[["camera_id", "motorcycle", "truck"]] \
        .rename(columns={"motorcycle": "motorcycle_share", "truck": "truck_share"})
    ep = pd.read_csv(ANALYSIS / "an_H_anomaly" / "episodes.csv")
    n_busy = ep[ep["kind"] == "busy"].groupby("camera_id").size().rename("busy_episodes")
    cams = (cams.merge(b, on="camera_id", how="left").merge(cl, on="camera_id", how="left")
            .merge(mix, on="camera_id", how="left").merge(n_busy, on="camera_id", how="left"))
    cams["busy_episodes"] = cams["busy_episodes"].fillna(0).astype(int)
    cams["usable_frames"] = cams["camera_id"].map(a.loc[ok].groupby("camera_id").size())
    cams = cams.join(q.round(4), on="camera_id")
    # Full Thai names (cctv_info.csv cuts Thai names at ~27 characters): written by hand from the
    # original Thai + the full English name, see data/manual/camera_names_th.csv
    names_th = pd.read_csv(PROJECT / "data" / "manual" / "camera_names_th.csv")
    cams = cams.merge(names_th[["camera_id", "name_th"]], on="camera_id", how="left")
    assert cams["name_th"].notna().all(), "camera without a full Thai name"
    cams.to_parquet(OUT / "cameras.parquet", index=False)

    shutil.copy(PROJECT / "data" / "external" / "bangkok_districts.geojson", OUT / "districts.geojson")
    t = pd.read_parquet(PROJECT / "data" / "external" / "traffy_reports.parquet")
    t[t["category"].isin(["traffic_jam", "flooding"])][["timestamp", "lat", "lon", "category", "description",
                                                        "nearest_camera_id", "nearest_camera_m"]] \
        .to_parquet(OUT / "traffy.parquet", index=False)

    tables = {
        "citywide_curve.csv": ANALYSIS / "an_A_temporal" / "citywide_curve.csv",
        "per_day.csv": ANALYSIS / "an_A_temporal" / "per_day.csv",
        "A_findings.json": ANALYSIS / "an_A_temporal" / "findings.json",
        "roads.csv": ANALYSIS / "an_B_spatial" / "roads.csv",
        "districts.csv": ANALYSIS / "an_B_spatial" / "districts.csv",
        "cluster_summary.csv": ANALYSIS / "an_C_clusters" / "cluster_summary.csv",
        "rain_effect.csv": ANALYSIS / "an_D_rain" / "rain_effect.csv",
        "rain_effect_occupancy.csv": ANALYSIS / "an_D_rain" / "rain_effect_occupancy.csv",
        "jam_topics.csv": ANALYSIS / "an_J_complaints" / "jam_topics.csv",
        "D_findings.json": ANALYSIS / "an_D_rain" / "findings.json",
        "share_by_hour.csv": ANALYSIS / "an_E_mix" / "share_by_hour.csv",
        "correlations.csv": ANALYSIS / "an_F_context" / "correlations.csv",
        "episodes.csv": ANALYSIS / "an_H_anomaly" / "episodes.csv",
        "H_findings.json": ANALYSIS / "an_H_anomaly" / "findings.json",
        "spread_by_distance.csv": ANALYSIS / "an_I_network" / "spread_by_distance.csv",
        "episode_spread.csv": ANALYSIS / "an_I_network" / "episode_spread.csv",
        "episode_neighbours.csv": ANALYSIS / "an_I_network" / "episode_neighbours.csv",
        "camera_pairs.csv": ANALYSIS / "an_I_network" / "camera_pairs.csv",
        "I_findings.json": ANALYSIS / "an_I_network" / "findings.json",
        "complaint_sites.csv": ANALYSIS / "an_J_complaints" / "per_site.csv",
        "J_findings.json": ANALYSIS / "an_J_complaints" / "findings.json",
        "occupancy_cameras.csv": ANALYSIS / "an_K_occupancy" / "per_camera.csv",
        "K_findings.json": ANALYSIS / "an_K_occupancy" / "findings.json",
        "road_seg_findings.json": VC / "vc_e12_road_segmentation" / "results" / "findings.json",
        "student_comparison.csv": VC / "vc_e05_full_training" / "results" / "summary.csv",
        "count_validation.json": VC / "vc_e07_count_validation" / "results" / "findings.json",
    }
    for name, src in tables.items():
        shutil.copy(src, OUT / "tables" / name)
    status = a["status"].value_counts().rename_axis("status").reset_index(name="slots")
    status.to_csv(OUT / "tables" / "status_counts.csv", index=False)

    # sizes of the scraped data and one night frame of the visual count check, for the method page
    ext = PROJECT / "data" / "external"
    poi = pd.read_parquet(ext / "osm_poi.parquet")
    traffy_all = pd.read_parquet(ext / "traffy_reports.parquet")
    scraped = {
        "districts": len(json.loads((ext / "bangkok_districts.geojson").read_text())["features"]),
        "places": len(poi),
        "rail_stations": int(poi["category"].isin(["rail_transit", "srt_rail"]).sum()),
        "weather_hours": len(pd.read_parquet(ext / "weather_hourly.parquet")),
        "holidays": len(pd.read_parquet(ext / "thai_holidays_2026.parquet")),
        "traffy_reports": len(traffy_all),
        "traffy_near_camera": int(traffy_all["near_camera"].sum()),
        "traffy_jam_flood": int(traffy_all["category"].isin(["traffic_jam", "flooding"]).sum()),
        "road_km": int(round(pd.read_parquet(ext / "osm_road_edges.parquet")["length_m"].sum() / 1000)),
    }
    (OUT / "tables" / "scraped_sizes.json").write_text(json.dumps(scraped, indent=2))
    for key in ["B_spatial", "C_clusters", "E_mix", "F_context"]:
        shutil.copy(ANALYSIS / f"an_{key}" / "findings.json", OUT / "tables" / f"{key[0]}_findings.json")
    # daily rain (mean over the 9 weather grid cells, hours labelled by their end) vs citizen flooding reports
    w = pd.read_parquet(ext / "weather_hourly.parquet").drop_duplicates(["grid_lat", "grid_lon", "hour_end"])
    rain = w.assign(date=w["hour_end"].dt.date).groupby(["date", "grid_lat", "grid_lon"])["precipitation"].sum().groupby("date").mean()
    flood = traffy_all[traffy_all["category"] == "flooding"].groupby(traffy_all["timestamp"].dt.date).size()
    pd.DataFrame({"rain_mm": rain.round(1), "flooding_reports": flood}).dropna().rename_axis("date").reset_index() \
        .to_csv(OUT / "tables" / "rain_flood_daily.csv", index=False)

    (OUT / "method").mkdir()
    Image.open(PROJECT / "document" / "pipeline_info" / "images" / "vehicle_counting" / "vc_e07_audit_night.png") \
        .convert("RGB").save(OUT / "method" / "audit_night.jpg", quality=85)
    # one example of each kind of frame that shows no road (first in time order)
    flagged = pd.read_parquet(PROCESSED / "image_index_flagged.parquet")
    for status in ["blank", "test_pattern", "glitch"]:
        row = flagged[flagged["status"] == status].sort_values("timestamp").iloc[0]
        img = Image.open(DATASET / row["file_path"]).convert("RGB")
        img.resize((352, round(352 * img.height / img.width))).save(OUT / "method" / f"bad_{status}.jpg", quality=85)

    # sample frames with boxes: every camera, every day, 4 times of day
    dets = pd.read_parquet(VC / "vc_e06_count_all" / "detections.parquet")
    dets = dets[dets["score"] >= THRESHOLD]
    a["hhmm"] = a["time_slot"].dt.strftime("%H:%M")
    a["minute"] = a["time_slot"].dt.hour * 60 + a["time_slot"].dt.minute
    a["day"] = a["time_slot"].dt.strftime("%Y-%m-%d")
    index = []
    for (cam, day_), g in a[ok].groupby(["camera_id", "day"]):
        for t_ in SAMPLE_TIMES:
            target = int(t_[:2]) * 60 + int(t_[3:])
            g2 = g.assign(dist=(g["minute"] - target).abs()).sort_values("dist")
            if not len(g2) or g2["dist"].iloc[0] > SAMPLE_MAX_GAP_MIN:
                continue
            r = g2.iloc[0]
            boxes = dets[(dets["camera_id"] == cam) & (dets["time_slot"] == r["time_slot"])]
            name = f"{cam}_{r['time_slot']:%Y%m%d_%H%M}.jpg"
            draw(DATASET / r["file_path"], boxes, scale=1).save(OUT / "frames" / name, quality=80)
            index.append({"camera_id": cam, "day": day_, "target_time": t_, "time_slot": r["time_slot"], "file": name,
                          **{c: int(r[c]) for c in CLASSES}, "total": int(r["total_vehicles"])})
    pd.DataFrame(index).to_csv(OUT / "frames" / "index.csv", index=False)
    occupancy_examples(a[ok], dets)

    # anomaly pairs
    busy = ep[ep["kind"] == "busy"].sort_values("peak_z", ascending=False).head(12)
    a["mod"] = a["time_slot"].dt.hour * 60 + a["time_slot"].dt.minute
    pairs = []
    for i, e in enumerate(busy.itertuples()):
        rows = a[(a["camera_id"] == e.camera_id) & (a["time_slot"] >= e.start) & (a["time_slot"] <= e.end) & ok]
        peak = rows.loc[rows["total_vehicles"].idxmax()]
        other = a[(a["camera_id"] == e.camera_id) & (a["mod"] == peak["mod"]) & ok
                  & (a["time_slot"].dt.date != peak["time_slot"].date())
                  & (a["is_weekend"] == peak["is_weekend"])]
        other = other.iloc[(other["total_vehicles"] - other["total_vehicles"].median()).abs().argsort()[:1]]
        for tag, r in [("peak", peak), ("usual", other.iloc[0] if len(other) else None)]:
            if r is None:
                continue
            boxes = dets[(dets["camera_id"] == e.camera_id) & (dets["time_slot"] == r["time_slot"])]
            draw(DATASET / r["file_path"], boxes).save(OUT / "anomalies" / f"{i:02d}_{tag}.jpg", quality=82)
        pairs.append({"rank": i, "camera_id": e.camera_id, "location": e.location, "start": e.start, "end": e.end,
                      "peak_z": round(e.peak_z, 1), "report_nearby": e.report_nearby,
                      "peak_time": peak["time_slot"], "peak_count": int(peak["total_vehicles"]),
                      "usual_time": other["time_slot"].iloc[0] if len(other) else None,
                      "usual_count": int(other["total_vehicles"].iloc[0]) if len(other) else None})
    pd.DataFrame(pairs).to_csv(OUT / "anomalies" / "index.csv", index=False)

    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"dashboard data: {size:.1f} MB in {OUT}")
    print(f"frames: {len(index)}, anomaly pairs: {len(pairs)}")


if __name__ == "__main__":
    main()
