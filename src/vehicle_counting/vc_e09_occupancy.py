"""vc_e09: how full is the road? Occupancy from the saved vehicle boxes (feasibility check, CPU only, no labels).

Why: a count depends on how much road the camera sees, so 30 vehicles can be a jam on a narrow street or light
traffic on a wide one. Occupancy = share of the camera's road area covered by vehicles; a full road is near 1
whatever its width, so it could compare cameras with each other.

Method (from vc_e06 boxes with score >= 0.40, the counting threshold):
1. Grid of 64 x 36 cells over each frame (coordinates scaled by that frame's size).
2. Footprint of a vehicle = the lower half of its box (the part on the road; tall buses otherwise cover sky).
3. Road area of a camera = cells covered by a footprint in >= 5% of its daytime frames (built from the week itself,
   no drawing by hand).
4. Occupancy of a frame = share of the road cells covered by a footprint.

Checks (is it measurable across camera angles?):
- road area stable: built from 25-28 Aug vs 29-31 Aug, overlap (IoU) per camera
- within each camera, occupancy follows the count (Spearman), but levels off when the road is full
- across cameras, occupancy at the busiest times vs the count at those times: if they rank cameras differently,
  occupancy carries information the count does not
- overlay sheets of the road area on one frame per camera, for a sample check by Claude (multimodal LLM), not ground truth

Output: data/vehicle_counting/vc_e09_occupancy/{results/*.csv|parquet|npz, results/findings.json, sheets/*.jpg}
"""
import json

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import spearmanr

from common import DATASET, PROCESSED, VC_DATA

OUT = VC_DATA / "vc_e09_occupancy"
RES, SHEETS = OUT / "results", OUT / "sheets"
DET = VC_DATA / "vc_e06_count_all" / "detections.parquet"
GW, GH, THRESHOLD, ROAD_SHARE = 64, 36, 0.40, 0.05
SPLIT = pd.Timestamp("2026-08-29")


def footprints(det: pd.DataFrame, frames: pd.DataFrame) -> np.ndarray:
    """Boolean grid per frame (frames order): cells covered by the lower half of any box."""
    grid = np.zeros((len(frames), GH, GW), bool)
    idx = pd.Series(np.arange(len(frames)), index=pd.MultiIndex.from_frame(frames[["camera_id", "time_slot"]]))
    d = det.join(frames.set_index(["camera_id", "time_slot"])[["width", "height"]], on=["camera_id", "time_slot"])
    fi = idx.reindex(pd.MultiIndex.from_frame(d[["camera_id", "time_slot"]])).values
    c0 = np.clip((d["x1"] / d["width"] * GW).astype(int), 0, GW - 1).values
    c1 = np.clip(np.ceil(d["x2"] / d["width"] * GW).astype(int), 1, GW).values
    r0 = np.clip((((d["y1"] + d["y2"]) / 2) / d["height"] * GH).astype(int), 0, GH - 1).values
    r1 = np.clip(np.ceil(d["y2"] / d["height"] * GH).astype(int), 1, GH).values
    for f, a, b, c, e in zip(fi, r0, r1, c0, c1):
        grid[f, a:max(b, a + 1), c:max(e, c + 1)] = True
    return grid


def road_mask(grid: np.ndarray, use: np.ndarray) -> np.ndarray:
    return grid[use].mean(axis=0) >= ROAD_SHARE if use.any() else np.zeros((GH, GW), bool)


def main():
    RES.mkdir(parents=True, exist_ok=True); SHEETS.mkdir(parents=True, exist_ok=True)
    a = pd.read_parquet(PROCESSED / "slot_analysis.parquet")
    frames = a[a["status"] == "ok"][["camera_id", "time_slot", "file_path", "width", "height", "light_period",
                                     "total_vehicles", "location_en"]].reset_index(drop=True)
    det = pd.read_parquet(DET)
    det = det[det["score"] >= THRESHOLD]
    occ_rows, cam_rows, masks = [], [], {}
    for cam, fr in frames.groupby("camera_id"):
        fr = fr.reset_index(drop=True)
        g = footprints(det[det["camera_id"] == cam], fr)
        day = (fr["light_period"] == "day").values
        mask = road_mask(g, day)
        masks[str(cam)] = mask
        m1, m2 = road_mask(g, day & (fr["time_slot"] < SPLIT).values), road_mask(g, day & (fr["time_slot"] >= SPLIT).values)
        iou = (m1 & m2).sum() / max((m1 | m2).sum(), 1)
        occ = (g & mask).reshape(len(fr), -1).sum(1) / max(mask.sum(), 1)
        occ_rows.append(fr[["camera_id", "time_slot", "light_period", "total_vehicles"]].assign(occupancy=occ.round(4)))
        rho = spearmanr(occ[day], fr.loc[day, "total_vehicles"])[0] if day.sum() > 10 else np.nan
        cam_rows.append({"camera_id": cam, "location_en": fr["location_en"].iloc[0], "road_cells": int(mask.sum()),
                         "road_share_of_frame": round(mask.mean(), 3), "mask_iou_split_week": round(float(iou), 3),
                         "spearman_occ_vs_count_day": round(float(rho), 3)})
        if cam_rows[-1]["road_cells"]:  # overlay: road area in yellow on the busiest daytime frame
            k = int(np.argmax(np.where(day, fr["total_vehicles"].values, -1)))
            img = Image.open(DATASET / fr.loc[k, "file_path"]).convert("RGB").resize((GW * 8, GH * 8))
            ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
            for r, c in zip(*np.nonzero(mask)):
                d.rectangle([c * 8, r * 8, c * 8 + 7, r * 8 + 7], fill=(255, 210, 0, 90))
            img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
            ImageDraw.Draw(img).text((4, 4), f"cam {cam} occ {occ[k]:.2f} n={int(fr.loc[k, 'total_vehicles'])}", fill="white")
            img.save(SHEETS / f"cam_{cam}.jpg", quality=80)
    np.savez_compressed(RES / "road_masks.npz", **masks)  # reused by vc_e10 (wet road on the road area only)
    occ = pd.concat(occ_rows)
    cams = pd.DataFrame(cam_rows)
    assert occ["occupancy"].between(0, 1).all() and len(occ) == len(frames)
    occ.to_parquet(RES / "occupancy.parquet", index=False)

    # busiest times: weekday 16:30-18:30, per camera
    day = occ[occ["light_period"] == "day"]
    pm = day[day["time_slot"].dt.strftime("%H:%M").between("16:30", "18:30") & (day["time_slot"].dt.dayofweek < 5)]
    cams = cams.merge(pm.groupby("camera_id").agg(pm_occupancy=("occupancy", "mean"), pm_count=("total_vehicles", "mean"),
                                                  p95_occupancy=("occupancy", lambda s: s.quantile(0.95))).round(3).reset_index())
    cams.to_csv(RES / "per_camera.csv", index=False)
    usable = cams[cams["road_cells"] >= 50]
    # saturation: occupancy by count decile within camera (pooled)
    day = day.assign(count_decile=day.groupby("camera_id")["total_vehicles"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 10, labels=False)))
    sat = day.groupby("count_decile")[["total_vehicles", "occupancy"]].mean().round(3)
    sat.to_csv(RES / "occupancy_by_count_decile.csv")
    f = {"cameras": int(len(cams)), "cameras_with_road_area_ge_50_cells": int(len(usable)),
         "road_share_of_frame_median": float(cams["road_share_of_frame"].median()),
         "mask_iou_split_week": {"median": float(usable["mask_iou_split_week"].median()),
                                 "p10": float(usable["mask_iou_split_week"].quantile(0.1))},
         "within_camera_spearman_occ_vs_count": {"median": float(usable["spearman_occ_vs_count_day"].median()),
                                                 "min": float(usable["spearman_occ_vs_count_day"].min())},
         "across_cameras_spearman_pm_occupancy_vs_pm_count": round(float(spearmanr(usable["pm_occupancy"], usable["pm_count"])[0]), 3),
         "occupancy_by_count_decile": sat.reset_index().to_dict("records"),
         "fullest_pm": usable.sort_values("pm_occupancy", ascending=False).head(8)[["camera_id", "location_en", "pm_occupancy", "pm_count"]].to_dict("records"),
         "most_vehicles_pm": usable.sort_values("pm_count", ascending=False).head(8)[["camera_id", "location_en", "pm_occupancy", "pm_count"]].to_dict("records")}
    (RES / "findings.json").write_text(json.dumps(f, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({k: v for k, v in f.items() if k not in ("fullest_pm", "most_vehicles_pm", "occupancy_by_count_decile")}, indent=1))
    print(sat.to_string()); print(pd.DataFrame(f["fullest_pm"]).to_string()); print(pd.DataFrame(f["most_vehicles_pm"]).to_string())


if __name__ == "__main__":
    main()
