"""vc_e12: road area from a pretrained segmentation model, to check the vc_e09 road area (no hand labels).

vc_e09 builds each camera's road area from where vehicle footprints appear. A sample check by Claude (multimodal LLM,
not ground truth) of all 100 overlays (vc_e09 results/claude_sample_check.csv) found 31 cameras where it leaves out
visible road (lanes the detector rarely fires on, the near road at the bottom of the frame) and 17 where it spills onto
a footpath, building or trees. Occupancy divides by that area, so both errors move it.

Method: Mask2Former (Swin-L) trained on Mapillary Vistas, a street-level dataset with many viewpoints, run on 3
quiet daytime frames of each camera, on 3 different days (least traffic covering the road). Each camera's emptiest 5%
of frames is skipped: a first run picked broken frames there (fog, green or smeared images that count as empty). Road = road, lane markings, crosswalk, bike
or service lane, manhole, catch basin, pothole, plus vehicles and riders (they stand on the road). Each frame is
reduced to the vc_e09 64 x 36 grid (cell = road if >= half its pixels are road); a cell is road when it is road in at
least 2 of the 3 frames.

Checks:
- overlap (IoU) with the vc_e09 road area; share of the model's road missing from vc_e09; share of vc_e09 outside it
- do these agree with the sample check (cameras marked "misses road" miss more, "spill" spill more)? AUC
- occupancy with the model's road area: does the evening ranking of cameras change (Spearman with the vc_e09 one)?
- overlay sheets for every camera: green = both, blue = model only, red = vc_e09 only

Output: data/vehicle_counting/vc_e12_road_segmentation/{results/*, sheets/*.jpg}
"""
import json

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import spearmanr

from common import DATASET, PROCESSED, VC_DATA
from vc_e08_wet_road_pilot import auc
from vc_e09_occupancy import DET, GH, GW, THRESHOLD, footprints

OUT = VC_DATA / "vc_e12_road_segmentation"
RES, SHEETS = OUT / "results", OUT / "sheets"
E09 = VC_DATA / "vc_e09_occupancy" / "results"
MODEL = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
ROAD = {"Road", "Lane Marking - General", "Lane Marking - Crosswalk", "Crosswalk - Plain", "Bike Lane", "Service Lane",
        "Manhole", "Catch Basin", "Pothole", "Car", "Bus", "Truck", "Motorcycle", "Motorcyclist", "Bicyclist",
        "Other Rider", "Other Vehicle", "Trailer", "Wheeled Slow"}
N_FRAMES, SKIP_EMPTIEST = 3, 0.05


def to_grid(road: np.ndarray) -> np.ndarray:
    """Pixel road mask -> 64 x 36 cells, road if at least half the cell is road."""
    return np.asarray(Image.fromarray(road.astype(np.float32)).resize((GW, GH), Image.BOX)) >= 0.5


def segment(paths: list) -> list:
    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL).to(device).eval()
    road_ids = [i for i, n in model.config.id2label.items() if n in ROAD]
    assert len(road_ids) == len(ROAD), "class names changed"
    grids = []
    with torch.no_grad():
        for k, p in enumerate(paths):
            img = Image.open(DATASET / p).convert("RGB")
            out = model(**proc(images=img, return_tensors="pt").to(device))
            lab = proc.post_process_semantic_segmentation(out, target_sizes=[img.size[::-1]])[0].cpu().numpy()
            grids.append(to_grid(np.isin(lab, road_ids)))
            if k % 50 == 0:
                print(f"{k}/{len(paths)}", flush=True)
    return grids


def main():
    RES.mkdir(parents=True, exist_ok=True); SHEETS.mkdir(parents=True, exist_ok=True)
    a = pd.read_parquet(PROCESSED / "slot_analysis.parquet")
    ok = a[a["status"] == "ok"]
    day = ok[ok["light_period"] == "day"]
    # quiet frames, skipping each camera's emptiest 5%: those include broken frames cleaning missed (fog, smears)
    day = day[day.groupby("camera_id")["total_vehicles"].rank(pct=True, method="first") > SKIP_EMPTIEST]
    pick = day.sort_values(["camera_id", "total_vehicles", "time_slot"]) \
        .drop_duplicates(["camera_id", "date"]).groupby("camera_id").head(N_FRAMES)  # 3 different days
    assert (pick.groupby("camera_id").size() == N_FRAMES).all()
    grids = segment(pick["file_path"].tolist())
    seg = {cam: np.mean([grids[i] for i in np.flatnonzero((pick["camera_id"] == cam).values)], axis=0) >= 2 / 3
           for cam in pick["camera_id"].unique()}
    e09 = dict(np.load(E09 / "road_masks.npz"))
    np.savez_compressed(RES / "road_masks_seg.npz", **{str(c): m for c, m in seg.items()})

    # compare masks; occupancy with the model's road area (same footprints as vc_e09)
    det = pd.read_parquet(DET)
    det = det[det["score"] >= THRESHOLD]
    frames = ok[["camera_id", "time_slot", "width", "height", "light_period", "total_vehicles"]]
    rows, occ_rows = [], []
    for cam, fr in frames.groupby("camera_id"):
        fr = fr.reset_index(drop=True)
        s, m = seg[cam], e09[str(cam)]
        g = footprints(det[det["camera_id"] == cam], fr)
        occ_rows.append(fr[["camera_id", "time_slot", "light_period", "total_vehicles"]].assign(
            occupancy_seg=((g & s).reshape(len(fr), -1).sum(1) / max(s.sum(), 1)).round(4)))
        rows.append({"camera_id": cam, "seg_cells": int(s.sum()), "e09_cells": int(m.sum()),
                     "iou": round((s & m).sum() / max((s | m).sum(), 1), 3),
                     "seg_missing_from_e09": round((s & ~m).sum() / max(s.sum(), 1), 3),
                     "e09_outside_seg": round((m & ~s).sum() / max(m.sum(), 1), 3)})
        img = Image.open(DATASET / pick.loc[pick["camera_id"] == cam, "file_path"].iloc[0]).convert("RGB").resize((GW * 8, GH * 8))
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
        for (r, c), col in [(rc, (0, 200, 80, 100)) for rc in zip(*np.nonzero(s & m))] + \
                           [(rc, (40, 110, 255, 120)) for rc in zip(*np.nonzero(s & ~m))] + \
                           [(rc, (230, 40, 40, 120)) for rc in zip(*np.nonzero(m & ~s))]:
            d.rectangle([c * 8, r * 8, c * 8 + 7, r * 8 + 7], fill=col)
        img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
        ImageDraw.Draw(img).text((4, 4), f"cam {cam} IoU {rows[-1]['iou']:.2f}", fill="white")
        img.save(SHEETS / f"cam_{cam}.jpg", quality=80)
    cams = pd.DataFrame(rows)
    occ = pd.concat(occ_rows)
    assert occ["occupancy_seg"].between(0, 1).all() and len(occ) == len(frames)
    occ.to_parquet(RES / "occupancy_seg.parquet", index=False)

    # agreement with the vc_e09 sample check (Claude, not ground truth)
    chk = pd.read_csv(E09 / "claude_sample_check.csv")
    cams = cams.merge(chk, on="camera_id", how="left")
    v = cams["verdict"]
    agree = {"AUC seg_missing_from_e09, 'misses road' vs others": round(auc(cams.loc[v == "misses road", "seg_missing_from_e09"],
                                                                           cams.loc[v != "misses road", "seg_missing_from_e09"]), 3),
             "AUC e09_outside_seg, 'spill' vs others": round(auc(cams.loc[v == "spill", "e09_outside_seg"],
                                                                 cams.loc[v != "spill", "e09_outside_seg"]), 3),
             "median by verdict": cams.groupby("verdict")[["iou", "seg_missing_from_e09", "e09_outside_seg"]].median().round(3).to_dict("index")}

    # evening ranking: weekday 16:30-18:30
    o9 = pd.read_parquet(E09 / "occupancy.parquet")
    occ = occ.merge(o9[["camera_id", "time_slot", "occupancy"]], on=["camera_id", "time_slot"])
    pm = occ[(occ["light_period"] == "day") & occ["time_slot"].dt.strftime("%H:%M").between("16:30", "18:30")
             & (occ["time_slot"].dt.dayofweek < 5)]
    pmc = pm.groupby("camera_id").agg(pm_occupancy_e09=("occupancy", "mean"), pm_occupancy_seg=("occupancy_seg", "mean"),
                                      pm_count=("total_vehicles", "mean")).round(3).reset_index()
    cams = cams.merge(pmc, on="camera_id", how="left")
    use = cams[cams["seg_cells"] >= 50]
    cams.to_csv(RES / "per_camera.csv", index=False)
    within = occ[occ["light_period"] == "day"].groupby("camera_id").apply(
        lambda d: spearmanr(d["occupancy"], d["occupancy_seg"])[0], include_groups=False)
    f = {"cameras": int(len(cams)), "cameras_with_seg_road_ge_50_cells": int(len(use)),
         "iou": {"median": float(use["iou"].median()), "p10": float(use["iou"].quantile(0.1))},
         "seg_missing_from_e09_median": float(use["seg_missing_from_e09"].median()),
         "e09_outside_seg_median": float(use["e09_outside_seg"].median()),
         "agreement_with_claude_sample_check": agree,
         "within_camera_spearman_e09_vs_seg_occupancy_median": round(float(within.median()), 3),
         "across_cameras_spearman_pm_occupancy_e09_vs_seg": round(float(spearmanr(use["pm_occupancy_e09"], use["pm_occupancy_seg"])[0]), 3),
         "across_cameras_spearman_pm_occupancy_seg_vs_pm_count": round(float(spearmanr(use["pm_occupancy_seg"], use["pm_count"])[0]), 3),
         "fullest_pm_seg": use.sort_values("pm_occupancy_seg", ascending=False).head(8)[
             ["camera_id", "pm_occupancy_seg", "pm_occupancy_e09", "pm_count"]].to_dict("records")}
    (RES / "findings.json").write_text(json.dumps(f, indent=2, ensure_ascii=False, default=str))
    print(json.dumps(f, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
