"""vc_e02 step 2: test the YOLO26 + RF-DETR teacher ensemble on the vc_e01 benchmark frames.

Re-uses the vc_e01 detections (saved down to score 0.05), so no detector is re-run.

Runs (overlay mask OFF for all; see the mask check below):
    yolo26x_1280_alone    YOLO26-x@1280 alone, score >= 0.25
    rfdetr_l_alone        RF-DETR-L alone, score >= 0.5
    yolo26x_1280_masked   YOLO26-x@1280 alone with the overlay mask ON (only to list the
                          boxes the mask would remove, for the visual check)
    ens_v1                both agree (YOLO >= 0.10, RF-DETR >= 0.20) OR single YOLO >= 0.25 / RF-DETR >= 0.5
    ens_v2                as v1, stricter singles: YOLO >= 0.40 / RF-DETR >= 0.60
    ens_v3                only boxes both models agree on
    ens_v1_tta            as v1, with yolo26x_1280_tta instead of yolo26x_1280
Evaluation (same as vc_e01): mean count per frame by bucket, boxes by class,
recall of the vc_e01 consensus set (>= 3 of 4 families), source of each kept box.
Review sheets: boxes removed by the overlay mask, single-model boxes kept by ens_v1,
"weak pairs" (both models agree but each is below its own threshold), and panels
(YOLO26 / RF-DETR / ens_v1) for the vc_e01 hard frames.

Output: data/vehicle_counting/vc_e02_teacher_ensemble/{detections,results,review}/
"""
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import vc_e01_compare as e01
from common import DATASET, VC_DATA
from ensemble import BOX, fuse, greedy_match, iou_matrix, overlay_share, prepare
from vc_e01_review_sheets import COLORS, draw_panel

E01 = VC_DATA / "vc_e01_teacher_benchmark"
OUT = VC_DATA / "vc_e02_teacher_ensemble"
SEED = 531

RUNS = {
    "yolo26x_1280_alone":  dict(single="yolo26x_1280", thr=0.25),
    "rfdetr_l_alone":      dict(single="rfdetr_l", thr=0.5),
    "yolo26x_1280_masked": dict(single="yolo26x_1280", thr=0.25, mask=True),
    "ens_v1":     dict(a="yolo26x_1280", b="rfdetr_l", low=(0.10, 0.20), single=(0.25, 0.50)),
    "ens_v2":     dict(a="yolo26x_1280", b="rfdetr_l", low=(0.10, 0.20), single=(0.40, 0.60)),
    "ens_v3":     dict(a="yolo26x_1280", b="rfdetr_l", low=(0.10, 0.20), single=(1.1, 1.1), pairs_only=True),
    "ens_v1_tta": dict(a="yolo26x_1280_tta", b="rfdetr_l", low=(0.10, 0.20), single=(0.25, 0.50)),
}


def raw(run_id: str) -> pd.DataFrame:
    return pd.read_parquet(E01 / "detections" / f"{run_id}.parquet")


def run_all(frames: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cache = {r: raw(r) for r in {"yolo26x_1280", "yolo26x_1280_tta", "rfdetr_l"}}
    out, dropped = [], []
    for run_id, cfg in RUNS.items():
        for f in frames.itertuples():
            if "single" in cfg and isinstance(cfg["single"], str):
                d = cache[cfg["single"]]; d = d[d["frame_id"] == f.frame_id]
                kept, n_drop = prepare(d, f.camera_id, cfg["thr"], use_mask=cfg.get("mask", False))
                kept = kept.assign(source="single")
                if n_drop:
                    b = d[d["score"] >= cfg["thr"]]
                    b = b[overlay_share(f.camera_id, b) >= 0.5]
                    dropped.append(b.assign(run_id=run_id, camera_id=f.camera_id))
            else:
                da = cache[cfg["a"]]; db = cache[cfg["b"]]
                a, _ = prepare(da[da["frame_id"] == f.frame_id], f.camera_id, cfg["low"][0])
                b, _ = prepare(db[db["frame_id"] == f.frame_id], f.camera_id, cfg["low"][1])
                kept = fuse(a, b, *cfg["single"], pairs_only=cfg.get("pairs_only", False))
            out.append(kept.assign(run_id=run_id, frame_id=f.frame_id))
    dets = pd.concat(out, ignore_index=True)
    (OUT / "detections").mkdir(parents=True, exist_ok=True)
    for run_id, g in dets.groupby("run_id"):
        g.to_parquet(OUT / "detections" / f"{run_id}.parquet", index=False)
    return dets, pd.concat(dropped, ignore_index=True) if dropped else pd.DataFrame()


def consensus_set(frames: pd.DataFrame) -> dict:
    """Recompute the vc_e01 consensus (>= 3 of 4 families) exactly as vc_e01_compare does."""
    d = e01.load_detections()
    fam = list(e01.FAMILIES.values())
    boxes = {(r, f): g[BOX].values for (r, f), g in d[d["run_id"].isin(fam)].groupby(["run_id", "frame_id"])}
    empty, cons = np.zeros((0, 4)), {}
    for fid in frames["frame_id"]:
        cand = []
        for r in fam:
            rb = boxes.get((r, fid), empty)
            support = np.ones(len(rb), dtype=int)
            for o in fam:
                if o != r:
                    for i, _ in greedy_match(rb, boxes.get((o, fid), empty)):
                        support[i] += 1
            cand += list(rb[support >= e01.CONSENSUS_MIN])
        kept = []
        for c in cand:
            if not kept or iou_matrix(np.array([c]), np.array(kept)).max() < 0.5:
                kept.append(c)
        cons[fid] = np.array(kept).reshape(-1, 4)
    return cons


def evaluate(frames: pd.DataFrame, dets: pd.DataFrame) -> pd.DataFrame:
    cons = consensus_set(frames)
    n_cons = sum(len(v) for v in cons.values())
    res = (OUT / "results"); res.mkdir(parents=True, exist_ok=True)
    counts = dets.groupby(["run_id", "frame_id"]).size().unstack(0).reindex(frames["frame_id"]).fillna(0)
    by_bucket = counts.join(frames.set_index("frame_id")["bucket"]).groupby("bucket").mean().T.round(1)
    by_bucket["all"] = counts.mean().round(1)
    rows = []
    for run_id, g in dets.groupby("run_id"):
        found = sum(len(greedy_match(cons[f], g[g["frame_id"] == f][BOX].values)) for f in frames["frame_id"])
        src = g["source"].value_counts()
        rows.append({"run_id": run_id, "boxes": len(g), "consensus_recall": round(found / n_cons, 3),
                     "from_both": int(src.get("both", 0)), "yolo_only": int(src.get("yolo_only", 0)),
                     "rfdetr_only": int(src.get("rfdetr_only", 0))})
    summary = pd.DataFrame(rows).set_index("run_id").join(by_bucket)
    summary = summary.join(dets.groupby(["run_id", "label"]).size().unstack(fill_value=0))
    summary.sort_values("consensus_recall").to_csv(res / "summary.csv")
    print(f"consensus set: {n_cons} boxes")
    return summary


def crop_sheet(boxes: pd.DataFrame, paths: pd.Series, out_png, n: int = 40, cols: int = 8):
    b = boxes.sample(min(n, len(boxes)), random_state=SEED).reset_index(drop=True)
    tiles = []
    for i, r in b.iterrows():
        img = Image.open(DATASET / paths[r.frame_id]).convert("RGB")
        cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
        half = max(r.x2 - r.x1, r.y2 - r.y1, 24)
        crop = img.crop((cx - half, cy - half, cx + half, cy + half)).resize((128, 128), Image.BICUBIC)
        s = 128 / (2 * half); d = ImageDraw.Draw(crop)
        d.rectangle([(r.x1 - cx + half) * s, (r.y1 - cy + half) * s, (r.x2 - cx + half) * s, (r.y2 - cy + half) * s],
                    outline=COLORS.get(r.label, (255, 255, 255)), width=2)
        d.rectangle([0, 0, 128, 12], fill=(0, 0, 0)); d.text((2, 0), f"{i} {r.label[:5]} {r.score:.2f}", fill=(255, 255, 0))
        tiles.append(crop)
    sheet = Image.new("RGB", (cols * 130, max(1, (len(tiles) + cols - 1) // cols) * 130), (40, 40, 40))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 130, (i // cols) * 130))
    sheet.save(out_png)
    b.to_csv(str(out_png).replace(".png", "_index.csv"), index_label="crop_idx")


def review(frames: pd.DataFrame, dets: pd.DataFrame, dropped: pd.DataFrame):
    rv = OUT / "review"; rv.mkdir(parents=True, exist_ok=True)
    paths = frames.set_index("frame_id")["file_path"]
    if len(dropped):
        crop_sheet(dropped, paths, rv / "mask_dropped.png")
    v1 = dets[dets["run_id"] == "ens_v1"]
    crop_sheet(v1[v1["source"] == "yolo_only"], paths, rv / "ens_v1_yolo_only.png")
    crop_sheet(v1[v1["source"] == "rfdetr_only"], paths, rv / "ens_v1_rfdetr_only.png")
    weak_pairs = v1[(v1["source"] == "both") & (v1["score_a"] < 0.25) & (v1["score_b"] < 0.5)]
    crop_sheet(weak_pairs, paths, rv / "ens_v1_weak_pairs.png")   # neither model alone would keep these
    print(f"ens_v1 weak pairs (both models below their own threshold): {len(weak_pairs)}")
    hard = sorted(p.stem.split("_")[-1] for p in (E01 / "review").glob("panels_*.png"))
    for fid in hard:
        f = frames.set_index("frame_id").loc[fid]
        img = Image.open(DATASET / f.file_path).convert("RGB")
        runs = ["yolo26x_1280_alone", "rfdetr_l_alone", "ens_v1"]
        panels = [draw_panel(img, dets[(dets["run_id"] == r) & (dets["frame_id"] == fid)], r) for r in runs]
        w, h = panels[0].size
        sheet = Image.new("RGB", (3 * w, h))
        for i, p in enumerate(panels):
            sheet.paste(p, (i * w, 0))
        sheet.save(rv / f"panels_{f.bucket}_{fid}.png")


def main():
    frames = pd.read_csv(E01 / "benchmark_frames.csv")
    dets, dropped = run_all(frames)
    summary = evaluate(frames, dets)
    review(frames, dets, dropped)
    pd.set_option("display.width", 250)
    print(summary.sort_values("consensus_recall").to_string())
    print(f"\nboxes removed by overlay mask: "
          f"{dropped.groupby('run_id').size().to_dict() if len(dropped) else 0}")
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
