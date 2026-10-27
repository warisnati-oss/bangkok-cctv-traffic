"""vc_e01 step 3: compare teacher candidates without ground truth.

1. Each run is cut at its library's usual score threshold (scores are not
   comparable across model families): YOLO 0.25, RF-DETR 0.5, Grounding DINO 0.35.
   Overlapping boxes (IoU > 0.7, any class) are merged, keeping the highest score,
   so one vehicle is never counted twice under two labels.
2. Counts per frame, by bucket (day_dry / day_rain / dusk / night) and class.
3. Pairwise agreement: boxes matched one-to-one at IoU >= 0.5 (class ignored);
   F1 = 2 * matched / (boxes_a + boxes_b).
4. Consensus: one representative run per model family; a box is "consensus"
   if >= 3 of the 4 families have a matching box. Per run: consensus_recall
   (share of consensus boxes it finds) and unique boxes (found by no other
   family). Consensus favours what most models see, so it is a reference,
   not ground truth; unique boxes are checked visually (vc_e01_review_sheets.py).
5. Class agreement on matched boxes with RF-DETR (YOLO26 for RF-DETR itself), and speed.

Output: data/vehicle_counting/vc_e01_teacher_benchmark/results/*.csv, unique_boxes.parquet
"""
import numpy as np
import pandas as pd

from common import VC_DATA

EXP_DIR = VC_DATA / "vc_e01_teacher_benchmark"
OUT = EXP_DIR / "results"
THRESHOLDS = {"yolo": 0.25, "rfdetr": 0.5, "gdino": 0.35}
FAMILIES = {   # representative run per model family, used for consensus
    "yolo11x": "yolo11x_1280", "yolo26x": "yolo26x_1280", "rfdetr": "rfdetr_l", "gdino_base": "gdino_base_coco4",
}
# MM-Grounding-DINO is excluded: with transformers 5.13.1 the checkpoint loads without
# missing keys, but its raw boxes are degenerate (width ~0.004, height ~0.6 of the image),
# so it matches no other model (F1 = 0.00). Its detection files are kept as evidence.
EXCLUDED_RUNS = ["mmgdino_tiny_coco4", "mmgdino_tiny_thai7"]
MATCH_IOU, MERGE_IOU, CONSENSUS_MIN = 0.5, 0.7, 3


def family_kind(run_id: str) -> str:
    return "yolo" if run_id.startswith("yolo") else "rfdetr" if run_id.startswith("rfdetr") else "gdino"


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def merge_overlaps(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("score", ascending=False)
    boxes, keep = g[["x1", "y1", "x2", "y2"]].values, []
    for i in range(len(g)):
        if not keep or iou_matrix(boxes[i:i + 1], boxes[keep]).max() <= MERGE_IOU:
            keep.append(i)
    return g.iloc[keep]


def greedy_match(a: np.ndarray, b: np.ndarray) -> list[tuple[int, int]]:
    iou = iou_matrix(a, b)
    pairs = []
    while iou.size and iou.max() >= MATCH_IOU:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        pairs.append((i, j)); iou[i, :] = 0; iou[:, j] = 0
    return pairs


def load_detections() -> pd.DataFrame:
    dets = pd.concat([pd.read_parquet(p) for p in sorted((EXP_DIR / "detections").glob("*.parquet"))])
    dets = dets[~dets["run_id"].isin(EXCLUDED_RUNS)]
    dets = dets[dets["score"] >= dets["run_id"].map(lambda r: THRESHOLDS[family_kind(r)])]
    return pd.concat([merge_overlaps(g) for _, g in dets.groupby(["run_id", "frame_id"])], ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = pd.read_csv(EXP_DIR / "benchmark_frames.csv")
    dets = load_detections()
    runs = sorted(dets["run_id"].unique())
    log = pd.read_csv(EXP_DIR / "runs_log.csv").set_index("run_id")

    # 2. counts
    counts = (dets.groupby(["run_id", "frame_id"]).size().unstack(0).reindex(frames["frame_id"]).fillna(0))
    by_bucket = counts.join(frames.set_index("frame_id")["bucket"]).groupby("bucket").mean().T.round(1)
    by_bucket["all"] = counts.mean().round(1)
    by_bucket["sec_per_img"] = log["sec_per_img"]
    by_bucket.sort_values("all").to_csv(OUT / "mean_count_per_frame.csv")
    by_class = dets.groupby(["run_id", "label"]).size().unstack(fill_value=0)
    by_class.to_csv(OUT / "boxes_by_class.csv")

    # 3. pairwise agreement
    boxes = {(r, f): g[["x1", "y1", "x2", "y2"]].values for (r, f), g in dets.groupby(["run_id", "frame_id"])}
    empty = np.zeros((0, 4))
    f1 = pd.DataFrame(index=runs, columns=runs, dtype=float)
    for a in runs:
        for b in runs:
            m = na = nb = 0
            for fid in frames["frame_id"]:
                ba, bb = boxes.get((a, fid), empty), boxes.get((b, fid), empty)
                m += len(greedy_match(ba, bb)); na += len(ba); nb += len(bb)
            f1.loc[a, b] = 2 * m / (na + nb) if na + nb else np.nan
    f1.round(2).to_csv(OUT / "pairwise_f1.csv")

    # 4. consensus set: boxes of the family representatives supported by >= CONSENSUS_MIN families
    fam_runs = list(FAMILIES.values())
    consensus = {}
    for fid in frames["frame_id"]:
        cand = []
        for r in fam_runs:
            rb = boxes.get((r, fid), empty)
            support = np.ones(len(rb), dtype=int)
            for o in fam_runs:
                if o != r:
                    for i, _ in greedy_match(rb, boxes.get((o, fid), empty)):
                        support[i] += 1
            cand += list(rb[support >= CONSENSUS_MIN])
        kept = []
        for c in cand:                               # same vehicle seen by several families -> one box
            if not kept or iou_matrix(np.array([c]), np.array(kept)).max() < MATCH_IOU:
                kept.append(c)
        consensus[fid] = np.array(kept).reshape(-1, 4)

    rows, unique, class_agree = [], [], []
    ref = FAMILIES["rfdetr"]
    for run in runs:
        own_family = run.split("_")[0]
        others = [r for r in fam_runs if r.split("_")[0] != own_family]
        n_total = n_unique = n_cons = n_cons_found = 0
        for fid in frames["frame_id"]:
            mine = dets[(dets["run_id"] == run) & (dets["frame_id"] == fid)].reset_index(drop=True)
            mb = mine[["x1", "y1", "x2", "y2"]].values
            support = np.zeros(len(mb), dtype=int)
            for o in others:
                for i, _ in greedy_match(mb, boxes.get((o, fid), empty)):
                    support[i] += 1
            unique.append(mine[support == 0])
            n_total += len(mb); n_unique += int((support == 0).sum())
            n_cons += len(consensus[fid]); n_cons_found += len(greedy_match(consensus[fid], mb))
            # 5. class agreement with the RF-DETR reference (YOLO26 when the run is RF-DETR itself)
            other = ref if run.split("_")[0] != "rfdetr" else FAMILIES["yolo26x"]
            ob = dets[(dets["run_id"] == other) & (dets["frame_id"] == fid)].reset_index(drop=True)
            for i, j in greedy_match(mb, ob[["x1", "y1", "x2", "y2"]].values):
                class_agree.append((run, mine.at[i, "label"] == ob.at[j, "label"]))
        rows.append({"run_id": run, "boxes": n_total, "consensus_recall": round(n_cons_found / max(n_cons, 1), 3),
                     "unique_boxes": n_unique, "unique_share": round(n_unique / max(n_total, 1), 3)})
    cons = pd.DataFrame(rows).set_index("run_id")
    cons["class_agreement_with_ref"] = (pd.DataFrame(class_agree, columns=["run_id", "same"])
                                        .groupby("run_id")["same"].mean().round(3))
    cons["sec_per_img"] = log["sec_per_img"]
    cons.sort_values("consensus_recall").to_csv(OUT / "consensus_summary.csv")
    pd.concat(unique).to_parquet(OUT / "unique_boxes.parquet", index=False)
    print(f"consensus set: {sum(len(v) for v in consensus.values())} boxes "
          f"(>= {CONSENSUS_MIN} of {len(fam_runs)} families)")

    pd.set_option("display.width", 200)
    print("== mean vehicles per frame (by bucket) and speed\n", by_bucket.sort_values("all").to_string())
    print("\n== boxes by class\n", by_class.to_string())
    print("\n== consensus summary\n", cons.sort_values("consensus_recall").to_string())
    print("\n== pairwise F1 (family representatives)\n", f1.loc[fam_runs, fam_runs].round(2).to_string())
    print(f"\nsaved to {OUT}")


if __name__ == "__main__":
    main()
