"""vc_e04: evaluate students against the teacher's labels (the only reference we have).

For every predictions/<run_id>.parquet (val + test frames):
1. Operating threshold: chosen on the VAL cameras as the score threshold that makes the
   student's total vehicle count closest to the teacher's (counts are what the project uses).
   Never tuned on test.
2. On the TEST cameras (20 cameras never seen in training), at that threshold:
   - AP50: average precision at IoU 0.5, class-agnostic and per class, vs teacher boxes
   - precision / recall / F1 at IoU 0.5 (class-agnostic)
   - count error per frame: MAE of the total and per class, and bias (% over/under count)
   - total-count MAE by bucket (day / day_rain / dusk / night)
3. Speed from runs_log.csv.

Output: data/vehicle_counting/vc_e04_student_training/results/{summary.csv, by_bucket.csv}
"""
import numpy as np
import pandas as pd

from common import VC_DATA, VEHICLE_CLASSES
from ensemble import BOX, greedy_match

E03 = VC_DATA / "vc_e03_pseudo_labels"
OUT = VC_DATA / "vc_e04_student_training"
THRESHOLDS = np.round(np.arange(0.10, 0.71, 0.025), 3)


def ap50(pred: pd.DataFrame, ref: pd.DataFrame, frames: list) -> float:
    """VOC-style AP at IoU 0.5 (all-point interpolation)."""
    hits, scores, n_ref = [], [], 0
    for fid in frames:
        p = pred[pred["frame_id"] == fid].sort_values("score", ascending=False)
        r = ref[ref["frame_id"] == fid][BOX].values
        n_ref += len(r)
        used = np.zeros(len(r), dtype=bool)
        for row in p.itertuples():
            ok = False
            if len(r):
                b = np.array([[row.x1, row.y1, row.x2, row.y2]])
                from ensemble import iou_matrix
                iou = iou_matrix(b, r)[0]; iou[used] = 0
                j = iou.argmax()
                if iou[j] >= 0.5:
                    used[j] = True; ok = True
            hits.append(ok); scores.append(row.score)
    if n_ref == 0 or not hits:
        return np.nan
    order = np.argsort(-np.array(scores)); tp = np.array(hits)[order].astype(float)
    tp_c, fp_c = np.cumsum(tp), np.cumsum(1 - tp)
    recall, precision = tp_c / n_ref, tp_c / np.maximum(tp_c + fp_c, 1e-9)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    r = np.concatenate([[0], recall]); p = np.concatenate([[precision[0] if len(precision) else 0], precision])
    return float(np.sum((r[1:] - r[:-1]) * p[1:]))


def counts(df: pd.DataFrame, frames: list) -> pd.DataFrame:
    c = df.groupby(["frame_id", "label"]).size().unstack(fill_value=0)
    return c.reindex(index=frames, columns=VEHICLE_CLASSES, fill_value=0)


def main(out=OUT):
    frames = pd.read_csv(E03 / "frames.csv")
    labels = pd.read_parquet(E03 / "pseudo_labels_final.parquet")
    ref = labels[labels["label"].notna()]
    val_ids = frames.loc[frames["split"] == "val", "frame_id"].tolist()
    test_ids = frames.loc[frames["split"] == "test", "frame_id"].tolist()
    ref_val_total = counts(ref, val_ids).sum(axis=1)
    ref_test = counts(ref, test_ids)
    log = pd.read_csv(out / "runs_log.csv").set_index("run_id")

    rows, buckets = [], []
    for path in sorted((out / "predictions").glob("*.parquet")):
        run_id = path.stem
        pred = pd.read_parquet(path)
        # 1. threshold on val: student total count closest to teacher's
        pv = pred[pred["frame_id"].isin(val_ids)]
        mae_by_t = {t: (counts(pv[pv["score"] >= t], val_ids).sum(axis=1) - ref_val_total).abs().mean()
                    for t in THRESHOLDS}
        thr = min(mae_by_t, key=mae_by_t.get)
        # 2. test metrics
        pt_all = pred[pred["frame_id"].isin(test_ids)]
        pt = pt_all[pt_all["score"] >= thr]
        m = n_p = n_r = 0
        for fid in test_ids:
            a = pt[pt["frame_id"] == fid][BOX].values; b = ref[ref["frame_id"] == fid][BOX].values
            m += len(greedy_match(a, b)); n_p += len(a); n_r += len(b)
        prec, rec = m / max(n_p, 1), m / max(n_r, 1)
        c = counts(pt, test_ids)
        err = c - ref_test
        row = {"run_id": run_id, "threshold": thr,
               "AP50": round(ap50(pt_all, ref, test_ids), 3),
               "precision": round(prec, 3), "recall": round(rec, 3), "F1": round(2 * prec * rec / max(prec + rec, 1e-9), 3),
               "count_MAE_total": round(err.sum(axis=1).abs().mean(), 2),
               "count_bias_pct": round(100 * err.sum().sum() / ref_test.sum().sum(), 1)}
        for cl in VEHICLE_CLASSES:
            row[f"MAE_{cl}"] = round(err[cl].abs().mean(), 2)
            row[f"AP50_{cl}"] = round(ap50(pt_all[pt_all["label"] == cl], ref[ref["label"] == cl], test_ids), 3)
        row["sec_per_img"] = log.at[run_id, "sec_per_img"] if run_id in log.index else np.nan
        row["train_minutes"] = log.at[run_id, "train_minutes"] if run_id in log.index else np.nan
        rows.append(row)
        b = frames[frames["split"] == "test"].set_index("frame_id")["bucket"]
        e = err.sum(axis=1).abs().rename("abs_err").to_frame().join(b)
        buckets.append(e.groupby("bucket")["abs_err"].mean().rename(run_id))

    (out / "results").mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows).set_index("run_id").sort_values("count_MAE_total")
    summary.to_csv(out / "results" / "summary.csv")
    by_bucket = pd.concat(buckets, axis=1).T.round(2)
    by_bucket.to_csv(out / "results" / "by_bucket.csv")
    pd.set_option("display.width", 250)
    print(f"test: {len(test_ids)} frames, teacher boxes {int(ref_test.sum().sum())} "
          f"(mean {ref_test.sum(axis=1).mean():.1f} per frame)")
    print(summary.to_string())
    print("\ncount MAE (total vehicles per frame) by bucket:\n", by_bucket.to_string())


if __name__ == "__main__":
    main()
