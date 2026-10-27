"""vc_e06: count vehicles in every usable frame with the chosen student, RF-DETR-Small (vc_e04 rfdetr_s).

Runs in the separate environment (rfdetr):
    dsde_project/.venv-rfdetr/bin/python vc_e06_count_all.py [--check]

- Frames: every slot with status == "ok" in data/processed/slot_features.parquet (60,467).
- Model: runs/rfdetr_s/checkpoint_best_total.pth from vc_e04.
- Boxes with score >= 0.20 are saved (so the threshold can be revisited without re-running);
  counts use the operating threshold 0.40, chosen on the validation cameras in vc_e04.
- Resumable: progress saved every 2,000 frames.
--check: first predicts 50 vc_e03 val/test frames and compares with the vc_e04 predictions
         made right after training (the loaded checkpoint must give the same boxes).

Output: data/vehicle_counting/vc_e06_count_all/
    detections.parquet  one row per box: camera_id, time_slot, label, score, x1..y2
    counts.parquet/csv  one row per frame: camera_id, time_slot, car, motorcycle, bus, truck, total,
                        mean_score (of counted boxes)
"""
import argparse
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
from PIL import Image

from common import DATASET, PROCESSED, VC_DATA, VEHICLE_CLASSES

E03 = VC_DATA / "vc_e03_pseudo_labels"
E04 = VC_DATA / "vc_e04_student_training"
OUT = VC_DATA / "vc_e06_count_all"
CHECKPOINT = E04 / "runs" / "rfdetr_s" / "checkpoint_best_total.pth"
SAVE_MIN, COUNT_THRESHOLD = 0.20, 0.40
CHUNK = 2000


def load_model():
    from rfdetr import RFDETRSmall
    model = RFDETRSmall(pretrain_weights=str(CHECKPOINT))
    names = model.class_names
    lookup = {int(k): v for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))
    lookup = {k: v for k, v in lookup.items() if v in VEHICLE_CLASSES}
    assert sorted(lookup.values()) == sorted(VEHICLE_CLASSES), f"unexpected classes {lookup}"
    return model, lookup


def detect(model, lookup, img) -> list:
    d = model.predict(img, threshold=SAVE_MIN)
    return [(lookup[int(c)], float(s), *map(float, b))
            for c, s, b in zip(d.class_id, d.confidence, d.xyxy) if int(c) in lookup]


def check(model, lookup):
    from ensemble import BOX, greedy_match
    ref = pd.read_parquet(E04 / "predictions" / "rfdetr_s.parquet")
    frames = pd.read_csv(E03 / "frames.csv")
    frames = frames[frames["split"].isin(["val", "test"])].sample(50, random_state=1)
    n_new = n_ref = n_same = 0
    for f in frames.itertuples():
        img = Image.open(E03 / "yolo_dataset" / "images" / f.split / f"{f.frame_id}.jpg").convert("RGB")
        new = pd.DataFrame(detect(model, lookup, img), columns=["label", "score", *BOX])
        new = new[new["score"] >= COUNT_THRESHOLD]
        r = ref[(ref["frame_id"] == f.frame_id) & (ref["score"] >= COUNT_THRESHOLD)]
        n_new += len(new); n_ref += len(r); n_same += len(greedy_match(new[BOX].values, r[BOX].values, 0.9))
    print(f"check on 50 frames: loaded checkpoint {n_new} boxes, vc_e04 predictions {n_ref}, identical {n_same}")
    return n_new, n_ref, n_same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    model, lookup = load_model()
    if args.check:
        check(model, lookup)
        return

    OUT.mkdir(parents=True, exist_ok=True)
    slots = pd.read_parquet(PROCESSED / "slot_features.parquet", columns=["camera_id", "time_slot", "status", "file_path"])
    frames = slots[slots["status"] == "ok"].reset_index(drop=True)
    det_path = OUT / "detections.parquet"
    dets = pd.read_parquet(det_path) if det_path.exists() else pd.DataFrame()
    done = set(zip(dets["camera_id"], dets["time_slot"])) if len(dets) else set()
    done_frames_path = OUT / "done_frames.parquet"
    if done_frames_path.exists():
        done |= set(map(tuple, pd.read_parquet(done_frames_path)[["camera_id", "time_slot"]].values))
    todo = frames[[k not in done for k in zip(frames["camera_id"], frames["time_slot"])]]
    print(f"{len(frames):,} usable frames, {len(todo):,} to process", flush=True)

    rows, finished, start = [], [], time.time()
    for i, f in enumerate(todo.itertuples(), 1):
        img = Image.open(DATASET / f.file_path).convert("RGB")
        rows += [(f.camera_id, f.time_slot, *d) for d in detect(model, lookup, img)]
        finished.append((f.camera_id, f.time_slot))
        if i % CHUNK == 0 or i == len(todo):
            new = pd.DataFrame(rows, columns=["camera_id", "time_slot", "label", "score", "x1", "y1", "x2", "y2"])
            dets = pd.concat([dets, new], ignore_index=True) if len(dets) else new
            dets.to_parquet(det_path, index=False)
            old = pd.read_parquet(done_frames_path) if done_frames_path.exists() else pd.DataFrame()
            pd.concat([old, pd.DataFrame(finished, columns=["camera_id", "time_slot"])], ignore_index=True) \
                .to_parquet(done_frames_path, index=False)
            rows, finished = [], []
            rate = (time.time() - start) / i
            print(f"  {i:,}/{len(todo):,} frames ({rate:.3f} s/frame, ~{rate * (len(todo) - i) / 60:.0f} min left)",
                  flush=True)

    counted = dets[dets["score"] >= COUNT_THRESHOLD]
    counts = (counted.groupby(["camera_id", "time_slot", "label"]).size().unstack(fill_value=0)
              .reindex(columns=VEHICLE_CLASSES, fill_value=0))
    counts = frames[["camera_id", "time_slot"]].merge(counts.reset_index(), on=["camera_id", "time_slot"], how="left")
    counts[VEHICLE_CLASSES] = counts[VEHICLE_CLASSES].fillna(0).astype(int)
    counts["total"] = counts[VEHICLE_CLASSES].sum(axis=1)
    mean_score = counted.groupby(["camera_id", "time_slot"])["score"].mean().rename("mean_score").reset_index()
    counts = counts.merge(mean_score, on=["camera_id", "time_slot"], how="left")
    counts.to_parquet(OUT / "counts.parquet", index=False)
    counts.to_csv(OUT / "counts.csv", index=False)
    print(f"counts: {len(counts):,} frames, {int(counts['total'].sum()):,} vehicles "
          f"(mean {counts['total'].mean():.1f} per frame); frames with 0 vehicles: {(counts['total'] == 0).sum():,}")
    print(counts[VEHICLE_CLASSES].sum().to_dict())


if __name__ == "__main__":
    main()
