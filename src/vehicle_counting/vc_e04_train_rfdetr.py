"""vc_e04: train an RF-DETR-Small student on the vc_e03 pseudo labels, then predict val + test frames.

Mac (MPS) settings: amp_dtype=None (no mixed precision) and multi_scale=False (fixed input
size). With the defaults, training ran at ~3.6 min per step (NaN warnings in the matcher);
with these two settings < 4 s per step (see EXPERIMENT_LOG, vc_e04 RF-DETR notes).

Runs in the separate environment dsde_project/.venv-rfdetr (rfdetr[train] would have changed
packages in the shared myenv-macos):
    dsde_project/.venv-rfdetr/bin/python vc_e04_train_rfdetr.py rfdetr_s [--epochs N] [--predict-only]

Output: data/vehicle_counting/vc_e04_student_training/runs/rfdetr_s/
        data/vehicle_counting/vc_e04_student_training/predictions/rfdetr_s.parquet
        data/vehicle_counting/vc_e04_student_training/runs_log.csv (row appended)
"""
import argparse
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import pandas as pd
import torch
from PIL import Image

from common import VC_DATA, VEHICLE_CLASSES

E03 = VC_DATA / "vc_e03_pseudo_labels"
OUT = VC_DATA / "vc_e04_student_training"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def class_lookup(model) -> dict:
    """Map the trained model's class ids to our class names (checked, not assumed)."""
    names = getattr(model, "class_names", None)
    if isinstance(names, dict):
        lookup = {int(k): v for k, v in names.items()}
    elif names:
        lookup = dict(enumerate(names))
    else:
        lookup = dict(enumerate(VEHICLE_CLASSES))
    unknown = set(lookup.values()) - set(VEHICLE_CLASSES)
    if unknown - {"background", "vehicles", "objects"}:
        raise ValueError(f"unexpected class names from RF-DETR: {lookup}")
    return {k: v for k, v in lookup.items() if v in VEHICLE_CLASSES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id", choices=["rfdetr_s"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--predict-only", action="store_true")
    ap.add_argument("--save-as", default=None,
                    help="run id for the predictions (e.g. rfdetr_s_ckpt when predicting from the saved checkpoint)")
    args = ap.parse_args()
    run_dir = OUT / "runs" / args.run_id
    pred_id = args.save_as or args.run_id
    from rfdetr import RFDETRSmall

    train_min = None
    if not args.predict_only:
        model = RFDETRSmall()
        start = time.time()
        model.train(dataset_dir=str(E03 / "yolo_dataset"), epochs=args.epochs, batch_size=8,
                    grad_accum_steps=2, output_dir=str(run_dir), device=DEVICE, seed=531,
                    amp_dtype=None, multi_scale=False)
        train_min = round((time.time() - start) / 60, 1)
    else:
        ckpt = next(p for p in [run_dir / "checkpoint_best_total.pth", run_dir / "checkpoint_best_ema.pth",
                                run_dir / "checkpoint_best_regular.pth"] if p.exists())
        model = RFDETRSmall(pretrain_weights=str(ckpt))
    lookup = class_lookup(model)
    print("class ids:", lookup)

    frames = pd.read_csv(E03 / "frames.csv")
    frames = frames[frames["split"].isin(["val", "test"])]
    rows, start = [], time.time()
    for f in frames.itertuples():
        img = Image.open(E03 / "yolo_dataset" / "images" / f.split / f"{f.frame_id}.jpg").convert("RGB")
        d = model.predict(img, threshold=0.05)
        for c, s, b in zip(d.class_id, d.confidence, d.xyxy):
            if int(c) in lookup:
                rows.append((f.frame_id, pred_id, lookup[int(c)], float(s), *map(float, b)))
    sec = (time.time() - start) / len(frames)
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["frame_id", "run_id", "label", "score", "x1", "y1", "x2", "y2"]) \
        .to_parquet(OUT / "predictions" / f"{pred_id}.parquet", index=False)

    info = {"run_id": pred_id, "weights": "rf-detr-small", "imgsz": getattr(model.model_config, "resolution", None),
            "trained": True, "epochs": args.epochs, "train_minutes": train_min, "sec_per_img": round(sec, 4)}
    log_path = OUT / "runs_log.csv"
    log = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame(columns=list(info))
    if args.predict_only and args.run_id in set(log["run_id"]):
        old = log[log["run_id"] == args.run_id].iloc[0]
        info["train_minutes"], info["epochs"] = old["train_minutes"], old["epochs"]
    log = pd.concat([log[log["run_id"] != pred_id], pd.DataFrame([info])], ignore_index=True)
    log.to_csv(log_path, index=False)
    print(info)


if __name__ == "__main__":
    main()
