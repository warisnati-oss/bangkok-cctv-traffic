"""vc_e04: train a YOLO student on the vc_e03 pseudo labels, then predict val + test frames.

Runs (run_id -> weights, image size):
    yolo26s_640, yolo26s_960, yolo11s_640     fine-tuned from COCO weights
    yolo26s_pretrained                        NOT trained, COCO weights only (baseline)

Usage:  python vc_e04_train_yolo.py <run_id> [--epochs N] [--predict-only]
Output: data/vehicle_counting/vc_e04_student_training/runs/<run_id>/      (ultralytics run, weights)
        data/vehicle_counting/vc_e04_student_training/predictions/<run_id>.parquet
        data/vehicle_counting/vc_e04_student_training/runs_log.csv
"""
import argparse
import os
import time

import pandas as pd
import torch

from common import COCO_TO_CLASS, VC_DATA, VEHICLE_CLASSES

E03 = VC_DATA / "vc_e03_pseudo_labels"
OUT = VC_DATA / "vc_e04_student_training"
WEIGHTS = VC_DATA / "weights"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
SEED = 531

RUNS = {
    "yolo26s_640":        dict(weights="yolo26s.pt", imgsz=640),
    "yolo26s_960":        dict(weights="yolo26s.pt", imgsz=960),
    "yolo11s_640":        dict(weights="yolo11s.pt", imgsz=640),
    "yolo26s_pretrained": dict(weights="yolo26s.pt", imgsz=640, train=False),
}


def load_base(weights: str):
    from ultralytics import YOLO
    cwd = os.getcwd(); os.chdir(WEIGHTS)
    model = YOLO(weights)
    os.chdir(cwd)
    return model


def predict(model, run_id: str, imgsz: int, trained: bool, out=OUT) -> float:
    frames = pd.read_csv(E03 / "frames.csv")
    frames = frames[frames["split"].isin(["val", "test"])]
    rows, start = [], time.time()
    for f in frames.itertuples():
        path = E03 / "yolo_dataset" / "images" / f.split / f"{f.frame_id}.jpg"
        r = model.predict(str(path), imgsz=imgsz, conf=0.05, device=DEVICE, verbose=False,
                          classes=None if trained else list(COCO_TO_CLASS))[0]
        for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy):
            label = VEHICLE_CLASSES[int(c)] if trained else COCO_TO_CLASS[int(c)]
            rows.append((f.frame_id, run_id, label, float(s), *map(float, b)))
    sec = (time.time() - start) / len(frames)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["frame_id", "run_id", "label", "score", "x1", "y1", "x2", "y2"]) \
        .to_parquet(out / "predictions" / f"{run_id}.parquet", index=False)
    return sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id", choices=list(RUNS))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--predict-only", action="store_true")
    args = ap.parse_args()
    cfg = RUNS[args.run_id]
    trained = cfg.get("train", True)
    OUT.mkdir(parents=True, exist_ok=True)

    train_min = None
    if trained and not args.predict_only:
        model = load_base(cfg["weights"])
        start = time.time()
        model.train(data=str(E03 / "yolo_dataset" / "data.yaml"), imgsz=cfg["imgsz"], epochs=args.epochs,
                    batch=16, device=DEVICE, workers=4, seed=SEED, project=str(OUT / "runs"),
                    close_mosaic=max(1, args.epochs // 5),   # default 10 would disable mosaic for a whole short run
                    name=args.run_id, exist_ok=True, plots=True, verbose=False)
        train_min = round((time.time() - start) / 60, 1)
    if trained:
        from ultralytics import YOLO
        model = YOLO(str(OUT / "runs" / args.run_id / "weights" / "best.pt"))
    else:
        model = load_base(cfg["weights"])
    sec = predict(model, args.run_id, cfg["imgsz"], trained)

    info = {"run_id": args.run_id, "weights": cfg["weights"], "imgsz": cfg["imgsz"], "trained": trained,
            "epochs": args.epochs if trained else 0, "train_minutes": train_min, "sec_per_img": round(sec, 4)}
    log_path = OUT / "runs_log.csv"
    log = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame(columns=list(info))
    if args.predict_only and args.run_id in set(log["run_id"]):
        old = log[log["run_id"] == args.run_id].iloc[0]
        info["train_minutes"], info["epochs"] = old["train_minutes"], old["epochs"]
    log = pd.concat([log[log["run_id"] != args.run_id], pd.DataFrame([info])], ignore_index=True)
    log.to_csv(log_path, index=False)
    print(info)


if __name__ == "__main__":
    main()
