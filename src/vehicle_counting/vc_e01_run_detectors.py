"""vc_e01 step 2: run every teacher candidate on the 200 benchmark frames.

Runs (run_id = model + setting):
    yolo11x_352 / _640 / _1280   YOLO11-x (COCO) at native, 2x and ~4x input size
    yolo26x_352 / _640 / _1280   YOLO26-x (COCO), same sizes
    yolo26x_1280_tta             YOLO26-x at 1280 with test-time augmentation
    rfdetr_l                     RF-DETR Large (COCO), model's own input size
    gdino_base_coco4             Grounding DINO base, prompt: the 4 COCO vehicle classes
    gdino_base_thai7             Grounding DINO base, prompt adds pickup truck, tuk-tuk, van
    mmgdino_tiny_coco4 / _thai7  MM-Grounding-DINO tiny (OpenMMLab retrain), same prompts

Boxes are saved with a LOW score threshold (0.05 closed-set, 0.15 Grounding DINO) so
thresholds can be compared later without re-running.

Usage:  python vc_e01_run_detectors.py [run_id ...]      (default: all runs)
Output: data/vehicle_counting/vc_e01_teacher_benchmark/detections/<run_id>.parquet
        data/vehicle_counting/vc_e01_teacher_benchmark/runs_log.csv
"""
import os
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import pandas as pd
import torch
from PIL import Image

from common import COCO_TO_CLASS, DATASET, DETECTION_COLUMNS, VC_DATA

EXP_DIR = VC_DATA / "vc_e01_teacher_benchmark"
DET_DIR = EXP_DIR / "detections"
WEIGHTS = VC_DATA / "weights"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

PROMPT_COCO4 = ["car", "motorcycle", "bus", "truck"]
PROMPT_THAI7 = PROMPT_COCO4 + ["pickup truck", "tuk-tuk", "van"]
RFDETR_TO_CLASS = {3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}   # RF-DETR uses 1-based COCO ids

RUNS = {
    "yolo11x_352":        dict(kind="yolo", weights="yolo11x.pt", imgsz=352),
    "yolo11x_640":        dict(kind="yolo", weights="yolo11x.pt", imgsz=640),
    "yolo11x_1280":       dict(kind="yolo", weights="yolo11x.pt", imgsz=1280),
    "yolo26x_352":        dict(kind="yolo", weights="yolo26x.pt", imgsz=352),
    "yolo26x_640":        dict(kind="yolo", weights="yolo26x.pt", imgsz=640),
    "yolo26x_1280":       dict(kind="yolo", weights="yolo26x.pt", imgsz=1280),
    "yolo26x_1280_tta":   dict(kind="yolo", weights="yolo26x.pt", imgsz=1280, augment=True),
    "rfdetr_l":           dict(kind="rfdetr"),
    "gdino_base_coco4":   dict(kind="gdino", model="IDEA-Research/grounding-dino-base", prompt=PROMPT_COCO4),
    "gdino_base_thai7":   dict(kind="gdino", model="IDEA-Research/grounding-dino-base", prompt=PROMPT_THAI7),
    "mmgdino_tiny_coco4": dict(kind="gdino", model="openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det",
                               prompt=PROMPT_COCO4),
    "mmgdino_tiny_thai7": dict(kind="gdino", model="openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det",
                               prompt=PROMPT_THAI7),
}


def gdino_label(text: str) -> str | None:
    """Map Grounding DINO's matched phrase to one class name (phrases can merge, e.g. 'car truck')."""
    for key, label in [("pickup", "pickup_truck"), ("tuk", "tuk_tuk"), ("van", "van"),
                       ("motor", "motorcycle"), ("bus", "bus"), ("truck", "truck"), ("car", "car")]:
        if key in text:
            return label
    return None


def make_detector(cfg: dict):
    """Return a function image -> list of (label, score, x1, y1, x2, y2)."""
    if cfg["kind"] == "yolo":
        from ultralytics import YOLO
        os.chdir(WEIGHTS)                       # ultralytics downloads weights into the working dir
        model = YOLO(cfg["weights"])

        def detect(img):
            r = model.predict(img, imgsz=cfg["imgsz"], conf=0.05, classes=list(COCO_TO_CLASS),
                              augment=cfg.get("augment", False), device=DEVICE, verbose=False)[0]
            return [(COCO_TO_CLASS[int(c)], float(s), *map(float, b))
                    for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
        return detect

    if cfg["kind"] == "rfdetr":
        from rfdetr import RFDETRLarge
        model = RFDETRLarge()

        def detect(img):
            d = model.predict(img, threshold=0.05)
            return [(RFDETR_TO_CLASS[int(c)], float(s), *map(float, b))
                    for c, s, b in zip(d.class_id, d.confidence, d.xyxy) if int(c) in RFDETR_TO_CLASS]
        return detect

    if cfg["kind"] == "gdino":
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        proc = AutoProcessor.from_pretrained(cfg["model"])
        model = AutoModelForZeroShotObjectDetection.from_pretrained(cfg["model"]).to(DEVICE).eval()

        def detect(img):
            inputs = proc(images=img, text=[cfg["prompt"]], return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                out = model(**inputs)
            res = proc.post_process_grounded_object_detection(
                out, threshold=0.15, text_threshold=0.15, target_sizes=[img.size[::-1]])[0]
            dets = []
            for text, s, b in zip(res["text_labels"], res["scores"], res["boxes"]):
                label = gdino_label(text)
                if label:
                    dets.append((label, float(s), *map(float, b)))
            return dets
        return detect

    raise ValueError(cfg["kind"])


def run(run_id: str, frames: pd.DataFrame) -> dict:
    cfg = RUNS[run_id]
    detect = make_detector(cfg)
    images = [(fid, Image.open(DATASET / p).convert("RGB")) for fid, p in zip(frames["frame_id"], frames["file_path"])]
    detect(images[0][1])                        # warm-up, not timed

    rows, start = [], time.time()
    for fid, img in images:
        rows += [(fid, run_id, *d) for d in detect(img)]
    sec_per_img = (time.time() - start) / len(images)

    DET_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=DETECTION_COLUMNS).to_parquet(DET_DIR / f"{run_id}.parquet", index=False)
    return {"run_id": run_id, **{k: (", ".join(v) if isinstance(v, list) else v) for k, v in cfg.items()},
            "n_frames": len(images), "n_boxes_raw": len(rows), "sec_per_img": round(sec_per_img, 3),
            "device": DEVICE}


def main():
    frames = pd.read_csv(EXP_DIR / "benchmark_frames.csv")
    run_ids = sys.argv[1:] or list(RUNS)
    log_path = EXP_DIR / "runs_log.csv"
    for run_id in run_ids:
        info = run(run_id, frames)
        print(f"{run_id}: {info['n_boxes_raw']} boxes, {info['sec_per_img']} s/img", flush=True)
        log = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
        log = pd.concat([log[log.get("run_id", pd.Series(dtype=str)) != run_id], pd.DataFrame([info])])
        log.to_csv(log_path, index=False)


if __name__ == "__main__":
    main()
