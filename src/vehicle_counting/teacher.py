"""The chosen teacher (vc_e02 ens_v1): YOLO26-x @1280 + RF-DETR-L, fused with ensemble.fuse().

    both models agree (IoU >= 0.5, YOLO >= 0.10, RF-DETR >= 0.20) -> keep
    YOLO only, score >= 0.25 -> keep;  RF-DETR only, score >= 0.50 -> keep
No overlay mask (see vc_e02).
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import pandas as pd
import torch
from PIL import Image

from common import COCO_TO_CLASS, VC_DATA
from ensemble import fuse, prepare

WEIGHTS = VC_DATA / "weights"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
RFDETR_TO_CLASS = {3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}   # RF-DETR uses 1-based COCO ids

YOLO_IMGSZ, YOLO_LOW, RFDETR_LOW = 1280, 0.10, 0.20
YOLO_SINGLE, RFDETR_SINGLE = 0.25, 0.50


class Teacher:
    def __init__(self):
        from rfdetr import RFDETRLarge
        from ultralytics import YOLO
        cwd = os.getcwd()
        os.chdir(WEIGHTS)                       # ultralytics looks for / downloads weights in the working dir
        self.yolo = YOLO("yolo26x.pt")
        os.chdir(cwd)
        self.rfdetr = RFDETRLarge()

    def _yolo(self, img) -> pd.DataFrame:
        r = self.yolo.predict(img, imgsz=YOLO_IMGSZ, conf=YOLO_LOW, classes=list(COCO_TO_CLASS),
                              device=DEVICE, verbose=False)[0]
        return pd.DataFrame([(COCO_TO_CLASS[int(c)], float(s), *map(float, b))
                             for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)],
                            columns=["label", "score", "x1", "y1", "x2", "y2"])

    def _rfdetr(self, img) -> pd.DataFrame:
        d = self.rfdetr.predict(img, threshold=RFDETR_LOW)
        return pd.DataFrame([(RFDETR_TO_CLASS[int(c)], float(s), *map(float, b))
                             for c, s, b in zip(d.class_id, d.confidence, d.xyxy) if int(c) in RFDETR_TO_CLASS],
                            columns=["label", "score", "x1", "y1", "x2", "y2"])

    def __call__(self, img: Image.Image, camera_id: int) -> pd.DataFrame:
        a, _ = prepare(self._yolo(img), camera_id, YOLO_LOW)
        b, _ = prepare(self._rfdetr(img), camera_id, RFDETR_LOW)
        return fuse(a, b, YOLO_SINGLE, RFDETR_SINGLE)
