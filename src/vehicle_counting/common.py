"""Shared paths and conventions for the vehicle-counting experiments (vc_eXX)."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DATASET = PROJECT / "dataset" / "cctv_dataset"
PROCESSED = PROJECT / "data" / "processed"
VC_DATA = PROJECT / "data" / "vehicle_counting"

# Vehicle classes used throughout. COCO ids for the closed-set detectors.
VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck"]
COCO_TO_CLASS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Every detector run is saved in this long format, one row per box:
DETECTION_COLUMNS = ["frame_id", "run_id", "label", "score", "x1", "y1", "x2", "y2"]
