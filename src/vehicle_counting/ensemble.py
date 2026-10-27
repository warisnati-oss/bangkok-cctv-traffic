"""Teacher ensemble: fuse YOLO26 and RF-DETR boxes for one frame, after removing overlay boxes.

Rule (class-agnostic, so a car/truck disagreement never yields two boxes):
    - both models see it (IoU >= 0.5, each above its LOW threshold)
        -> keep; box = score-weighted average of the two; label = higher-score label;
           score = mean of the two scores
    - only one model sees it
        -> keep only if that model's score >= its SINGLE threshold
Before fusion, overlapping boxes within one model (IoU > 0.7) are merged.
Overlay masking (dropping boxes on the burned-in timestamp text) is available but OFF:
in vc_e02 every mask version removed more real vehicles than text boxes (text boxes are
only ~0.2% of all boxes), see vc_e02_build_overlay_masks.py.
"""
import numpy as np
import pandas as pd
from PIL import Image

from common import VC_DATA

MASK_DIR = VC_DATA / "vc_e02_teacher_ensemble" / "masks"
MATCH_IOU, MERGE_IOU, MASK_OVERLAP = 0.5, 0.7, 0.5
BOX = ["x1", "y1", "x2", "y2"]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def greedy_match(a: np.ndarray, b: np.ndarray, min_iou: float = MATCH_IOU) -> list[tuple[int, int]]:
    iou = iou_matrix(a, b)
    pairs = []
    while iou.size and iou.max() >= min_iou:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        pairs.append((int(i), int(j))); iou[i, :] = 0; iou[:, j] = 0
    return pairs


def merge_overlaps(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("score", ascending=False)
    boxes, keep = g[BOX].values, []
    for i in range(len(g)):
        if not keep or iou_matrix(boxes[i:i + 1], boxes[keep]).max() <= MERGE_IOU:
            keep.append(i)
    return g.iloc[keep]


_masks: dict = {}


def overlay_share(camera_id: int, boxes: pd.DataFrame) -> np.ndarray:
    """Share of each box's area that lies inside the camera's overlay mask."""
    if camera_id not in _masks:
        path = MASK_DIR / f"{camera_id}.png"
        m = np.asarray(Image.open(path)) > 0 if path.exists() else None
        _masks[camera_id] = None if m is None else np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    integral = _masks[camera_id]
    if integral is None or len(boxes) == 0:
        return np.zeros(len(boxes))
    h, w = integral.shape[0] - 1, integral.shape[1] - 1
    out = []
    for x1, y1, x2, y2 in boxes[BOX].values:
        x1, x2 = int(np.clip(x1, 0, w)), int(np.clip(np.ceil(x2), 0, w))
        y1, y2 = int(np.clip(y1, 0, h)), int(np.clip(np.ceil(y2), 0, h))
        area = max((x2 - x1) * (y2 - y1), 1)
        inside = integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]
        out.append(inside / area)
    return np.array(out)


def prepare(boxes: pd.DataFrame, camera_id: int, low: float, use_mask: bool = False) -> tuple[pd.DataFrame, int]:
    """Low threshold, merge duplicates, optionally drop overlay boxes. Returns (boxes, n_dropped_by_mask)."""
    b = boxes[boxes["score"] >= low]
    b = merge_overlaps(b) if len(b) else b
    if not use_mask:
        return b.reset_index(drop=True), 0
    share = overlay_share(camera_id, b)
    return b[share < MASK_OVERLAP].reset_index(drop=True), int((share >= MASK_OVERLAP).sum())


def fuse(a: pd.DataFrame, b: pd.DataFrame, single_a: float, single_b: float,
         name_a: str = "yolo", name_b: str = "rfdetr", pairs_only: bool = False) -> pd.DataFrame:
    """Fuse two prepared box sets of one frame. Returns label, score, x1..y2, source, score_a, score_b."""
    rows, used_a, used_b = [], set(), set()
    for i, j in greedy_match(a[BOX].values, b[BOX].values):
        ra, rb = a.iloc[i], b.iloc[j]
        w = np.array([ra.score, rb.score])
        coords = (np.vstack([ra[BOX].values, rb[BOX].values]).astype(float) * w[:, None]).sum(0) / w.sum()
        rows.append({"label": ra.label if ra.score >= rb.score else rb.label, "score": w.mean(),
                     **dict(zip(BOX, coords)), "source": "both", "score_a": ra.score, "score_b": rb.score})
        used_a.add(i); used_b.add(j)
    if not pairs_only:
        for df, used, thr, name in [(a, used_a, single_a, name_a), (b, used_b, single_b, name_b)]:
            for k, r in df.iterrows():
                if k not in used and r.score >= thr:
                    rows.append({"label": r.label, "score": r.score, **{c: r[c] for c in BOX},
                                 "source": f"{name}_only",
                                 "score_a": r.score if name == name_a else np.nan,
                                 "score_b": r.score if name == name_b else np.nan})
    return pd.DataFrame(rows, columns=["label", "score", *BOX, "source", "score_a", "score_b"])
