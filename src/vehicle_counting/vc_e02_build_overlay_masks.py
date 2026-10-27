"""vc_e02 step 1: build one overlay mask per camera (timestamp / camera-code text).

The burned-in text is white at the same pixels in EVERY frame, by day and by night.
Other white things are white only part of the time: sky and lane markings by day,
the glow of headlights where the road meets the horizon by night. So for each camera
we sample 20 day and 20 dusk/night frames and mark pixels that are near-white (all
channels >= 200) in >= 50% of the day frames AND >= 50% of the dark frames. Letters
are joined into text blocks (morphological closing) and only text-shaped blocks are
kept (wide, short, touching the top or bottom 25% of the frame). Changing digits
(date, time, weekday) are white less often, so within the rows of the blocks found,
pixels white in >= 15% of day and of dark frames are added. Finally dilate a little.

History (vc_e02):
  v1  day+night frames, >= 230 in >= 80%: missed most text (JPEG noise), masked sky.
  v2  dark frames only, >= 200 in >= 60%: found the text, but also masked the
      horizon headlight glow, so real distant vehicles were removed (in a check of
      33 removed boxes, only ~6 were text).
  v3  (this) white in both day and dark frames.

Detections are later dropped if >= 50% of the box lies inside the mask.

Output: data/vehicle_counting/vc_e02_teacher_ensemble/masks/<camera_id>.png (255 = overlay)
        data/vehicle_counting/vc_e02_teacher_ensemble/masks_preview_<n>.png
"""
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from common import DATASET, PROCESSED, VC_DATA

OUT_DIR = VC_DATA / "vc_e02_teacher_ensemble"
MASK_DIR = OUT_DIR / "masks"
FRAMES_PER_PERIOD = 20
WHITE, STATIC_SHARE, ROW_SHARE = 200, 0.5, 0.15
SEED = 531


def white_share(paths: list, shape=None) -> np.ndarray:
    imgs = [np.asarray(Image.open(DATASET / p).convert("RGB")) for p in paths]
    shape = shape or imgs[0].shape[:2]
    return np.mean([(im.min(axis=2) >= WHITE) for im in imgs if im.shape[:2] == shape], axis=0)


def build_mask(day_paths: list, dark_paths: list) -> np.ndarray:
    share_day = white_share(day_paths)
    share_dark = white_share(dark_paths, share_day.shape)
    share = np.minimum(share_day, share_dark)          # white by day AND by night
    h, w = share.shape
    m = (share >= STATIC_SHARE).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 9)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        text_like = bw >= 2 * bh and bw >= 20 and bh <= 0.12 * h
        near_edge = y + bh <= 0.25 * h or y >= 0.75 * h
        if text_like and near_edge:
            keep[labels == i] = 255
    rows = np.zeros(h, dtype=bool)
    for y in np.flatnonzero(keep.any(axis=1)):
        rows[max(0, y - 2):y + 3] = True
    digits = ((share >= ROW_SHARE) & rows[:, None]).astype(np.uint8) * 255
    digits = cv2.morphologyEx(digits, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 9)))
    keep = np.maximum(keep, digits * rows[:, None])
    return cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 7)))


def main():
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    slots = pd.read_parquet(PROCESSED / "slot_features.parquet")
    ok = slots[slots["status"] == "ok"]

    stats, previews = [], []
    for cam, g in ok.groupby("camera_id"):
        day = g[g["light_period"] == "day"].sample(FRAMES_PER_PERIOD, random_state=SEED)["file_path"].tolist()
        dark = g[g["light_period"].isin(["dusk", "night"])]
        dark = dark.sample(min(FRAMES_PER_PERIOD, len(dark)), random_state=SEED)["file_path"].tolist()
        mask = build_mask(day, dark)
        Image.fromarray(mask).save(MASK_DIR / f"{cam}.png")
        stats.append({"camera_id": cam, "mask_share": round((mask > 0).mean(), 4)})
        if len(previews) < 48:
            day_path = g[g["light_period"] == "day"].sample(1, random_state=SEED)["file_path"].iloc[0]
            img = Image.open(DATASET / day_path).convert("RGB")
            overlay = np.asarray(img).copy()
            overlay[mask > 0] = (0.5 * overlay[mask > 0] + [127, 0, 0]).astype(np.uint8)
            p = Image.fromarray(overlay); ImageDraw.Draw(p).text((3, 3), str(cam), fill=(255, 255, 0))
            previews.append(p.resize((352, 288)))

    for k in range(0, len(previews), 24):
        sheet = Image.new("RGB", (6 * 352, 4 * 288))
        for i, p in enumerate(previews[k:k + 24]):
            sheet.paste(p, ((i % 6) * 352, (i // 6) * 288))
        sheet.save(OUT_DIR / f"masks_preview_{k // 24 + 1}.png")
    s = pd.DataFrame(stats)
    s.to_csv(OUT_DIR / "mask_stats.csv", index=False)
    print(f"{len(s)} masks; share of frame masked: median {s['mask_share'].median():.3f}, "
          f"max {s['mask_share'].max():.3f}; cameras with empty mask: {(s['mask_share'] == 0).sum()}")


if __name__ == "__main__":
    main()
