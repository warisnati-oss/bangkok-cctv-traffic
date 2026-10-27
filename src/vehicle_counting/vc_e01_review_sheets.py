"""vc_e01 step 4: build image sheets for visual review (no hand labelling; Claude reviews samples).

1. Panel sheets: for each bucket, the frames where the reviewed runs disagree
   most (largest spread of counts). One image per frame, one panel per run,
   frame enlarged 1.5x, boxes coloured by class.
       review/panels_<bucket>_<frame_id>.png
2. Unique-box sheets: for each reviewed run, up to 40 random boxes that
   no other model family found, cropped with context and enlarged to 128x128, numbered.
       review/unique_<run_id>.png  +  review/unique_<run_id>_index.csv
   Verdicts (vehicle / not_vehicle / unclear) are recorded in review/verdicts.csv.
"""
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from common import DATASET, VC_DATA
from vc_e01_compare import load_detections

EXP_DIR = VC_DATA / "vc_e01_teacher_benchmark"
OUT = EXP_DIR / "review"
COLORS = {"car": (0, 200, 255), "motorcycle": (255, 60, 60), "bus": (255, 200, 0), "truck": (180, 0, 255),
          "pickup_truck": (0, 255, 120), "tuk_tuk": (255, 120, 220), "van": (255, 255, 255)}
FRAMES_PER_BUCKET = 4
CROPS_PER_RUN = 40
SEED = 531
REVIEW_RUNS = ["yolo11x_1280", "yolo26x_1280", "yolo26x_1280_tta", "rfdetr_l", "gdino_base_coco4"]


def draw_panel(img: Image.Image, boxes: pd.DataFrame, title: str, scale: float = 1.5) -> Image.Image:
    panel = img.resize((int(img.width * scale), int(img.height * scale)), Image.BICUBIC)
    d = ImageDraw.Draw(panel)
    for b in boxes.itertuples():
        d.rectangle([b.x1 * scale, b.y1 * scale, b.x2 * scale, b.y2 * scale], outline=COLORS.get(b.label, (255, 255, 255)), width=2)
    d.rectangle([0, 0, panel.width, 16], fill=(0, 0, 0))
    d.text((3, 2), f"{title}: {len(boxes)}", fill=(255, 255, 0))
    return panel


def panel_sheets(frames: pd.DataFrame, dets: pd.DataFrame):
    reps = REVIEW_RUNS
    counts = (dets[dets["run_id"].isin(reps)].groupby(["frame_id", "run_id"]).size()
              .unstack(fill_value=0).reindex(frames["frame_id"], fill_value=0))
    spread = (counts.max(axis=1) - counts.min(axis=1)).rename("spread")
    picked = (frames.join(spread, on="frame_id").sort_values("spread", ascending=False)
              .groupby("bucket").head(FRAMES_PER_BUCKET))
    for f in picked.itertuples():
        img = Image.open(DATASET / f.file_path).convert("RGB")
        panels = [draw_panel(img, dets[(dets["run_id"] == r) & (dets["frame_id"] == f.frame_id)], r) for r in reps]
        w, h = panels[0].size
        sheet = Image.new("RGB", (3 * w, 2 * h), (40, 40, 40))
        for i, p in enumerate(panels):
            sheet.paste(p, ((i % 3) * w, (i // 3) * h))
        d = ImageDraw.Draw(sheet)
        d.text((2 * w + 10, h + 10), f"{f.frame_id}  camera {f.camera_id}\n{f.time_slot}\n{f.bucket}, rain={f.rain_level}"
               f"\nspread={f.spread}\n\ncolours:\n" + "\n".join(COLORS), fill=(255, 255, 255))
        sheet.save(OUT / f"panels_{f.bucket}_{f.frame_id}.png")
    return picked


def unique_sheets(frames: pd.DataFrame):
    unique = pd.read_parquet(EXP_DIR / "results" / "unique_boxes.parquet")
    paths = frames.set_index("frame_id")["file_path"]
    for run in REVIEW_RUNS:
        u = unique[unique["run_id"] == run]
        u = u.sample(min(CROPS_PER_RUN, len(u)), random_state=SEED).reset_index(drop=True)
        tiles = []
        for i, b in u.iterrows():
            img = Image.open(DATASET / paths[b.frame_id]).convert("RGB")
            cx, cy = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2
            half = max(b.x2 - b.x1, b.y2 - b.y1, 24) * 1.0       # box plus the same size again as context
            crop = img.crop((cx - half, cy - half, cx + half, cy + half)).resize((128, 128), Image.BICUBIC)
            d = ImageDraw.Draw(crop)
            s = 128 / (2 * half)
            d.rectangle([(b.x1 - cx + half) * s, (b.y1 - cy + half) * s, (b.x2 - cx + half) * s, (b.y2 - cy + half) * s],
                        outline=COLORS.get(b.label, (255, 255, 255)), width=2)
            d.rectangle([0, 0, 128, 12], fill=(0, 0, 0))
            d.text((2, 0), f"{i} {b.label[:5]} {b.score:.2f}", fill=(255, 255, 0))
            tiles.append(crop)
        cols = 8
        sheet = Image.new("RGB", (cols * 130, ((len(tiles) + cols - 1) // cols) * 130), (40, 40, 40))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * 130, (i // cols) * 130))
        sheet.save(OUT / f"unique_{run}.png")
        u.to_csv(OUT / f"unique_{run}_index.csv", index_label="crop_idx")
        print(f"{run}: {len(unique[unique['run_id'] == run])} unique boxes, {len(u)} sampled")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = pd.read_csv(EXP_DIR / "benchmark_frames.csv")
    dets = load_detections()
    picked = panel_sheets(frames, dets)
    print(f"{len(picked)} panel sheets:", picked[["frame_id", "bucket", "spread"]].to_dict("records"))
    unique_sheets(frames)
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
