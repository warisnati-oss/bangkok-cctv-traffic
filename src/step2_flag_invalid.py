"""Step 2: flag images that are not real camera frames.

Adds columns to the step-1 index:
    format, width, height, file_size, status

status values:
    ok            real camera frame
    blank         single solid color (the white PNG placeholders saved as .jpg)
    test_pattern  246x205 colour-bar screen ("gst-launch" window, no video signal)
    glitch        video-decoding glitch: most of the frame replaced by flat mid-gray
                  blocks (seen only on cameras 169 and 206)
    corrupt       file cannot be decoded

Glitch rule (both must hold):
    - exact_gray > 0.003: among 8x8 blocks whose pixels are all identical, the
      most common colour is pure mid-gray (R=G=B, 127-132) and covers > 0.3% of
      the frame; real frames' uniform blocks are white sky, not mid-gray
    - gray_blocks > 5x that camera's usual level (90th percentile): share of
      near-flat mid-gray blocks. Relative, because cameras looking at smooth
      gray roads (256, 370, 371) score high on every frame

Files are only flagged, never deleted.

Input:  data/processed/image_index.parquet
Output: data/processed/image_index_flagged.{parquet,csv}
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
DATASET = PROJECT / "dataset" / "cctv_dataset"
OUT_DIR = PROJECT / "data" / "processed"

TEST_PATTERN_SIZE = (246, 205)
GLITCH_EXACT_GRAY = 0.003
GLITCH_RATIO = 5
GLITCH_BASELINE_FLOOR = 0.005


def gray_block_stats(pixels: np.ndarray) -> tuple[float, float]:
    """Share of 8x8 blocks that are near-flat mid-gray, and exactly-uniform mid-gray."""
    h, w = (pixels.shape[0] // 8) * 8, (pixels.shape[1] // 8) * 8
    blocks = (pixels[:h, :w].astype(np.int16)
              .reshape(h // 8, 8, w // 8, 8, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 64, 3))
    gray = blocks.mean(axis=2)
    near_flat = (gray.std(axis=1) < 1.0) & (np.abs(gray.mean(axis=1) - 130) < 6)
    uniform = (blocks.max(axis=1) - blocks.min(axis=1)).max(axis=1) <= 1
    colors, counts = np.unique(blocks[uniform, 0, :], axis=0, return_counts=True)
    exact_gray = 0.0
    if len(colors):
        r, g, b = colors[counts.argmax()]
        if r == g == b and 127 <= r <= 132:   # most common uniform colour is pure mid-gray
            exact_gray = counts.max() / len(blocks)
    return float(near_flat.mean()), float(exact_gray)


def inspect(rel_path: str) -> dict:
    path = DATASET / rel_path
    info = {"format": None, "width": None, "height": None,
            "file_size": path.stat().st_size, "status": "corrupt",
            "gray_blocks": np.nan, "exact_gray": np.nan}
    try:
        with Image.open(path) as img:
            info["format"] = img.format
            info["width"], info["height"] = img.size
            pixels = np.asarray(img.convert("RGB"))
    except Exception:
        return info

    if pixels.min() == pixels.max():
        info["status"] = "blank"
    elif img.size == TEST_PATTERN_SIZE:
        info["status"] = "test_pattern"
    else:
        info["status"] = "ok"
        info["gray_blocks"], info["exact_gray"] = gray_block_stats(pixels)
    return info


def flag_glitches(df: pd.DataFrame) -> pd.Series:
    ok = df["status"] == "ok"
    baseline = (df[ok].groupby("camera_id")["gray_blocks"].quantile(0.9)
                .clip(lower=GLITCH_BASELINE_FLOOR))
    ratio = df["gray_blocks"] / df["camera_id"].map(baseline)
    return ok & (df["exact_gray"] > GLITCH_EXACT_GRAY) & (ratio > GLITCH_RATIO)


def main():
    index = pd.read_parquet(OUT_DIR / "image_index.parquet")

    with ThreadPoolExecutor() as pool:
        results = list(pool.map(inspect, index["file_path"], chunksize=256))
    flagged = pd.concat([index, pd.DataFrame(results)], axis=1)
    flagged[["width", "height"]] = flagged[["width", "height"]].astype("Int64")
    flagged.loc[flag_glitches(flagged), "status"] = "glitch"
    flagged = flagged.drop(columns=["gray_blocks", "exact_gray"])

    flagged.to_parquet(OUT_DIR / "image_index_flagged.parquet", index=False)
    flagged.to_csv(OUT_DIR / "image_index_flagged.csv", index=False, encoding="utf-8-sig")

    print(flagged["status"].value_counts().to_string(), "\n")
    print("status by format and size:")
    print(flagged.groupby(["status", "format", "width", "height"]).size().to_string(), "\n")
    bad = flagged[flagged["status"] != "ok"]
    print("cameras with most invalid frames:")
    print(bad.groupby("camera_id").size().sort_values(ascending=False).head(10).to_string())
    print(f"\nsaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
