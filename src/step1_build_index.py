"""Step 1: build an index of all CCTV images (one row per image).

Each row is parsed from the filename:
    {camera_id}_{location}_{detail}_{YYYYMMDD}_{HHMMSS}.jpg

Output: data/processed/image_index.{parquet,csv}
"""
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
DATASET = PROJECT / "dataset" / "cctv_dataset"
OUT_DIR = PROJECT / "data" / "processed"


def build_index() -> pd.DataFrame:
    rows = []
    for f in (DATASET / "cctv_images").glob("*/*.jpg"):
        parts = f.stem.split("_")
        rows.append({
            "camera_id": int(parts[0]),
            "timestamp": pd.to_datetime(parts[-2] + parts[-1], format="%Y%m%d%H%M%S"),
            "file_path": str(f.relative_to(DATASET)),
        })
    return (pd.DataFrame(rows)
            .sort_values(["camera_id", "timestamp"])
            .reset_index(drop=True))


def main():
    index = build_index()

    # Sanity check: counts per camera must match cctv_info.csv
    info = pd.read_csv(DATASET / "cctv_info.csv")
    counts = index.groupby("camera_id").size()
    expected = info.set_index("camera_id")["image_count"]
    assert counts.sort_index().equals(expected.sort_index()), "image counts differ from cctv_info.csv"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index.to_parquet(OUT_DIR / "image_index.parquet", index=False)
    # utf-8-sig so Excel displays the Thai characters in file paths correctly
    index.to_csv(OUT_DIR / "image_index.csv", index=False, encoding="utf-8-sig")

    print(f"{len(index):,} images, {index['camera_id'].nunique()} cameras, "
          f"{index['timestamp'].min()} -> {index['timestamp'].max()}")
    print(f"saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
