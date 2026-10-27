"""Step 4: build the full camera x time-slot grid so gaps are explicit.

Grid = every camera x every 10-minute slot from 06:10 to 21:00 x every day
(100 x 90 x 7 = 63,000 rows). Images from step 3 are left-joined on;
slots with no image get status "missing" instead of disappearing.

The 06:00 slot is excluded: cameras start ~06:00-06:06 and rounding sends
06:05+ captures to 06:10, so 06:00 was only ~40% filled. Those images stay
in the step-3 index but are not part of the grid.

Input:  data/processed/image_index_slotted.parquet
Output: data/processed/slot_grid.{parquet,csv}
"""
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT / "data" / "processed"

DAY_START = "06:10"
DAY_END = "21:00"
SLOT = "10min"


def build_slots(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([
        t for d in dates
        for t in pd.date_range(f"{d.date()} {DAY_START}", f"{d.date()} {DAY_END}", freq=SLOT)
    ])


def main():
    images = pd.read_parquet(OUT_DIR / "image_index_slotted.parquet")

    dates = pd.DatetimeIndex(images["time_slot"].dt.normalize().unique()).sort_values()
    cameras = sorted(images["camera_id"].unique())
    grid = pd.MultiIndex.from_product(
        [cameras, build_slots(dates)], names=["camera_id", "time_slot"]
    ).to_frame(index=False)

    out = grid.merge(images, on=["camera_id", "time_slot"], how="left", validate="one_to_one")
    out["status"] = out["status"].fillna("missing")

    out.to_parquet(OUT_DIR / "slot_grid.parquet", index=False)
    out.to_csv(OUT_DIR / "slot_grid.csv", index=False, encoding="utf-8-sig")

    excluded = len(images) - out["file_path"].notna().sum()
    print(f"grid: {len(cameras)} cameras x {len(grid) // len(cameras)} slots = {len(out):,} rows")
    print(f"images outside grid (06:00 slot): {excluded}\n")
    print(out["status"].value_counts().to_string(), "\n")
    missing = out[out["status"] == "missing"]
    print("missing by date:")
    print(missing.groupby(missing["time_slot"].dt.date).size().to_string())
    print(f"\nsaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
