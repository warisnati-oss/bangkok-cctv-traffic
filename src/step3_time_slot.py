"""Step 3: assign each image to a 10-minute time slot.

Cameras capture every ~10 minutes but at different seconds/minutes
(e.g. 08:00:48, 08:05:26), so a shared time label is needed to compare
cameras and join other data.

time_slot = timestamp rounded to the nearest 10 minutes, ties going UP
(07:05:00 -> 07:10). Implemented as floor(timestamp + 5 min) because
pandas' round() sends ties to the "even" slot, which made 06:55:00 and
07:05:00 both land on 07:00 (458 duplicate slots).

Input:  data/processed/image_index_flagged.parquet
Output: data/processed/image_index_slotted.{parquet,csv}
"""
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT / "data" / "processed"

SLOT = pd.Timedelta("10min")


def round_half_up(ts: pd.Series, freq: pd.Timedelta) -> pd.Series:
    return (ts + freq / 2).dt.floor(freq)


def main():
    df = pd.read_parquet(OUT_DIR / "image_index_flagged.parquet")

    df["time_slot"] = round_half_up(df["timestamp"], SLOT)
    df["slot_offset_sec"] = (df["timestamp"] - df["time_slot"]).dt.total_seconds().astype(int)

    dups = df.duplicated(["camera_id", "time_slot"], keep=False)
    assert not dups.any(), f"{dups.sum()} images share a camera/time_slot"

    df.to_parquet(OUT_DIR / "image_index_slotted.parquet", index=False)
    df.to_csv(OUT_DIR / "image_index_slotted.csv", index=False, encoding="utf-8-sig")

    print(f"{len(df):,} images, no duplicate camera/time_slot")
    print(f"slots: {df['time_slot'].min()} -> {df['time_slot'].max()}")
    print(f"offset from slot (sec): min {df['slot_offset_sec'].min()}, "
          f"max {df['slot_offset_sec'].max()}")
    print(f"saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
