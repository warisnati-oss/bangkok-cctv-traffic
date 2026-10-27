"""Step 6: add simple, model-free features to every slot in the grid.

Time features (all 63,000 slots):
    date, day_of_week, is_weekend, hour, light_period

light_period (from time_slot; Bangkok 25-31 Aug 2026: sunset 18:30-18:34,
civil dusk ends 18:52-18:56; matches the drop in mean image brightness):
    day    06:10-18:30
    dusk   18:40-18:50
    night  19:00-21:00

Image features (only status == "ok", otherwise empty):
    brightness  mean grayscale pixel value, 0 (black) - 255 (white)
    contrast    std of grayscale pixel values (low = flat / foggy / washed-out)

Input:  data/processed/slot_grid.parquet
Output: data/processed/slot_features.{parquet,csv}
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
DATASET = PROJECT / "dataset" / "cctv_dataset"
OUT_DIR = PROJECT / "data" / "processed"

DUSK_START = "18:40"
NIGHT_START = "19:00"


def light_period(time_slot: pd.Series) -> pd.Series:
    hhmm = time_slot.dt.strftime("%H:%M")
    return pd.Series(
        np.select([hhmm >= NIGHT_START, hhmm >= DUSK_START], ["night", "dusk"], "day"),
        index=time_slot.index,
    )


def image_stats(rel_path: str) -> tuple[float, float]:
    with Image.open(DATASET / rel_path) as img:
        gray = np.asarray(img.convert("L"), dtype=np.float32)
    return float(gray.mean()), float(gray.std())


def main():
    df = pd.read_parquet(OUT_DIR / "slot_grid.parquet")

    ts = df["time_slot"]
    df["date"] = ts.dt.date
    df["day_of_week"] = ts.dt.day_name()
    df["is_weekend"] = ts.dt.dayofweek >= 5
    df["hour"] = ts.dt.hour
    df["light_period"] = light_period(ts)

    ok = df["status"] == "ok"
    with ThreadPoolExecutor() as pool:
        stats = list(pool.map(image_stats, df.loc[ok, "file_path"], chunksize=256))
    df.loc[ok, ["brightness", "contrast"]] = np.round(stats, 1)

    df.to_parquet(OUT_DIR / "slot_features.parquet", index=False)
    df.to_csv(OUT_DIR / "slot_features.csv", index=False, encoding="utf-8-sig")

    print(f"{len(df):,} slots, image features for {ok.sum():,}\n")
    print(df.groupby("light_period", sort=False)
            .agg(slots=("time_slot", "size"), brightness=("brightness", "mean"),
                 contrast=("contrast", "mean")).round(1).to_string(), "\n")
    print(df.groupby("day_of_week", sort=False)["is_weekend"].first().to_string(), "\n")
    print(df[["brightness", "contrast"]].describe().round(1).to_string())
    print(f"\nsaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
