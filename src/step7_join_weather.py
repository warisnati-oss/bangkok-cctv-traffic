"""Step 7: join scraped hourly weather onto every camera slot.

Weather hours are labelled by the END of the hour (precipitation at 14:00 =
rain that fell 13:00-14:00), so a slot is matched to the hour it falls in:
hour_end = ceil(time_slot to the hour), e.g. slot 13:10 -> 14:00, slot 14:00 -> 14:00.

Added columns:
    precip_mm      precipitation in the slot's hour
    precip_3h_mm   precipitation in the slot's hour + the 2 hours before
                   (roads stay wet after rain stops)
    rain_level     none (<0.1 mm/h), light (<2.5), moderate (<7.6), heavy (>=7.6)
                   (standard hourly rain-rate classes)
    temperature_c, humidity_pct, cloud_cover_pct, wind_kmh, weather_code
    weather_grid   which ~8 km model cell the camera is in (9 cells)

Input:  data/processed/slot_features.parquet, data/external/weather_hourly.parquet
Output: data/processed/slot_features_weather.{parquet,csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT / "data" / "processed"
WEATHER = PROJECT / "data" / "external" / "weather_hourly.parquet"

RAIN_BINS = [-np.inf, 0.1, 2.5, 7.6, np.inf]
RAIN_LABELS = ["none", "light", "moderate", "heavy"]


def main():
    slots = pd.read_parquet(OUT_DIR / "slot_features.parquet")
    weather = pd.read_parquet(WEATHER).sort_values(["camera_id", "hour_end"])

    weather["precip_3h_mm"] = (weather.groupby("camera_id")["precipitation"]
                               .transform(lambda s: s.rolling(3, min_periods=1).sum()))
    cells = weather[["grid_lat", "grid_lon"]].drop_duplicates().sort_values(["grid_lat", "grid_lon"])
    cells["weather_grid"] = range(1, len(cells) + 1)
    weather = weather.merge(cells, on=["grid_lat", "grid_lon"])
    weather = weather.rename(columns={
        "precipitation": "precip_mm", "temperature_2m": "temperature_c",
        "relative_humidity_2m": "humidity_pct", "cloud_cover": "cloud_cover_pct",
        "wind_speed_10m": "wind_kmh",
    })[["camera_id", "hour_end", "precip_mm", "precip_3h_mm", "temperature_c",
        "humidity_pct", "cloud_cover_pct", "wind_kmh", "weather_code", "weather_grid"]]

    slots["hour_end"] = slots["time_slot"].dt.ceil("h")
    out = slots.merge(weather, on=["camera_id", "hour_end"], how="left", validate="many_to_one")
    assert out["precip_mm"].notna().all(), "some slots have no weather"
    out["rain_level"] = pd.cut(out["precip_mm"], RAIN_BINS, labels=RAIN_LABELS, right=False).astype(str)

    out.to_parquet(OUT_DIR / "slot_features_weather.parquet", index=False)
    out.to_csv(OUT_DIR / "slot_features_weather.csv", index=False, encoding="utf-8-sig")

    print(f"{len(out):,} slots with weather")
    print("rain_level share of slots:", (out["rain_level"].value_counts(normalize=True) * 100).round(1).to_dict())
    print(f"temperature {out['temperature_c'].min()}-{out['temperature_c'].max()} °C")
    print(f"saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
