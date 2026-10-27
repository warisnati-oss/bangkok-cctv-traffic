"""Web scraping source 2: hourly historical weather from the Open-Meteo Archive API.

Fetches hourly weather for every camera location for 25-31 Aug 2026 in one
request (the API accepts a list of coordinates). The API snaps each point to
its model grid cell (~8 km here), so the 100 cameras share 9 distinct cells.

Hourly values are labelled by the END of the hour: precipitation at 14:00 is
the total that fell 13:00-14:00; temperature etc. are the value at 14:00.

Output:
    data/external/raw/open_meteo_archive.json   raw API response
    data/external/weather_hourly.{parquet,csv}  one row per camera per hour

Data: Open-Meteo.com, CC BY 4.0.
"""
import json
import time
from pathlib import Path

import pandas as pd
import requests

PROJECT = Path(__file__).resolve().parents[2]
CAMERAS = PROJECT / "data" / "processed" / "cameras_clean.parquet"
RAW_DIR = PROJECT / "data" / "external" / "raw"
OUT = PROJECT / "data" / "external" / "weather_hourly"

API_URL = "https://archive-api.open-meteo.com/v1/archive"
START, END = "2026-08-25", "2026-08-31"
HOURLY = ["temperature_2m", "relative_humidity_2m", "precipitation", "rain",
          "cloud_cover", "weather_code", "wind_speed_10m"]


def fetch(cameras: pd.DataFrame, attempts: int = 3) -> list[dict]:
    params = {
        "latitude": ",".join(map(str, cameras["latitude"])),
        "longitude": ",".join(map(str, cameras["longitude"])),
        "start_date": START, "end_date": END,
        "hourly": ",".join(HOURLY),
        "timezone": "Asia/Bangkok",
    }
    for attempt in range(1, attempts + 1):
        try:
            resp = requests.get(API_URL, params=params, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else [data]
        except requests.RequestException as e:
            print(f"attempt {attempt}: {e}")
            time.sleep(10 * attempt)
    raise RuntimeError("Open-Meteo request failed")


def main():
    cameras = pd.read_parquet(CAMERAS, columns=["camera_id", "latitude", "longitude"])
    data = fetch(cameras)
    assert len(data) == len(cameras), f"expected {len(cameras)} locations, got {len(data)}"

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "open_meteo_archive.json").write_text(json.dumps(data))

    frames = []
    for cam_id, loc in zip(cameras["camera_id"], data):   # response keeps request order
        h = pd.DataFrame(loc["hourly"])
        h.insert(0, "camera_id", cam_id)
        h["grid_lat"], h["grid_lon"] = loc["latitude"], loc["longitude"]
        frames.append(h)
    weather = pd.concat(frames, ignore_index=True)
    weather["time"] = pd.to_datetime(weather["time"])
    weather = weather.rename(columns={"time": "hour_end"})

    expected_rows = len(cameras) * 7 * 24
    assert len(weather) == expected_rows, f"expected {expected_rows} rows, got {len(weather)}"
    assert weather[HOURLY].notna().all().all(), "API returned missing values"

    weather.to_parquet(OUT.with_suffix(".parquet"), index=False)
    weather.to_csv(OUT.with_suffix(".csv"), index=False)

    cells = weather.drop_duplicates(["grid_lat", "grid_lon", "hour_end"])
    print(f"{len(weather):,} rows ({len(cameras)} cameras x 168 h), "
          f"{weather.groupby(['grid_lat', 'grid_lon']).ngroups} grid cells")
    daily = cells.groupby(cells["hour_end"].dt.date)["precipitation"].sum() / cells[["grid_lat", "grid_lon"]].drop_duplicates().shape[0]
    print("mean daily precipitation across cells (mm):", daily.round(1).to_dict())
    print(f"saved to {OUT.parent}")


if __name__ == "__main__":
    main()
