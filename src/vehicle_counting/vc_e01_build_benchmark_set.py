"""vc_e01 step 1: pick the 200 benchmark frames used to compare teacher candidates.

2 frames per camera (100 cameras), in four fixed buckets:
    day_dry     50 cameras: a daytime frame with no rain (rain_level == "none")
    day_rain    the other 50: a daytime frame with moderate/heavy rain
                (light rain if the camera had none)
    night       75 cameras: a 19:00-21:00 frame
    dusk        the other 25: an 18:40-18:50 frame
Cameras are assigned to buckets by a seeded shuffle. Only status == "ok"
frames. Fixed seed, so the set is reproducible.

Output: data/vehicle_counting/vc_e01_teacher_benchmark/benchmark_frames.csv
"""
import pandas as pd

from common import PROCESSED, VC_DATA

OUT_DIR = VC_DATA / "vc_e01_teacher_benchmark"
SEED = 531


def main():
    slots = pd.read_parquet(PROCESSED / "slot_features_weather.parquet")
    ok = slots[slots["status"] == "ok"]

    cams = ok["camera_id"].drop_duplicates().sample(frac=1, random_state=SEED).tolist()
    day_bucket = {c: ("day_dry" if i < 50 else "day_rain") for i, c in enumerate(cams)}
    dark_bucket = {c: ("night" if i < 75 else "dusk") for i, c in enumerate(cams[::-1])}

    picks = []
    for cam, g in ok.groupby("camera_id"):
        day = g[g["light_period"] == "day"]
        if day_bucket[cam] == "day_dry":
            pool = day[day["rain_level"] == "none"]
        else:
            pool = day[day["rain_level"].isin(["moderate", "heavy"])]
            pool = pool if len(pool) else day[day["rain_level"] == "light"]
        picks.append(pool.sample(1, random_state=SEED).assign(bucket=day_bucket[cam]))
        dark = g[g["light_period"] == dark_bucket[cam]]
        picks.append(dark.sample(1, random_state=SEED).assign(bucket=dark_bucket[cam]))

    frames = pd.concat(picks, ignore_index=True)
    frames.insert(0, "frame_id", [f"b{i:03d}" for i in range(len(frames))])
    frames = frames[["frame_id", "bucket", "camera_id", "time_slot", "file_path", "light_period",
                     "rain_level", "precip_mm", "brightness", "contrast", "width", "height"]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames.to_csv(OUT_DIR / "benchmark_frames.csv", index=False)
    print(f"{len(frames)} frames from {frames['camera_id'].nunique()} cameras")
    print(frames["bucket"].value_counts().to_string())
    print(frames.groupby("bucket")["rain_level"].value_counts().to_string())
    print(f"saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
