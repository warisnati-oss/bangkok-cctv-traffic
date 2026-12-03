"""vc_e13: traffic levels from how full the road is (occupancy), one set of cuts for every camera.

The dashboard's levels used to compare each camera with its own week (very busy = that camera's busiest 5%), which is
hard to read and calls every camera "very busy" equally often. Occupancy (vc_e12: share of the road area covered by
vehicle footprints) can be compared across cameras, so one city-wide set of cuts can be used.

Smoothed occupancy = mean of 3 consecutive 10-minute frames (centred, >= 2 usable), same smoothing as the map.
Three ways to set the cuts light | normal | busy | very busy were compared:
  A  city mean -0.5 / +0.5 / +1.5 standard deviations
  B  city-wide 33rd / 80th / 95th percentiles (same shares of time as the old per-camera levels)   <- best
  C  15 / 25 / 35% from a sample check of frames by Claude (multimodal LLM, not ground truth): ~10% empty road,
     ~20% flowing, ~30% busy or one lane queued, ~40% queues in nearly every lane, >= 50% often a bus or truck right
     in front of the camera
B was the best of the three: its very-busy cut (38%) agrees with C and with the frames that show queues in every lane, and it keeps
the old balance of colours. A sample check by Claude of the 7 cameras very busy > 30% of the time: 6 show real
queues at signals; camera 123 is zoomed in, so each car covers more road and its occupancy runs high.
NOT USED: city-wide cuts change what "busy" means (the dashboard's levels compare a camera with its own week), and
per-camera occupancy levels match the count-based ones within one level 98% of the time, so the dashboard keeps the
count-based levels (decision 2 Dec 2026, IMAGE_FEATURES.md).

Output: data/vehicle_counting/vc_e13_occupancy_levels/results/{levels.json, schemes.csv}
"""
import json

import numpy as np
import pandas as pd

from common import VC_DATA

OCC = VC_DATA / "vc_e12_road_segmentation" / "results" / "occupancy_seg.parquet"
OUT = VC_DATA / "vc_e13_occupancy_levels" / "results"
CHOSEN = "B"


def smoothed(o: pd.DataFrame) -> pd.Series:
    """30-minute centred mean per camera and day (>= 2 of 3 frames), aligned with o's index."""
    o = o.sort_values(["camera_id", "time_slot"])
    return o.groupby(["camera_id", o["time_slot"].dt.date])["occupancy_seg"] \
        .transform(lambda s: s.rolling(3, center=True, min_periods=2).mean())


def level(x: np.ndarray, cuts) -> np.ndarray:
    return np.select([x >= cuts[2], x >= cuts[1], x >= cuts[0]], [3, 2, 1], 0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    o = pd.read_parquet(OCC)
    x = smoothed(o).dropna()
    m, sd = float(x.mean()), float(x.std())
    schemes = {"A": (m - 0.5 * sd, m + 0.5 * sd, m + 1.5 * sd), "B": tuple(x.quantile([0.33, 0.80, 0.95])),
               "C": (0.15, 0.25, 0.35)}
    cam = o.loc[x.index, "camera_id"].values
    rows = []
    for k, c in schemes.items():
        lv = level(x.values, c)
        very = pd.Series(lv == 3).groupby(cam).mean()
        rows.append({"scheme": k, "light_from": 0, "normal_from": round(c[0], 3), "busy_from": round(c[1], 3),
                     "very_busy_from": round(c[2], 3), **{f"share_{n}": round(float((lv == i).mean()), 3)
                                                         for i, n in enumerate(["light", "normal", "busy", "very_busy"])},
                     "cameras_never_very_busy": int((very == 0).sum()), "cameras_very_busy_over_30pct": int((very > 0.3).sum())})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "schemes.csv", index=False)
    cuts = [round(float(v), 3) for v in schemes[CHOSEN]]
    assert cuts == sorted(cuts) and 0 < cuts[0] < cuts[2] < 1
    (OUT / "levels.json").write_text(json.dumps({"scheme": CHOSEN, "cuts": cuts, "city_mean": round(m, 3),
                                                 "city_sd": round(sd, 3), "smoothed_frames": int(len(x))}, indent=2))
    print(t.T.to_string()); print("chosen", CHOSEN, cuts)


if __name__ == "__main__":
    main()
