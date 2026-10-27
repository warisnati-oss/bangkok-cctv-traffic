"""vc_e06 step 2: sanity checks of the full counts (no ground truth, so check that they behave plausibly).

1. City-wide profile: mean vehicles per frame for every 10-minute slot of the day,
   weekday vs weekend (expect morning/evening peaks, lower weekend mornings).
2. By light period and rain level.
3. Per camera: share of usable frames with 0 vehicles (a camera always at 0 would be a red flag)
   and the largest drop between consecutive slots (sudden collapses can mean detector failure).
4. Example frames with boxes drawn (day / rain / dusk / night, busy and quiet) for the report/video.
5. Night check: is the night count drop explained by less traffic or by darker images?
   (correlation of count with brightness within the night period, per camera).

Output: data/vehicle_counting/vc_e06_count_all/checks/*.csv, *.png
"""
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from common import DATASET, PROCESSED, VC_DATA
from vc_e01_review_sheets import COLORS

OUT = VC_DATA / "vc_e06_count_all"
CHK = OUT / "checks"
THRESHOLD = 0.40


def main():
    CHK.mkdir(parents=True, exist_ok=True)
    a = pd.read_parquet(PROCESSED / "slot_analysis.parquet")
    ok = a[a["status"] == "ok"].copy()
    ok["hhmm"] = ok["time_slot"].dt.strftime("%H:%M")

    # 1. profile
    prof = ok.groupby(["hhmm", "is_weekend"])["total_vehicles"].mean().unstack().rename(
        columns={False: "weekday", True: "weekend"}).round(2)
    prof.to_csv(CHK / "citywide_profile.csv")
    hourly = ok.groupby([ok["time_slot"].dt.hour, "is_weekend"])["total_vehicles"].mean().unstack().round(2)
    hourly.columns = ["weekday", "weekend"]
    print("mean vehicles per frame by hour:\n", hourly.to_string())

    # 2. light period / rain
    print("\nby light period:", ok.groupby("light_period")["total_vehicles"].mean().round(2).to_dict())
    print("by rain level (day only):", ok[ok["light_period"] == "day"].groupby("rain_level")["total_vehicles"]
          .mean().round(2).to_dict())
    print("by class share:", (ok[["car", "motorcycle", "bus", "truck"]].sum() / ok["total_vehicles"].sum())
          .round(3).to_dict())

    # 3. per camera
    ok = ok.sort_values(["camera_id", "time_slot"])
    ok["prev"] = ok.groupby("camera_id")["total_vehicles"].shift()
    ok["gap_ok"] = ok.groupby("camera_id")["time_slot"].diff() == pd.Timedelta("10min")
    cam = ok.groupby("camera_id").agg(mean=("total_vehicles", "mean"), zero_share=("total_vehicles", lambda s: (s == 0).mean()),
                                      max=("total_vehicles", "max"))
    drops = ok[ok["gap_ok"] & (ok["prev"] >= 10)]
    cam["big_drops"] = (drops.assign(d=drops["total_vehicles"] <= 0.2 * drops["prev"])
                        .groupby("camera_id")["d"].sum()).reindex(cam.index, fill_value=0)
    cam.round(3).to_csv(CHK / "per_camera.csv")
    print(f"\ncameras: mean vehicles/frame min {cam['mean'].min():.1f}, median {cam['mean'].median():.1f}, "
          f"max {cam['mean'].max():.1f}")
    print("cameras with > 30% zero frames:", cam[cam["zero_share"] > 0.3].round(2).to_dict("index"))
    print(f"sudden drops (>= 10 vehicles to <= 20% of that in 10 min): {int(cam['big_drops'].sum())} "
          f"over {len(drops):,} eligible slot pairs")

    # 5. night: count vs brightness within night, per camera
    night = ok[ok["light_period"] == "night"]
    corr = night.groupby("camera_id").apply(lambda g: g["total_vehicles"].corr(g["brightness"]) if len(g) > 20 else np.nan)
    print(f"night count-brightness correlation per camera: median {corr.median():.2f} "
          f"(positive = darker frames have fewer detections)")

    # 4. example frames
    dets = pd.read_parquet(OUT / "detections.parquet")
    dets = dets[dets["score"] >= THRESHOLD]
    picks = []
    for period, rain in [("day", "none"), ("day", "moderate"), ("dusk", None), ("night", None)]:
        pool = ok[(ok["light_period"] == period) & ((ok["rain_level"] == rain) if rain else True)]
        picks.append(pool[pool["total_vehicles"] >= pool["total_vehicles"].quantile(0.9)].sample(1, random_state=531))
        picks.append(pool[pool["total_vehicles"].between(3, 8)].sample(1, random_state=531))
    picks = pd.concat(picks)
    tiles = []
    for f in picks.itertuples():
        img = Image.open(DATASET / f.file_path).convert("RGB")
        img = img.resize((img.width * 2, img.height * 2), Image.BICUBIC)
        d = ImageDraw.Draw(img)
        for b in dets[(dets["camera_id"] == f.camera_id) & (dets["time_slot"] == f.time_slot)].itertuples():
            d.rectangle([b.x1 * 2, b.y1 * 2, b.x2 * 2, b.y2 * 2], outline=COLORS[b.label], width=2)
        d.rectangle([0, 0, img.width, 18], fill=(0, 0, 0))
        d.text((4, 3), f"cam {f.camera_id}  {f.time_slot:%a %d %b %H:%M}  {f.light_period}/{f.rain_level}  "
                       f"car {f.car} moto {f.motorcycle} bus {f.bus} truck {f.truck}", fill=(255, 255, 0))
        tiles.append(img)
    w, h = tiles[0].size
    sheet = Image.new("RGB", (2 * w, 4 * h), (30, 30, 30))
    for i, t in enumerate(tiles):
        sheet.paste(t.resize((w, h)), ((i % 2) * w, (i // 2) * h))
    sheet.save(CHK / "example_frames.png")
    print(f"\nsaved to {CHK}")


if __name__ == "__main__":
    main()
