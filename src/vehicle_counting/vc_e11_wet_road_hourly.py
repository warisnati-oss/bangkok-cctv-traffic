"""vc_e11: is the road wet? One frame per camera per hour over the whole week (method of vc_e10, no hand labels).

Score = SigLIP 2 wet-minus-dry logit of the full frame, minus the camera's own baseline (25th percentile of its
day or night baseline frames in vc_e10); wet when > 2.5 (cut chosen in vc_e10 by a sample check by Claude,
multimodal LLM, not ground truth). Frames: the :30 slot of every hour, status ok, day or night (dusk left out:
neither baseline fits it).

Checks: share of wet frames by weather-model rain level; wet share by day across the city; neighbouring cameras
wet together more often than far ones.

Output: data/vehicle_counting/vc_e11_wet_road_hourly/results/{wet_hourly.parquet, findings.json}
"""
import json

import numpy as np
import pandas as pd

from common import PROCESSED, VC_DATA
from vc_e10_wet_road_relative import WET_AT, haversine_m

OUT = VC_DATA / "vc_e11_wet_road_hourly" / "results"
E10 = VC_DATA / "vc_e10_wet_road_relative" / "results" / "frames.csv"


def main():
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
    from common import DATASET
    from vc_e08_wet_road_pilot import BATCH, DRY, MODEL, WET, emb

    OUT.mkdir(parents=True, exist_ok=True)
    a = pd.read_parquet(PROCESSED / "slot_analysis.parquet")
    fr = a[(a["status"] == "ok") & (a["time_slot"].dt.minute == 30) & a["light_period"].isin(["day", "night"])]
    fr = fr[["camera_id", "time_slot", "file_path", "light_period", "precip_mm", "rain_level", "latitude", "longitude"]] \
        .reset_index(drop=True)
    e10 = pd.read_csv(E10)
    base = e10[e10["group"].str.startswith("baseline")].assign(light_period=lambda d: d["group"].str.split().str[1]) \
        .groupby(["camera_id", "light_period"])["full"].quantile(0.25).rename("baseline")
    fr = fr.join(base, on=["camera_id", "light_period"])
    assert fr["baseline"].notna().all(), "camera without a baseline"

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    proc = AutoProcessor.from_pretrained(MODEL)
    with torch.no_grad():
        txt = proc(text=WET + DRY, padding="max_length", max_length=64, return_tensors="pt").to(device)
        t = emb(model.get_text_features(**txt)); t = t / t.norm(dim=-1, keepdim=True)
        out = []
        for k in range(0, len(fr), BATCH):
            imgs = [Image.open(DATASET / p).convert("RGB") for p in fr["file_path"].iloc[k:k + BATCH]]
            i = emb(model.get_image_features(**proc(images=imgs, return_tensors="pt").to(device)))
            i = i / i.norm(dim=-1, keepdim=True)
            lg = (i @ t.T) * model.logit_scale.exp() + model.logit_bias
            out.append((lg[:, :len(WET)].mean(1) - lg[:, len(WET):].mean(1)).float().cpu().numpy())
            if k % (BATCH * 50) == 0:
                print(f"{k}/{len(fr)}", flush=True)
    fr["score"] = np.concatenate(out)
    fr["rel"] = fr["score"] - fr["baseline"]
    fr["wet"] = fr["rel"] > WET_AT
    fr.drop(columns=["file_path"]).round(3).to_parquet(OUT / "wet_hourly.parquet", index=False)

    # checks
    f = {"frames": int(len(fr)), "wet_share": round(float(fr["wet"].mean()), 3),
         "wet_share_by_rain_level": fr.groupby("rain_level")["wet"].mean().round(3).to_dict(),
         "wet_share_by_light": fr.groupby("light_period")["wet"].mean().round(3).to_dict(),
         "wet_share_by_day": fr.groupby(fr["time_slot"].dt.strftime("%a %d"))["wet"].mean().round(3).to_dict()}
    # spatial coherence: for each hour, pairs of cameras both wet, by straight-line distance
    cams = fr.groupby("camera_id")[["latitude", "longitude"]].first()
    ids = cams.index.values
    d = haversine_m(cams["latitude"].values[:, None], cams["longitude"].values[:, None],
                    cams["latitude"].values[None], cams["longitude"].values[None])
    wide = fr.pivot_table(index="time_slot", columns="camera_id", values="wet", aggfunc="first").reindex(columns=ids)
    w = wide.values.astype(float)  # NaN = no frame
    res = {}
    for lo, hi in [(0, 2000), (2000, 5000), (5000, 30000)]:
        m = np.triu((d > lo) & (d <= hi), 1)
        i, j = np.nonzero(m)
        a_, b_ = w[:, i], w[:, j]
        ok = ~np.isnan(a_) & ~np.isnan(b_)
        given = ok & (a_ == 1)
        res[f"{lo // 1000}-{hi // 1000} km"] = round(float((b_[given] == 1).mean()), 3)  # P(neighbour wet | camera wet)
    f["p_other_wet_given_wet_by_distance"] = res
    (OUT / "findings.json").write_text(json.dumps(f, indent=2, ensure_ascii=False))
    print(json.dumps(f, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
