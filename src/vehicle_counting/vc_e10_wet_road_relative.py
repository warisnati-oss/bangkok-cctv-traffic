"""vc_e10: wet road, round 2 -- score only the road, and compare each camera with itself (no hand labels).

vc_e08 found that SigLIP 2 ranks frames sensibly but a fixed cut at 0 calls many dry frames wet: haze, a broken frame
or a shiny road surface raise the score of the whole image, and some cameras look "wet" all the time.
Two changes, tested on the same frames:
1. Road only: everything outside the camera's road area (vc_e09, from where vehicles drive) is greyed out and the
   frame is cropped to that area, so sky, buildings and haze weigh less.
2. Relative score: score minus the camera's own baseline = 25th percentile of the scores of 10 random daytime
   (or 6 night) frames of that camera. Most hours in Bangkok are dry, so the low quarter is a dry road. A frame is
   called wet when the relative score is > 2.5. First run used 1.0; a sample check by Claude (multimodal LLM, not
   ground truth) of every frame called wet found most frames at 1.0-2.3 dry and ~36 of 40 at >= 2.5 wet
   (results/claude_sample_check.csv), so the cut was raised to 2.5.

Groups (weak labels, all from data the project already has):
- the 4 vc_e08 groups (dry day, dry night, rain day >= 2.5 mm, light-rain day; set by the weather model)
- flood report: daytime frames of cameras within 1 km of a Traffy flooding report, from 2 h before to 30 min
  after it (reports are filed during or after the flooding), one frame per camera and report
AUCs: flood report vs dry day, rain day vs dry day, and dry night vs dry day (close to 0.5 = no night glare bias).

Output: data/vehicle_counting/vc_e10_wet_road_relative/{results/*.csv, results/findings.json, sheets/*.jpg}
"""
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image

from common import DATASET, PROCESSED, VC_DATA
from vc_e08_wet_road_pilot import BATCH, DRY, MODEL, WET, auc, emb, sheet

OUT = VC_DATA / "vc_e10_wet_road_relative"
RES, SHEETS = OUT / "results", OUT / "sheets"
PILOT = VC_DATA / "vc_e08_wet_road_pilot" / "results" / "frames.csv"
MASKS = VC_DATA / "vc_e09_occupancy" / "results" / "road_masks.npz"
SEED, N_BASE_DAY, N_BASE_NIGHT, WET_AT = 531, 10, 6, 2.5


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(a))


def frame_sets(ok: pd.DataFrame) -> pd.DataFrame:
    pilot = pd.read_csv(PILOT, parse_dates=["time_slot"])[["group", "camera_id", "time_slot", "file_path"]]
    # flood report group
    t = pd.read_parquet(PROCESSED.parent / "external" / "traffy_reports.parquet")
    fl = t[t["category"] == "flooding"]
    cams = ok.groupby("camera_id")[["latitude", "longitude"]].first()
    day = ok[ok["light_period"] == "day"]
    rows = []
    for r in fl.itertuples():
        near = cams.index[haversine_m(r.lat, r.lon, cams["latitude"].values, cams["longitude"].values) <= 1000]
        w = day[day["camera_id"].isin(near) & day["time_slot"].between(r.timestamp - pd.Timedelta("2h"),
                                                                         r.timestamp + pd.Timedelta("30min"))]
        rows.append(w.sample(frac=1, random_state=SEED).drop_duplicates("camera_id"))
    flood = pd.concat(rows).drop_duplicates(["camera_id", "time_slot"]).assign(group="flood report")
    # baseline frames per camera
    rng = np.random.default_rng(SEED)
    base = []
    for (cam, lp), g in ok[ok["light_period"].isin(["day", "night"])].groupby(["camera_id", "light_period"]):
        k = N_BASE_DAY if lp == "day" else N_BASE_NIGHT
        base.append(g.iloc[rng.choice(len(g), min(k, len(g)), replace=False)].assign(group=f"baseline {lp}"))
    cols = ["group", "camera_id", "time_slot", "file_path"]
    return pd.concat([pilot, flood[cols], pd.concat(base)[cols]], ignore_index=True)


def road_only(img: Image.Image, mask: np.ndarray) -> Image.Image:
    """Grey out everything outside the road area and crop to its bounding box."""
    w, h = img.size
    m = Image.fromarray((mask * 255).astype(np.uint8)).resize((w, h), Image.NEAREST)
    grey = Image.new("RGB", (w, h), (128, 128, 128))
    out = Image.composite(img, grey, m)
    ys, xs = np.nonzero(np.asarray(m))
    return out.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


@torch.no_grad()
def scores(paths, cams, masks) -> tuple:
    from transformers import AutoModel, AutoProcessor
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    proc = AutoProcessor.from_pretrained(MODEL)
    txt = proc(text=WET + DRY, padding="max_length", max_length=64, return_tensors="pt").to(device)
    t = emb(model.get_text_features(**txt)); t = t / t.norm(dim=-1, keepdim=True)

    def run(imgs):
        i = emb(model.get_image_features(**proc(images=imgs, return_tensors="pt").to(device)))
        i = i / i.norm(dim=-1, keepdim=True)
        lg = (i @ t.T) * model.logit_scale.exp() + model.logit_bias
        return (lg[:, :len(WET)].mean(1) - lg[:, len(WET):].mean(1)).float().cpu().numpy()

    full, road = [], []
    for k in range(0, len(paths), BATCH):
        imgs = [Image.open(DATASET / p).convert("RGB") for p in paths[k:k + BATCH]]
        full.append(run(imgs))
        road.append(run([road_only(im, masks[str(c)]) for im, c in zip(imgs, cams[k:k + BATCH])]))
        if k % (BATCH * 20) == 0:
            print(f"{k}/{len(paths)}", flush=True)
    return np.concatenate(full), np.concatenate(road)


def main():
    RES.mkdir(parents=True, exist_ok=True); SHEETS.mkdir(parents=True, exist_ok=True)
    a = pd.read_parquet(PROCESSED / "slot_analysis.parquet")
    ok = a[a["status"] == "ok"]
    df = frame_sets(ok)
    assert (df["group"] == "flood report").sum() >= 15, "too few frames near flooding reports"
    masks = dict(np.load(MASKS))
    df["full"], df["road"] = scores(df["file_path"].tolist(), df["camera_id"].tolist(), masks)
    df["light"] = np.where(df["group"].isin(["dry night", "baseline night"]), "night", "day")
    base = df[df["group"].str.startswith("baseline")].groupby(["camera_id", "light"])[["full", "road"]].quantile(0.25)
    b = base.reindex(pd.MultiIndex.from_frame(df[["camera_id", "light"]]))
    df["full_rel"], df["road_rel"] = df["full"].values - b["full"].values, df["road"].values - b["road"].values
    df.round(3).to_csv(RES / "frames.csv", index=False)

    ev = df[~df["group"].str.startswith("baseline")]
    variants = {"full image, cut at 0 (vc_e08)": ("full", 0.0), "road only, cut at 0": ("road", 0.0),
                "full image, vs own camera": ("full_rel", WET_AT), "road only, vs own camera": ("road_rel", WET_AT)}
    groups = ["dry day", "dry night", "light-rain day", "rain day", "flood report"]
    table, f = [], {"frames": ev["group"].value_counts().to_dict(), "wet_at_relative": WET_AT}
    for name, (col, cut) in variants.items():
        g = {k: ev.loc[ev["group"] == k, col] for k in groups}
        row = {"variant": name} | {f"wet % {k}": round(100 * float((g[k] > cut).mean()), 0) for k in groups}
        row |= {"AUC flood vs dry day": round(auc(g["flood report"], g["dry day"]), 3),
                "AUC rain vs dry day": round(auc(g["rain day"], g["dry day"]), 3),
                "AUC dry night vs dry day": round(auc(g["dry night"], g["dry day"]), 3)}
        table.append(row)
    table = pd.DataFrame(table)
    table.to_csv(RES / "comparison.csv", index=False)
    f["comparison"] = table.to_dict("records")
    (RES / "findings.json").write_text(json.dumps(f, indent=2, ensure_ascii=False))
    for g, d in ev.groupby("group"):
        d = d.sort_values("road_rel").assign(wet_score=lambda x: x["road_rel"], wet=lambda x: x["road_rel"] > WET_AT)
        sheet(d.iloc[np.linspace(0, len(d) - 1, min(24, len(d))).round().astype(int)], SHEETS / f"{g.replace(' ', '_')}.jpg")
    print(f["frames"]); print(table.T.to_string())


if __name__ == "__main__":
    main()
