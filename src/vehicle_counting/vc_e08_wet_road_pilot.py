"""vc_e08: can a zero-shot image model tell a wet road from a dry one? (pilot, ~200 frames, no hand labels)

Why: rain in the analyses comes from a weather model on an ~8 km grid (9 values for 100 cameras), and it calls 61% of
slots "light rain". Whether the road in the frame is actually wet would be a far more local measure of rain.

Method: SigLIP 2 (google/siglip2-so400m-patch16-384) compares each frame with a few "wet road" and "dry road" text
prompts; wet score = mean wet logit - mean dry logit, called wet when > 0. Nothing is trained, nothing is labelled.

Checks without hand labels, on 4 groups of 50 frames (at most one frame per camera per group):
- dry day / dry night: no rain in the frame's grid cell in the last 3 hours -> should be almost never wet
  (dry night shows whether street-light glare looks wet)
- rain day: moderate or heavy rain (>= 2.5 mm) in that hour -> should be mostly wet
- light-rain day: 0.1-2.4 mm, the bulk of the week; the share called wet here is what the detector adds
- AUC of the wet score, rain day vs dry day
- a contact sheet per group for a sample check by Claude (multimodal LLM), not ground truth

Output: data/vehicle_counting/vc_e08_wet_road_pilot/{results/*.csv, results/findings.json, sheets/*.jpg}
"""
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from transformers import AutoModel, AutoProcessor

from common import DATASET, PROCESSED, VC_DATA

OUT = VC_DATA / "vc_e08_wet_road_pilot"
RES, SHEETS = OUT / "results", OUT / "sheets"
MODEL = "google/siglip2-so400m-patch16-384"
PER_GROUP, SEED, BATCH = 50, 531, 16
WET = ["a CCTV photo of a wet road after rain", "a traffic camera image of a rain-soaked street with puddles",
       "a wet asphalt road reflecting lights", "a street in the rain"]
DRY = ["a CCTV photo of a dry road", "a traffic camera image of a dry street",
       "a dry asphalt road at night under street lights", "a street on a dry day"]


def sample() -> pd.DataFrame:
    a = pd.read_parquet(PROCESSED / "slot_analysis.parquet")
    ok = a[a["status"] == "ok"]
    groups = {
        "dry day": (ok["light_period"] == "day") & (ok["precip_3h_mm"] == 0),
        "dry night": (ok["light_period"] == "night") & (ok["precip_3h_mm"] == 0),
        "rain day": (ok["light_period"] == "day") & (ok["precip_mm"] >= 2.5),
        "light-rain day": (ok["light_period"] == "day") & ok["precip_mm"].between(0.1, 2.4),
    }
    rows = []
    for g, mask in groups.items():
        pool = ok[mask].sample(frac=1, random_state=SEED).drop_duplicates("camera_id")  # one frame per camera
        rows.append(pool.head(PER_GROUP).assign(group=g))
    return pd.concat(rows)[["group", "camera_id", "time_slot", "file_path", "precip_mm", "precip_3h_mm", "brightness"]]


def emb(out):
    return out if torch.is_tensor(out) else out.pooler_output  # transformers 5 returns an output object


@torch.no_grad()
def wet_scores(paths: list) -> np.ndarray:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    proc = AutoProcessor.from_pretrained(MODEL)
    txt = proc(text=WET + DRY, padding="max_length", max_length=64, return_tensors="pt").to(device)
    t_emb = emb(model.get_text_features(**txt))
    t_emb = t_emb / t_emb.norm(dim=-1, keepdim=True)
    out = []
    for i in range(0, len(paths), BATCH):
        imgs = [Image.open(DATASET / p).convert("RGB") for p in paths[i:i + BATCH]]
        px = proc(images=imgs, return_tensors="pt").to(device)
        i_emb = emb(model.get_image_features(**px))
        i_emb = i_emb / i_emb.norm(dim=-1, keepdim=True)
        logits = (i_emb @ t_emb.T) * model.logit_scale.exp() + model.logit_bias
        out.append((logits[:, :len(WET)].mean(1) - logits[:, len(WET):].mean(1)).float().cpu().numpy())
    return np.concatenate(out)


def auc(pos, neg) -> float:
    """Probability that a random positive scores above a random negative (Mann-Whitney)."""
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def sheet(df: pd.DataFrame, path, cols=6, w=320):
    h = int(w * 9 / 16)
    img = Image.new("RGB", (cols * w, -(-len(df) // cols) * (h + 22)), "white")
    d = ImageDraw.Draw(img)
    for k, r in enumerate(df.itertuples()):
        x, y = (k % cols) * w, (k // cols) * (h + 22)
        img.paste(Image.open(DATASET / r.file_path).convert("RGB").resize((w, h)), (x, y))
        d.text((x + 4, y + h + 4), f"#{k} cam {r.camera_id} score {r.wet_score:+.1f} {'WET' if r.wet else 'dry'}", fill="black")
    img.save(path, quality=85)


def main():
    RES.mkdir(parents=True, exist_ok=True); SHEETS.mkdir(parents=True, exist_ok=True)
    df = sample().reset_index(drop=True)
    assert df.groupby("group").size().min() >= 30, "too few frames in a group"
    assert auc([1, 2], [0, 0]) == 1.0 and auc([0], [0]) == 0.5
    df["wet_score"] = wet_scores(df["file_path"].tolist()).round(3)
    df["wet"] = df["wet_score"] > 0
    df.to_csv(RES / "frames.csv", index=False)

    by = df.groupby("group", sort=False).agg(frames=("wet", "size"), share_wet=("wet", "mean"),
                                              median_score=("wet_score", "median"))
    f = {"model": MODEL, "prompts": {"wet": WET, "dry": DRY}, "by_group": by.round(3).to_dict("index"),
         "auc_rain_day_vs_dry_day": round(auc(df.loc[df.group == "rain day", "wet_score"],
                                              df.loc[df.group == "dry day", "wet_score"]), 3),
         "auc_rain_day_vs_dry_night": round(auc(df.loc[df.group == "rain day", "wet_score"],
                                                df.loc[df.group == "dry night", "wet_score"]), 3)}
    (RES / "findings.json").write_text(json.dumps(f, indent=2, ensure_ascii=False))
    for g, d in df.groupby("group", sort=False):
        d = d.sort_values("wet_score")  # 24 frames spread over the score range, driest first
        sheet(d.iloc[np.linspace(0, len(d) - 1, 24).round().astype(int)], SHEETS / f"{g.replace(' ', '_')}.jpg")
    print(by.round(3).to_string()); print({k: v for k, v in f.items() if k.startswith("auc")})


if __name__ == "__main__":
    main()
