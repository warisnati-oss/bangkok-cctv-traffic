"""vc_e07: how far can the counts be trusted? Checks that do not rely on the teacher alone.

Every student score so far (vc_e04/vc_e05) measures agreement with the teacher, which the student was trained to copy.
This experiment adds three kinds of evidence, all on CPU from saved outputs (no model is re-run):

1. Independent detector: on the 200 vc_e01 benchmark frames, compare the student's boxes and counts with
   Grounding DINO, an open-vocabulary detector that is NOT part of the teacher (different architecture and training
   data). If the student agrees with it about as well as the teacher does, the student is about as good as the teacher.
2. Visual audit: sheets of frames from the 20 test cameras (never used in training), raw image next to the student's
   boxes, for a person (here the AI assistant) to count false boxes and missed vehicles by eye.
   The judgements are entered in results/visual_audit.csv and summarised on the next run.
3. Sensitivity of the findings: recount every frame at score thresholds 0.30 / 0.40 (used) / 0.50 from the saved
   boxes (score >= 0.20) and recompute the headline numbers of the dashboard. If they barely move, the conclusions do
   not hinge on the exact count level.

Output: data/vehicle_counting/vc_e07_count_validation/{results/*.csv, sheets/*.png}
"""
import json

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from common import DATASET, PROCESSED, VC_DATA, VEHICLE_CLASSES
from ensemble import BOX, greedy_match
from vc_e01_review_sheets import COLORS

OUT = VC_DATA / "vc_e07_count_validation"
RES, SHEETS = OUT / "results", OUT / "sheets"
E01 = VC_DATA / "vc_e01_teacher_benchmark"
THRESHOLD = 0.40
GDINO_THRESHOLD = 0.35  # its library default, as in vc_e01
AUDIT_PER_BUCKET = 6
SEED = 531


def bucket(light_period: str, rain_level: str) -> str:
    if light_period == "day":
        return "day_rain" if rain_level in ("moderate", "heavy") else ("day_dry" if rain_level == "none" else "")
    return light_period


# ---------- 1. independent detector ----------
def independent_check(dets: pd.DataFrame, test_cams: set) -> pd.DataFrame:
    frames = pd.read_csv(E01 / "benchmark_frames.csv", parse_dates=["time_slot"])
    student = dets[dets["score"] >= THRESHOLD].merge(frames[["frame_id", "camera_id", "time_slot"]], on=["camera_id", "time_slot"])
    runs = {
        "student (RF-DETR-S)": student,
        "teacher (ens_v1)": pd.read_parquet(VC_DATA / "vc_e02_teacher_ensemble" / "detections" / "ens_v1.parquet"),
        "RF-DETR-L alone": (lambda d: d[d["score"] >= 0.5])(pd.read_parquet(E01 / "detections" / "rfdetr_l.parquet")),
        "YOLO26-x 1280 alone": (lambda d: d[d["score"] >= 0.25])(pd.read_parquet(E01 / "detections" / "yolo26x_1280.parquet")),
    }
    gd = pd.read_parquet(E01 / "detections" / "gdino_base_coco4.parquet")
    gd = gd[gd["score"] >= GDINO_THRESHOLD]
    rows = []
    for subset, fids in [("all 200 frames", frames["frame_id"]),
                         ("test cameras only", frames.loc[frames["camera_id"].isin(test_cams), "frame_id"])]:
        fids = list(fids)
        g_count = gd.groupby("frame_id").size().reindex(fids, fill_value=0)
        for name, d in runs.items():
            count = d.groupby("frame_id").size().reindex(fids, fill_value=0)
            confirmed = matched_ref = n_ref = 0
            for fid in fids:
                a, b = d.loc[d["frame_id"] == fid, BOX].values, gd.loc[gd["frame_id"] == fid, BOX].values
                pairs = greedy_match(a, b)
                confirmed += len(pairs); matched_ref += len(pairs); n_ref += len(b)
            rows.append({"subset": subset, "frames": len(fids), "run": name, "boxes": int(count.sum()),
                         "share_confirmed_by_gdino": round(confirmed / max(count.sum(), 1), 3),
                         "share_of_gdino_found": round(matched_ref / max(n_ref, 1), 3),
                         "count_corr_with_gdino": round(count.corr(g_count), 3),
                         "count_mae_vs_gdino": round((count - g_count).abs().mean(), 2)})
    return pd.DataFrame(rows)


# ---------- 2. visual audit sheets ----------
def audit_sheets(ok: pd.DataFrame, dets: pd.DataFrame, test_cams: set) -> pd.DataFrame:
    pool = ok[ok["camera_id"].isin(test_cams)].copy()
    pool["bucket"] = [bucket(l, r) for l, r in zip(pool["light_period"], pool["rain_level"])]
    picks = pd.concat([pool[pool["bucket"] == b].sample(AUDIT_PER_BUCKET, random_state=SEED)
                       for b in ["day_dry", "day_rain", "dusk", "night"]]).reset_index(drop=True)
    picks["audit_id"] = [f"a{i:02d}" for i in range(len(picks))]
    SHEETS.mkdir(parents=True, exist_ok=True)
    scale = 2.5
    for start in range(0, len(picks), 2):
        rows = []
        for f in picks.iloc[start:start + 2].itertuples():
            img = Image.open(DATASET / f.file_path).convert("RGB")
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.BICUBIC)
            boxed = img.copy()
            d = ImageDraw.Draw(boxed)
            b = dets[(dets["camera_id"] == f.camera_id) & (dets["time_slot"] == f.time_slot) & (dets["score"] >= THRESHOLD)]
            for x in b.itertuples():
                d.rectangle([x.x1 * scale, x.y1 * scale, x.x2 * scale, x.y2 * scale], outline=COLORS[x.label], width=2)
            row = Image.new("RGB", (img.width * 2 + 10, img.height + 26), (30, 30, 30))
            row.paste(img, (0, 26)); row.paste(boxed, (img.width + 10, 26))
            ImageDraw.Draw(row).text((6, 6), f"{f.audit_id}  cam {f.camera_id}  {f.time_slot:%a %d %b %H:%M}  {f.bucket}   "
                                             f"student: {len(b)} boxes (car {f.car} moto {f.motorcycle} bus {f.bus} truck {f.truck})",
                                     fill=(255, 255, 0))
            rows.append(row)
        sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows) + 10 * (len(rows) - 1)), (30, 30, 30))
        y = 0
        for r in rows:
            sheet.paste(r, (0, y)); y += r.height + 10
        sheet.save(SHEETS / f"audit_{start // 2:02d}.png")
    return picks[["audit_id", "camera_id", "time_slot", "bucket", "total_vehicles", "car", "motorcycle", "bus", "truck"]]


def audit_summary(path) -> pd.DataFrame | None:
    """visual_audit.csv: per frame, student boxes, false boxes and missed vehicles counted by eye."""
    if not path.exists():
        return None
    a = pd.read_csv(path)
    if a["false_boxes"].isna().any():
        return None
    a["true_seen"] = a["total_vehicles"] - a["false_boxes"] + a["missed"]
    out = a.groupby("bucket").agg(frames=("audit_id", "size"), student_boxes=("total_vehicles", "sum"),
                                  false_boxes=("false_boxes", "sum"), missed=("missed", "sum"), true_seen=("true_seen", "sum"),
                                  count_error_per_frame=("total_vehicles", lambda s: (s - a.loc[s.index, "true_seen"]).abs().mean()))
    out.loc["all"] = [len(a), a["total_vehicles"].sum(), a["false_boxes"].sum(), a["missed"].sum(), a["true_seen"].sum(),
                      (a["total_vehicles"] - a["true_seen"]).abs().mean()]
    out["precision"] = 1 - out["false_boxes"] / out["student_boxes"]
    out["recall"] = (out["student_boxes"] - out["false_boxes"]) / out["true_seen"]
    out["count_bias"] = out["student_boxes"] / out["true_seen"] - 1
    return out.round(3)


# ---------- 3. sensitivity of the findings ----------
def headline(ok: pd.DataFrame, counts: pd.DataFrame) -> dict:
    """The dashboard's headline numbers recomputed from one set of counts (same definitions as dashboard/app.py)."""
    a = ok[["camera_id", "time_slot", "is_weekend"]].merge(counts, on=["camera_id", "time_slot"], how="left").fillna(0)
    a["rel"] = a["total_vehicles"] / a.groupby("camera_id")["total_vehicles"].transform("mean")
    a["day_type"] = np.where(a["is_weekend"], "weekend", "weekday")
    a["hh"] = a["time_slot"].dt.floor("30min").dt.strftime("%H:%M")
    a["hhmm"] = a["time_slot"].dt.strftime("%H:%M")
    c = a.groupby(["camera_id", "day_type", "hh"])["rel"].mean().groupby(["day_type", "hh"]).mean().unstack(0)
    wd, we = c["weekday"], c["weekend"]
    pm, am, wep = wd["15:00":].idxmax(), wd[:"09:30"].idxmax(), we.idxmax()
    w = a[(a["day_type"] == "weekday") & a["hhmm"].between("16:30", "18:30")]
    pm_rel = w.groupby("camera_id")["rel"].mean().sort_values(ascending=False)
    return {"vehicles per frame": round(a["total_vehicles"].mean(), 2),
            "motorcycle share": round(a["motorcycle"].sum() / a["total_vehicles"].sum(), 3),
            "weekday evening peak": pm, "weekday morning peak": am, "weekend peak": wep,
            "18:30 below evening peak": round(1 - wd["18:30"] / wd[pm], 3),
            "19:00 below evening peak": round(1 - wd["19:00"] / wd[pm], 3),
            "06:30 below morning peak": round(1 - wd["06:30"] / wd[am], 3),
            "weekend peak below weekday peak": round(1 - we[wep] / wd[pm], 3),
            "top-3 evening-rush cameras": " ".join(str(i) for i in pm_rel.index[:3]),
            "top-10 overlap with 0.40": None, "_top10": list(pm_rel.index[:10]),
            "_weekday_curve": wd}


def sensitivity(ok: pd.DataFrame, dets: pd.DataFrame) -> pd.DataFrame:
    res = {}
    for thr in (0.30, 0.40, 0.50):
        d = dets[dets["score"] >= thr]
        counts = d.groupby(["camera_id", "time_slot", "label"]).size().unstack(fill_value=0).reindex(
            columns=VEHICLE_CLASSES, fill_value=0).reset_index()
        counts["total_vehicles"] = counts[VEHICLE_CLASSES].sum(axis=1)
        res[thr] = headline(ok, counts)
    base = res[0.40]
    for thr, h in res.items():
        h["top-10 overlap with 0.40"] = f"{len(set(h['_top10']) & set(base['_top10']))}/10"
        h["weekday curve corr with 0.40"] = round(h["_weekday_curve"].corr(base["_weekday_curve"]), 4)
    table = pd.DataFrame({f"threshold {t:.2f}": {k: v for k, v in h.items() if not k.startswith("_")} for t, h in res.items()})
    return table


def main():
    RES.mkdir(parents=True, exist_ok=True)
    a = pd.read_parquet(PROCESSED / "slot_analysis.parquet")
    ok = a[a["status"] == "ok"].copy()
    dets = pd.read_parquet(VC_DATA / "vc_e06_count_all" / "detections.parquet")
    splits = pd.read_csv(VC_DATA / "vc_e03_pseudo_labels" / "splits.csv")
    test_cams = set(splits.loc[splits["split"] == "test", "camera_id"])

    ind = independent_check(dets, test_cams)
    ind.to_csv(RES / "independent_detector.csv", index=False)
    print("1. agreement with Grounding DINO (not part of the teacher):\n", ind.to_string(index=False))

    audit_path = RES / "visual_audit.csv"
    if not audit_path.exists():
        picks = audit_sheets(ok, dets, test_cams)
        picks.assign(false_boxes=np.nan, missed=np.nan, unclear=np.nan, note="").to_csv(audit_path, index=False)
        print(f"\n2. audit sheets written to {SHEETS}; fill in {audit_path} and rerun")
    summ = audit_summary(audit_path)
    if summ is not None:
        summ.to_csv(RES / "visual_audit_summary.csv")
        print("\n2. visual audit (test cameras):\n", summ.to_string())

    sens = sensitivity(ok, dets)
    sens.to_csv(RES / "threshold_sensitivity.csv")
    print("\n3. headline findings at three score thresholds:\n", sens.to_string())

    findings = {"independent_detector": ind.to_dict("records"), "threshold_sensitivity": sens.astype(str).to_dict()}
    if summ is not None:
        findings["visual_audit"] = summ.reset_index().to_dict("records")
    (RES / "findings.json").write_text(json.dumps(findings, indent=2, default=str))


if __name__ == "__main__":
    main()
