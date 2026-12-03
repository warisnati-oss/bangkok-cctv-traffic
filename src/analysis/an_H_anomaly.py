"""Analysis H: unusual congestion at a camera, checked against citizen reports (Traffy Fondue).

1. Expected level: for each camera, 10-minute slot of the day and day type, the MEDIAN count of the
   OTHER days of the same type (leave-one-day-out), so an anomaly cannot hide in its own baseline.
   Both observed and expected are smoothed over 30 minutes (3 slots, centred).
2. Robust score: z = (observed - expected) / (1.4826 * MAD of that camera's deviations).
   Anomaly slot: z >= 3 (unusually busy) or z <= -3 (unusually empty); an EPISODE is >= 2
   consecutive anomaly slots (>= 20 minutes). Slots with fewer than 3 frames in the window are skipped.
3. Validation with Traffy reports (scraped, keyword categories): is a traffic-jam or flooding report
   within 500 m of the camera and within +-60 minutes MORE likely during anomaly episodes than at
   other times? Permutation test that keeps episodes intact: each camera's sequence of anomaly
   labels is circularly shifted by a random offset (2,000 times), so episodes stay contiguous and
   only their timing relative to the reports changes. (A slot-by-slot shuffle breaks the runs and
   gives a too-small p-value; it is reported for comparison.)
   Traffy reports are few and often filed late, so this is a weak test either way.
4. Top episodes listed with nearby reports and the frame at the peak, for visual review.

Output: data/analysis/an_H_anomaly/ (slot_scores.parquet: smoothed observed/expected count and z per camera slot)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from common import ANALYSIS, EXTERNAL, PROCESSED, PROJECT, SERIES, TEXT2, save, style, write_findings

OUT = ANALYSIS / "an_H_anomaly"
DATASET = PROJECT / "dataset" / "cctv_dataset"
Z, MIN_SLOTS, RADIUS_M, WINDOW_MIN = 3.0, 2, 500, 60
SEED = 531


def expected_lodo(g: pd.DataFrame) -> pd.Series:
    """Median of other days of the same day type, per camera and slot of day."""
    out = pd.Series(np.nan, index=g.index)
    for (cam, dt), sub in g.groupby(["camera_id", "day_type"]):
        piv = sub.pivot_table(index="date", columns="mod", values="obs_s")
        for d in piv.index:
            others = piv.drop(index=d)
            if len(others):
                med = others.median()
                idx = sub.index[sub["date"] == d]
                out.loc[idx] = sub.loc[idx, "mod"].map(med).values
    return out


def main():
    style()
    a = pd.read_parquet(PROCESSED / "slot_analysis.parquet",
                        columns=["camera_id", "time_slot", "status", "total_vehicles", "is_weekend", "latitude",
                                 "longitude", "file_path", "location_en", "rain_level"])
    a = a.sort_values(["camera_id", "time_slot"]).reset_index(drop=True)
    a["date"] = a["time_slot"].dt.date
    a["mod"] = a["time_slot"].dt.hour * 60 + a["time_slot"].dt.minute
    a["day_type"] = np.where(a["is_weekend"], "weekend", "weekday")
    grp = a.groupby(["camera_id", "date"])["total_vehicles"]
    a["obs_s"] = grp.transform(lambda s: s.rolling(3, center=True, min_periods=3).mean())
    a["exp_s"] = expected_lodo(a)
    a["dev"] = a["obs_s"] - a["exp_s"]
    mad = a.groupby("camera_id")["dev"].transform(lambda s: (s - s.median()).abs().median())
    a["z"] = a["dev"] / (1.4826 * mad.replace(0, np.nan))

    # episodes
    a["flag"] = np.select([a["z"] >= Z, a["z"] <= -Z], ["busy", "empty"], "normal")
    a["run"] = (a["flag"] != a.groupby(["camera_id", "date"])["flag"].shift()).cumsum()
    runs = a[a["flag"] != "normal"].groupby("run").agg(
        camera_id=("camera_id", "first"), kind=("flag", "first"), start=("time_slot", "min"), end=("time_slot", "max"),
        slots=("z", "size"), peak_z=("z", lambda s: s.abs().max()), location=("location_en", "first"))
    episodes = runs[runs["slots"] >= MIN_SLOTS].copy()
    a["episode"] = a["run"].map(episodes["kind"]).fillna("normal")
    valid = a["z"].notna()
    f = {"slots_scored": int(valid.sum()), "episodes": episodes["kind"].value_counts().to_dict(),
         "episode_slots": a.loc[valid, "episode"].value_counts().to_dict(),
         "cameras_with_busy_episode": int(episodes.loc[episodes["kind"] == "busy", "camera_id"].nunique())}

    # Traffy reports near each camera and time
    t = pd.read_parquet(EXTERNAL / "traffy_reports.parquet")
    t = t[t["category"].isin(["traffic_jam", "flooding"])]
    cams = a.groupby("camera_id")[["latitude", "longitude"]].first()
    lat1, lon1 = np.radians(cams["latitude"].values)[:, None], np.radians(cams["longitude"].values)[:, None]
    lat2, lon2 = np.radians(t["lat"].values), np.radians(t["lon"].values)
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    near = 6_371_000 * 2 * np.arcsin(np.sqrt(h)) <= RADIUS_M
    a["report_nearby"] = False
    a["report_text"] = ""
    for ci, cam in enumerate(cams.index):
        rep = t[near[ci]]
        if not len(rep):
            continue
        m = (a["camera_id"] == cam).values
        ts = a.loc[m, "time_slot"].values
        diff = np.abs(ts[:, None] - rep["timestamp"].values[None, :]) <= np.timedelta64(WINDOW_MIN, "m")
        a.loc[m, "report_nearby"] = diff.any(axis=1)
        texts = [" | ".join(f"{c}: {d[:80]}" for c, d in zip(rep["category"].values[row], rep["description"].values[row]))
                 for row in diff]
        a.loc[m, "report_text"] = texts
    f["reports_used"] = int(len(t)); f["cameras_with_report_within_500m"] = int(near.any(axis=1).sum())

    v = a[valid].copy()
    def rate(kind):
        return float(v.loc[v["episode"] == kind, "report_nearby"].mean()) if (v["episode"] == kind).any() else np.nan
    rates = {k: rate(k) for k in ["busy", "empty", "normal"]}
    f["report_rate"] = {k: round(r, 4) for k, r in rates.items()}

    # permutation test for busy episodes: shuffle episode labels within camera
    rng = np.random.default_rng(SEED)
    obs_ratio = rates["busy"] / rates["normal"] if rates["normal"] else np.nan
    labels = v["episode"].values; cam_ids = v["camera_id"].values; rep = v["report_nearby"].values
    cam_idx = {c: np.flatnonzero(cam_ids == c) for c in np.unique(cam_ids)}
    perm = []
    for _ in range(2000):
        lab = labels.copy()
        for idx in cam_idx.values():
            lab[idx] = rng.permutation(lab[idx])
        b, n = rep[lab == "busy"].mean(), rep[lab == "normal"].mean()
        perm.append(b / n if n else np.nan)
    perm = np.array(perm)
    f["busy_vs_normal_rate_ratio"] = round(float(obs_ratio), 2)
    f["p_value_slot_shuffle"] = round(float((np.sum(perm >= obs_ratio) + 1) / (len(perm) + 1)), 4)
    shift = []
    for _ in range(2000):
        lab = labels.copy()
        for idx in cam_idx.values():
            lab[idx] = np.roll(lab[idx], rng.integers(1, len(idx)))
        b, n = rep[lab == "busy"].mean(), rep[lab == "normal"].mean()
        shift.append(b / n if n else np.nan)
    shift = np.array(shift)
    f["permutation_p_value"] = round(float((np.sum(shift >= obs_ratio) + 1) / (len(shift) + 1)), 4)
    f["shifted_ratio_95th_percentile"] = round(float(np.nanpercentile(shift, 95)), 2)

    # top episodes with reports and rain
    episodes["report_nearby"] = episodes.index.map(lambda r: bool(a.loc[a["run"] == r, "report_nearby"].any()))
    episodes["rain"] = episodes.index.map(lambda r: a.loc[a["run"] == r, "rain_level"].mode().iloc[0])
    episodes["report_text"] = episodes.index.map(lambda r: next((x for x in a.loc[a["run"] == r, "report_text"] if x), ""))
    episodes.sort_values("peak_z", ascending=False).to_csv(OUT / "episodes.csv") if OUT.exists() else None
    busy = episodes[episodes["kind"] == "busy"].sort_values("peak_z", ascending=False)
    f["top_busy_episodes"] = busy.head(10)[["camera_id", "location", "start", "end", "slots", "peak_z", "rain",
                                            "report_nearby"]].round(1).astype(str).to_dict("records")
    f["busy_episodes_with_report"] = int(busy["report_nearby"].sum())
    f["busy_episodes_by_hour"] = busy["start"].dt.hour.value_counts().sort_index().to_dict()
    f["busy_episodes_by_rain"] = busy["rain"].value_counts().to_dict()

    # charts
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ks = ["busy", "normal", "empty"]
    vals = [100 * rates[k] for k in ks]
    ax.bar(ks, vals, color=[SERIES[1], SERIES[0], SERIES[2]], width=0.55)
    for k, val in zip(ks, vals):
        ax.annotate(f"{val:.2f}%", (k, val), xytext=(0, 3), textcoords="offset points", ha="center", color=TEXT2)
    ax.set_ylabel("% of slots with a traffic-jam/flooding\nreport within 500 m and ±60 min")
    ax.set_title(f"Citizen reports during anomalies (busy vs normal: ×{obs_ratio:.1f}, p = {f['permutation_p_value']})")
    save(fig, OUT, "H1_report_rate")

    if len(busy):
        top = busy.iloc[0]
        d = a[(a["camera_id"] == top["camera_id"]) & (a["date"] == top["start"].date())]
        fig, ax = plt.subplots(figsize=(9, 3.6))
        ax.plot(d["time_slot"], d["total_vehicles"], color="#b5b4ae", lw=1, label="count per frame")
        ax.plot(d["time_slot"], d["obs_s"], color=SERIES[0], label="observed (30-min mean)")
        ax.plot(d["time_slot"], d["exp_s"], color=SERIES[1], ls="--", label="expected (other days)")
        ep = d[d["run"] == busy.index[0]]
        ax.axvspan(ep["time_slot"].min(), ep["time_slot"].max(), color=SERIES[1], alpha=0.12, lw=0)
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
        ax.set_ylabel("vehicles in frame"); ax.legend(fontsize=8, loc="upper left")
        ax.set_title(f"Strongest busy anomaly: camera {top['camera_id']}, {top['start']:%a %d %b}")
        save(fig, OUT, "H2_top_anomaly_timeline")

        tiles = []
        for run_id, ep in busy.head(8).iterrows():
            rows = a[a["run"] == run_id]
            peak = rows.loc[rows["z"].idxmax()]
            usual = a[(a["camera_id"] == ep["camera_id"]) & (a["mod"] == peak["mod"]) & (a["date"] != peak["date"])
                      & (a["status"] == "ok")]
            for path, label in [(peak["file_path"], f"cam {ep['camera_id']} {peak['time_slot']:%a %H:%M}  z={peak['z']:.1f}"),
                                (usual["file_path"].iloc[0] if len(usual) else None, "same time, another day")]:
                if path is None or pd.isna(path):
                    im = Image.new("RGB", (352, 288), (40, 40, 40))
                else:
                    im = Image.open(DATASET / path).convert("RGB").resize((352, 288))
                ImageDraw.Draw(im).rectangle([0, 0, 352, 14], fill=(0, 0, 0))
                ImageDraw.Draw(im).text((3, 1), label, fill=(255, 255, 0))
                tiles.append(im)
        sheet = Image.new("RGB", (4 * 352, ((len(tiles) + 3) // 4) * 288))
        for i, im in enumerate(tiles):
            sheet.paste(im, ((i % 4) * 352, (i // 4) * 288))
        sheet.save(OUT / "H3_top_busy_episodes.png")

    episodes.sort_values("peak_z", ascending=False).to_csv(OUT / "episodes.csv")
    # per-slot scores for analysis I (do anomalies spread to neighbouring cameras?)
    a[["camera_id", "time_slot", "obs_s", "exp_s", "z", "flag", "episode"]].to_parquet(OUT / "slot_scores.parquet", index=False)
    write_findings(OUT, f)
    for k in ["slots_scored", "episodes", "episode_slots", "cameras_with_busy_episode", "reports_used",
              "cameras_with_report_within_500m", "report_rate", "busy_vs_normal_rate_ratio", "permutation_p_value",
              "busy_episodes_with_report", "busy_episodes_by_hour", "busy_episodes_by_rain"]:
        print(k, f[k])
    print(pd.DataFrame(f["top_busy_episodes"]).to_string())


if __name__ == "__main__":
    main()
