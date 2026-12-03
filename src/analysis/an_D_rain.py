"""Analysis D: does rain change traffic?

Rain falls mostly in the afternoon, so comparing rainy and dry frames directly would mostly
compare afternoon with other hours. We compare the SAME camera at the SAME hour and day type:
    y = log(1 + vehicles)
    residual = y - mean(y over the camera's frames at that hour and day type)   ("within" estimator)
    residual ~ rain_level dummies (light / moderate / heavy vs none)
exp(coefficient) - 1 = % change in vehicles in that rain level vs a dry slot, holding camera,
hour and weekday/weekend fixed.

The same estimator is run on occupancy (vc_e12: share of the camera's road area covered by vehicles), y = log(0.01 +
occupancy), because the dashboard answers "is the road busier?" with occupancy; counts are kept for the vehicle mix and
for comparison. Output rain_effect_occupancy.csv, plus the dry mean occupancy so the effect can be shown as % of road.

Uncertainty: rain is shared by nearby cameras at the same time, so frames are not independent.
95% CIs come from a cluster bootstrap that resamples whole camera-days (700 clusters), and a
leave-one-day-out check shows whether one day drives the result. With 7 days the number of
independent rain events is small: the CIs are optimistic and the result is indicative.

Wet road from the images (vc_e11, if present): one frame per camera per hour is called wet or dry by a zero-shot
image model compared with the camera's own baseline; the same within estimator is run with "road wet" instead of
the weather model's rain level, so rain is measured at the camera, not on an ~8 km grid.

Also: dose-response by rain in the last 3 hours; vehicle mix in rain (motorcycle share);
citizen flooding reports (Traffy) within 1 km and 2 h of a slot; and the weekend 15:00 dip.

Output: data/analysis/an_D_rain/
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import ANALYSIS, CLASSES, EXTERNAL, PROJECT, SERIES, TEXT2, load_ok, save, style, write_findings

OUT = ANALYSIS / "an_D_rain"
LEVELS = ["light", "moderate", "heavy"]
OCC = PROJECT / "data" / "vehicle_counting" / "vc_e12_road_segmentation" / "results" / "occupancy_seg.parquet"
WET = PROJECT / "data" / "vehicle_counting" / "vc_e11_wet_road_hourly" / "results" / "wet_hourly.parquet"
SEED = 531


def within(ok: pd.DataFrame, col: str) -> pd.Series:
    g = ok.groupby(["camera_id", "hour", "day_type"])[col]
    return ok[col] - g.transform("mean")


def ols(resid: pd.Series, X: pd.DataFrame) -> np.ndarray:
    Xc = X.values - X.values.mean(axis=0)            # residuals already centred within groups
    beta, *_ = np.linalg.lstsq(Xc, resid.values - resid.values.mean(), rcond=None)
    return beta


def cluster_bootstrap(df: pd.DataFrame, cols: list, n: int = 500) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    keys = df["cluster"].unique()
    groups = {k: g for k, g in df.groupby("cluster")}
    out = []
    for _ in range(n):
        sample = pd.concat([groups[k] for k in rng.choice(keys, len(keys))], ignore_index=True)
        out.append(ols(sample["resid"], sample[cols]))
    return np.array(out)


def pct(b):
    return 100 * (np.exp(b) - 1)


def main():
    style()
    ok = load_ok()
    ok["hour"] = ok["time_slot"].dt.hour
    ok["y"] = np.log1p(ok["total_vehicles"])
    ok["resid"] = within(ok, "y")
    for lv in LEVELS:
        ok[lv] = (ok["rain_level"] == lv).astype(float)
    ok["cluster"] = ok["camera_id"].astype(str) + "_" + ok["date"].astype(str)
    f = {"slots_by_rain_level": ok["rain_level"].value_counts().to_dict()}

    rows = []
    for name, sub in [("all hours", ok), ("daytime 06:10-18:30", ok[ok["light_period"] == "day"])]:
        beta = ols(sub["resid"], sub[LEVELS])
        boots = cluster_bootstrap(sub, LEVELS)
        for i, lv in enumerate(LEVELS):
            lo, hi = np.percentile(boots[:, i], [2.5, 97.5])
            rows.append({"sample": name, "rain_level": lv, "n_slots": int(sub[lv].sum()),
                         "effect_pct": round(pct(beta[i]), 1), "ci_lo": round(pct(lo), 1), "ci_hi": round(pct(hi), 1)})
    eff = pd.DataFrame(rows)
    eff.to_csv(OUT / "rain_effect.csv", index=False) if OUT.exists() else None
    f["rain_effect"] = eff.to_dict("records")

    # same estimator on occupancy (how full the road is); +0.01 keeps empty roads finite in the log
    o = ok.merge(pd.read_parquet(OCC, columns=["camera_id", "time_slot", "occupancy_seg"]), on=["camera_id", "time_slot"])
    assert len(o) == len(ok) and o["occupancy_seg"].between(0, 1).all()
    o["y"] = np.log(o["occupancy_seg"] + 0.01)
    o["resid"] = within(o, "y")
    occ_rows = []
    for name, sub in [("all hours", o), ("daytime 06:10-18:30", o[o["light_period"] == "day"])]:
        beta = ols(sub["resid"], sub[LEVELS])
        boots = cluster_bootstrap(sub, LEVELS)
        for i, lv in enumerate(LEVELS):
            lo, hi = np.percentile(boots[:, i], [2.5, 97.5])
            occ_rows.append({"sample": name, "rain_level": lv, "n_slots": int(sub[lv].sum()),
                             "effect_pct": round(pct(beta[i]), 1), "ci_lo": round(pct(lo), 1), "ci_hi": round(pct(hi), 1)})
    eff_occ = pd.DataFrame(occ_rows)
    eff_occ.to_csv(OUT / "rain_effect_occupancy.csv", index=False)
    f["rain_effect_occupancy"] = occ_rows
    f["occupancy_dry_mean"] = round(float(o.loc[o["rain_level"] == "none", "occupancy_seg"].mean()), 4)
    lodo_o = {}
    for d in sorted(o["date"].unique()):
        sub = o[o["date"] != d]
        sub = sub.assign(resid=within(sub, "y"))
        b = ols(sub["resid"], sub[LEVELS])
        lodo_o[str(d)] = {lv: round(pct(b[i]), 1) for i, lv in enumerate(LEVELS)}
    f["leave_one_day_out_occupancy"] = lodo_o
    print("occupancy", eff_occ.to_string(), lodo_o)

    # wet road seen in the image (vc_e11), same within estimator on the hourly frames
    if WET.exists():
        w = pd.read_parquet(WET, columns=["camera_id", "time_slot", "wet"])
        sub = ok.merge(w, on=["camera_id", "time_slot"])
        sub["wet"] = sub["wet"].astype(float)
        wet_rows = []
        for name, d in [("all hours", sub), ("daytime 06:10-18:30", sub[sub["light_period"] == "day"])]:
            d = d.assign(resid=within(d, "y"))  # re-centred on the hourly frames only
            b = ols(d["resid"], d[["wet"]])[0]
            lo, hi = np.percentile(cluster_bootstrap(d, ["wet"])[:, 0], [2.5, 97.5])
            wet_rows.append({"sample": name, "frames": len(d), "wet_frames": int(d["wet"].sum()),
                             "effect_pct": round(pct(b), 1), "ci_lo": round(pct(lo), 1), "ci_hi": round(pct(hi), 1)})
        f["wet_road_effect"] = wet_rows
        f["wet_share_by_rain_level"] = sub.groupby("rain_level")["wet"].mean().round(3).to_dict()
        lodo_w = {}
        for d_ in sorted(sub["date"].unique()):
            d = sub[sub["date"] != d_]
            d = d.assign(resid=within(d, "y"))
            lodo_w[str(d_)] = round(pct(ols(d["resid"], d[["wet"]])[0]), 1)
        f["wet_road_leave_one_day_out"] = lodo_w
        m = sub[sub["total_vehicles"] >= 5].copy()
        m["moto"] = m["motorcycle"] / m["total_vehicles"]
        r = within(m, "moto")
        f["wet_road_motorcycle_share_change_pct_points"] = round(100 * float(r[m["wet"] == 1].mean() - r[m["wet"] == 0].mean()), 2)
        print("wet road", wet_rows, lodo_w, f["wet_road_motorcycle_share_change_pct_points"])

    # leave-one-day-out (all hours)
    lodo = {}
    for d in sorted(ok["date"].unique()):
        sub = ok[ok["date"] != d]
        sub = sub.assign(resid=within(sub, "y"))
        b = ols(sub["resid"], sub[LEVELS])
        lodo[str(d)] = {lv: round(pct(b[i]), 1) for i, lv in enumerate(LEVELS)}
    f["leave_one_day_out"] = lodo

    # dose-response: rain in the slot's hour + 2 previous hours
    bins = [-0.01, 0.0999, 1, 3, 6, 100]
    labels = ["0", "0.1-1", "1-3", "3-6", ">6"]
    ok["rain3h_bin"] = pd.cut(ok["precip_3h_mm"], bins, labels=labels)
    dose = ok.groupby("rain3h_bin", observed=True).agg(n=("resid", "size"), resid=("resid", "mean"))
    dose["effect_pct"] = pct(dose["resid"] - dose.loc["0", "resid"]).round(1)
    f["dose_response_3h"] = dose[["n", "effect_pct"]].to_dict("index")

    # vehicle mix in rain: motorcycle share (frames with >= 5 vehicles), within camera-hour
    mix = ok[ok["total_vehicles"] >= 5].copy()
    for c in CLASSES:
        mix[f"{c}_share"] = mix[c] / mix["total_vehicles"]
    mix_rows = {}
    for c in CLASSES:
        r = within(mix, f"{c}_share")
        mix_rows[c] = {lv: round(100 * float(r[mix["rain_level"] == lv].mean() - r[mix["rain_level"] == "none"].mean()), 2)
                       for lv in LEVELS}
    f["share_change_pct_points_vs_dry"] = mix_rows

    # Traffy flooding reports within 1 km and the previous 2 hours of a slot
    t = pd.read_parquet(EXTERNAL / "traffy_reports.parquet")
    flood = t[t["category"] == "flooding"]
    cams = ok.groupby("camera_id")[["latitude", "longitude"]].first()
    lat1, lon1 = np.radians(cams["latitude"].values)[:, None], np.radians(cams["longitude"].values)[:, None]
    lat2, lon2 = np.radians(flood["lat"].values), np.radians(flood["lon"].values)
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    near = 6_371_000 * 2 * np.arcsin(np.sqrt(a)) <= 1000
    ok["flood_report"] = False
    for ci, cam in enumerate(cams.index):
        times = flood["timestamp"].values[near[ci]]
        if len(times):
            m = ok["camera_id"] == cam
            ts = ok.loc[m, "time_slot"].values
            hit = ((ts[:, None] - times[None, :]) >= np.timedelta64(0, "m")) & \
                  ((ts[:, None] - times[None, :]) <= np.timedelta64(120, "m"))
            ok.loc[m, "flood_report"] = hit.any(axis=1)
    fr = ok.groupby("flood_report")["resid"].agg(["size", "mean"])
    f["flood_reports"] = {"reports": int(len(flood)), "cameras_with_report_within_1km": int(near.any(axis=1).sum()),
                          "slots_flagged": int(ok["flood_report"].sum()),
                          "effect_pct_vs_unflagged": round(pct(fr.loc[True, "mean"] - fr.loc[False, "mean"]), 1)
                          if True in fr.index else None}

    # weekend 15:00 dip: was it raining?
    we = ok[(ok["day_type"] == "weekend") & ok["hhmm"].between("13:00", "17:00")]
    dip = we.groupby(["date", "hour"]).agg(rel=("rel", "mean"), precip=("precip_mm", "mean"),
                                           heavy_or_moderate=("rain_level", lambda s: s.isin(["moderate", "heavy"]).mean()))
    f["weekend_afternoon_by_hour"] = {f"{d} {h}h": {k: round(float(v), 2) for k, v in r.items()} for (d, h), r in dip.iterrows()}

    # charts
    fig, ax = plt.subplots(figsize=(7, 3.4))
    e = eff[eff["sample"] == "all hours"]
    x = np.arange(len(e))
    ax.bar(x, e["effect_pct"], color=SERIES[0], width=0.55)
    ax.errorbar(x, e["effect_pct"], yerr=[e["effect_pct"] - e["ci_lo"], e["ci_hi"] - e["effect_pct"]],
                fmt="none", ecolor=TEXT2, capsize=4, lw=1.2)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(x, [f"{lv}\n({n:,} slots)" for lv, n in zip(e["rain_level"], e["n_slots"])])
    ax.set_ylabel("% change in vehicles vs dry\n(same camera, hour, day type)")
    ax.set_title("Traffic during rain (95% CI, cluster bootstrap)")
    save(fig, OUT, "D1_rain_effect")

    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(dose.index.astype(str), dose["effect_pct"], color=SERIES[0], marker="o")
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xlabel("rain in the last 3 hours (mm)"); ax.set_ylabel("% change vs dry")
    ax.set_title("More rain, less or more traffic?")
    save(fig, OUT, "D2_dose_response")

    eff.to_csv(OUT / "rain_effect.csv", index=False)
    write_findings(OUT, f)
    print(eff.to_string()); print("LODO", lodo); print("dose", f["dose_response_3h"])
    print("mix", mix_rows); print("flood", f["flood_reports"])
    print(dip.round(2).to_string())


if __name__ == "__main__":
    main()
