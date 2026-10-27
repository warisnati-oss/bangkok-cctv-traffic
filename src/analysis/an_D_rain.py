"""Analysis D: does rain change traffic?

Rain falls mostly in the afternoon, so comparing rainy and dry frames directly would mostly
compare afternoon with other hours. We compare the SAME camera at the SAME hour and day type:
    y = log(1 + vehicles)
    residual = y - mean(y over the camera's frames at that hour and day type)   ("within" estimator)
    residual ~ rain_level dummies (light / moderate / heavy vs none)
exp(coefficient) - 1 = % change in vehicles in that rain level vs a dry slot, holding camera,
hour and weekday/weekend fixed.

Uncertainty: rain is shared by nearby cameras at the same time, so frames are not independent.
95% CIs come from a cluster bootstrap that resamples whole camera-days (700 clusters), and a
leave-one-day-out check shows whether one day drives the result. With 7 days the number of
independent rain events is small: the CIs are optimistic and the result is indicative.

Also: dose-response by rain in the last 3 hours; vehicle mix in rain (motorcycle share);
citizen flooding reports (Traffy) within 1 km and 2 h of a slot; and the weekend 15:00 dip.

Output: data/analysis/an_D_rain/
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import ANALYSIS, CLASSES, EXTERNAL, SERIES, TEXT2, load_ok, save, style, write_findings

OUT = ANALYSIS / "an_D_rain"
LEVELS = ["light", "moderate", "heavy"]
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
