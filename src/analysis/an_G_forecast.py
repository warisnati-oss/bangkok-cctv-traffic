"""Analysis G: short-term traffic forecasting per camera (10 min, 1 h, 3 h ahead).

Target: total vehicles in the frame at slot t + h, for horizons h = 1, 6, 18 slots (10 min, 1 h, 3 h).
Features, all known at time t (the moment the forecast is made):
    - recent counts at the camera: count at t, t-1, t-2 slots, mean of the last hour
    - the camera's usual level for the target slot: mean count of that camera at the same time of day
      and day type, computed from TRAINING days only (no leakage)
    - same slot yesterday (target time minus 1 day)
    - target time: minute of day, day of week, weekend flag
    - weather at the target hour (precipitation, temperature): assumes a weather forecast is available;
      with only 7 days this mainly tests whether weather adds anything
Model: sklearn HistGradientBoostingRegressor (missing values handled natively), fixed seed.

Two versions (both reported):
  v1  predicts the count directly from all features above, incl. day of week and temperature.
      Worse than the baselines: day of week of each test day never occurs in its training days
      (Sunday / Monday), and temperature effectively identifies the day, so the model memorises days.
  v2  (fixes, chosen by reasoning, not by test score) drops day of week and temperature and predicts
      the DEVIATION from the camera's usual level: target - usual_level, from the current deviation
      (count now - usual level now), the deviation over the last hour, yesterday's deviation at the
      target slot, time of day, weekend flag and rain at the target hour. Also no better: features
      that describe day-specific deviations get negative permutation importance (they help on the
      training days but hurt on the new day).
  v3  linear blend of the two best baselines: usual_level + alpha * (count now - usual level now),
      one alpha per horizon fitted by least squares on the training days. Final design; no further
      iterations, to avoid tuning to the two test days.

Baselines: persistence (count at t), same slot yesterday, camera's usual level for the slot.

Evaluation on UNSEEN later days (time-ordered folds):
    fold 1: train Tue 25 - Sat 29, test Sun 30
    fold 2: train Tue 25 - Sun 30, test Mon 31
Metric: mean absolute error (vehicles per frame) on test slots where the target has a count.
Per-frame counts themselves differ from the teacher by ~1.9 vehicles, so errors near that level are
close to the measurement noise.

Output: data/analysis/an_G_forecast/
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from common import ANALYSIS, PROCESSED, SERIES, TEXT2, save, style, write_findings

OUT = ANALYSIS / "an_G_forecast"
HORIZONS = {"10 min": 1, "1 hour": 6, "3 hours": 18}
FOLDS = [("2026-08-30", ["2026-08-25", "2026-08-26", "2026-08-27", "2026-08-28", "2026-08-29"]),
         ("2026-08-31", ["2026-08-25", "2026-08-26", "2026-08-27", "2026-08-28", "2026-08-29", "2026-08-30"])]
FEATURES = ["count_t", "count_t1", "count_t2", "mean_last_hour", "usual_level", "same_slot_yesterday",
            "minute_of_day", "day_of_week", "is_weekend", "precip_mm", "temperature_c"]
FEATURES_V2 = ["dev_t", "dev_t1", "dev_last_hour", "dev_yesterday", "usual_level", "minute_of_day", "is_weekend", "precip_mm"]
SEED = 531


def build(grid: pd.DataFrame, h: int, train_days: list) -> pd.DataFrame:
    """One row per (camera, origin slot t); target = count at t + h slots within the same day."""
    g = grid.sort_values(["camera_id", "time_slot"]).copy()
    g["date"] = g["time_slot"].dt.strftime("%Y-%m-%d")
    by = g.groupby(["camera_id", "date"])["total_vehicles"]
    g["count_t"] = g["total_vehicles"]
    g["count_t1"] = by.shift(1); g["count_t2"] = by.shift(2)
    g["mean_last_hour"] = by.transform(lambda s: s.rolling(6, min_periods=1).mean())
    g["target"] = by.shift(-h)
    g["target_slot"] = g.groupby(["camera_id", "date"])["time_slot"].shift(-h)
    tgt = g[["camera_id", "time_slot", "precip_mm", "temperature_c", "total_vehicles"]].rename(
        columns={"time_slot": "target_slot", "total_vehicles": "_t"})
    g = g.drop(columns=["precip_mm", "temperature_c"]).merge(tgt.drop(columns="_t"), on=["camera_id", "target_slot"], how="left")
    g = g.dropna(subset=["target", "target_slot"])
    ts = g["target_slot"]
    g["minute_of_day"] = ts.dt.hour * 60 + ts.dt.minute
    g["day_of_week"] = ts.dt.dayofweek
    g["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    # usual level of the camera at the target time-of-day and day type, from training days only
    tr = grid[grid["time_slot"].dt.strftime("%Y-%m-%d").isin(train_days)].copy()
    tr["mod"] = tr["time_slot"].dt.hour * 60 + tr["time_slot"].dt.minute
    tr["we"] = (tr["time_slot"].dt.dayofweek >= 5).astype(int)
    usual = tr.groupby(["camera_id", "mod", "we"])["total_vehicles"].mean().rename("usual_level")
    usual_any = tr.groupby(["camera_id", "mod"])["total_vehicles"].mean().rename("usual_any")
    g = g.join(usual, on=["camera_id", "minute_of_day", "is_weekend"]).join(usual_any, on=["camera_id", "minute_of_day"])
    g["usual_level"] = g["usual_level"].fillna(g["usual_any"])
    # usual level at the ORIGIN slot t (for the current deviation)
    g["mod_t"] = g["time_slot"].dt.hour * 60 + g["time_slot"].dt.minute
    g["we_t"] = (g["time_slot"].dt.dayofweek >= 5).astype(int)
    g = g.join(usual.rename("usual_now"), on=["camera_id", "mod_t", "we_t"]).join(usual_any.rename("usual_now_any"), on=["camera_id", "mod_t"])
    g["usual_now"] = g["usual_now"].fillna(g["usual_now_any"])
    g["dev_t"] = g["count_t"] - g["usual_now"]
    g["dev_t1"] = g["count_t1"] - g["usual_now"]
    g["dev_last_hour"] = g["mean_last_hour"] - g["usual_now"]
    # same slot yesterday
    y = grid[["camera_id", "time_slot", "total_vehicles"]].copy()
    y["target_slot"] = y["time_slot"] + pd.Timedelta(days=1)
    g = g.merge(y[["camera_id", "target_slot", "total_vehicles"]].rename(columns={"total_vehicles": "same_slot_yesterday"}),
                on=["camera_id", "target_slot"], how="left")
    g["dev_yesterday"] = g["same_slot_yesterday"] - g["usual_level"]
    g["target_date"] = g["target_slot"].dt.strftime("%Y-%m-%d")
    return g


def main():
    style()
    grid = pd.read_parquet(PROCESSED / "slot_analysis.parquet",
                           columns=["camera_id", "time_slot", "status", "total_vehicles", "precip_mm", "temperature_c"])
    f, rows, imp_rows = {}, [], []
    example = None
    for hname, h in HORIZONS.items():
        for test_day, train_days in FOLDS:
            d = build(grid, h, train_days)
            train = d[d["target_date"].isin(train_days)]
            test = d[d["target_date"] == test_day]
            model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=SEED)
            model.fit(train[FEATURES], train["target"])
            pred_v1 = model.predict(test[FEATURES])
            model2 = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=SEED)
            model2.fit(train[FEATURES_V2], train["target"] - train["usual_level"])
            pred = test["usual_level"].values + model2.predict(test[FEATURES_V2])
            trb = train.dropna(subset=["dev_t"])
            alpha = float(np.dot(trb["dev_t"], trb["target"] - trb["usual_level"]) / np.dot(trb["dev_t"], trb["dev_t"]))
            pred_v3 = test["usual_level"] + alpha * test["dev_t"].fillna(0)
            res = {"horizon": hname, "test_day": test_day, "n_test": len(test), "alpha_v3": round(alpha, 3),
                   "blend_v3": np.mean(np.abs(pred_v3 - test["target"])),
                   "gradient_boosting_v1": np.mean(np.abs(pred_v1 - test["target"])),
                   "gradient_boosting": np.mean(np.abs(pred - test["target"])),
                   "persistence (last count)": np.mean(np.abs(test["count_t"].fillna(test["usual_level"]) - test["target"])),
                   "same slot yesterday": np.mean(np.abs(test["same_slot_yesterday"].fillna(test["usual_level"]) - test["target"])),
                   "camera's usual level": np.mean(np.abs(test["usual_level"] - test["target"]))}
            rows.append(res)
            if hname == "1 hour" and test_day == "2026-08-31":
                pi = permutation_importance(model2, test[FEATURES_V2], test["target"] - test["usual_level"], n_repeats=5,
                                            random_state=SEED, scoring="neg_mean_absolute_error")
                imp_rows = sorted(zip(FEATURES_V2, pi.importances_mean), key=lambda x: -x[1])
                example = test.assign(pred=pred)
    res = pd.DataFrame(rows).round(3)
    res.to_csv(OUT / "mae_by_model.csv", index=False) if OUT.exists() else None
    avg = res.groupby("horizon", sort=False)[["blend_v3", "gradient_boosting", "gradient_boosting_v1", "persistence (last count)",
                                              "same slot yesterday", "camera's usual level", "alpha_v3"]].mean()
    avg["best_baseline"] = avg[["persistence (last count)", "same slot yesterday", "camera's usual level"]].min(axis=1)
    avg["gb_v2_vs_best_baseline_pct"] = (100 * (1 - avg["gradient_boosting"] / avg["best_baseline"])).round(1)
    avg["blend_v3_vs_best_baseline_pct"] = (100 * (1 - avg["blend_v3"] / avg["best_baseline"])).round(1)
    f["mae_by_fold"] = res.to_dict("records")
    f["mae_mean_over_folds"] = avg.round(3).to_dict("index")
    f["permutation_importance_1h_mon31"] = {k: round(float(v), 3) for k, v in imp_rows}

    # hourly-mean error (smoother quantity used in the dashboard), 1 hour horizon, Mon 31
    ex = example.copy()
    ex["hour"] = ex["target_slot"].dt.hour
    hourly = ex.groupby(["camera_id", "hour"]).agg(actual=("target", "mean"), pred=("pred", "mean"), usual=("usual_level", "mean"))
    f["hourly_mean_mae_1h_mon31"] = {"gradient_boosting": round(float((hourly["pred"] - hourly["actual"]).abs().mean()), 3),
                                     "camera's usual level": round(float((hourly["usual"] - hourly["actual"]).abs().mean()), 3),
                                     "mean_hourly_count": round(float(hourly["actual"].mean()), 2)}

    # charts
    fig, ax = plt.subplots(figsize=(9, 3.8))
    models = ["blend_v3", "gradient_boosting", "persistence (last count)", "same slot yesterday", "camera's usual level"]
    labels = {"blend_v3": "blend: usual + α·current deviation", "gradient_boosting": "gradient boosting (v2)"}
    x = np.arange(len(avg)); w = 0.16
    for i, m in enumerate(models):
        ax.bar(x + (i - 2) * w, avg[m], width=w * 0.9, color=SERIES[i], label=labels.get(m, m))
    ax.set_xticks(x, avg.index); ax.set_ylabel("mean absolute error (vehicles per frame)")
    ax.set_title("Forecast error on unseen days (mean of 2 folds)"); ax.legend(fontsize=8, ncol=2, loc="upper left")
    ax.set_ylim(0, avg[models].values.max() * 1.3)
    save(fig, OUT, "G1_mae_by_horizon")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    names, vals = zip(*imp_rows[:8])
    ax.barh(range(len(names))[::-1], vals, color=SERIES[0])
    ax.set_yticks(range(len(names))[::-1], names); ax.set_xlabel("increase in MAE when the feature is shuffled")
    ax.set_title("What the 1-hour forecast relies on")
    save(fig, OUT, "G2_feature_importance")

    cam = ex.groupby("camera_id")["target"].mean().sort_values().index[len(ex["camera_id"].unique()) // 2]
    e = ex[ex["camera_id"] == cam].sort_values("target_slot")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(e["target_slot"], e["target"], color=TEXT2, lw=1.2, label="actual count")
    ax.plot(e["target_slot"], e["pred"], color=SERIES[0], label="gradient boosting (v2), forecast made 1 hour earlier")
    ax.plot(e["target_slot"], e["usual_level"], color=SERIES[1], lw=1.4, ls="--", label="camera's usual level")
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
    ax.set_ylabel("vehicles in frame"); ax.set_title(f"Camera {cam}, Mon 31 Aug: 1-hour-ahead forecast")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, OUT, "G3_example_camera")

    res.to_csv(OUT / "mae_by_model.csv", index=False)
    write_findings(OUT, f)
    pd.set_option("display.width", 220)
    print(res.to_string()); print(avg.round(3).to_string())
    print(f["permutation_importance_1h_mon31"]); print(f["hourly_mean_mae_1h_mon31"])


if __name__ == "__main__":
    main()
