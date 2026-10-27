"""Analysis A: when is traffic busiest? (rush hours, weekday vs weekend, day by day)

Uses the relative index (count / camera's own mean), averaged over cameras, so every camera
weighs the same regardless of how much road it sees.

1. City-wide daily curve, weekday vs weekend, per 10-minute slot (+ 95% CI over cameras).
2. Peak hours: when the city-wide weekday curve peaks in the morning / evening, and when each
   camera's own weekday curve peaks (distribution over cameras).
3. Day by day: mean relative traffic per date, 06:10-21:00 (note the 27 Aug 06-09h outage).
4. Weekend effect by hour: weekend / weekday ratio.

Output: data/analysis/an_A_temporal/
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import ANALYSIS, SERIES, TEXT2, bootstrap_ci, load_ok, save, style, write_findings

OUT = ANALYSIS / "an_A_temporal"


def main():
    style()
    ok = load_ok()
    f = {}

    # 1. city-wide curve: first average per camera per slot-of-day, then across cameras
    per_cam = ok.groupby(["day_type", "hhmm", "camera_id"])["rel"].mean().reset_index()
    curve = per_cam.groupby(["day_type", "hhmm"])["rel"].agg(["mean", "count"]).reset_index()
    ci = per_cam.groupby(["day_type", "hhmm"])["rel"].apply(lambda s: bootstrap_ci(s.values, n=500))
    curve[["lo", "hi"]] = pd.DataFrame(ci.tolist(), index=ci.index).values
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, dt in enumerate(["weekday", "weekend"]):
        c = curve[curve["day_type"] == dt]
        x = pd.to_datetime(c["hhmm"], format="%H:%M")
        ax.fill_between(x, c["lo"], c["hi"], color=SERIES[i], alpha=0.15, lw=0)
        ax.plot(x, c["mean"], color=SERIES[i], label=dt)
    ax.axhline(1, color=TEXT2, lw=0.8, ls=":")
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
    ax.set_ylabel("traffic relative to camera's average (1.0 = normal)")
    ax.set_title("City-wide traffic through the day: weekday vs weekend")
    ax.legend(loc="upper left")
    save(fig, OUT, "A1_citywide_curve")

    wd = curve[curve["day_type"] == "weekday"].set_index("hhmm")["mean"]
    we = curve[curve["day_type"] == "weekend"].set_index("hhmm")["mean"]
    am = wd[wd.index < "12:00"]; pm = wd[wd.index >= "12:00"]
    f["weekday_morning_peak"] = {"time": am.idxmax(), "rel": round(am.max(), 3)}
    f["weekday_evening_peak"] = {"time": pm.idxmax(), "rel": round(pm.max(), 3)}
    f["weekend_peak"] = {"time": we.idxmax(), "rel": round(we.max(), 3)}
    f["weekday_lowest"] = {"time": wd.idxmin(), "rel": round(wd.min(), 3)}

    # 2. each camera's own weekday peak hour
    ok["hour"] = ok["time_slot"].dt.hour
    cam_hour = ok[ok["day_type"] == "weekday"].groupby(["camera_id", "hour"])["rel"].mean().unstack()
    peak_hour = cam_hour.idxmax(axis=1)
    am_peak = cam_hour.loc[:, 6:11].idxmax(axis=1); pm_peak = cam_hour.loc[:, 12:21].idxmax(axis=1)
    dist = peak_hour.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(dist.index, dist.values, color=SERIES[0], width=0.8)
    ax.set_xticks(range(6, 22)); ax.set_xlabel("hour of the camera's busiest weekday hour")
    ax.set_ylabel("cameras"); ax.set_title("When does each camera have its busiest weekday hour?")
    save(fig, OUT, "A2_camera_peak_hour")
    f["camera_peak_hour_counts"] = dist.to_dict()
    f["camera_peak_in_evening_16_18h_share"] = round(float(peak_hour.between(16, 18).mean()), 3)
    f["camera_peak_in_morning_7_9h_share"] = round(float(peak_hour.between(7, 9).mean()), 3)
    f["median_am_peak_hour"] = float(am_peak.median()); f["median_pm_peak_hour"] = float(pm_peak.median())

    # 3. day by day (per camera mean, then across cameras); full-day mean excludes nothing,
    #    so 27 Aug (outage 06-09h) is also shown for 09:00-21:00 only, comparable across days
    per_day = ok.groupby(["date", "camera_id"])["rel"].mean().groupby("date").mean()
    per_day_09 = (ok[ok["hhmm"] >= "09:00"].groupby(["date", "camera_id"])["rel"].mean().groupby("date").mean())
    days = pd.DataFrame({"all_day": per_day, "from_09h": per_day_09}).round(3)
    days.index = pd.to_datetime(days.index)
    days["weekday"] = days.index.day_name()
    days.to_csv(OUT / "per_day.csv")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = [SERIES[1] if d in ("Saturday", "Sunday") else SERIES[0] for d in days["weekday"]]
    ax.bar(days.index.strftime("%a %d"), days["from_09h"], color=colors, width=0.7)
    for x, v in zip(days.index.strftime("%a %d"), days["from_09h"]):
        ax.annotate(f"{v:.2f}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center", color=TEXT2, fontsize=9)
    ax.set_ylim(0, days["from_09h"].max() * 1.15)
    ax.set_ylabel("mean relative traffic, 09:00-21:00"); ax.set_title("Traffic by day (weekend in orange)")
    save(fig, OUT, "A3_per_day")
    f["per_day_from_09h"] = {f"{d:%a %d}": v for d, v in days["from_09h"].items()}

    # 4. weekend / weekday ratio by hour
    ratio = (we / wd)
    by_hour = ratio.groupby(ratio.index.str[:2]).mean().round(3)
    f["weekend_to_weekday_ratio_by_hour"] = by_hour.to_dict()
    f["weekend_to_weekday_ratio_06_09h"] = round(float(ratio[(ratio.index >= "06:10") & (ratio.index < "09:00")].mean()), 3)
    f["weekend_to_weekday_ratio_11_14h"] = round(float(ratio[(ratio.index >= "11:00") & (ratio.index < "14:00")].mean()), 3)
    f["weekend_to_weekday_ratio_whole_day"] = round(float(ratio.mean()), 3)

    curve.to_csv(OUT / "citywide_curve.csv", index=False)
    write_findings(OUT, f)
    print(pd.Series(f).to_string())


if __name__ == "__main__":
    main()
