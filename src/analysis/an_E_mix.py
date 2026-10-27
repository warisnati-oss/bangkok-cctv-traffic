"""Analysis E: what is the vehicle mix, and how does it change by hour and place?

Shares are computed from summed counts (sum of class / sum of all vehicles), so busy frames
weigh more, which is what "share of traffic" means. Per-camera shares use cameras with
>= 1,000 vehicles counted in total.

1. City-wide share of each class by hour, weekday vs weekend.
2. Motorcycle and truck share per camera: highest and lowest cameras, by camera type and cluster.
3. Day vs night shares (trucks are often restricted in daytime in Bangkok's inner area).

Note: bus and truck are the least reliable classes (AP50 ~0.69-0.71 vs teacher; some vans are
labelled bus), so small differences in those shares should not be over-read.

Output: data/analysis/an_E_mix/
"""
import pandas as pd
import matplotlib.pyplot as plt

from common import ANALYSIS, CLASS_COLORS, CLASSES, load_cameras, load_ok, save, style, write_findings

OUT = ANALYSIS / "an_E_mix"


def shares(df: pd.DataFrame, by) -> pd.DataFrame:
    s = df.groupby(by)[CLASSES + ["total_vehicles"]].sum()
    return s[CLASSES].div(s["total_vehicles"], axis=0)


def main():
    style()
    ok = load_ok()
    ok["hour"] = ok["time_slot"].dt.hour
    cams = load_cameras().set_index("camera_id")
    clusters = pd.read_csv(ANALYSIS / "an_C_clusters" / "members.csv", index_col=0)["cluster"]
    f = {"overall_share": shares(ok.assign(all=1), "all").iloc[0].round(4).to_dict()}

    # 1. by hour
    by_hour = shares(ok, ["day_type", "hour"])
    by_hour.round(4).to_csv(OUT / "share_by_hour.csv") if OUT.exists() else None
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, dt in zip(axes, ["weekday", "weekend"]):
        s = by_hour.loc[dt]
        for c in CLASSES:
            ax.plot(s.index, 100 * s[c], color=CLASS_COLORS[c], marker="o", ms=3, label=c)
        ax.set_title(f"Vehicle mix by hour, {dt}"); ax.set_xticks(range(6, 22, 2)); ax.set_xlabel("hour")
    axes[0].set_ylabel("% of vehicles counted"); axes[0].legend(loc="center left", fontsize=9)
    save(fig, OUT, "E1_mix_by_hour")
    wd = by_hour.loc["weekday"]
    f["weekday_motorcycle_share_by_hour"] = (100 * wd["motorcycle"]).round(1).to_dict()
    f["weekday_truck_share_by_hour"] = (100 * wd["truck"]).round(1).to_dict()

    # 3. day vs night
    dn = shares(ok, "light_period")
    f["share_by_light_period"] = (100 * dn).round(2).to_dict("index")

    # 2. per camera
    totals = ok.groupby("camera_id")["total_vehicles"].sum()
    cam = shares(ok[ok["camera_id"].isin(totals[totals >= 1000].index)], "camera_id")
    cam = cam.join(cams[["location_en", "camera_type", "district_en"]]).join(clusters)
    cam.round(4).to_csv(OUT / "share_per_camera.csv")
    f["highest_motorcycle_share"] = (cam.nlargest(5, "motorcycle")[["location_en", "motorcycle"]]
                                     .assign(motorcycle=lambda d: (100 * d["motorcycle"]).round(1)).to_dict("index"))
    f["lowest_motorcycle_share"] = (cam.nsmallest(5, "motorcycle")[["location_en", "motorcycle"]]
                                    .assign(motorcycle=lambda d: (100 * d["motorcycle"]).round(1)).to_dict("index"))
    f["highest_truck_share"] = (cam.nlargest(5, "truck")[["location_en", "truck"]]
                                .assign(truck=lambda d: (100 * d["truck"]).round(1)).to_dict("index"))
    f["motorcycle_share_by_camera_type"] = (100 * cam.groupby("camera_type")["motorcycle"].median()).round(1).to_dict()
    f["motorcycle_share_by_cluster"] = (100 * cam.groupby("cluster")["motorcycle"].median()).round(1).to_dict()
    f["motorcycle_share_range"] = [round(100 * cam["motorcycle"].min(), 1), round(100 * cam["motorcycle"].max(), 1)]

    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(100 * cam["motorcycle"], bins=20, color=CLASS_COLORS["motorcycle"], edgecolor="#fcfcfb")
    ax.set_xlabel("motorcycle share of a camera's vehicles (%)"); ax.set_ylabel("cameras")
    ax.set_title("Motorcycle share varies a lot between locations")
    save(fig, OUT, "E2_motorcycle_share_cameras")

    by_hour.round(4).to_csv(OUT / "share_by_hour.csv")
    write_findings(OUT, f)
    print({k: f[k] for k in ["overall_share", "share_by_light_period", "motorcycle_share_by_camera_type",
                             "motorcycle_share_by_cluster", "motorcycle_share_range"]})
    print("moto by hour", f["weekday_motorcycle_share_by_hour"]); print("truck by hour", f["weekday_truck_share_by_hour"])
    print(f["highest_motorcycle_share"]); print(f["lowest_motorcycle_share"]); print(f["highest_truck_share"])


if __name__ == "__main__":
    main()
