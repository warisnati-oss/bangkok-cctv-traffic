"""Analysis C: which kinds of locations exist? Cluster cameras by the SHAPE of their daily traffic curve.

Feature vector per camera: weekday mean relative traffic for each hour 06-21 (16 values) and
the weekend/weekday ratio for 06-11h and 12-21h (2 values), so clusters reflect when a place is
busy, not how many vehicles its camera happens to see. Features standardised; k-means with
k = 2..6 compared by silhouette score; among k whose smallest cluster has >= 5 cameras, the
LARGEST k within 0.005 of the best silhouette is used (k = 2 and 3 tied at 0.190 / 0.189; k = 3
separates an extra, clearly interpretable group). Fixed seed, 50 restarts.
Silhouette scores are low (~0.19): daily patterns form a continuum rather than sharply separated
types, so clusters summarise typical shapes; they are not natural categories.

Each cluster is then described by its curve, members, districts, camera types and surroundings
(nearest rail station, schools, malls, markets within 500 m).

Output: data/analysis/an_C_clusters/
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from common import ANALYSIS, SERIES, TEXT2, draw_districts, load_cameras, load_ok, save, style, write_findings

OUT = ANALYSIS / "an_C_clusters"
SEED = 531


def main():
    style()
    ok = load_ok()
    ok["hour"] = ok["time_slot"].dt.hour
    cams = load_cameras().set_index("camera_id")
    f = {}

    wd = ok[ok["day_type"] == "weekday"].groupby(["camera_id", "hour"])["rel"].mean().unstack()
    we = ok[ok["day_type"] == "weekend"].groupby(["camera_id", "hour"])["rel"].mean().unstack()
    feats = wd.copy()
    feats["we_wd_morning"] = we.loc[:, 6:11].mean(axis=1) / wd.loc[:, 6:11].mean(axis=1)
    feats["we_wd_afternoon"] = we.loc[:, 12:21].mean(axis=1) / wd.loc[:, 12:21].mean(axis=1)
    feats = feats.dropna()
    X = StandardScaler().fit_transform(feats.values)

    scores = {}
    for k in range(2, 7):
        km = KMeans(k, n_init=50, random_state=SEED).fit(X)
        sizes = np.bincount(km.labels_)
        scores[k] = {"silhouette": round(float(silhouette_score(X, km.labels_)), 3), "smallest_cluster": int(sizes.min())}
    f["k_selection"] = scores
    valid = [k for k in scores if scores[k]["smallest_cluster"] >= 5]
    best = max(scores[k]["silhouette"] for k in valid)
    k_best = max(k for k in valid if scores[k]["silhouette"] >= best - 0.005)
    km = KMeans(k_best, n_init=50, random_state=SEED).fit(X)
    feats["cluster"] = km.labels_

    # name clusters by curve shape (computed, then mapped to a readable label)
    prof = wd.loc[feats.index].groupby(feats["cluster"]).mean()
    desc = pd.DataFrame({
        "cameras": feats.groupby("cluster").size(),
        "am_peak_7_9": prof.loc[:, 7:9].mean(axis=1), "midday_11_14": prof.loc[:, 11:14].mean(axis=1),
        "pm_peak_16_18": prof.loc[:, 16:18].mean(axis=1), "night_19_21": prof.loc[:, 19:21].mean(axis=1),
        "weekend_vs_weekday_morning": feats.groupby("cluster")["we_wd_morning"].mean(),
        "weekend_vs_weekday_afternoon": feats.groupby("cluster")["we_wd_afternoon"].mean(),
    })
    ctx_cols = ["nearest_rail_m", "n_school_500m", "n_mall_500m", "n_market_500m", "n_hospital_500m", "n_rail_500m"]
    ctx = cams.loc[feats.index, ctx_cols].groupby(feats["cluster"]).agg(
        {"nearest_rail_m": "median", **{c: "mean" for c in ctx_cols[1:]}})
    desc = desc.join(ctx)
    desc["mean_count"] = ok.groupby("camera_id")["total_vehicles"].mean().loc[feats.index].groupby(feats["cluster"]).mean()
    types = cams.loc[feats.index, "camera_type"].groupby(feats["cluster"]).value_counts().unstack(fill_value=0)
    desc = desc.join(types)
    top_d = cams.loc[feats.index, "district_en"].groupby(feats["cluster"]).agg(lambda s: ", ".join(s.value_counts().head(3).index))
    desc["top_districts"] = top_d
    # order clusters by evening peak strength for stable presentation
    order = desc.sort_values("pm_peak_16_18", ascending=False).index.tolist()
    rename = {old: new for new, old in enumerate(order)}
    feats["cluster"] = feats["cluster"].map(rename)
    desc = desc.rename(index=rename).sort_index()
    prof = prof.rename(index=rename).sort_index()
    desc.round(3).to_csv(OUT / "cluster_summary.csv") if OUT.exists() else None

    members = feats[["cluster"]].join(cams[["location_en", "district_en", "camera_type", "latitude", "longitude"]])
    f["k"] = k_best
    f["clusters"] = desc.round(3).to_dict("index")
    f["members"] = {int(c): g.index.tolist() for c, g in members.groupby("cluster")}

    # curves
    fig, ax = plt.subplots(figsize=(9, 4))
    for c in prof.index:
        ax.plot(prof.columns, prof.loc[c], color=SERIES[c], marker="o", ms=4,
                label=f"cluster {c} ({int(desc.loc[c, 'cameras'])} cameras)")
    ax.axhline(1, color=TEXT2, lw=0.8, ls=":")
    ax.set_xticks(range(6, 22)); ax.set_xlabel("hour (weekday)"); ax.set_ylabel("relative traffic (1.0 = camera's average)")
    ax.set_title("Camera clusters: typical weekday traffic curve"); ax.legend(loc="upper left", fontsize=9)
    save(fig, OUT, "C1_cluster_curves")

    # map
    fig, ax = plt.subplots(figsize=(9, 5.4))
    draw_districts(ax)
    for c in sorted(members["cluster"].unique()):
        m = members[members["cluster"] == c]
        ax.scatter(m["longitude"], m["latitude"], color=SERIES[c], s=46, edgecolor="#fcfcfb", linewidth=1.2,
                   zorder=3, label=f"cluster {c}")
    ax.legend(loc="lower left"); ax.set_title("Where each cluster is")
    save(fig, OUT, "C2_cluster_map")

    # k selection
    fig, ax = plt.subplots(figsize=(5, 3))
    ks = list(scores); ax.plot(ks, [scores[k]["silhouette"] for k in ks], color=SERIES[0], marker="o")
    ax.set_xticks(ks); ax.set_xlabel("k"); ax.set_ylabel("silhouette"); ax.set_title(f"Choosing k (chosen: {k_best})")
    save(fig, OUT, "C3_k_selection")

    desc.round(3).to_csv(OUT / "cluster_summary.csv")
    members.to_csv(OUT / "members.csv")
    write_findings(OUT, f)
    pd.set_option("display.width", 250)
    print(scores); print(desc.round(2).to_string())


if __name__ == "__main__":
    main()
