"""Analysis B: where is traffic heaviest, and does it flow in opposite directions morning vs evening?

1. Maps (one measure each):
   - mean vehicles per frame per camera (raw count: depends on how much road the camera sees)
   - weekday evening rush intensity: mean relative traffic 16:30-18:30 (camera vs its own average)
2. Roads with >= 3 cameras and districts with >= 3 cameras: mean count, morning and evening intensity.
3. Commute direction: at sites where two cameras face opposite directions, compare each camera's
   morning (07:00-09:00) and evening (16:30-18:30) weekday intensity. If commuting drives traffic,
   one direction should be morning-heavy and the other evening-heavy.

Output: data/analysis/an_B_spatial/
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import ANALYSIS, DIV_CMAP, SEQ_CMAP, SERIES, TEXT2, draw_districts, load_cameras, load_ok, save, style, write_findings

OUT = ANALYSIS / "an_B_spatial"
AM, PM = ("07:00", "09:00"), ("16:30", "18:30")


def window_rel(ok: pd.DataFrame, lo: str, hi: str) -> pd.Series:
    w = ok[(ok["day_type"] == "weekday") & (ok["hhmm"] >= lo) & (ok["hhmm"] <= hi)]
    return w.groupby("camera_id")["rel"].mean()


def main():
    style()
    ok = load_ok()
    cams = load_cameras().set_index("camera_id")
    f = {}

    cam = pd.DataFrame({
        "mean_count": ok.groupby("camera_id")["total_vehicles"].mean(),
        "am_rel": window_rel(ok, *AM), "pm_rel": window_rel(ok, *PM),
    }).join(cams[["location_en", "location_detail_en", "road", "district_en", "camera_type", "site_id",
                  "latitude", "longitude"]])
    cam["am_pm_ratio"] = cam["am_rel"] / cam["pm_rel"]
    cam.round(3).to_csv(OUT / "per_camera.csv") if OUT.exists() else None

    # 1. maps
    for col, title, cmap, label, name in [
        ("mean_count", "Mean vehicles per frame (depends on each camera's view)", SEQ_CMAP, "vehicles per frame", "B1_map_mean_count"),
        ("pm_rel", "Weekday evening rush (16:30-18:30) vs each camera's average", DIV_CMAP, "relative traffic (1.0 = normal)", "B2_map_evening_rush"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5.4))
        draw_districts(ax)
        kw = dict(vmin=0.4, vmax=1.6) if col == "pm_rel" else {}
        sc = ax.scatter(cam["longitude"], cam["latitude"], c=cam[col], cmap=cmap, s=46, edgecolor="#fcfcfb",
                        linewidth=1.2, zorder=3, **kw)
        cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.01); cb.set_label(label, color=TEXT2); cb.outline.set_visible(False)
        top = cam.nlargest(5, col)
        for cid, r in top.iterrows():
            ax.annotate(f"{cid}", (r["longitude"], r["latitude"]), xytext=(5, 4), textcoords="offset points",
                        fontsize=8, color=TEXT2)
        ax.set_title(title)
        save(fig, OUT, name)
    f["busiest_cameras_mean_count"] = cam.nlargest(5, "mean_count")[["location_en", "mean_count"]].round(1).to_dict("index")
    f["strongest_evening_rush_cameras"] = cam.nlargest(5, "pm_rel")[["location_en", "pm_rel"]].round(2).to_dict("index")
    f["weakest_evening_rush_cameras"] = cam.nsmallest(5, "pm_rel")[["location_en", "pm_rel"]].round(2).to_dict("index")

    # 2. roads and districts
    roads = (cam.dropna(subset=["road"]).groupby("road")
             .agg(cameras=("mean_count", "size"), mean_count=("mean_count", "mean"),
                  am_rel=("am_rel", "mean"), pm_rel=("pm_rel", "mean")).query("cameras >= 3")
             .sort_values("mean_count", ascending=False).round(2))
    roads.to_csv(OUT / "roads.csv")
    districts = (cam.groupby("district_en")
                 .agg(cameras=("mean_count", "size"), mean_count=("mean_count", "mean"),
                      am_rel=("am_rel", "mean"), pm_rel=("pm_rel", "mean")).query("cameras >= 3")
                 .sort_values("mean_count", ascending=False).round(2))
    districts.to_csv(OUT / "districts.csv")
    f["roads"] = roads.to_dict("index"); f["districts"] = districts.to_dict("index")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    d = districts.sort_values("pm_rel")
    y = np.arange(len(d))
    ax.scatter(d["am_rel"], y, color=SERIES[0], s=40, label="morning 07:00-09:00", zorder=3)
    ax.scatter(d["pm_rel"], y, color=SERIES[1], s=40, label="evening 16:30-18:30", zorder=3)
    ax.hlines(y, d[["am_rel", "pm_rel"]].min(axis=1), d[["am_rel", "pm_rel"]].max(axis=1), color="#d6d5d0", lw=2, zorder=2)
    ax.set_yticks(y, [f"{n} ({c})" for n, c in zip(d.index, d["cameras"])])
    ax.axvline(1, color=TEXT2, lw=0.8, ls=":")
    ax.set_xlabel("weekday traffic relative to cameras' average"); ax.legend(loc="lower right")
    ax.set_title("Morning vs evening rush by district (cameras in brackets)")
    save(fig, OUT, "B3_districts_am_pm")

    # 3. commute direction at opposite-facing pairs
    pairs = []
    for site, g in cam.groupby("site_id"):
        g = g.dropna(subset=["location_detail_en"])
        if len(g) == 2:
            a, b = g.iloc[0], g.iloc[1]
            pairs.append({"site_id": site, "location": a["location_en"],
                          "cam_a": g.index[0], "dir_a": a["location_detail_en"], "am_pm_a": round(a["am_pm_ratio"], 2),
                          "cam_b": g.index[1], "dir_b": b["location_detail_en"], "am_pm_b": round(b["am_pm_ratio"], 2)})
    pairs = pd.DataFrame(pairs)
    pairs["opposite_asymmetry"] = (pairs["am_pm_a"] - 1) * (pairs["am_pm_b"] - 1) < 0
    pairs["gap"] = (pairs["am_pm_a"] - pairs["am_pm_b"]).abs().round(2)
    pairs.sort_values("gap", ascending=False).to_csv(OUT / "direction_pairs.csv", index=False)
    f["direction_pairs"] = int(len(pairs))
    f["pairs_with_opposite_asymmetry"] = int(pairs["opposite_asymmetry"].sum())
    f["all_cameras_am_heavy_share"] = round(float((cam["am_pm_ratio"] > 1).mean()), 3)
    f["direction_pairs_table"] = pairs.sort_values("gap", ascending=False).to_dict("records")

    fig, ax = plt.subplots(figsize=(8, 0.42 * len(pairs) + 1.2))
    p = pairs.sort_values("gap")
    y = np.arange(len(p))
    ax.hlines(y, p[["am_pm_a", "am_pm_b"]].min(axis=1), p[["am_pm_a", "am_pm_b"]].max(axis=1), color="#d6d5d0", lw=2)
    ax.scatter(p["am_pm_a"], y, color=SERIES[0], s=36, zorder=3, label="camera A")
    ax.scatter(p["am_pm_b"], y, color=SERIES[2], s=36, zorder=3, label="camera B (opposite direction)")
    ax.set_yticks(y, [f"{loc[:38]}  ({a}/{b})" for loc, a, b in zip(p["location"], p["cam_a"], p["cam_b"])], fontsize=8)
    ax.axvline(1, color=TEXT2, lw=0.8, ls=":")
    ax.set_xlabel("morning ÷ evening rush intensity  (>1 = busier in the morning)")
    ax.set_title("Opposite-direction camera pairs: morning vs evening")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, OUT, "B4_direction_pairs")

    cam.round(3).to_csv(OUT / "per_camera.csv")
    write_findings(OUT, f)
    print(roads.to_string()); print(districts.to_string())
    print(pairs[["location", "cam_a", "am_pm_a", "cam_b", "am_pm_b", "opposite_asymmetry"]].to_string())
    print({k: f[k] for k in ["direction_pairs", "pairs_with_opposite_asymmetry", "all_cameras_am_heavy_share"]})


if __name__ == "__main__":
    main()
