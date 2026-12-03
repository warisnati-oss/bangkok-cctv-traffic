"""Analysis K: how full is the road? Occupancy next to the count-based results (B, H, J).

The other analyses compare each camera with its own normal, so a road that is jammed every evening never looks
"unusual", and a count cannot be compared across cameras that see different amounts of road. Occupancy = share of
the camera's road area covered by vehicle footprints (vc_e09 boxes; road area from vc_e12 road segmentation, see
IMAGE_FEATURES.md). Daytime frames only (road areas and the detector are daytime-reliable).

1. Evening rush (B): weekday 16:30-18:30 occupancy vs vehicles per frame and vs the camera's own evening rise.
   Cameras whose road is among the fullest in the evening but whose evening is not busier than their own normal
   are the jams the camera-relative measures miss.
2. Unusual congestion (H): during each busy episode, how full is the road? Rank of the episode's occupancy among
   all daytime frames of the city; "really full" = in the city's top quarter.
3. Complaints (J): do traffic-jam reports follow roads that are full (site level, same 81 sites as J)?

Output: data/analysis/an_K_occupancy/
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from an_J_complaints import MIN_SLOTS, rho
from common import ANALYSIS, PROJECT, SERIES, TEXT2, save, style, write_findings

OUT = ANALYSIS / "an_K_occupancy"
SEG = PROJECT / "data" / "vehicle_counting" / "vc_e12_road_segmentation" / "results"
OCC, COL = SEG / "occupancy_seg.parquet", "occupancy_seg"
MIN_ROAD_CELLS = 50  # a smaller road area makes occupancy jump in big steps
PM = ("16:30", "18:30")
FULL_Q = 0.75


def main():
    style()
    seg = pd.read_csv(SEG / "per_camera.csv").set_index("camera_id")
    occ = pd.read_parquet(OCC)
    occ = occ[(occ["light_period"] == "day") & occ["camera_id"].isin(seg.index[seg["seg_cells"] >= MIN_ROAD_CELLS])]
    occ = occ.rename(columns={COL: "occ"})
    hhmm = occ["time_slot"].dt.strftime("%H:%M")
    full_at = float(occ["occ"].quantile(FULL_Q))
    f = {"cameras": int(occ["camera_id"].nunique()), "frames": int(len(occ)),
         "city_daytime_occupancy": {"median": round(float(occ["occ"].median()), 3), "top_quarter_from": round(full_at, 3)}}

    # 1. evening rush
    b = pd.read_csv(ANALYSIS / "an_B_spatial" / "per_camera.csv", index_col="camera_id")
    pm = occ[hhmm.between(*PM) & (occ["time_slot"].dt.dayofweek < 5)]
    cam = pm.groupby("camera_id").agg(pm_occupancy=("occ", "mean"), pm_count=("total_vehicles", "mean")) \
        .join(occ.groupby("camera_id")["occ"].mean().rename("day_occupancy")) \
        .join(b[["location_en", "pm_rel", "mean_count"]])
    top = cam["pm_occupancy"] >= cam["pm_occupancy"].quantile(FULL_Q)
    cam["full_in_evening"] = top
    cam["chronic"] = top & (cam["pm_rel"] <= cam["pm_rel"].median())  # full road, evening no busier than own normal
    f["pm_occupancy_vs_pm_count"] = rho(cam["pm_occupancy"], cam["pm_count"])
    f["pm_occupancy_vs_pm_rel"] = rho(cam["pm_occupancy"], cam["pm_rel"])
    n_top = int(top.sum())
    f["top_quarter_overlap_occupancy_vs_count"] = {
        "cameras_in_top_quarter": n_top,
        "also_top_quarter_by_count": int((top & (cam["pm_count"] >= cam["pm_count"].quantile(FULL_Q))).sum())}
    f["fullest_evening"] = cam.nlargest(8, "pm_occupancy")[["location_en", "pm_occupancy", "pm_count", "pm_rel"]].round(3).to_dict("index")
    f["chronic_full_cameras"] = cam[cam["chronic"]].sort_values("pm_occupancy", ascending=False)[
        ["location_en", "pm_occupancy", "pm_count", "pm_rel"]].round(3).to_dict("index")

    # 2. unusual congestion episodes
    ep = pd.read_csv(ANALYSIS / "an_H_anomaly" / "episodes.csv", parse_dates=["start", "end"])
    ep = ep[ep["kind"] == "busy"].reset_index(drop=True)
    o = occ.set_index(["camera_id", "time_slot"])["occ"].sort_index()
    city = np.sort(occ["occ"].values)
    rows = []
    for e in ep.itertuples():
        if e.camera_id not in o.index.get_level_values(0):
            continue
        own = o.loc[e.camera_id]
        w = own[(own.index >= e.start) & (own.index <= e.end)]
        if len(w):
            v = float(w.mean())
            rows.append({"episode": e.Index, "camera_id": e.camera_id, "start": e.start, "location": e.location,
                         "occupancy": round(v, 3), "city_rank": round(np.searchsorted(city, v) / len(city), 3),
                         "own_rank": round(float((own < v).mean()), 3), "really_full": v >= full_at})
    epo = pd.DataFrame(rows)
    assert epo["city_rank"].between(0, 1).all() and epo["own_rank"].between(0, 1).all()
    f["busy_episodes_with_occupancy"] = int(len(epo))
    f["busy_episodes_really_full"] = int(epo["really_full"].sum())
    f["busy_episode_own_rank_median"] = round(float(epo["own_rank"].median()), 3)
    f["busy_episode_city_rank_median"] = round(float(epo["city_rank"].median()), 3)

    # 3. complaints, site level (as J)
    j = pd.read_csv(ANALYSIS / "an_J_complaints" / "per_camera.csv", index_col="camera_id")
    j = j[j["slots_scored"] >= MIN_SLOTS].join(cam[["pm_occupancy", "day_occupancy"]], how="inner")
    site = j.groupby("site_id").agg(jam=("jam_1km", "mean"), jam_share=("jam_share_1km", "mean"),
                                    pm_occupancy=("pm_occupancy", "mean"), day_occupancy=("day_occupancy", "mean"),
                                    mean_count=("mean_count", "mean"), busy_share=("busy_share", "mean"))
    f["complaints_site_level_1km"] = {f"{c}|{m}": rho(site[c], site[m]) for c in ["jam", "jam_share"]
                                      for m in ["pm_occupancy", "day_occupancy", "mean_count", "busy_share"]}

    OUT.mkdir(parents=True, exist_ok=True)
    cam.round(4).to_csv(OUT / "per_camera.csv")
    epo.to_csv(OUT / "episodes.csv", index=False)
    site.round(5).to_csv(OUT / "per_site.csv")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(cam["pm_count"], cam["pm_occupancy"], s=30, color=np.where(cam["chronic"], SERIES[1], SERIES[0]),
               edgecolor="#fcfcfb", linewidth=0.8, zorder=3)
    for cid, r in pd.concat([cam.nlargest(4, "pm_occupancy"), cam.nlargest(3, "pm_count")]).iterrows():
        ax.annotate(f"{cid}", (r["pm_count"], r["pm_occupancy"]), xytext=(4, 3), textcoords="offset points", fontsize=8, color=TEXT2)
    ax.set_xlabel("vehicles per frame, weekday 16:30-18:30"); ax.set_ylabel("share of road covered by vehicles")
    ax.set_title("Evening rush: many vehicles is not the same as a full road\n(orange = full road, evening no busier than own normal)")
    save(fig, OUT, "K1_evening_count_vs_occupancy")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(epo["city_rank"] * 100, bins=np.arange(0, 105, 5), color=SERIES[0], edgecolor="#fcfcfb")
    ax.axvline(FULL_Q * 100, color=TEXT2, lw=1, ls=":")
    ax.set_xlabel("how full the road is during the episode, rank among all daytime frames of the city (%)")
    ax.set_ylabel("busy episodes"); ax.set_title("Unusual congestion: is the road really full?")
    save(fig, OUT, "K2_episode_occupancy_rank")

    write_findings(OUT, f)
    print({k: v for k, v in f.items() if k not in ("fullest_evening", "chronic_full_cameras")})
    print(pd.DataFrame(f["fullest_evening"]).T.to_string()); print(pd.DataFrame(f["chronic_full_cameras"]).T.to_string())


if __name__ == "__main__":
    main()
