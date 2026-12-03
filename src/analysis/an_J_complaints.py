"""Analysis J: do the places people complain about match the places the cameras see congested?

Traffy Fondue reports of the same week (25-31 Aug), turned into a smooth density map with kernel density
estimation (sklearn KernelDensity, haversine distance, Gaussian kernel, 1 km bandwidth; course Week 13).
The density is read off at each camera and compared with what the camera measured.

1. Complaint density at each camera:
   - jam: reports in the traffic_jam category (reports per km2 over the week)
   - flood: reports in the flooding category
   - all other categories, as a baseline for "how many people report anything here"
   - jam share = jam density / all-report density: is a place reported more for jams than for other problems?
2. Camera-measured congestion (each camera compared with itself, as in the other analyses):
   - unusually busy share: share of the camera's scored 10-min slots flagged busy by analysis H (z >= 3)
   - busy episodes: number of analysis H busy episodes at the camera
   - evening rush: weekday 16:30-18:30 traffic vs the camera's own average (analysis B)
   - mean vehicles per frame (raw, depends on how much road the camera sees; reference only)
3. Spearman correlation at SITE level (cameras at one intersection share the same complaint density, so they
   are averaged first), with 0.5 and 2 km bandwidths as a sensitivity check.
5. What jam reports are about: keyword topics in the report text (a report can mention several; "none" = only says
   traffic is jammed). Keywords were tuned on a sample check by Claude (multimodal LLM, not ground truth, not exactly
   repeatable) of 40 reports: "accident" was dropped (mostly "this could cause an accident"), "U-turn" alone matched
   road works, so only rule-breaking words are kept. Output jam_topics.csv.
4. Places that disagree: the most congested sites with few jam complaints, and complaint hotspots whose
   cameras look normal.

Needs: an_B (per_camera.csv) and an_H (slot_scores.parquet, episodes.csv).
Output: data/analysis/an_J_complaints/
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.neighbors import KernelDensity

from common import ANALYSIS, EXTERNAL, SEQ_CMAP, SERIES, TEXT2, draw_districts, load_cameras, save, style, write_findings

OUT = ANALYSIS / "an_J_complaints"
EARTH_KM = 6371.0
BANDWIDTH_KM = 1.0
SENSITIVITY_KM = [0.5, 1.0, 2.0]
XLIM, YLIM = (100.37, 100.66), (13.68, 13.84)
# topics of traffic-jam reports, by keywords in the Thai text (multi-label)
JAM_TOPICS = [
    ("parking", r"จอดรถ|จอดขวาง|จอดซ้อน|จอดกีดขวาง|จอดทับ|จอดริม|จอดแช่|รถจอด|จอดทิ้ง|ห้ามจอด|มาจอด"),
    ("signal", r"ไฟจราจร|สัญญาณไฟ|ไฟแดง|ไฟเขียว|จังหวะไฟ"),
    ("works", r"ก่อสร้าง|ซ่อมถนน|ขุดถนน|ทำถนน|ปิดช่องจราจร|ปิดช่องการจราจร|ปิดเลน|ปิดถนน|ปิดกั้น|แบริเออร์|วางท่อ|ท่อประปา"),
    ("rules", r"ย้อนศร|ห้ามกลับรถ|ห้ามเลี้ยว|ฝ่าไฟ|ฝ่าฝืน|ผิดกฎ"),
    ("vendors", r"แผงลอย|หาบเร่|ตลาด|วางของ|วางสินค้า|ขายของ|พ่อค้า|แม่ค้า"),
    ("transit", r"รถเมล์|ป้ายรถ|รถตู้|แท็กซี่|แท็กซี|เท็กซี่|สามล้อ|ตุ๊กตุ๊ก|วินมอเตอร์ไซค์|วินจักรยานยนต์|มอเตอร์ไซค์รับจ้าง"),
]
MIN_SLOTS = 300  # cameras with fewer scored slots give an unstable busy share


def density_per_km2(points: pd.DataFrame, at_lat, at_lon, bw_km: float) -> np.ndarray:
    """Reports per km2 at the given places: KDE probability density times the number of reports."""
    kde = KernelDensity(bandwidth=bw_km / EARTH_KM, metric="haversine", kernel="gaussian")
    kde.fit(np.radians(points[["lat", "lon"]].values))
    log_p = kde.score_samples(np.radians(np.column_stack([at_lat, at_lon])))
    return np.exp(log_p) / EARTH_KM ** 2 * len(points)  # density per steradian -> per km2, times count


def rho(x, y) -> dict:
    r, p = spearmanr(x, y)
    return {"rho": round(float(r), 3), "p": round(float(p), 4), "n": int(len(x))}


def main():
    style()
    traffy = pd.read_parquet(EXTERNAL / "traffy_reports.parquet")
    groups = {"jam": traffy[traffy["category"] == "traffic_jam"],
              "flood": traffy[traffy["category"] == "flooding"],
              "other": traffy[~traffy["category"].isin(["traffic_jam", "flooding"])]}

    cams = load_cameras().set_index("camera_id")
    scores = pd.read_parquet(ANALYSIS / "an_H_anomaly" / "slot_scores.parquet")
    scores = scores[scores["z"].notna()]
    episodes = pd.read_csv(ANALYSIS / "an_H_anomaly" / "episodes.csv")
    b = pd.read_csv(ANALYSIS / "an_B_spatial" / "per_camera.csv", index_col="camera_id")

    cam = pd.DataFrame({
        "slots_scored": scores.groupby("camera_id").size(),
        "busy_share": scores.groupby("camera_id")["flag"].apply(lambda s: (s == "busy").mean()),
        "busy_episodes": episodes[episodes["kind"] == "busy"].groupby("camera_id").size(),
    }).reindex(cams.index)
    cam["busy_episodes"] = cam["busy_episodes"].fillna(0).astype(int)
    cam = cam.join(b[["pm_rel", "mean_count"]]).join(cams[["site_id", "location_en", "road", "district_en",
                                                            "latitude", "longitude"]])
    for bw in SENSITIVITY_KM:
        for g, pts in groups.items():
            cam[f"{g}_{bw:g}km"] = density_per_km2(pts, cam["latitude"], cam["longitude"], bw)
    for bw in SENSITIVITY_KM:
        cam[f"jam_share_{bw:g}km"] = cam[f"jam_{bw:g}km"] / (cam[f"jam_{bw:g}km"] + cam[f"other_{bw:g}km"])
    assert cam[f"jam_{BANDWIDTH_KM:g}km"].gt(0).all(), "KDE gave zero density at a camera"
    # self-check: integrating the jam density over a wide grid gives back about the number of jam reports
    gl, gn = np.meshgrid(np.linspace(13.4, 14.1, 140), np.linspace(100.2, 101.0, 160))
    cell_km2 = (0.7 / 139 * 111.32) * (0.8 / 159 * 111.32 * np.cos(np.radians(13.75)))
    total = density_per_km2(groups["jam"], gl.ravel(), gn.ravel(), BANDWIDTH_KM).sum() * cell_km2
    assert abs(total / len(groups["jam"]) - 1) < 0.1, f"KDE does not integrate to the report count ({total:.0f})"

    OUT.mkdir(parents=True, exist_ok=True)
    cam.round(5).to_csv(OUT / "per_camera.csv")

    # site level: cameras at one intersection share the complaint density
    ok = cam[cam["slots_scored"] >= MIN_SLOTS]
    site = ok.groupby("site_id").agg(
        location_en=("location_en", "first"), road=("road", "first"), n_cameras=("location_en", "size"),
        latitude=("latitude", "mean"), longitude=("longitude", "mean"), busy_share=("busy_share", "mean"),
        busy_episodes=("busy_episodes", "sum"), pm_rel=("pm_rel", "mean"), mean_count=("mean_count", "mean"),
        **{c: (c, "mean") for c in cam.columns if c.endswith("km")})

    measures = {"busy_share": "unusually busy share", "busy_episodes": "busy episodes",
                "pm_rel": "evening rush vs own average", "mean_count": "mean vehicles per frame (raw)"}
    f = {"reports": {g: int(len(p)) for g, p in groups.items()}, "bandwidth_km": BANDWIDTH_KM,
         "cameras_used": int(len(ok)), "sites_used": int(len(site)),
         "kde_integral_check": round(float(total / len(groups["jam"])), 3)}
    corr = {}
    for bw in SENSITIVITY_KM:
        for comp in ["jam", "jam_share", "flood", "other"]:
            for m in measures:
                corr[f"{comp}|{m}|{bw:g}km"] = rho(site[f"{comp}_{bw:g}km"], site[m])
    f["spearman_site_level"] = corr
    pd.DataFrame(corr).T.rename_axis("complaint|measure|bandwidth").to_csv(OUT / "correlations.csv")

    # where they disagree (1 km bandwidth): congestion and complaint ranks as quartiles
    col = f"jam_{BANDWIDTH_KM:g}km"
    site["jam_rank_pct"] = site[col].rank(pct=True)
    site["busy_rank_pct"] = site["busy_share"].rank(pct=True)
    site["agree"] = np.select(
        [(site["busy_rank_pct"] > 0.75) & (site["jam_rank_pct"] < 0.5),
         (site["jam_rank_pct"] > 0.75) & (site["busy_rank_pct"] < 0.5),
         (site["busy_rank_pct"] > 0.75) & (site["jam_rank_pct"] > 0.75)],
        ["busy, few complaints", "complaints, camera normal", "both high"], "other")
    site.round(5).to_csv(OUT / "per_site.csv")
    f["site_groups"] = site["agree"].value_counts().to_dict()
    show = ["location_en", "road", "busy_share", "busy_episodes", col]
    for g in ["busy, few complaints", "complaints, camera normal", "both high"]:
        f[g] = site[site["agree"] == g].sort_values("busy_share", ascending=g != "complaints, camera normal")[show] \
            .round(4).reset_index().to_dict("records")
    f["jam_density_range_per_km2"] = [round(float(site[col].min()), 2), round(float(site[col].max()), 2)]
    f["jam_reports_within_1km_of_a_camera"] = round(float((groups["jam"]["nearest_camera_m"] <= 1000).mean()), 3)
    f["top_jam_hotspot_sites"] = site.sort_values(col, ascending=False).head(5)[show].round(4).reset_index() \
        .to_dict("records")

    # --- figures ---
    # J1: jam-complaint density surface with camera sites coloured by unusually busy share
    gx, gy = np.meshgrid(np.linspace(*XLIM, 290), np.linspace(*YLIM, 160))
    dens = density_per_km2(groups["jam"], gy.ravel(), gx.ravel(), BANDWIDTH_KM).reshape(gx.shape)
    fig, ax = plt.subplots(figsize=(10, 6))
    draw_districts(ax, XLIM, YLIM)
    cs = ax.contourf(gx, gy, dens, levels=np.r_[0.1, np.arange(0.5, dens.max() + 0.5, 0.5)], cmap=SEQ_CMAP, alpha=0.75)
    fig.colorbar(cs, ax=ax, shrink=0.6, label="traffic-jam reports per km² (week)")
    sc = ax.scatter(site["longitude"], site["latitude"], s=20 + 900 * site["busy_share"], facecolor="none",
                    edgecolor=SERIES[1], lw=1.6, zorder=3)
    for s in [0.02, 0.05, 0.10]:
        ax.scatter([], [], s=20 + 900 * s, facecolor="none", edgecolor=SERIES[1], lw=1.6, label=f"{s:.0%} of slots busy")
    ax.legend(loc="lower left", title="camera site", fontsize=8, title_fontsize=8)
    r = corr[f"jam|busy_share|{BANDWIDTH_KM:g}km"]
    ax.set_title(f"Traffic-jam complaints (shaded) vs unusually busy cameras (circles): rho = {r['rho']}, p = {r['p']}")
    save(fig, OUT, "J1_complaint_density_vs_busy")

    # J2: correlation table as a dot chart (1 km), complaint type x measure
    fig, ax = plt.subplots(figsize=(8, 3.6))
    comps = [("jam", "jam reports"), ("jam_share", "jam share of all reports"), ("flood", "flood reports"),
             ("other", "all other reports")]
    for i, (m, mlab) in enumerate(measures.items()):
        vals = [corr[f"{c}|{m}|{BANDWIDTH_KM:g}km"] for c, _ in comps]
        y = np.arange(len(comps)) + (i - 1.5) * 0.18
        ax.scatter([v["rho"] for v in vals], y, color=SERIES[i], label=mlab, zorder=3,
                   marker="o" if m != "mean_count" else "s")
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_yticks(range(len(comps)), [c[1] for c in comps]); ax.invert_yaxis()
    ax.set_xlabel(f"Spearman rho across {len(site)} camera sites (|rho| > ~0.22 is p < 0.05)")
    ax.set_xlim(-0.6, 0.6)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5), title="camera measure", title_fontsize=8)
    ax.set_title("Complaint density vs camera-measured congestion")
    save(fig, OUT, "J2_correlations")

    # 5. what jam reports are about
    text = groups["jam"]["description"].fillna("")
    hits = pd.DataFrame({k: text.str.contains(p) for k, p in JAM_TOPICS})
    hits["none"] = ~hits.any(axis=1)
    topics = hits.sum().rename("reports").to_frame()
    topics["share"] = (topics["reports"] / len(text)).round(3)
    topics.rename_axis("topic").to_csv(OUT / "jam_topics.csv")
    f["jam_topics"] = {"reports": int(len(text)), "unique_texts": int(text.nunique()),
                       "by_topic": topics["reports"].astype(int).to_dict()}
    assert topics.loc["none", "reports"] < len(text)

    write_findings(OUT, f)
    print("jam topics", f["jam_topics"])
    for k in ["reports", "sites_used", "cameras_used", "site_groups", "kde_integral_check", "jam_density_range_per_km2",
              "jam_reports_within_1km_of_a_camera"]:
        print(k, f[k])
    print(pd.DataFrame(corr).T.to_string())
    for g in ["busy, few complaints", "complaints, camera normal", "both high", "top_jam_hotspot_sites"]:
        print(g); print(pd.DataFrame(f[g]).to_string())


if __name__ == "__main__":
    main()
