"""Analysis I: the cameras as a network. Does unusual congestion spread to nearby cameras, and which cameras move together?

1. Road graph: the surface roads from OSM (scrape_roads.py; motorways left out because BMA cameras film the street
   below), one node per OSM node, edge weight = length. Each camera is snapped to the nearest road node, preferring a
   road whose name matches the camera's road within 60 m. Road distance between cameras = shortest path (undirected:
   queues grow against the traffic flow, so both directions matter).
2. Spread of unusual congestion: for each busy episode of analysis H (>= 20 min with z >= 3), is a nearby camera
   (different site) also unusually busy (any slot with z >= 3) in the same window, widened by 10 minutes each side?
   Chance level: the same episode placed at a random day and start time (1,000 times), same neighbours and window
   length. Done per road-distance band; same-site cameras (other views of the same intersection) shown separately,
   and cameras > 5 km away as a reference for city-wide timing (many cameras busy at once without any spread).
3. Betweenness: how many shortest road paths pass by each camera (estimated from 400 random start nodes). Is it
   related to how often a camera has unusual congestion? (Spearman.)
4. Correlation graph: residual = smoothed count minus the expected count of analysis H (the camera's normal day
   shape removed). Pairs of cameras whose residuals correlate in the top 5% are joined; Louvain communities are
   compared with districts and with the clusters of analysis C (adjusted Rand index), and the graph with random
   graphs of the same size (clustering, path length). Mantel test: do residuals correlate more when cameras are close?

Output: data/analysis/an_I_network/
"""
import re

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

from common import ANALYSIS, EXTERNAL, PROCESSED, SERIES, TEXT2, draw_districts, save, style, write_findings

OUT = ANALYSIS / "an_I_network"
H = ANALYSIS / "an_H_anomaly"
MAX_M, NEIGHBOUR_M, SNAP_PREFER_M, PAD_SLOTS = 3000, 1500, 60, 1
BANDS = [(0, 500), (500, 1000), (1000, 1500), (1500, 3000)]
N_SHIFT, N_BETWEEN, EDGE_Q, SEED = 1000, 400, 0.95, 531
KX, KY = 111_320 * np.cos(np.radians(13.76)), 110_574  # metres per degree at Bangkok
ALIASES = {"rajavithi": "ratchawithi", "narathiwas": "naradhiwasrajanagarindra", "southsathorn": "sathontai",
           "northsathorn": "sathonnuea", "phahonyothin": "phahonyothin"}
ROMAN = {"iii": "3", "ii": "2", "iv": "4", "vi": "6", "v": "5", "ix": "9", "i": "1"}


def norm_road(name) -> str:
    if not isinstance(name, str):
        return ""
    s = name.lower().removesuffix(" road").strip()
    s = re.sub(r"\b(" + "|".join(ROMAN) + r")\b", lambda m: ROMAN[m.group(1)], s)
    s = re.sub(r"[^a-z0-9]", "", s)
    return ALIASES.get(s, s)


def road_graph():
    e = pd.read_parquet(EXTERNAL / "osm_road_edges.parquet")
    e = e[~e["highway"].str.startswith("motorway")]
    nodes = pd.read_parquet(EXTERNAL / "osm_road_nodes.parquet").set_index("node_id")
    g = nx.Graph()
    g.add_weighted_edges_from(e[["u", "v", "length_m"]].itertuples(index=False), weight="length")
    g = g.subgraph(max(nx.connected_components(g), key=len)).copy()
    names = {}
    for u, v, a, b in e[["u", "v", "name_en", "name"]].itertuples(index=False):
        for n in (u, v):
            names.setdefault(n, set()).update({norm_road(a), norm_road(b)} - {""})
    ids = np.array(list(g.nodes))
    return g, ids, nodes.loc[ids, ["latitude", "longitude"]].to_numpy(), names


def snap(cams, ids, xy, names):
    d = np.hypot((xy[None, :, 1] - cams["longitude"].values[:, None]) * KX,
                 (xy[None, :, 0] - cams["latitude"].values[:, None]) * KY)
    out, dist, matched = [], [], []
    for i, road in enumerate(cams["road"].map(norm_road)):
        order = np.argsort(d[i])[:400]
        pick = order[0]
        if road:
            hit = [j for j in order if d[i, j] <= SNAP_PREFER_M and road in names.get(ids[j], ())]
            pick = hit[0] if hit else pick
        out.append(ids[pick]); dist.append(d[i, pick]); matched.append(bool(road) and road in names.get(ids[pick], ()))
    return np.array(out), np.array(dist), np.array(matched)


def straight_m(cams):
    lat, lon = cams["latitude"].values, cams["longitude"].values
    return np.hypot((lon[:, None] - lon[None]) * KX, (lat[:, None] - lat[None]) * KY)


def main():
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    f = {}
    cams = pd.read_parquet(PROCESSED / "cameras_clean.parquet").sort_values("camera_id").reset_index(drop=True)
    g, ids, xy, names = road_graph()
    cams["node"], cams["snap_m"], cams["road_matched"] = snap(cams, ids, xy, names)
    f["road_graph"] = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
                       "km": round(g.size(weight="length") / 1000)}
    f["snap"] = {"median_m": round(float(cams["snap_m"].median()), 1), "max_m": round(float(cams["snap_m"].max()), 1),
                 "road_name_matched": int(cams["road_matched"].sum()), "cameras_with_road_name": int(cams["road"].notna().sum())}

    # 1. road distance between cameras
    n = len(cams)
    road = np.full((n, n), np.inf)
    pos = {nd: [] for nd in cams["node"]}
    for i, nd in enumerate(cams["node"]):
        pos[nd].append(i)
    for i, nd in enumerate(cams["node"]):
        for target, dist in nx.single_source_dijkstra_path_length(g, nd, cutoff=MAX_M, weight="length").items():
            for j in pos.get(target, ()):
                road[i, j] = dist
    line = straight_m(cams)
    same_site = cams["site_id"].values[:, None] == cams["site_id"].values[None]
    iu = np.triu_indices(n, 1)
    pairs = pd.DataFrame({"camera_a": cams["camera_id"].values[iu[0]], "camera_b": cams["camera_id"].values[iu[1]],
                          "same_site": same_site[iu], "line_m": line[iu].round(0), "road_m": road[iu].round(0)})
    pairs["road_m"] = pairs["road_m"].replace(np.inf, np.nan)
    nb = (road <= NEIGHBOUR_M) & ~same_site
    np.fill_diagonal(nb, False)
    f["neighbours"] = {"pairs_within_road_m": {str(hi): int(((pairs.road_m <= hi) & ~pairs.same_site).sum()) for _, hi in BANDS},
                       "cameras_with_road_neighbour": int(nb.any(axis=1).sum()), "same_site_pairs": int(pairs.same_site.sum()),
                       "near_by_line_but_over_3km_by_road": int(((pairs.line_m <= 1000) & ~(pairs.road_m <= MAX_M) & ~pairs.same_site).sum())}

    # 2. spread of busy episodes
    s = pd.read_parquet(H / "slot_scores.parquet")
    s["date"] = s["time_slot"].dt.date
    s["mod"] = s["time_slot"].dt.hour * 60 + s["time_slot"].dt.minute
    dates, mods = sorted(s["date"].unique()), sorted(s["mod"].unique())
    cam_i = {c: i for i, c in enumerate(cams["camera_id"])}
    busy = np.zeros((n, len(dates), len(mods)), bool)  # slot-level z >= 3
    valid = np.zeros_like(busy)
    di, mi = {d: i for i, d in enumerate(dates)}, {m: i for i, m in enumerate(mods)}
    ci, dd, mm = s["camera_id"].map(cam_i).values, s["date"].map(di).values, s["mod"].map(mi).values
    busy[ci, dd, mm] = (s["z"] >= 3).values
    valid[ci, dd, mm] = s["z"].notna().values
    ep = pd.read_csv(H / "episodes.csv", parse_dates=["start", "end"])
    ep = ep[ep["kind"] == "busy"].reset_index(drop=True)
    ep["ci"], ep["di"] = ep["camera_id"].map(cam_i), ep["start"].dt.date.map(di)
    ep["m0"] = (ep["start"].dt.hour * 60 + ep["start"].dt.minute).map(mi) - PAD_SLOTS
    ep["L"] = ep["slots"] + 2 * PAD_SLOTS
    groups = {"same site": same_site & ~np.eye(n, dtype=bool)}
    groups |= {f"{lo}-{hi} m": (road > lo) & (road <= hi) & ~same_site for lo, hi in BANDS}
    groups["far (> 5 km straight)"] = line > 5000  # reference: city-wide timing, not spread

    def co_busy(day, start):
        """for each episode and group: share of that group's cameras with any z>=3 slot in the window"""
        res = {k: [] for k in groups}
        for e, d, m0 in zip(ep.itertuples(), day, start):
            m0, m1 = max(m0, 0), min(m0 + e.L, len(mods))
            win_b, win_v = busy[:, d, m0:m1].any(axis=1), valid[:, d, m0:m1].any(axis=1)
            for k, mask in groups.items():
                sel = mask[e.ci] & win_v
                res[k].append((win_b[sel].sum(), sel.sum()))
        return {k: np.array(v) for k, v in res.items()}

    obs = co_busy(ep["di"].values, ep["m0"].values)
    rng = np.random.default_rng(SEED)
    sims = {k: [] for k in groups}
    for _ in range(N_SHIFT):
        day = rng.integers(0, len(dates), len(ep))
        start = np.array([rng.integers(0, len(mods) - L + 1) for L in ep["L"]])
        for k, v in co_busy(day, start).items():
            sims[k].append(v[:, 0].sum() / max(v[:, 1].sum(), 1))
    spread = []
    for k in groups:
        o = obs[k]; rate = o[:, 0].sum() / max(o[:, 1].sum(), 1); sim = np.array(sims[k])
        spread.append({"group": k, "episodes_with_such_camera": int((o[:, 1] > 0).sum()), "camera_windows": int(o[:, 1].sum()),
                       "share_also_busy": round(float(rate), 3), "chance_share": round(float(sim.mean()), 3),
                       "times_chance": round(float(rate / sim.mean()), 1) if sim.mean() else None,
                       "p_value": round(float((np.sum(sim >= rate) + 1) / (N_SHIFT + 1)), 4)})
    spread = pd.DataFrame(spread)
    spread.to_csv(OUT / "spread_by_distance.csv", index=False)
    f["spread_by_distance"] = spread.to_dict("records")

    # episode classification with road neighbours (different site, <= NEIGHBOUR_M)
    near = (road <= NEIGHBOUR_M) & ~same_site
    np.fill_diagonal(near, False)
    kinds, nb_rows = [], []
    ids_arr = cams["camera_id"].values
    for k, e in enumerate(ep.itertuples()):
        m0, m1 = max(e.m0, 0), min(e.m0 + e.L, len(mods))
        sel = near[e.ci] & valid[:, e.di, m0:m1].any(axis=1)
        for j in np.flatnonzero(near[e.ci] | (same_site[e.ci] & (np.arange(n) != e.ci))):  # what each neighbour showed (dashboard map)
            has = valid[j, e.di, m0:m1].any()
            nb_rows.append((k, e.camera_id, ids_arr[j], bool(same_site[e.ci, j]), round(float(road[e.ci, j]), 0),
                            "busy" if has and busy[j, e.di, m0:m1].any() else "normal" if has else "no image"))
        if not sel.any():
            kinds.append("no neighbour with images")
        else:
            kinds.append("spread" if busy[sel, e.di, m0:m1].any() else "local")
    ep["spread"] = kinds
    ep[["camera_id", "start", "end", "slots", "peak_z", "location", "spread"]].to_csv(OUT / "episode_spread.csv", index=False)
    pd.DataFrame(nb_rows, columns=["episode", "camera_id", "neighbour_id", "same_site", "road_m", "neighbour_status"]) \
        .to_csv(OUT / "episode_neighbours.csv", index=False)
    nbd = pd.read_csv(OUT / "episode_neighbours.csv").query("~same_site")
    assert set(nbd.loc[nbd.neighbour_status == "busy", "episode"]) == set(ep.index[ep["spread"] == "spread"]), "neighbour table disagrees"
    f["episode_spread"] = ep["spread"].value_counts().to_dict()

    # 3. betweenness on the road graph
    bc = nx.betweenness_centrality(g, k=N_BETWEEN, weight="length", seed=SEED)
    node_xy = dict(zip(ids, xy))
    cams["betweenness"] = [max(bc[v] for v in [nd] + [u for u in g.neighbors(nd)]) for nd in cams["node"]]
    cams["busy_episodes"] = cams["camera_id"].map(ep["camera_id"].value_counts()).fillna(0).astype(int)
    rho, p = spearmanr(cams["betweenness"], cams["busy_episodes"])
    f["betweenness_vs_busy_episodes"] = {"spearman": round(float(rho), 3), "p_value": round(float(p), 4)}
    top_b = cams.sort_values("betweenness", ascending=False).head(10)
    f["top_betweenness"] = top_b[["camera_id", "location_en", "betweenness", "busy_episodes"]].round(4).astype(str).to_dict("records")

    # 4. correlation graph of residuals
    s["resid"] = s["obs_s"] - s["exp_s"]
    R = s.pivot_table(index="time_slot", columns="camera_id", values="resid").reindex(columns=cams["camera_id"])
    C = R.corr(min_periods=200).to_numpy()
    r_pairs = C[iu]
    pairs["resid_r"] = r_pairs.round(3)
    ok = ~np.isnan(r_pairs)
    f["residual_correlation"] = {"median_r": round(float(np.nanmedian(r_pairs)), 3),
                                 "by_line_distance": pairs.assign(band=pd.cut(pairs.line_m, [0, 500, 1000, 2000, 5000, 10000, 30000]))
                                 .groupby("band", observed=True)["resid_r"].median().round(3).rename(lambda iv: f"{iv.left / 1000:g}-{iv.right / 1000:g} km").to_dict()}
    rho_m = spearmanr(line[iu][ok], r_pairs[ok])[0]
    perm = []
    for _ in range(999):
        pi = rng.permutation(n)
        rp = C[np.ix_(pi, pi)][iu]
        okp = ~np.isnan(rp)
        perm.append(spearmanr(line[iu][okp], rp[okp])[0])
    f["mantel_distance_vs_r"] = {"spearman": round(float(rho_m), 3),
                                 "p_value": round(float((np.sum(np.array(perm) <= rho_m) + 1) / 1000), 4)}
    thr = float(np.nanquantile(r_pairs, EDGE_Q))
    cg = nx.Graph()
    cg.add_nodes_from(cams["camera_id"])
    for a, b, r in zip(pairs.camera_a, pairs.camera_b, pairs.resid_r):
        if r >= thr:
            cg.add_edge(a, b, weight=r)
    comms = nx.community.louvain_communities(cg, weight="weight", seed=SEED, resolution=1.0)
    comm_of = {c: i for i, cs in enumerate(sorted(comms, key=len, reverse=True)) for c in cs}
    cams["community"] = cams["camera_id"].map(comm_of)
    clusters = pd.read_csv(ANALYSIS / "an_C_clusters" / "members.csv").set_index("camera_id")["cluster"]
    big = cams[cams["community"].map(cams["community"].value_counts()) >= 3]
    rand_c, rand_l = [], []
    m_edges = cg.number_of_edges()
    for sd in range(20):
        rg = nx.gnm_random_graph(n, m_edges, seed=sd)
        rand_c.append(nx.average_clustering(rg))
        lcc = rg.subgraph(max(nx.connected_components(rg), key=len))
        rand_l.append(nx.average_shortest_path_length(lcc))
    lcc = cg.subgraph(max(nx.connected_components(cg), key=len))
    within = [line[np.ix_(idx, idx)][np.triu_indices(len(idx), 1)].mean()
              for _, grp in big.groupby("community") for idx in [grp.index.values]]
    f["correlation_graph"] = {
        "edge_threshold_r": round(thr, 3), "edges": m_edges, "isolated_cameras": int(sum(1 for v in cg if cg.degree(v) == 0)),
        "communities_3plus": int(big["community"].nunique()), "cameras_in_them": len(big),
        "ari_vs_district": round(float(adjusted_rand_score(big["district_en"], big["community"])), 3),
        "ari_vs_clusters_C": round(float(adjusted_rand_score(big["camera_id"].map(clusters), big["community"])), 3),
        "mean_km_within_community": round(float(np.mean(within)) / 1000, 1),
        "mean_km_all_pairs": round(float(line[iu].mean()) / 1000, 1),
        "clustering": round(nx.average_clustering(cg), 3), "clustering_random": round(float(np.mean(rand_c)), 3),
        "path_length_lcc": round(nx.average_shortest_path_length(lcc), 2), "path_length_random": round(float(np.mean(rand_l)), 2)}

    pairs.to_csv(OUT / "camera_pairs.csv", index=False)
    cams[["camera_id", "site_id", "location_en", "road", "district_en", "latitude", "longitude", "snap_m", "road_matched",
          "betweenness", "busy_episodes", "community"]].to_csv(OUT / "nodes.csv", index=False)

    # figures
    fig, ax = plt.subplots(figsize=(9, 7))
    draw_districts(ax)
    for i, j in zip(*np.nonzero(np.triu(near))):
        ax.plot(cams.longitude[[i, j]], cams.latitude[[i, j]], color="#8a8984", lw=0.8, zorder=1)
    sc = ax.scatter(cams.longitude, cams.latitude, c=cams.betweenness, cmap="viridis", s=20 + 15 * cams.busy_episodes, zorder=2)
    fig.colorbar(sc, ax=ax, shrink=0.7, label="betweenness (share of shortest road paths)")
    ax.set_title(f"Road neighbours (different site, <= {NEIGHBOUR_M / 1000:g} km by road); size = busy episodes", loc="left")
    save(fig, OUT, "I1_road_neighbours")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(spread))
    ax.bar(x - 0.2, spread.share_also_busy * 100, 0.4, color=SERIES[0], label="during a busy episode")
    ax.bar(x + 0.2, spread.chance_share * 100, 0.4, color="#b9b8b2", label="same cameras at random times")
    ax.set_xticks(x, spread.group, rotation=15)
    ax.set_ylabel("% of nearby cameras also unusually busy")
    ax.legend(frameon=False)
    ax.set_title("Does unusual congestion spread to nearby cameras?", loc="left")
    save(fig, OUT, "I2_spread_by_distance")

    fig, ax = plt.subplots(figsize=(9, 7))
    draw_districts(ax)
    byid = cams.set_index("camera_id")
    for a, b in cg.edges:
        ax.plot(byid.longitude[[a, b]], byid.latitude[[a, b]], color="#b9b8b2", lw=0.5, zorder=1)
    col = cams["community"].map(lambda c: SERIES[c % len(SERIES)] if cams["community"].value_counts()[c] >= 3 else "#d9d8d4")
    ax.scatter(cams.longitude, cams.latitude, c=col, s=30, zorder=2)
    ax.set_title("Cameras whose traffic rises and falls together (Louvain communities)", loc="left", color=TEXT2)
    save(fig, OUT, "I3_correlation_communities")

    write_findings(OUT, f)
    for k, v in f.items():
        print(k, ":", v)


if __name__ == "__main__":
    main()
