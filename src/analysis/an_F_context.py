"""Analysis F: does a camera's surroundings relate to its traffic pattern? (exploratory, n = 100 cameras)

Camera-level outcomes (from the counts):
    evening_rush   weekday 16:30-18:30 relative traffic
    morning_rush   weekday 07:00-09:00 relative traffic
    weekend_ratio  weekend / weekday mean traffic (whole day)
    night_ratio    weekday 19:00-21:00 relative traffic
    motorcycle_share
Surroundings (scraped OpenStreetMap, cleaning step 5): distance to the nearest BTS/MRT/ARL/Red
Line station (log), schools / universities / malls / markets / hospitals within 500 m.

Spearman rank correlations with 95% bootstrap CIs (resampling cameras). With 100 cameras and many
pairs, a few "significant" correlations are expected by chance; only correlations whose CI clearly
excludes 0 are reported as findings, and they describe association, not cause.

Output: data/analysis/an_F_context/
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from common import ANALYSIS, DIV_CMAP, SERIES, TEXT2, load_cameras, load_ok, save, style, write_findings

OUT = ANALYSIS / "an_F_context"
SEED = 531


def window(ok, day_type, lo, hi):
    w = ok[(ok["day_type"] == day_type) & (ok["hhmm"] >= lo) & (ok["hhmm"] <= hi)]
    return w.groupby("camera_id")["rel"].mean()


def boot_spearman(x, y, n=2000):
    rng = np.random.default_rng(SEED)
    x, y = np.asarray(x), np.asarray(y)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        r = spearmanr(x[i], y[i]).statistic
        if not np.isnan(r):
            vals.append(r)
    return np.percentile(vals, [2.5, 97.5])


def main():
    style()
    ok = load_ok()
    cams = load_cameras().set_index("camera_id")
    out = pd.DataFrame({
        "evening_rush": window(ok, "weekday", "16:30", "18:30"),
        "morning_rush": window(ok, "weekday", "07:00", "09:00"),
        "night_ratio": window(ok, "weekday", "19:00", "21:00"),
        "weekend_ratio": ok[ok["day_type"] == "weekend"].groupby("camera_id")["rel"].mean()
                         / ok[ok["day_type"] == "weekday"].groupby("camera_id")["rel"].mean(),
        "motorcycle_share": ok.groupby("camera_id")["motorcycle"].sum() / ok.groupby("camera_id")["total_vehicles"].sum(),
    })
    ctx = pd.DataFrame({
        "log_dist_rail": np.log10(cams["nearest_rail_m"]),
        "schools": cams["n_school_500m"], "universities": cams["n_university_500m"], "malls": cams["n_mall_500m"],
        "markets": cams["n_market_500m"], "hospitals": cams["n_hospital_500m"],
    })
    df = out.join(ctx).dropna()

    rows = []
    for o in out.columns:
        for c in ctx.columns:
            r = spearmanr(df[c], df[o]).statistic
            lo, hi = boot_spearman(df[c], df[o])
            rows.append({"outcome": o, "context": c, "spearman": round(r, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
                         "ci_excludes_0": bool(lo > 0 or hi < 0)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "correlations.csv", index=False) if OUT.exists() else None

    mat = res.pivot(index="outcome", columns="context", values="spearman").loc[out.columns, ctx.columns]
    sig = res.pivot(index="outcome", columns="context", values="ci_excludes_0").loc[out.columns, ctx.columns]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    im = ax.imshow(mat.values, cmap=DIV_CMAP, vmin=-0.5, vmax=0.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat.values[i, j]:+.2f}{'*' if sig.values[i, j] else ''}", ha="center", va="center",
                    fontsize=9, color="#0b0b0b")
    ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=30, ha="right"); ax.set_yticks(range(mat.shape[0]), mat.index)
    ax.grid(False); cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.outline.set_visible(False); cb.set_label("Spearman r", color=TEXT2)
    ax.set_title("Surroundings vs traffic pattern (* = 95% CI excludes 0)")
    save(fig, OUT, "F1_correlations")

    findings = res[res["ci_excludes_0"]].sort_values("spearman", key=abs, ascending=False)
    for _, r in findings.head(2).iterrows():
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.scatter(df[r["context"]], df[r["outcome"]], color=SERIES[0], s=24, alpha=0.8)
        ax.set_xlabel(r["context"]); ax.set_ylabel(r["outcome"])
        ax.set_title(f"{r['outcome']} vs {r['context']} (Spearman {r['spearman']:+.2f})")
        save(fig, OUT, f"F2_{r['outcome']}_vs_{r['context']}")

    res.to_csv(OUT / "correlations.csv", index=False)
    df.round(4).to_csv(OUT / "camera_table.csv")
    write_findings(OUT, {"n_cameras": len(df), "n_tests": len(res),
                         "ci_excludes_0": findings.to_dict("records")})
    print(f"{len(df)} cameras, {len(res)} correlations; CI excludes 0 for {len(findings)}:")
    print(findings.to_string(index=False))


if __name__ == "__main__":
    main()
