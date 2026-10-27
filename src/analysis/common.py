"""Shared data loading and chart style for the analyses (an_A ... an_F).

Key idea: a count is a snapshot of how crowded the camera's stretch of road is, and every
camera sees a different stretch. So most analyses use the RELATIVE index
    rel = total_vehicles / (that camera's mean total over all usable frames)
(1.0 = the camera's normal level, 1.3 = 30% busier than normal), and compare each camera
with itself. Raw counts are only used where a statement is about one camera at a time,
or clearly labelled as depending on camera view.

Chart style follows the dataviz reference palette (validated categorical order, single-hue
sequential ramp, blue<->red diverging with a gray midpoint, recessive grid, 2px lines).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from shapely.geometry import shape

PROJECT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT / "data" / "processed"
EXTERNAL = PROJECT / "data" / "external"
ANALYSIS = PROJECT / "data" / "analysis"
CLASSES = ["car", "motorcycle", "bus", "truck"]

# --- palette (light mode, reference instance) ---
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
       "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)
DIV_CMAP = LinearSegmentedColormap.from_list("div_blue_red", ["#104281", "#3987e5", "#9ec5f4", "#f0efec",
                                                               "#f2a3a2", "#e34948", "#a32626"])
CLASS_COLORS = dict(zip(CLASSES, SERIES[:4]))


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10,
        "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "lines.linewidth": 2,
        "legend.frameon": False, "figure.dpi": 150, "axes.axisbelow": True,
    })


def save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def load_ok() -> pd.DataFrame:
    """Usable frames (status ok) with relative index and handy time columns."""
    a = pd.read_parquet(PROCESSED / "slot_analysis.parquet")
    ok = a[a["status"] == "ok"].copy()
    cam_mean = ok.groupby("camera_id")["total_vehicles"].transform("mean")
    ok["rel"] = ok["total_vehicles"] / cam_mean
    ok["hhmm"] = ok["time_slot"].dt.strftime("%H:%M")
    ok["day_type"] = np.where(ok["is_weekend"], "weekend", "weekday")
    ok["date"] = ok["time_slot"].dt.date
    return ok


def load_cameras() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "cameras_clean.parquet")


def district_shapes() -> list:
    feats = json.loads((EXTERNAL / "bangkok_districts.geojson").read_text())["features"]
    return [(f["properties"]["district_en"], shape(f["geometry"])) for f in feats]


def draw_districts(ax, xlim=(100.37, 100.66), ylim=(13.68, 13.84)):
    """District outlines as a recessive base map, zoomed to the cameras."""
    for _, geom in district_shapes():
        for poly in getattr(geom, "geoms", [geom]):
            x, y = poly.exterior.xy
            ax.fill(x, y, color="#f0efec", lw=0)
            ax.plot(x, y, color="#d6d5d0", lw=0.5)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect(1 / np.cos(np.radians(13.76)))
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def bootstrap_ci(values: np.ndarray, stat=np.mean, n: int = 2000, seed: int = 531) -> tuple:
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    boots = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def write_findings(out_dir: Path, findings: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "findings.json").write_text(json.dumps(findings, indent=2, ensure_ascii=False, default=str))
