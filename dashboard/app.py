"""Bangkok CCTV Traffic dashboard (2110531 DSDE project). Thai / English.

Reads only the files in dashboard/data/ (built by src/dashboard/build_dashboard_data.py).
Run locally:  dsde_project/.venv-dashboard/bin/streamlit run dsde_project/dashboard/app.py
"""
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
CLASSES = ["car", "motorcycle", "bus", "truck"]
# SEATS design system: Midnight, Brass, steel blue, Oxblood first (option A); traffic-level colours stay in LEVELS
SERIES = ["#1A2340", "#B8892F", "#6F86B8", "#8E2F2A", "#3E8E7E", "#9AA3B8", "#5A6072", "#D4AF6A"]
SEQ = ["#E6E9F2", "#C3CADD", "#9AA5C4", "#7080A8", "#4A5A85", "#2E3B63", "#1A2340"]
DIV = ["#1A2340", "#4A5A85", "#A3AECB", "#F2F4F8", "#D9A9A6", "#B05A54", "#8E2F2A"]
GRID = "#E4E7EF"
FONT, HEAD_FONT = "Plus Jakarta Sans, sans-serif", "Fraunces, serif"  # faces in .streamlit/config.toml

st.set_page_config(page_title="Bangkok CCTV Traffic", page_icon=":material/traffic:", layout="wide")

# ---------- language ----------
# "label: text" reads as bold label, lighter text: the body font has no 400 weight for Thai, so the contrast comes from
# a softer text colour plus a heavier, darker bold
st.markdown('<style>[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{color:#3C4254}'
            '[data-testid="stMarkdownContainer"] strong{font-weight:700;color:#11141C}</style>', unsafe_allow_html=True)
lang = st.sidebar.radio("ภาษา / Language", ["ไทย", "English"], horizontal=True, key="lang")
TH = lang == "ไทย"


def t(th: str, en: str) -> str:
    return th if TH else en


NAMES = {
    "weekday": ("วันธรรมดา", "weekday"), "weekend": ("วันหยุดสุดสัปดาห์", "weekend"),
    "car": ("รถยนต์", "car"), "motorcycle": ("รถจักรยานยนต์", "motorcycle"), "bus": ("รถบัส", "bus"),
    "truck": ("รถบรรทุก", "truck"),
    "none": ("ไม่มีฝน", "none"), "light": ("ฝนตกเล็กน้อย", "light"), "moderate": ("ฝนตกปานกลาง", "moderate"),
    "heavy": ("ฝนตกหนัก", "heavy"),
    "ok": ("ใช้ได้", "ok"), "missing": ("ไม่มีภาพ", "missing"), "blank": ("ภาพขาวล้วน", "blank"),
    "glitch": ("ภาพเสีย (glitch)", "glitch"), "test_pattern": ("ภาพแถบสีทดสอบ", "test pattern"),
    "busy": ("รถหนาแน่นผิดปกติ", "unusually busy"), "empty": ("รถโล่งผิดปกติ", "unusually empty"),
    "normal": ("ปกติ", "normal"),
}
CLUSTERS = {0: ("เน้นเดินทางไป-กลับงาน", "Pure commuter"), 1: ("พีคช่วงเย็น", "Evening peak"),
            2: ("หนาแน่นทั้งวัน", "All-day busy")}
TH_DAYS = ["จ.", "อ.", "พ.", "พฤ.", "ศ.", "ส.", "อา."]
TH_MONTHS = ["", "ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."]


def n(key: str) -> str:
    th, en = NAMES.get(key, (key, key))
    return t(th, en)


def cluster_name(c) -> str:
    return t(*CLUSTERS[int(c)]) if pd.notna(c) else ""


def day_label(d) -> str:
    d = pd.Timestamp(d)
    return f"{TH_DAYS[d.day_of_week]} {d.day}" if TH else d.strftime("%a %d")


def date_label(d) -> str:
    d = pd.Timestamp(d)
    return f"{TH_DAYS[d.day_of_week]} {d.day} {TH_MONTHS[d.month]}" if TH else d.strftime("%a %d %b")


CLASS_COLORS = {n(c): SERIES[i] for i, c in enumerate(CLASSES)}
DAY_TYPE_COLORS = {n("weekday"): SERIES[0], n("weekend"): SERIES[1]}
CLUSTER_COLORS = {cluster_name(i): SERIES[i] for i in range(3)}


# ---------- data ----------
@st.cache_data
def load(data_version: float):
    """data_version = newest modification time of the data files, so the cache refreshes after a rebuild."""
    slots = pd.read_parquet(DATA / "slots.parquet")
    slots["hhmm"] = slots["time_slot"].dt.strftime("%H:%M")
    slots["hour"] = slots["time_slot"].dt.hour
    slots["date"] = slots["time_slot"].dt.date
    slots["day_type"] = np.where(slots["is_weekend"], "weekend", "weekday")
    cams = pd.read_parquet(DATA / "cameras.parquet")
    traffy = pd.read_parquet(DATA / "traffy.parquet")
    geo = json.loads((DATA / "districts.geojson").read_text())
    tdir = DATA / "tables"
    tables = {p.stem: pd.read_csv(p) for p in tdir.glob("*.csv")}
    findings = {p.stem: json.loads(p.read_text()) for p in tdir.glob("*.json")}
    frames = pd.read_csv(DATA / "frames" / "index.csv", parse_dates=["time_slot"])
    anomalies = pd.read_csv(DATA / "anomalies" / "index.csv", parse_dates=["start", "end", "peak_time", "usual_time"])
    return slots, cams, traffy, geo, tables, findings, frames, anomalies


DATA_VERSION = max(f.stat().st_mtime for f in DATA.rglob("*.*"))
if st.session_state.get("data_version") != DATA_VERSION:
    # the other cached helpers take no arguments, so a data rebuild would not refresh them on its own
    st.cache_data.clear()
    st.session_state["data_version"] = DATA_VERSION
slots, cams, traffy, geo, tables, findings, frames, anomalies = load(DATA_VERSION)
ok = slots[slots["status"] == "ok"]
cams = cams.copy()
cams["cluster_name"] = cams["cluster"].map(cluster_name)
cams["district"] = cams["district_th"] if TH else cams["district_en"]
if TH:
    cams["label"] = cams["camera_id"].astype(str) + " · " + cams["name_th"]
else:
    cams["label"] = cams["camera_id"].astype(str) + " · " + cams["location_en"]


WINDOWS = {"am": ("07:00", "09:00"), "mid": ("11:00", "14:00"), "pm": ("16:30", "18:30"), "night": ("19:00", "21:00")}


@st.cache_data
def camera_windows() -> pd.DataFrame:
    """Weekday road fullness (occupancy) vs each camera's weekly average in four windows, and its fullest hour."""
    wd = ok[ok["day_type"] == "weekday"]
    out = pd.DataFrame({k: wd[wd["hhmm"].between(lo, hi)].groupby("camera_id")["occ_rel"].mean() for k, (lo, hi) in WINDOWS.items()})
    by_hour = wd.groupby(["camera_id", "hour"])["occ_rel"].mean().unstack()
    out["busiest_hour"] = by_hour.idxmax(axis=1)
    out["busiest_rel"] = by_hour.max(axis=1)
    return out.reset_index()


def style(fig, height=360, legend=True):
    # title on top, legend in its own row under it, then the plot
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=90 if legend else 60, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(size=13, family=FONT, color="#11141C"), hoverlabel=dict(font_size=12),
                      title=dict(y=0.98, yanchor="top", x=0, xanchor="left", font=dict(size=18, family=HEAD_FONT)), barcornerradius=6,
                      showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0, title=None))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def camera_map(df, color, title, color_kw, hover, height=560):
    fig = px.scatter_map(df, lat="latitude", lon="longitude", color=color, hover_name="label",
                         hover_data={c: True for c in hover} | {"latitude": False, "longitude": False},
                         zoom=11.2, center={"lat": 13.765, "lon": 100.53}, map_style="carto-positron", **color_kw)
    fig.update_traces(marker=dict(size=13))
    fig.update_layout(map_layers=[{"source": geo, "type": "line", "color": "#b9b8b2", "line": {"width": 0.6}}],
                      height=height, margin=dict(l=0, r=0, t=30, b=0), title=title,
                      legend=dict(orientation="h", y=1.02, x=0, title=None))
    return fig


# ---------- pages ----------
@st.cache_data
def hourly_grid():
    """City traffic for every day x hour (06-20): mean over cameras of each camera's occupancy vs its own average.
    Cells are put into the same four levels as the map, using percentiles of the week's cells (33/80/95).
    Cells with fewer than 50 cameras imaged are left empty (27 Aug morning outage)."""
    s = ok[ok["hour"] <= 20]
    per_cam = s.groupby(["camera_id", "date", "hour"])["occ_rel"].mean()
    cell = per_cam.groupby(["date", "hour"]).mean().unstack()
    cell = cell.where(per_cam.groupby(["date", "hour"]).size().unstack() >= 50)
    q = np.nanpercentile(cell.values, [33, 80, 95])
    level = pd.DataFrame(np.select([cell >= q[2], cell >= q[1], cell >= q[0]], [3, 2, 1], 0).astype(float),
                         index=cell.index, columns=cell.columns).where(cell.notna())
    return cell, level, q


@st.cache_data
def half_hour_rel() -> pd.DataFrame:
    """Equal-weighted city curve of how full the roads are (occupancy vs each camera's mean) per half hour,
    as a fraction of the weekday peak."""
    s = ok.assign(hh=ok["time_slot"].dt.floor("30min").dt.strftime("%H:%M"))
    c = s.groupby(["camera_id", "day_type", "hh"])["occ_rel"].mean().groupby(["day_type", "hh"]).mean().unstack(0)
    return c / c["weekday"].max()


def hero(title):
    # SEATS-style page header: Midnight panel, Champagne kicker, Fraunces title
    st.html('<div style="background:#1A2340;color:#FFFFFF;border-radius:28px;padding:30px 36px;margin:0 0 8px">'
            '<div style="font-size:13px;font-weight:700;letter-spacing:' + t("0.3px", "2.5px") + ';color:#D4AF6A">'
            + html.escape(t("กล้องจราจร กทม. 100 ตัว · 25–31 ส.ค.", "100 BMA TRAFFIC CAMERAS · 25–31 AUG")) + '</div>'
            '<h1 style="margin:10px 0 0;font-family:Fraunces,serif;font-weight:700;font-size:clamp(30px,4vw,44px);'
            'line-height:1.25;color:#FFFFFF">' + html.escape(title) + '</h1></div>')


BASIS_DOTS = {"green": "#0ca30c", "yellow": "#fab219", "orange": "#ec835a", "red": "#d03b3b", "gray": "#b9b8b2",
              "gold": "#B8892F", "navy": "#1A2340", "steel": "#6F86B8"}  # LEVELS colours, gold bars, cluster colours (SERIES)


def basis(th: str, en: str):
    """A collapsible card under an element: the principle and cut-offs behind its colours or numbers.
    Points are separated by " · " in the source text and shown one per line; **bold** and :colour[●] work."""
    def fmt(x: str) -> str:
        x = re.sub(r"\*\*(.+?)\*\*", r'<span style="font-weight:600">\1</span>', html.escape(x))
        return re.sub(r":(\w+)\[(.+?)\]", lambda m: f'<span style="color:{BASIS_DOTS.get(m[1], "inherit")}">{m[2]}</span>', x)
    # Streamlit styles <li> itself, so the size goes on each item
    items = "".join(f'<li style="font-size:11.5px;line-height:1.5;margin:0 0 1px;color:#6B7183">{fmt(x.strip())}</li>'
                    for x in t(th, en).split(" · ") if x.strip())
    # collapsed by default (<details>): the principle is there for readers who want it, without lengthening the page
    st.html('<details style="background:#F7F8FB;border:1px solid #EAECF2;border-left:3px solid #D4AF6A;border-radius:12px;'
            'padding:7px 16px;margin:0 0 16px;color:#6B7183;font-size:12px;font-weight:400;line-height:1.55">'
            '<summary style="cursor:pointer;font-size:13px;font-weight:600;letter-spacing:' + t("0.2px", "1.2px") + ';color:#A88A4D">'
            + html.escape(t("เกณฑ์ที่ใช้", "BASIS")) + '</summary>'
            f'<ul style="margin:6px 0 2px;padding-left:16px;font-weight:400">{items}</ul></details>')


def travel_cards(cards) -> str:
    """Advice cards: kicker, big headline, a half-hour timeline coloured from the city curve, time chips, a short note.
    card = dict(kicker, headline, curve (pd.Series hh -> fraction of peak) or None, red_at, chips [(ok?, text)], note, body)."""
    def timeline(c: pd.Series, red_at: float) -> str:
        col = lambda v: "#d03b3b" if v >= red_at else ("#fab219" if v >= 2 / 3 else "#0ca30c")  # noqa: E731
        cells = "".join(f'<div title="{hh}" style="flex:1;height:12px;background:{col(v)};opacity:{0.35 + 0.65 * min(v, 1):.2f}"></div>'
                        for hh, v in c.items())
        ticks = [hh for hh in c.index if hh.endswith(":00") and int(hh[:2]) % 3 == 0]
        lab = "".join(f'<span style="position:absolute;left:{100 * list(c.index).index(hh) / len(c):.1f}%;transform:translateX(-10%)">'
                      f'{hh}</span>' for hh in ticks)
        return (f'<div style="display:flex;gap:2px;border-radius:6px;overflow:hidden;margin:12px 0 4px">{cells}</div>'
                f'<div style="position:relative;height:16px;font-size:11px;color:#8A90A2">{lab}</div>')

    def chip(ok_: bool, text: str) -> str:
        fg, bg = ("#0B7A0B", "#E3F3E3") if ok_ else ("#B02A2A", "#FBE4E4")
        return (f'<span style="display:inline-block;background:{bg};color:{fg};border-radius:999px;padding:3px 11px;'
                f'margin:6px 6px 0 0;font-size:13px;font-weight:600">{"✓" if ok_ else "✕"} {html.escape(text)}</span>')

    items = []
    for c in cards:
        tl = timeline(c["curve"], c["red_at"]) if c.get("curve") is not None else ""
        body = c.get("body", "")
        items.append('<div class="tcard"><div class="tk">' + html.escape(c["kicker"]) + '</div>'
                     '<div class="th">' + html.escape(c["headline"]) + '</div>' + tl + body
                     + "".join(chip(o, x) for o, x in c.get("chips", []))
                     + (f'<div class="tn">{html.escape(c["note"])}</div>' if c.get("note") else "") + '</div>')
    return ("<style>.tcards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:4px 0 12px}"
            "@media (max-width:700px){.tcards{grid-template-columns:1fr}}"
            ".tcard{background:#F2F4F8;border:1.5px solid #E4E7EF;border-radius:24px;padding:18px 22px 16px;color:#11141C}"
            ".tk{font-size:15.5px;font-weight:600;color:#A88A4D}.th{font-size:21px;font-weight:700;color:#1A2340;margin-top:2px;line-height:1.35}"
            ".tn{font-size:12.5px;color:#6B7183;margin-top:10px;line-height:1.5}"
            ".tp{margin:10px 0 0;padding-left:18px;font-size:14px;line-height:1.7;color:#2B3142}</style>"
            f'<div class="tcards">{"".join(items)}</div>')


TH_DAY_FULL = ["จันทร์", "อังคาร", "พุธ", "พฤหัสบดี", "ศุกร์", "เสาร์", "อาทิตย์"]


MARKS = {"busy": ("▲", "รถหนาแน่นผิดปกติ", "unusually busy"), "empty": ("▼", "รถโล่งผิดปกติ", "unusually empty")}


def week_grid(level: pd.DataFrame, title: str | None = None, marks: dict | None = None) -> str:
    """Day x hour grid as rounded HTML cells in the map's level colours; weekend days in brass, gaps hatched.
    marks: {(date, hour): "busy" | "empty"} drawn as a symbol in the cell (unusual episodes)."""
    marks = marks or {}
    names = [t(th, en) for th, en, _, _ in LEVELS]
    hours = list(level.columns)
    head = '<div></div>' + "".join(f'<div class="wg-h">{hr:02d}</div>' for hr in hours)
    rows = ""
    for d, r in level.iterrows():
        d = pd.Timestamp(d)
        we = d.day_of_week >= 5
        lab = (f"{TH_DAY_FULL[d.day_of_week]} {d.day}" if TH else d.strftime("%A %d"))
        rows += f'<div class="wg-d{" wg-we" if we else ""}">{html.escape(lab)}</div>'
        for hr, v in r.items():
            mk = marks.get((d.date(), hr))
            tip = f"{lab} {hr:02d}:00 · " + (t("ไม่มีภาพ", "no image") if pd.isna(v) else names[int(v)]) \
                + (f" · {t(MARKS[mk][1], MARKS[mk][2])}" if mk else "")
            style_ = "wg-na" if pd.isna(v) else f'" style="background:{LEVELS[int(v)][2]}'
            rows += f'<div class="wg-c {style_}" title="{html.escape(tip)}">{MARKS[mk][0] if mk else ""}</div>'
    legend = "".join(f'<span class="wg-l"><i style="background:{c}"></i>{html.escape(t(th, en))}</span>' for th, en, c, _ in LEVELS) \
        + f'<span class="wg-l"><i class="wg-na"></i>{html.escape(t("ไม่มีภาพ", "no image"))}</span>' \
        + "".join(f'<span class="wg-l"><b>{MARKS[k][0]}</b>{html.escape(t(MARKS[k][1], MARKS[k][2]))}</span>'
                  for k in MARKS if k in set(marks.values()))
    title = title or t("ตารางการจราจรทั้งสัปดาห์ (ทุกชั่วโมง 06:00-20:00)", "The whole week, hour by hour (06:00-20:00)")
    n_cols = len(hours)
    return ("<style>.wg-wrap{overflow-x:auto;margin:6px 0 14px}"
            f".wg{{display:grid;grid-template-columns:118px repeat({n_cols},minmax(30px,1fr));gap:5px;min-width:640px;align-items:center}}"
            ".wg-h{font-size:12px;color:#8A90A2;text-align:center}"
            ".wg-d{font-size:13.5px;color:#2B3142;white-space:nowrap}.wg-we{color:#A88A4D;font-weight:600}"
            ".wg-c{height:30px;border-radius:8px;transition:transform .12s;display:flex;align-items:center;justify-content:center;"
            "font-size:13px;color:#11141C}.wg-c:hover{transform:scale(1.12);box-shadow:0 2px 8px rgba(0,0,0,.18)}"
            ".wg-na{background:repeating-linear-gradient(45deg,#ECEDF1 0 5px,#F7F8FB 5px 10px)}"
            ".wg-title{font-family:Fraunces,serif;font-size:18px;font-weight:700;color:#11141C;margin:8px 0 6px}"
            ".wg-leg{display:flex;flex-wrap:wrap;gap:14px;margin:0 0 12px;font-size:13px;color:#3C4254}"
            ".wg-l{display:inline-flex;align-items:center;gap:6px}.wg-l i{width:14px;height:14px;border-radius:4px;display:inline-block}</style>"
            f'<div class="wg-title">{html.escape(title)}</div>'
            f'<div class="wg-leg">{legend}</div><div class="wg-wrap"><div class="wg">{head}{rows}</div></div>')


def fact_tiles(facts) -> str:
    """Equal boxes with a brass edge: (label, big value, small line) each; 2 per row on phones."""
    return ("<style>.facts{display:grid;grid-template-columns:repeat(var(--n),minmax(0,1fr));gap:12px;margin:0 0 12px}"
            "@media (max-width:700px){.facts{grid-template-columns:repeat(2,minmax(0,1fr))}.fact-v{font-size:18px}}"
            ".fact{background:#F2F4F8;border:1.5px solid #E4E7EF;border-left:5px solid #D4AF6A;border-radius:18px;padding:14px 18px}"
            ".fact-k{font-size:13px;color:#5A6072}.fact-v{font-size:22px;font-weight:700;color:#1A2340;margin:2px 0;line-height:1.3}"
            f".fact-s{{font-size:13px;color:#5A6072}}</style><div class='facts' style='--n:{len(facts)}'>"
            + "".join(f"<div class='fact'><div class='fact-k'>{html.escape(k)}</div><div class='fact-v'>{html.escape(v)}</div>"
                      f"<div class='fact-s'>{html.escape(sub)}</div></div>" for k, v, sub in facts) + "</div>")


def page_overview():
    hero(t("การจราจรกรุงเทพฯ จากกล้อง CCTV 100 ตัว", "Bangkok traffic seen by 100 CCTV cameras"))
    facts = [(t("ช่วงข้อมูล", "Period"), t("25-31 ส.ค. 2026", "25-31 Aug 2026"), t("7 วัน", "7 days")),
             (t("ภาพจากกล้อง", "Camera frames"), t("ทุก 10 นาที", "every 10 minutes"), "06:10-21:00"),
             (t("รถที่นับได้", "Vehicles counted"), f"{int(ok['total_vehicles'].sum()):,}", t(f"คัน จาก {len(ok):,} ภาพ", f"in {len(ok):,} frames")),
             (t("โมเดลนับรถ", "Counting model"), "RF-DETR-Small", t("เทรนเอง", "trained by us"))]
    st.html(fact_tiles(facts))

    h = half_hour_rel()
    wd, we = h["weekday"], h["weekend"]
    end = lambda hh: (pd.Timestamp(f"2000-01-01 {hh}") + pd.Timedelta("30min")).strftime("%H:%M")  # noqa: E731
    am_peak, pm_peak = wd[:"09:30"].idxmax(), wd["15:00":].idxmax()
    pm_busy = wd["15:00":][wd["15:00":] >= 0.9 * wd[pm_peak]].index          # fullest stretch of the evening
    go_at = next(hh for hh in wd[pm_peak:].index if wd[hh] <= 2 / 3 * wd[pm_peak])  # clearly emptier
    am_busy = wd[:"09:30"][wd[:"09:30"] >= 0.9 * wd[am_peak]].index
    am_before = wd[:am_peak][wd[:am_peak] < 0.85 * wd[am_peak]].index[-1]     # last calm half hour before the peak
    am_after = next(hh for hh in wd[am_peak:].index if wd[hh] < 0.85 * wd[am_peak])
    we_busy = we[we >= 0.8 * we.max()].index
    top = cams.merge(camera_windows(), on="camera_id").sort_values("pm", ascending=False).head(3)
    top_names = top["name_th"] if TH else top["location_en"]

    st.subheader(t("ควรเดินทางเมื่อไหร่ เลี่ยงที่ไหน", "When to travel, where to avoid"))
    pm_win, am_win = f"{pm_busy[0]}-{end(pm_busy[-1])}", f"{am_busy[0]}-{end(am_busy[-1])}"
    we_win = f"{we_busy[0]}-{end(we_busy[-1])}"
    cards = [
        dict(kicker=t("เย็นวันธรรมดา", "Weekday evening"),
             headline=t(f"ออกก่อน {pm_busy[0]} หรือหลัง {go_at}", f"Leave before {pm_busy[0]} or after {go_at}"),
             curve=wd["15:00":] / wd.max(), red_at=0.9,
             chips=[(False, t(f"แน่นที่สุด {pm_win}", f"fullest {pm_win}")), (True, t(f"หลัง {go_at} โล่ง", f"clear after {go_at}"))],
             note=t(f"หนักสุดราว {pm_peak} และเป็นช่วงที่ถนนแน่นที่สุดของทั้งสัปดาห์",
                    f"worst around {pm_peak}, the fullest time of the whole week")),
        dict(kicker=t("เช้าวันธรรมดา", "Weekday morning"),
             headline=t(f"ออกก่อน {end(am_before)}", f"Leave before {end(am_before)}"),
             curve=wd[:"10:30"] / wd[:"10:30"].max(), red_at=0.9,
             chips=[(False, t(f"แน่น {am_win}", f"full {am_win}")), (True, t(f"หรือหลัง {am_after}", f"or after {am_after}"))],
             note=t("หลังช่วงเร่งด่วน ถนนแน่นปานกลางไปจนถึงบ่าย", "after the rush, roads stay moderately busy into the afternoon")),
        dict(kicker=t("วันหยุด", "Weekends"),
             headline=t("ออกช่วงเช้า ถนนโล่งกว่าวันธรรมดามาก", "Go in the morning, far emptier than weekdays"),
             curve=we / we.max(), red_at=0.8,
             chips=[(True, t(f"ก่อน {we_busy[0]} โล่ง", f"clear before {we_busy[0]}")), (False, t(f"แน่น {we_win}", f"full {we_win}"))],
             note=t("ไม่มีชั่วโมงเร่งด่วนตอนเช้า · สัปดาห์นี้บ่ายวันหยุดทั้งสองวันมีพายุ ช่วงบ่ายจึงแน่นนานกว่าปกติ",
                    "no morning rush · both weekend afternoons of this week had storms, so afternoons stayed full longer")),
        dict(kicker=t("เย็นวันธรรมดา: จุดที่ควรเลี่ยง", "Weekday evening: places to avoid"),
             headline=t("3 จุดที่ถนนแน่นขึ้นมากที่สุด", "The 3 places that fill up most"),
             body='<ul class="tp">' + "".join(f"<li>{html.escape(nm)}</li>" for nm in top_names) + "</ul>",
             chips=[(False, t(f"เลี่ยง {pm_win}", f"avoid {pm_win}"))],
             note=t("ถ้าต้องผ่าน ให้ผ่านก่อนหรือหลังช่วงนี้", "if you must pass, go before or after this window")),
    ]
    st.markdown(travel_cards(cards), unsafe_allow_html=True)
    basis("ความแน่นของถนน = รถทับพื้นที่ถนนในภาพกี่ส่วน (occupancy) หารด้วยค่าเฉลี่ยทั้งสัปดาห์ของจุดนั้น "
          "แล้วเฉลี่ยทุกจุดเท่ากันเป็นเส้นของทั้งเมืองทุกครึ่งชั่วโมง · ช่วงแน่นที่สุด = ครึ่งชั่วโมงที่แน่นอย่างน้อย 90% ของช่วงที่แน่นที่สุด "
          "(วันหยุดใช้ 80%) · ออกก่อน = ครึ่งชั่วโมงสุดท้ายที่ยังต่ำกว่า 85% ของพีคเช้า · โล่งลงชัดเจน = ความแน่นเหลือไม่ถึงสองในสามของพีค · "
          "จุดที่ควรเลี่ยง = 3 จุดที่ช่วง 16:30-18:30 วันธรรมดาแน่นกว่าค่าเฉลี่ยของตัวเองมากที่สุด · "
          "แถบเวลา: แต่ละช่อง = ครึ่งชั่วโมง เทียบกับช่วงที่แน่นที่สุดในแถบ :red[●] แดง = อย่างน้อย 90% (วันหยุด 80%) "
          ":yellow[●] เหลือง = สองในสามขึ้นไป :green[●] เขียว = ต่ำกว่าสองในสาม · สีเข้มขึ้นตามความแน่น",
          "road fullness = share of the road in frame covered by vehicles (occupancy) divided by that place's weekly average, "
          "then averaged over all places with equal weight into a city curve per half hour · fullest stretch = half hours at "
          "least 90% of the peak (80% at weekends) · leave before = the last half hour still below 85% of the morning peak · "
          "clearly emptier = under two thirds of the peak · places to avoid = the 3 places fullest at 16:30-18:30 on weekdays "
          "relative to their own average · timeline: each cell = half an hour against the fullest time in the strip, "
          ":red[●] red = at least 90% (weekends 80%), :yellow[●] yellow = two thirds or more, :green[●] green = below two "
          "thirds; darker = fuller")

    # day x hour grid in the map's four levels, drawn as styled HTML cells
    _, level, _ = hourly_grid()
    names = [t(th, en) for th, en, _, _ in LEVELS]
    colors = [c for _, _, c, _ in LEVELS]
    st.html(week_grid(level))
    basis("ค่าของแต่ละช่อง = ความแน่นของถนนทั้งเมืองในชั่วโมงนั้น (แต่ละจุดเทียบกับค่าเฉลี่ยของตัวเองก่อน "
          "ถนนกว้างกับถนนแคบจึงมีน้ำหนักเท่ากัน) แล้วเรียงทั้ง 105 ช่องของสัปดาห์จากโล่งไปแน่น · "
          ":green[●] โล่ง = 1 ใน 3 ที่โล่งที่สุด · :yellow[●] ปกติ = ถึงลำดับ 80% · :orange[●] หนาแน่น = 80-95% · "
          ":red[●] หนาแน่นมาก = 5% ที่แน่นที่สุด · :gray[○] เว้นว่างเมื่อมีภาพไม่ถึง 50 จุด (กล้องดับเช้า 27 ส.ค.)",
          "each cell = how full the city's roads are in that hour (each place first against its own average, so wide and "
          "narrow roads weigh the same), then all 105 cells of the week are ranked from empty to full · :green[●] light = "
          "the emptiest third · :yellow[●] normal = up to the 80th percentile · :orange[●] busy = 80th-95th · :red[●] very "
          "busy = the fullest 5% · :gray[○] blank when fewer than 50 places have an image (27 Aug morning outage)")

    # how full the roads are, by hour
    _, _, q = hourly_grid()
    for col, which in zip(st.columns(2), ["weekday", "weekend"]):
        per_cam = ok[(ok["day_type"] == which) & (ok["hour"] <= 20)].groupby(["camera_id", "hour"])
        bars = pd.DataFrame({"occ": 100 * per_cam["occ_smooth"].mean().groupby("hour").mean(),
                             "rel": per_cam["occ_rel"].mean().groupby("hour").mean()}).reset_index()
        bars["level"] = np.select([bars["rel"] >= q[2], bars["rel"] >= q[1], bars["rel"] >= q[0]], [3, 2, 1], 0)
        bars["level_name"] = bars["level"].map(lambda v: names[v])
        bars["hh"] = bars["hour"].map(lambda v: f"{v:02d}")
        fig = px.bar(bars, x="hh", y="occ", color="level_name", color_discrete_map=dict(zip(names, colors)),
                     category_orders={"level_name": names}, custom_data=["level_name"], text=bars["occ"].map(lambda v: f"{v:.0f}"),
                     labels={"occ": t("รถทับพื้นที่ถนน (%)", "road covered by vehicles (%)"), "hh": t("ชั่วโมง", "hour"), "level_name": ""})
        fig.update_traces(textposition="outside", hovertemplate="%{x}:00 · %{y:.0f}% · %{customdata[0]}<extra></extra>")
        fig = style(fig, 360).update_layout(
            title=t(f"ถนนแน่นแค่ไหน แต่ละชั่วโมง · {n(which)}", f"How full the roads are, by hour · {n(which)}"))
        fig.update_layout(yaxis=dict(range=[0, 25], autorange=False, ticksuffix="%"),  # same scale on both charts
                          xaxis=dict(type="category", categoryorder="array", categoryarray=sorted(bars["hh"])))
        col.plotly_chart(fig, width="stretch")
    basis("ความสูง = รถทับพื้นที่ถนนในภาพกี่ % (ค่าเฉลี่ย 30 นาที เฉลี่ยทุกจุดเท่ากัน) · ถนนที่รถติดเต็มทุกเลนวัดได้ราว 40% ไม่ถึง 100% "
          "เพราะนับเฉพาะครึ่งล่างของรถและมีช่องว่างระหว่างคัน ค่าเฉลี่ยทั้งเมืองจึงอยู่ราว 10-20% · "
          "สี = ระดับของชั่วโมงนั้น ใช้เกณฑ์เดียวกับตารางด้านบน (แต่ละจุดเทียบกับค่าเฉลี่ยของตัวเอง)",
          "height = % of the road in frame covered by vehicles (30-minute average, all places weighted equally) · a road "
          "queued in every lane reads about 40%, not 100%, because only the lower half of each vehicle counts and vehicles "
          "leave gaps, so the city average sits around 10-20% · colour = the level of that hour, same cuts as the grid "
          "above (each place against its own average)")

    with st.expander(t("ทำไมตัวเลขดูน้อย: ดูตัวอย่างการวัดจากภาพ", "Why the numbers look low: see how it is measured")):
        st.markdown(t(
            "ภาพด้านล่างเป็น**กล้องเดียวกัน** 3 ช่วงเวลา · :blue[ฟ้า] = พื้นที่ถนนที่โมเดลแยกถนนหาจากภาพ · "
            ":orange[ส้ม] = ส่วนของถนนที่รถทับ · ตัวเลข = ส้ม ÷ (ฟ้า + ส้ม)\n\n"
            "- **นับแค่ครึ่งล่างของรถ** ส่วนที่แตะพื้นถนน ไม่นับหลังคาที่บังถนนส่วนอื่นในภาพ\n"
            "- **มีช่องว่างระหว่างคันและระหว่างเลน** ถึงรถจะต่อคิวยาว ถนนก็ไม่ถูกทับเต็ม\n"
            "- **ถนนทั้งสองฝั่งนับรวมกัน** ฝั่งหนึ่งติด อีกฝั่งอาจวิ่งได้\n"
            "- **รถไกลกล้องตัวเล็ก** โมเดลจับได้ไม่ครบ\n\n"
            "ภาพขวาที่รถต่อคิวแน่นเกือบทุกเลนวัดได้ราว 40% ค่าเฉลี่ยทั้งเมือง 10-20% จึงไม่ได้แปลว่าถนนว่าง "
            "ตัวเลขนี้ใช้เทียบว่าช่วงไหนแน่นกว่าช่วงไหน",
            "The frames below are **one camera** at three times · :blue[blue] = road area found by the road segmentation "
            "model · :orange[orange] = road covered by vehicles · the number = orange ÷ (blue + orange)\n\n"
            "- **only the lower half of each vehicle counts**, the part on the road, not the roof hiding more road in the image\n"
            "- **gaps between vehicles and lanes**: even a long queue does not cover the whole road\n"
            "- **both directions count**: one side may be jammed while the other flows\n"
            "- **far vehicles are small** and the model misses some\n\n"
            "The right frame, queued in nearly every lane, reads about 40%, so a city average of 10-20% does not mean "
            "empty roads; the number is for comparing times with each other"))
        ex = pd.read_csv(DATA / "method" / "occupancy_examples.csv", parse_dates=["time_slot"])
        for col, r in zip(st.columns(3), ex.itertuples()):
            col.image(str(DATA / "method" / r.file), width="stretch",
                      caption=t(f"รถทับพื้นที่ถนน **{100 * r.occupancy:.0f}%** · {r.vehicles} คัน · {r.time_slot:%H:%M}",
                                f"road covered **{100 * r.occupancy:.0f}%** · {r.vehicles} vehicles · {r.time_slot:%H:%M}"))

    st.subheader(t("ข้อค้นพบอื่น", "Other findings"))
    st.markdown(t(
        "- **ฝน** ไม่ได้ทำให้ภาพดูรถหนาแน่นขึ้นอย่างชัดเจน\n"
        "- **กล้องเห็นรถหนาแน่นผิดปกติ 103 ครั้ง แต่มีคนแจ้ง Traffy Fondue แค่ 7 ครั้ง** กล้องช่วยเห็นปัญหาที่คนไม่ได้แจ้ง",
        "- **Rain** does not make roads look clearly more crowded.\n"
        "- **Cameras caught 103 unusual congestion episodes, but only 7 were reported on Traffy Fondue**: "
        "cameras see problems people don't report."))
    basis("ฝน: เทียบกล้องเดียวกัน ชั่วโมงเดียวกัน ประเภทวันเดียวกัน ตอนฝนตกกับไม่ตก (หน้าสภาพอากาศ) · รถหนาแน่นผิดปกติ: "
          "จำนวนรถสูงกว่าเวลาเดียวกันของวันอื่นอย่างชัดเจน นาน 20 นาทีขึ้นไป (หน้ารถหนาแน่นผิดปกติ) · ทั้งหน้านี้ไม่ได้วัดความเร็ว",
          "rain: the same camera, hour and day type with and without rain (weather page) · unusual congestion: clearly more "
          "vehicles than at the same time on other days, for 20 minutes or more (unusual congestion page) · nothing on this "
          "page measures speed")


# dot colours come from the theme (.streamlit/config.toml), matched to these hex values
LEVELS = [("โล่ง", "light", "#0ca30c", ":green[●]"), ("ปกติ", "normal", "#fab219", ":yellow[●]"),
          ("หนาแน่น", "busy", "#ec835a", ":orange[●]"), ("หนาแน่นมาก", "very busy", "#d03b3b", ":red[●]")]
NO_IMAGE_COLOR = "#b9b8b2"


def level_name(v) -> str:
    return t("ไม่มีภาพ", "no image") if pd.isna(v) else t(LEVELS[int(v)][0], LEVELS[int(v)][1])


def level_colors() -> dict:
    return {t(th, en): c for th, en, c, _ in LEVELS} | {t("ไม่มีภาพ", "no image"): NO_IMAGE_COLOR}


def classify(smooth: pd.Series, cam_ids: pd.Series) -> pd.Series:
    """Level from smoothed occupancy vs the camera's own week (thresholds p33/p80/p95 of occupancy)."""
    th = cams.set_index("camera_id")[["p33", "p80", "p95"]].reindex(cam_ids.values)
    sm = smooth.values
    lv = np.select([sm >= th["p95"].values, sm >= th["p80"].values, sm >= th["p33"].values], [3, 2, 1], 0).astype(float)
    lv[np.isnan(sm)] = np.nan
    return pd.Series(lv, index=smooth.index)


def levels_at(mode: str, day, hhmm: str) -> pd.DataFrame:
    """Level of every camera at one time: an actual day, or a typical weekday/weekend (mean of those days)."""
    if mode == "real":
        cur = slots[(slots["date"] == day) & (slots["hhmm"] == hhmm)][["camera_id", "smooth", "occ_smooth", "level", "total_vehicles"]]
    else:
        sub = slots[(slots["day_type"] == mode) & (slots["hhmm"] == hhmm)]
        cur = sub.groupby("camera_id").agg(smooth=("smooth", "mean"), occ_smooth=("occ_smooth", "mean"),
                                           total_vehicles=("total_vehicles", "mean")).reset_index()
        cur["level"] = classify(cur["occ_smooth"], cur["camera_id"])
    return cams.merge(cur, on="camera_id", how="left")


def window_levels(win: pd.DataFrame, key: str) -> pd.DataFrame:
    """Districts/roads (>= 3 cameras) x weekday time windows: mean over cameras of road fullness vs each camera's own
    average (camera_windows), put into levels with the week grid's cut-offs (hourly_grid), so both read the same."""
    q = hourly_grid()[2]
    g = win.dropna(subset=[key]).groupby(key).agg(n=("camera_id", "size"), **{k: (k, "mean") for k in WINDOWS}).query("n >= 3")
    for k in WINDOWS:
        g[k] = np.select([g[k] >= q[2], g[k] >= q[1], g[k] >= q[0]], [3, 2, 1], 0)
    return g.sort_values(["pm", "am"], ascending=False).rename_axis("name").reset_index()


ROAD_TH = {"Ratchadaphisek Road": "ถนนรัชดาภิเษก", "Phahon Yothin Road": "ถนนพหลโยธิน", "Lat Phrao Road": "ถนนลาดพร้าว",
           "Narathiwas Road": "ถนนนราธิวาสราชนครินทร์", "Phetchaburi Road": "ถนนเพชรบุรี"}  # roads with >= 3 cameras


def window_names() -> dict:
    return {"am": t("เช้า 07-09", "morning 07-09"), "mid": t("กลางวัน 11-14", "midday 11-14"),
            "pm": t("เย็น 16:30-18:30", "evening 16:30-18:30"), "night": t("กลางคืน 19-21", "night 19-21")}


def window_strip(w: pd.Series, cid: int) -> str:
    """One camera's four weekday windows as cards: level of the window (same cut-offs as the district table, i.e. the
    week grid's) and a half-hour strip inside it with the same cut-offs."""
    q = hourly_grid()[2]
    lv = lambda v: int(np.select([v >= q[2], v >= q[1], v >= q[0]], [3, 2, 1], 0))  # noqa: E731
    wd = ok[(ok["camera_id"] == cid) & (ok["day_type"] == "weekday")]
    hh = wd.groupby(wd["time_slot"].dt.floor("30min").dt.strftime("%H:%M"))["occ_rel"].mean()
    titles = {"am": t("เช้า", "Morning"), "mid": t("กลางวัน", "Midday"), "pm": t("เย็น", "Evening"), "night": t("กลางคืน", "Night")}
    cards = ""
    for k, (lo, hi) in WINDOWS.items():
        i = lv(w[k])
        name, col = t(LEVELS[i][0], LEVELS[i][1]), LEVELS[i][2]
        fg = "#2B1D00" if i in (1, 2) else "#FFFFFF"
        seg = hh[(hh.index >= lo) & (hh.index < hi)]
        bars = "".join(f'<div title="{h_} · {html.escape(t(LEVELS[lv(v)][0], LEVELS[lv(v)][1]))}" style="flex:1;height:10px;'
                       f'border-radius:4px;background:{LEVELS[lv(v)][2]}"></div>' for h_, v in seg.items())
        cards += (f'<div class="wc"><div class="wc-top" style="background:{col};color:{fg}">'
                  f'<div class="wc-t">{html.escape(titles[k])}</div><div class="wc-l">{html.escape(name)}</div></div>'
                  f'<div class="wc-b"><div class="wc-h">{lo}–{hi}</div><div class="wc-bars">{bars}</div>'
                  f'<div class="wc-s">{html.escape(t("ทุกครึ่งชั่วโมง", "every half hour"))}</div></div></div>')
    return ("<style>.wcs{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:2px 0 14px}"
            "@media (max-width:700px){.wcs{grid-template-columns:repeat(2,minmax(0,1fr))}}"
            ".wc{border:1.5px solid #E4E7EF;border-radius:18px;overflow:hidden;background:#FFFFFF}"
            ".wc-top{padding:12px 16px 10px}.wc-t{font-size:13.5px;font-weight:600;opacity:.85}"
            ".wc-l{font-size:24px;font-weight:700;line-height:1.3}"
            ".wc-b{padding:10px 16px 12px;background:#F7F8FB}.wc-h{font-size:13px;color:#3C4254;font-weight:600}"
            ".wc-bars{display:flex;gap:3px;margin:8px 0 4px}.wc-s{font-size:11.5px;color:#8A90A2}</style>"
            '<div style="font-family:Fraunces,serif;font-size:18px;font-weight:700;color:#11141C;margin:6px 0 8px">'
            + html.escape(t("วันธรรมดา จุดนี้แน่นแค่ไหนในแต่ละช่วง (วัดจากพื้นที่ถนนที่รถทับ)",
                            "Weekdays: how busy this place is in each window (from road covered)")) + '</div>'
            f'<div class="wcs">{cards}</div>')


def level_chips(counts: dict, n_na: int) -> str:
    """One row of pills: level colour, name and number of places."""
    pill = ('<span style="display:inline-flex;align-items:center;gap:8px;background:#F2F4F8;border:1px solid #E4E7EF;'
            'border-radius:999px;padding:6px 14px;font-size:14px;color:#2B3142">'
            '<i style="width:12px;height:12px;border-radius:50%;background:{c};display:inline-block"></i>{name}'
            '<b style="font-size:17px;color:#11141C">{k}</b>{unit}</span>')
    unit = t("จุด", "places")
    items = [pill.format(c=c, name=html.escape(t(th, en)), k=int(counts.get(float(i), 0)), unit=unit)
             for i, (th, en, c, _) in enumerate(LEVELS)]
    items.append(pill.format(c=NO_IMAGE_COLOR, name=html.escape(t("ไม่มีภาพ", "no image")), k=n_na, unit=unit))
    return f'<div style="display:flex;flex-wrap:wrap;gap:8px;margin:6px 0 4px">{"".join(items)}</div>'


def level_table(rows: pd.DataFrame, label: str, names: dict) -> str:
    """Districts/roads x time windows as coloured level cells (no numbers); rows = name, n, am, mid, pm, night (level 0-3)."""
    lv = [t(th, en) for th, en, _, _ in LEVELS]
    head = (f'<div class="lt-h lt-n">{html.escape(label)}</div><div class="lt-h">{html.escape(t("กล้อง", "cameras"))}</div>'
            + "".join(f'<div class="lt-h">{html.escape(names[k])}</div>' for k in WINDOWS))
    body = ""
    for _, r in rows.iterrows():
        body += f'<div class="lt-n">{html.escape(str(r["name"]))}</div><div class="lt-k">{int(r["n"])}</div>'
        for k in WINDOWS:
            i = int(round(r[k]))
            fg = "#2B1D00" if i in (1, 2) else "#FFFFFF"  # dark text on yellow/orange for contrast
            body += (f'<div class="lt-c" style="background:{LEVELS[i][2]};color:{fg}" title="{html.escape(str(r["name"]))} · '
                     f'{html.escape(names[k])} · {html.escape(lv[i])}">{html.escape(lv[i])}</div>')
    return ("<style>.lt-wrap{overflow-x:auto;margin:4px 0 12px}"
            ".lt{display:grid;grid-template-columns:minmax(150px,1.6fr) 60px repeat(4,minmax(96px,1fr));gap:5px;min-width:620px;align-items:center}"
            ".lt-h{font-size:12.5px;color:#8A90A2;text-align:center}.lt-h.lt-n{text-align:left}"
            ".lt-n{font-size:14px;color:#2B3142;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
            ".lt-k{font-size:13px;color:#8A90A2;text-align:center}"
            ".lt-c{height:32px;border-radius:8px;color:#FFFFFF;font-size:13px;font-weight:600;display:flex;align-items:center;"
            "justify-content:center}</style>"
            f'<div class="lt-wrap"><div class="lt">{head}{body}</div></div>')


def page_map():
    hero(t("แผนที่การจราจร", "Traffic map"))
    modes = {"real": t("วันและเวลาจริง", "Actual day and time"), "weekday": t("วันธรรมดาทั่วไป", "Typical weekday"),
             "weekend": t("วันหยุดทั่วไป", "Typical weekend")}
    f = st.columns([2.8, 1.3, 2])
    mode = f[0].radio(t("แสดง", "Show"), list(modes), format_func=modes.get, horizontal=True)
    days = sorted(slots["date"].unique())
    day = f[1].selectbox(t("วัน", "Day"), days, index=3, format_func=date_label, disabled=mode != "real")
    times = sorted(slots["hhmm"].unique())
    hhmm = f[2].select_slider(t("เวลา", "Time"), options=times, value="17:20")

    df = levels_at(mode, day, hhmm)
    df["level_name"] = df["level"].map(level_name)
    st.html(level_chips(df["level"].value_counts().to_dict(), int(df["level"].isna().sum())))

    usual = ok.groupby("camera_id")["occ_smooth"].mean()
    now_col, usual_col = t("รถทับพื้นที่ถนนตอนนี้", "road covered now"), t("ปกติของจุดนี้", "usual here")
    df[t("ระดับ", "level")] = df["level_name"]
    df[now_col] = (100 * df["occ_smooth"]).map(lambda v: "" if pd.isna(v) else f"{v:.0f}%")
    df[usual_col] = (100 * df["camera_id"].map(usual)).map(lambda v: f"{v:.0f}%")
    df[t("เขต", "district")] = df["district"]
    hover = [t("ระดับ", "level"), now_col, usual_col, t("เขต", "district")]
    when = f"{date_label(day)} {hhmm}" if mode == "real" else f"{modes[mode]} {hhmm}"
    order = [t(th_, en_) for th_, en_, _, _ in LEVELS] + [t("ไม่มีภาพ", "no image")]
    fig = camera_map(df, "level_name", when, dict(color_discrete_map=level_colors(), category_orders={"level_name": order}), hover)
    fig.update_layout(showlegend=False)  # the pills above are the legend
    st.plotly_chart(fig, width="stretch")
    st.caption(t("ขอบเขตเขต © OpenStreetMap contributors", "district outlines © OpenStreetMap contributors"))
    basis("สีของแต่ละจุด = ตอนนี้ถนนที่จุดนั้นเต็มแค่ไหน **เทียบกับทั้งสัปดาห์ของจุดนั้นเอง** (วัดจากรถทับพื้นที่ถนนในภาพ เฉลี่ย 30 นาที) "
          "· เรียงทุกช่วงเวลาของจุดนั้นจากโล่งไปแน่น แล้วแบ่งเป็น 4 กลุ่ม: · :green[●] โล่ง = 1 ใน 3 ที่โล่งที่สุด "
          "· :yellow[●] ปกติ = ช่วงกลาง · :orange[●] หนาแน่น = แน่นรองลงมา 15% · :red[●] หนาแน่นมาก = 5% ที่แน่นที่สุด (ราว 5 ชั่วโมงต่อสัปดาห์) "
          "· แดงจึงแปลว่า \"ช่วงที่แน่นที่สุดของที่นั่น\" ไม่ได้แปลว่าถนนนี้เต็มกว่าถนนอื่น "
          "· วัดว่ารถทับถนนมากแค่ไหน ไม่ได้วัดความเร็ว: \"หนาแน่นมาก\" ส่วนใหญ่เป็นรถต่อคิว แต่ไม่ได้ยืนยันว่ารถหยุดนิ่ง "
          "· ชี้ที่จุดเพื่อดูว่ารถทับพื้นที่ถนนกี่ % เทียบกับปกติของจุดนั้น (ถนนที่รถเต็มทุกเลนวัดได้ราว 40% ไม่ถึง 100%)",
          "each place's colour = how full its road is now **compared with that place's own week** (share of the road in frame "
          "covered by vehicles, 30-minute average) · all of that place's times are ranked from empty to full and split into "
          "4 groups: · :green[●] light = the emptiest third · :yellow[●] normal = the middle · :orange[●] busy = the next 15% "
          "· :red[●] very busy = the fullest 5% (about 5 hours a week) · so red means \"the fullest times of that place\", "
          "not that this road is fuller than others · it measures road covered, not speed: \"very busy\" is usually queues, "
          "but not proof of a standstill · hover a place to see the % of road covered next to its usual value (a road full "
          "in every lane reads about 40%, not 100%)")

    with st.expander(t("ดูแผนที่แบบเคลื่อนไหว: ระดับการจราจรเปลี่ยนไปอย่างไรตั้งแต่ 06:00 ถึง 21:00",
                         "Animated map: how traffic levels change from 06:00 to 21:00")):
        frames_ = []
        for tt in times:
            d_ = levels_at(mode, day, tt)[["camera_id", "label", "latitude", "longitude", "level"]]
            d_["hhmm"] = tt
            frames_.append(d_)
        anim = pd.concat(frames_, ignore_index=True)
        anim["color"] = anim["level"].map(lambda v: NO_IMAGE_COLOR if pd.isna(v) else LEVELS[int(v)][2])
        anim["level_name"] = anim["level"].map(level_name)
        fig = px.scatter_map(anim, lat="latitude", lon="longitude", color="color", color_discrete_map="identity",
                             animation_frame="hhmm", hover_name="label", hover_data={"level_name": True, "color": False,
                             "latitude": False, "longitude": False, "hhmm": False},
                             zoom=11.2, center={"lat": 13.765, "lon": 100.53}, map_style="carto-positron")
        fig.update_traces(marker=dict(size=12))
        fig.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
                          map_layers=[{"source": geo, "type": "line", "color": "#b9b8b2", "line": {"width": 0.6}}])
        st.caption(" · ".join(f"{icon} {t(th_, en_)}" for th_, en_, _, icon in LEVELS)
                   + t(" · เกณฑ์สีเดียวกับแผนที่ด้านบน · กด ▶ ใต้แผนที่ แผนที่จะเปลี่ยนทีละ 10 นาที (ใช้วันและโหมดเดียวกับแผนที่ด้านบน)",
                     " · same colour basis as the map above · press ▶ below the map to step through the day 10 minutes at a time "
                     "(same day and mode as the map above)"))
        st.plotly_chart(fig, width="stretch")

    st.divider()
    st.subheader(t("ลักษณะของแต่ละจุด", "What each location is like"))
    options = {"cluster": t("รูปแบบการจราจรรายวัน", "Daily traffic pattern"),
               "moto": t("สัดส่วนรถจักรยานยนต์", "Motorcycle share"),
               "anom": t("จำนวนครั้งที่รถหนาแน่นผิดปกติ", "Unusual congestion episodes"),
               "full": t("ถนนเต็มแค่ไหนตอนเย็นวันธรรมดา", "How full the road is on weekday evenings")}
    metric = st.selectbox(t("ระบายสีตาม", "Colour by"), list(options), format_func=options.get)
    df = cams.copy()
    col = {"cluster": t("รูปแบบ", "pattern"), "moto": t("% รถจักรยานยนต์", "motorcycle %"),
           "anom": t("รถหนาแน่นผิดปกติ (ครั้ง)", "busy episodes"), "full": t("% ถนนที่รถทับ ตอนเย็น", "% road covered, evening")}
    df[col["cluster"]] = df["cluster_name"]
    df[col["moto"]] = (100 * df["motorcycle_share"]).round(1)
    df[col["anom"]] = df["busy_episodes"]
    df[col["full"]] = (100 * df["camera_id"].map(tables["occupancy_cameras"].set_index("camera_id")["pm_occupancy"])).round(0)
    df[t("เขต", "district")] = df["district"]
    hover = [t("เขต", "district"), col["cluster"]]
    if metric == "cluster":
        kw = dict(color_discrete_map=CLUSTER_COLORS)
    else:
        kw = dict(color_continuous_scale=SEQ)
    st.plotly_chart(camera_map(df, col[metric], options[metric], kw, hover + [col[metric]], height=500), width="stretch")
    k = cams["cluster"].value_counts()
    basis(*{"cluster": (f":navy[●] เน้นไป-กลับงาน ({k.get(0, 0)} จุด) = ตอนเย็นแน่นขึ้นมากที่สุด กลางคืนและเช้าวันหยุดโล่งมาก ส่วนใหญ่อยู่ไกลรถไฟฟ้า "
                        f"· :gold[●] พีคช่วงเย็น ({k.get(1, 0)} จุด) = เช้ากับกลางวันพอๆ กัน ตอนเย็นแน่นขึ้นชัด กลางคืนยังมีรถมาก ส่วนใหญ่ใกล้รถไฟฟ้าและห้าง "
                        f"· :steel[●] หนาแน่นทั้งวัน ({k.get(2, 0)} จุด) = เช้า กลางวัน เย็น แน่นใกล้กัน ลดลงตอนกลางคืน "
                        "· วิธีจัดกลุ่ม: ดูรูปร่างของวันโดยเฉลี่ยจากจำนวนรถ (แต่ละชั่วโมงวันธรรมดาเทียบกับค่าเฉลี่ยของกล้อง และวันหยุดเทียบกับวันธรรมดา) "
                        "ไม่ใช่ว่ารถมากหรือน้อย แล้วใช้ k-means เลือกจำนวนกลุ่มจากคะแนน silhouette (ลอง 2-6 กลุ่ม) · กลุ่มต่อเนื่องกัน ไม่ได้แยกขาด",
                        f":navy[●] pure commuter ({k.get(0, 0)} places) = the evening rises the most, nights and weekend mornings are "
                        f"very quiet, mostly far from rail · :gold[●] evening peak ({k.get(1, 0)} places) = morning and midday alike, "
                        "clearly busier in the evening, still busy at night, mostly near rail and malls · "
                        f":steel[●] all-day busy ({k.get(2, 0)} places) = morning, midday and evening alike, quieter at night · "
                        "method: the shape of the average day from vehicle counts (each weekday hour vs the camera's average, and "
                        "weekends vs weekdays), not how many vehicles, grouped with k-means; the number of groups chosen by "
                        "silhouette score (2-6 tried) · the groups blend into each other"),
            "moto": ("รถจักรยานยนต์ ÷ รถทั้งหมดที่นับได้ทั้งสัปดาห์ของกล้องนั้น",
                     "motorcycles ÷ all vehicles counted at that camera over the week"),
            "anom": ("จำนวนครั้งใน 7 วันที่จำนวนรถสูงกว่าเวลาเดียวกันของวันอื่นอย่างชัดเจน (z ≥ 3 แบบทนทาน) นาน 20 นาทีขึ้นไป",
                     "episodes in 7 days with clearly more vehicles than at the same time on other days (robust z ≥ 3) for 20 minutes or more"),
            "full": ("ยิ่งเข้มยิ่งเต็ม = รถทับพื้นที่ถนนในภาพกี่ % เฉลี่ยช่วง 16:30-18:30 วันธรรมดา · พื้นที่ถนนของแต่ละกล้องหาจากภาพด้วยโมเดลแยกถนน "
                     "จึงเทียบข้ามถนนได้ ต่างจากแผนที่ด้านบนที่เทียบแต่ละจุดกับตัวเอง · ถนนที่รถเต็มทุกเลนวัดได้ราว 40% ไม่ถึง 100%",
                     "darker = fuller: % of the road in frame covered by vehicles, mean of weekday 16:30-18:30 · each camera's road "
                     "area comes from a road segmentation model, so roads can be compared, unlike the map above, which compares each "
                     "place with itself · a road full in every lane reads about 40%, not 100%")}[metric])

    full_every_evening()

    win = cams.merge(camera_windows(), on="camera_id")
    win["road_name"] = win["road"].map(lambda r: ROAD_TH.get(r, r) if TH else r)
    names = window_names()
    st.subheader(t("เขตไหนแน่นช่วงไหน (วันธรรมดา)", "Which districts are busy when (weekdays)"))
    win["district"] = win["district"].str.removeprefix("เขต")
    st.html(level_table(window_levels(win, "district"), t("เขต", "district"), names))
    st.subheader(t("ถนนไหนแน่นช่วงไหน (วันธรรมดา)", "Which roads are busy when (weekdays)"))
    st.html(level_table(window_levels(win, "road_name"), t("ถนน", "road"), names))
    basis("วันธรรมดา · ค่าของแต่ละช่อง = ความเต็มของถนน (รถทับพื้นที่ถนนในภาพกี่ส่วน) ในช่วงนั้น เทียบกับ**ค่าเฉลี่ยทั้งสัปดาห์ของกล้องตัวเอง** "
          "แล้วเฉลี่ยทุกกล้องในเขตหรือถนนนั้น · ใช้เกณฑ์เดียวกับตารางการจราจรทั้งสัปดาห์ในหน้าภาพรวม: เรียงทุกชั่วโมงของทั้งเมืองทั้งสัปดาห์จากโล่งไปแน่น "
          "· :green[●] โล่ง = 1 ใน 3 ที่โล่งที่สุด · :yellow[●] ปกติ = ถึงลำดับ 80% · :orange[●] หนาแน่น = 80-95% "
          "· :red[●] หนาแน่นมาก = แน่นเท่ากับ 5% ที่แน่นที่สุดของทั้งเมืองในสัปดาห์ · เรียงจากเขตหรือถนนที่แน่นที่สุดตอนเย็น "
          "· แสดงเฉพาะเขตหรือถนนที่มีกล้อง 3 ตัวขึ้นไป",
          "weekdays · each cell = how full the road is (share of the road in frame covered by vehicles) in that window "
          "compared with **each camera's own weekly average**, averaged over the cameras of the district or road · same "
          "cut-offs as the whole-week grid on the overview: every city hour of the week ranked from empty to full · "
          ":green[●] light = the emptiest third · :yellow[●] normal = up to the 80th percentile · :orange[●] busy = 80th-95th "
          "· :red[●] very busy = as full as the city's fullest 5% of the week · sorted by the fullest in the evening · only "
          "districts or roads with 3 or more cameras")


def page_camera():
    hero(t("สำรวจรายกล้อง", "Camera explorer"))
    order = cams.sort_values("camera_id")
    label = st.selectbox(t("กล้อง", "Camera"), order["label"], index=int(np.flatnonzero(order["camera_id"] == 170)[0]))
    cam = order[order["label"] == label].iloc[0]
    cid = int(cam["camera_id"])
    detail = cam["location_detail_en"] if pd.notna(cam["location_detail_en"]) else ""
    st.caption(t(f"{cam['district_th']} · สถานีรถไฟฟ้าที่ใกล้ที่สุด "
                 f"{cam['nearest_rail_name']} ({cam['nearest_rail_m']:.0f} ม.) · ภาพที่ใช้ได้ {cam['usable_frames']} ภาพ",
                 f"{cam['location_en']} · {detail} · district {cam['district_en']} · nearest rail station "
                 f"{cam['nearest_rail_name']} ({cam['nearest_rail_m']:.0f} m) · {cam['usable_frames']} usable frames"))
    w = camera_windows().set_index("camera_id").loc[cid]
    shape = {0: t("เย็นแน่นมาก กลางคืนโล่ง", "big evening rush, quiet nights"),
             1: t("แน่นขึ้นชัดตอนเย็น", "clearly busier in the evening"), 2: t("แน่นใกล้กันทั้งวัน", "similar all day")}
    st.html(fact_tiles([
        (t("รถต่อภาพ", "Vehicles per frame"), f"{cam['mean_count']:.1f}", t("คัน เฉลี่ยทั้งสัปดาห์", "mean over the week")),
        (t("รูปแบบรายวัน", "Daily pattern"), cam["cluster_name"], shape.get(int(cam["cluster"]), "")),
        (t("ชั่วโมงที่แน่นที่สุด", "Busiest hour"), f"{int(w['busiest_hour']):02d}:00", t("วันธรรมดา", "weekdays")),
        (t("รถจักรยานยนต์", "Motorcycles"), f"{100 * cam['motorcycle_share']:.0f}%", t("ของรถที่นับได้", "of vehicles counted")),
        (t("รถหนาแน่นผิดปกติ", "Unusual congestion"), t(f"{cam['busy_episodes']} ครั้ง", f"{cam['busy_episodes']} times"), t("ใน 7 วัน", "in 7 days"))]))
    st.html(window_strip(w, cid))
    basis("รถต่อภาพ = จำนวนรถในภาพเฉลี่ยทั้งสัปดาห์ (ขึ้นกับว่ากล้องเห็นถนนกว้างแค่ไหน) · รูปแบบรายวัน = กลุ่มจากรูปร่างของวันโดยเฉลี่ย (คำอธิบายแต่ละกลุ่มอยู่หน้าแผนที่) "
          "· ชั่วโมงที่แน่นที่สุด = ชั่วโมงในวันธรรมดาที่ถนนเต็มที่สุด (รถทับพื้นที่ถนนในภาพ) "
          "· การ์ด 4 ช่วง = ถนนเต็มแค่ไหนในช่วงนั้นเทียบกับค่าเฉลี่ยทั้งสัปดาห์ของจุดนี้ ตัดระดับด้วยเกณฑ์เดียวกับตารางเขตในหน้าแผนที่และตารางทั้งสัปดาห์ในหน้าภาพรวม "
          "แถบเล็กในการ์ด = ค่าเดียวกันทีละครึ่งชั่วโมง "
          "· รถหนาแน่นผิดปกติ = จำนวนรถสูงกว่าเวลาเดียวกันของวันอื่นอย่างชัดเจน (z ≥ 3 แบบทนทาน) นาน 20 นาทีขึ้นไป",
          "vehicles per frame = mean count over the week (depends on how much road the camera sees) · daily pattern = group "
          "from the shape of the average day (each group is described on the map page) · busiest hour = the weekday hour "
          "when the road is fullest (road in frame covered by vehicles) · the 4 windows = how full the road is in that window "
          "vs this place's weekly average, cut with the same cut-offs as the district table (map page) and the week grid "
          "(overview); the small strip in each card is the same per half hour · unusual congestion = clearly more vehicles than at the same time on other days (robust z ≥ 3) for 20 minutes or more")

    s = slots[slots["camera_id"] == cid]
    so = s[s["status"] == "ok"]
    left, right = st.columns([3, 2])
    with left:
        prof = so.groupby(["day_type", "hhmm"])["occ_smooth"].mean().mul(100).reset_index()
        prof["t"] = pd.to_datetime(prof["hhmm"], format="%H:%M")
        prof["day_type"] = prof["day_type"].map(n)
        fig = px.line(prof, x="t", y="occ_smooth", color="day_type", color_discrete_map=DAY_TYPE_COLORS,
                      labels={"t": "", "occ_smooth": t("รถทับพื้นที่ถนน (%)", "road covered (%)"), "day_type": ""})
        cuts = [0] + [100 * cam[p] for p in ["p33", "p80", "p95"]] + [max(prof["occ_smooth"].max(), 100 * cam["p95"]) * 1.15]
        for i in range(4):  # background = this place's level bands, as on the map
            fig.add_hrect(y0=cuts[i], y1=cuts[i + 1], fillcolor=LEVELS[i][2], opacity=0.13, line_width=0, layer="below")
        fig.update_xaxes(tickformat="%H:%M"); fig.update_traces(line_width=2.2, hovertemplate="%{x|%H:%M}: %{y:.0f}%")
        fig.update_yaxes(range=[0, cuts[-1]], ticksuffix="%")
        st.plotly_chart(style(fig, 330).update_layout(title=t("วันโดยเฉลี่ย: ถนนเต็มแค่ไหน", "Average day: how full the road is")), width="stretch")
    with right:
        mix = so[CLASSES].sum()
        names = [n(c_) for c_ in mix.index]
        fig = px.bar(x=mix.values, y=names, orientation="h", color=names, color_discrete_map=CLASS_COLORS,
                     labels={"x": t("จำนวนรถที่นับได้ (ทั้งสัปดาห์)", "vehicles counted (week)"), "y": ""},
                     text=[f"{100 * v / mix.sum():.0f}%" for v in mix.values])
        st.plotly_chart(style(fig, 330, legend=False).update_layout(title=t("สัดส่วนประเภทรถ", "Vehicle mix")), width="stretch")
    basis("วันโดยเฉลี่ย = รถทับพื้นที่ถนนในภาพกี่ % (เฉลี่ย 30 นาที) เฉลี่ยวันธรรมดา (5 วัน) และวันหยุด (2 วัน) แยกกัน "
          "· สีพื้นหลัง = เกณฑ์ระดับของจุดนี้ ชุดเดียวกับแผนที่ แบ่งที่ลำดับ 33%, 80% และ 95% ของทุกช่วงเวลาในสัปดาห์ของจุดนี้ "
          "· :green[●] โล่ง · :yellow[●] ปกติ · :orange[●] หนาแน่น · :red[●] หนาแน่นมาก "
          "· เส้นเป็นค่าเฉลี่ยหลายวัน จึงเข้าแถบแดงเฉพาะช่วงที่แน่นเกือบทุกวัน · ถนนที่รถเต็มทุกเลนวัดได้ราว 40% ไม่ถึง 100% "
          "· สัดส่วนประเภทรถ = รถที่โมเดลนับได้ทั้งสัปดาห์แยกตามประเภท (รถบัสและรถบรรทุกแม่นน้อยที่สุด)",
          "average day = % of the road in frame covered by vehicles (30-minute average), averaged over weekdays (5 days) and "
          "weekends (2) separately · background = this place's level cut-offs, the same as the map, cut at the 33rd, 80th and "
          "95th percentiles of all of this place's times in the week · :green[●] light · :yellow[●] normal · :orange[●] busy · "
          ":red[●] very busy · the line averages several days, so it enters the red band only where it is full on almost "
          "every day · a road full in every lane reads about 40%, not 100% · vehicle mix = vehicles "
          "counted over the week by type (bus and truck are the least accurate classes)")

    # usual = median of the other days of the same type at the same time (leave-one-day-out, as in analysis H)
    s = s.sort_values("time_slot").copy()
    s["usual"] = np.nan
    for _, sub in s.groupby("day_type"):
        piv = sub.pivot_table(index="date", columns="hhmm", values="smooth")
        for d in piv.index:
            idx = sub.index[sub["date"] == d]
            if len(piv) > 1:
                s.loc[idx, "usual"] = sub.loc[idx, "hhmm"].map(piv.drop(index=d).median()).values
    h = s[s["hour"] <= 20]
    occ_h = h.groupby(["date", "hour"])["occ_smooth"].mean()
    lv = classify(occ_h, pd.Series(cid, index=occ_h.index)).unstack()
    ep = tables["episodes"]
    ep = ep[ep["camera_id"] == cid].assign(start=lambda d: pd.to_datetime(d["start"]), end=lambda d: pd.to_datetime(d["end"]))
    marks = {}
    for e in ep.itertuples():
        for ts in pd.date_range(e.start.floor("h"), e.end, freq="h"):
            marks[(ts.date(), ts.hour)] = e.kind
    st.html(week_grid(lv, t(f"ทั้งสัปดาห์ของกล้อง {cam['label']} (ทุกชั่วโมง 06:00-20:00)", f"The whole week at camera {cam['label']} (hour by hour, 06:00-20:00)"), marks))

    if len(ep):
        cards = ""
        for e in ep.sort_values("start").itertuples():
            w_ = s[(s["time_slot"] >= e.start) & (s["time_slot"] <= e.end)]
            busy = e.kind == "busy"
            mins = int((e.end - e.start) / pd.Timedelta("1min")) + 10
            nums = t(f"รถราว {w_['smooth'].mean():.0f} คัน (ปกติ {w_['usual'].mean():.0f})",
                     f"about {w_['smooth'].mean():.0f} vehicles (usual {w_['usual'].mean():.0f})")
            rep_ = t(" · มีคนแจ้งใน Traffy แถวนั้น", " · reported on Traffy nearby") if busy and e.report_nearby else ""
            col = LEVELS[2][2] if busy else LEVELS[0][2]
            cards += (f'<div class="ep" style="border-left-color:{col}"><div class="ep-k" style="color:{col}">'
                      f'{MARKS[e.kind][0]} {html.escape(t(MARKS[e.kind][1], MARKS[e.kind][2]))}</div>'
                      f'<div class="ep-t">{html.escape(date_label(e.start))} {e.start:%H:%M}–{e.end + pd.Timedelta("10min"):%H:%M}</div>'
                      f'<div class="ep-s">{html.escape(nums)} · {html.escape(t(f"นาน {mins} นาที", f"{mins} minutes"))}{html.escape(rep_)}</div></div>')
        st.html("<style>.eps{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:10px;margin:0 0 12px}"
                ".ep{background:#F7F8FB;border:1.5px solid #E4E7EF;border-left:5px solid;border-radius:14px;padding:10px 14px}"
                ".ep-k{font-size:12.5px;font-weight:700}.ep-t{font-size:16px;font-weight:700;color:#1A2340;margin:2px 0}"
                ".ep-s{font-size:12.5px;color:#5A6072;line-height:1.5}</style>"
                f'<div style="font-size:14px;font-weight:600;color:#2B3142;margin:4px 0 8px">'
                f'{html.escape(t(f"เหตุผิดปกติของกล้อง {cid}", f"Unusual episodes at camera {cid}"))}</div><div class="eps">{cards}</div>')
    else:
        st.caption(t("สัปดาห์นี้ไม่มีเหตุผิดปกติที่จุดนี้", "No unusual episodes at this place this week"))
    basis("สีของแต่ละช่อง = ถนนเต็มแค่ไหนในชั่วโมงนั้น (รถทับพื้นที่ถนนในภาพ เฉลี่ยทั้งชั่วโมง) เทียบกับ**ทั้งสัปดาห์ของจุดนี้เอง** เกณฑ์เดียวกับแผนที่ "
          "· :green[●] โล่ง · :yellow[●] ปกติ · :orange[●] หนาแน่น · :red[●] หนาแน่นมาก "
          "· ▲ / ▼ = ชั่วโมงที่มีเหตุรถหนาแน่นหรือโล่งผิดปกติ: จำนวนรถเฉลี่ย 30 นาทีสูงหรือต่ำกว่า \"ปกติของเวลานี้\" มาก "
          "(ห่างตั้งแต่ 3 เท่าของความแกว่งปกติของกล้องนี้) ต่อเนื่อง 20 นาทีขึ้นไป "
          "· ปกติของเวลานี้ = ค่ากลางของวันอื่นประเภทเดียวกัน (วันธรรมดาเทียบวันธรรมดา วันหยุดเทียบวันหยุด) ณ เวลาเดียวกัน ไม่นับวันนั้นเอง "
          "· เหตุผิดปกติใช้จำนวนรถ (การวิเคราะห์ H) สีช่องใช้พื้นที่ถนน ช่องที่มี ▲ จึงไม่จำเป็นต้องเป็นสีแดง: แดงคือแน่นที่สุดของสัปดาห์ ▲ คือแน่นกว่าปกติของเวลานั้น",
          "cell colour = how full the road is in that hour (road in frame covered by vehicles, hourly mean) compared with "
          "**this place's own week**, same cut-offs as the map · :green[●] light · :yellow[●] normal · :orange[●] busy · "
          ":red[●] very busy · ▲ / ▼ = hours with an unusually busy or empty episode: the 30-minute vehicle count far above or "
          "below \"usual at this time\" (at least 3 times this camera's normal spread) for 20 minutes or more · usual at this "
          "time = median of the other days of the same type (weekdays vs weekdays, weekends vs weekends) at the same time, "
          "leaving that day out · episodes use vehicle counts (analysis H), cell colours use road covered, so a ▲ cell need "
          "not be red: red is the fullest of the week, ▲ is fuller than usual for that time")

    st.subheader(t("ภาพตัวอย่าง (กรอบจากโมเดลนับรถของเรา)", "Sample frames (boxes from our counting model)"))
    fr_all = frames[frames["camera_id"] == cid]
    day_opts = sorted(fr_all["day"].unique())

    def day_option(d: str) -> str:
        return date_label(d) + (t(" · วันหยุด", " · weekend") if pd.Timestamp(d).day_of_week >= 5 else "")
    default = day_opts.index("2026-08-26") if "2026-08-26" in day_opts else 0
    pick = st.selectbox(t("เลือกวัน", "Day"), day_opts, index=default, format_func=day_option)
    box = {"car": "#2A78D6", "motorcycle": "#EB6834", "bus": "#1BAF7A", "truck": "#EDA100"}  # BOX_COLORS in build_dashboard_data.py
    st.html('<div style="display:flex;flex-wrap:wrap;gap:14px;align-items:center;font-size:13px;color:#3C4254;margin:0 0 8px">'
            + "".join(f'<span style="display:inline-flex;align-items:center;gap:6px"><i style="width:14px;height:14px;'
                      f'border:2.5px solid {c};border-radius:3px;display:inline-block"></i>{html.escape(n(k))}</span>' for k, c in box.items())
            + f'<span style="color:#8A90A2">{html.escape(t("ใช้ภาพที่ใกล้เวลาที่สุดภายใน ±30 นาที", "nearest usable frame within ±30 minutes"))}</span></div>')
    fr = fr_all[fr_all["day"] == pick].set_index("target_time")
    cols = st.columns(4)
    for col, tt in zip(cols, ["08:00", "12:00", "17:20", "20:00"]):
        if tt not in fr.index:
            col.info(t(f"{tt}: ไม่มีภาพที่ใช้ได้", f"{tt}: no usable frame"))
            continue
        r = fr.loc[tt]
        col.image(str(DATA / "frames" / r["file"]), width="stretch",
                  caption=t(f"{r['time_slot']:%H:%M} · {r['total']} คัน (รถยนต์ {r['car']}, รถจักรยานยนต์ {r['motorcycle']}, รถบัส {r['bus']}, รถบรรทุก {r['truck']})",
                            f"{r['time_slot']:%H:%M} · {r['total']} vehicles (car {r['car']}, moto {r['motorcycle']}, bus {r['bus']}, truck {r['truck']})"))


def page_weather():
    hero(t("สภาพอากาศและฝน", "Weather and rain"))
    hourly = slots.assign(hour_ts=slots["time_slot"].dt.floor("h")).drop_duplicates(["camera_id", "hour_ts"])
    daily_rain = (hourly.groupby("date")["precip_mm"].sum() / slots["camera_id"].nunique()).reset_index(name="rain_mm")
    daily_rain["day"] = daily_rain["date"].map(day_label)
    fl = traffy[traffy["category"] == "flooding"].copy()
    fl["date"] = fl["timestamp"].dt.date
    daily_fl = fl.groupby("date").size().reindex(daily_rain["date"]).fillna(0).reset_index(name="flooding_reports")
    daily_fl["day"] = daily_fl["date"].map(day_label)
    la1, lo1 = np.radians(cams["latitude"].values)[:, None], np.radians(cams["longitude"].values)[:, None]
    la2, lo2 = np.radians(fl["lat"].values), np.radians(fl["lon"].values)
    hav = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    near = 6_371_000 * 2 * np.arcsin(np.sqrt(hav)) <= 1000  # camera x flooding report within 1 km
    # where people reported flooding: report density on the map, cameras on top
    def report_map(rep: pd.DataFrame, scale: list, title: str):
        fig = go.Figure([
            go.Densitymap(lat=rep["lat"], lon=rep["lon"], radius=22, showscale=False, opacity=0.75, hoverinfo="skip",
                          colorscale=scale),
            go.Scattermap(lat=cams["latitude"], lon=cams["longitude"], mode="markers", name=t("กล้อง", "camera"),
                          marker=dict(size=9, color="#1A2340"), text=cams["label"], hovertemplate="%{text}<extra></extra>",
                          below="")])  # on top of the base map's road and label layers
        fig.update_layout(map=dict(style="carto-positron", zoom=10.2, center={"lat": 13.76, "lon": 100.54}),
                          map_layers=[{"source": geo, "type": "line", "color": "#b9b8b2", "line": {"width": 0.6}}],
                          height=460, margin=dict(l=0, r=0, t=40, b=0), showlegend=False,
                          title=dict(text=title, x=0, font=dict(size=17, family=HEAD_FONT)))
        return fig

    # traffic-jam reports have their own density map on the unusual-congestion page (analysis J)
    st.plotly_chart(report_map(fl, [[0, "rgba(42,120,214,0)"], [0.2, "rgba(42,120,214,0.35)"], [1, "#0B3F86"]],
                               t(f"เรื่องร้องเรียนน้ำท่วม ({len(fl)} เรื่อง)", f"Flooding reports ({len(fl)})")),
                    width="stretch", config={"scrollZoom": False})
    basis(f"สี = ความหนาแน่นของเรื่องร้องเรียนน้ำท่วมใน Traffy Fondue ใน 7 วัน ยิ่งเข้มยิ่งมีคนแจ้งมากในบริเวณนั้น "
          "(แต่ละเรื่องกระจายสีออกรอบตำแหน่งที่แจ้ง แล้วรวมกัน) · จุดน้ำเงินเข้ม = ตำแหน่งกล้อง "
          "· จัดเป็นน้ำท่วมจากคำสำคัญในข้อความ (เช่น น้ำท่วม น้ำขัง) "
          f"· เรื่องส่วนใหญ่อยู่ไกลกล้อง: {int(near.any(axis=0).sum())} จาก {len(fl)} เรื่องอยู่ห่างกล้องไม่เกิน 1 กม. "
          "· มีคนแจ้ง = มีน้ำท่วมแถวนั้น ไม่มีคนแจ้งไม่ได้แปลว่าไม่ท่วม · แผนที่เรื่องร้องเรียนรถติดอยู่หน้ารถหนาแน่นผิดปกติ",
          f"colour = density of Traffy Fondue flooding reports over the 7 days, darker = more reports in that area (each "
          "report spreads colour around where it was made, and they add up) · dark dots = cameras · flooding from keywords "
          f"in the text (e.g. flood, standing water) · most reports are far from a camera: {int(near.any(axis=0).sum())} of "
          f"the {len(fl)} are within 1 km of one · a report means flooding nearby; no report does not mean no flooding · "
          "the traffic-jam report map is on the unusual congestion page")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(daily_rain, x="day", y="rain_mm", text_auto=".1f", color_discrete_sequence=[SERIES[0]],
                     labels={"rain_mm": t("ปริมาณฝนต่อจุดกล้อง (มม./วัน)", "rain per camera location (mm/day)"), "day": ""})
        st.plotly_chart(style(fig, 320, False).update_layout(title=t("ปริมาณฝนรายวัน", "Rain per day")), width="stretch")
    with c2:
        fig = px.bar(daily_fl, x="day", y="flooding_reports", text_auto=True, color_discrete_sequence=[SERIES[2]],
                     labels={"flooding_reports": t("เรื่องร้องเรียนน้ำท่วม", "citizen flooding reports"), "day": ""})
        st.plotly_chart(style(fig, 320, False).update_layout(title=t("เรื่องร้องเรียนน้ำท่วมรายวัน", "Flooding reports per day")),
                        width="stretch")
    r = float(np.corrcoef(daily_rain["rain_mm"], daily_fl["flooding_reports"])[0, 1])
    st.html('<div style="border-left:4px solid #D4AF6A;background:#F7F8FB;border-radius:12px;padding:12px 18px;margin:4px 0 12px;'
            'font-size:17px;font-weight:600;color:#1A2340;line-height:1.5">'
            + html.escape(t(f"วันที่ฝนตกมาก คนแจ้งน้ำท่วมมากตาม (r = {r:.2f}) ข้อมูลสองแหล่งที่ไม่เกี่ยวกันบอกเรื่องเดียวกัน",
                            f"On rainier days more people report flooding (r = {r:.2f}): two unrelated sources tell the same story"))
            + '</div>')
    basis("ฝนรายวัน = ปริมาณฝนรายชั่วโมงจากแบบจำลองสภาพอากาศ Open-Meteo (ค่าประมาณ ความละเอียดราว 8 กม.) ณ ตำแหน่งกล้อง รวมทั้งวัน แล้วเฉลี่ยทุกกล้อง · "
          "เรื่องร้องเรียนน้ำท่วม = เรื่องที่ประชาชนแจ้งใน Traffy Fondue ที่จัดเป็นน้ำท่วมด้วยคำสำคัญ (เช่น น้ำท่วม น้ำขัง) · "
          "r = สหสัมพันธ์ของ 7 วัน (1 = ขึ้นลงพร้อมกันทุกวัน, 0 = ไม่เกี่ยวกัน)",
          "daily rain = hourly rain from the Open-Meteo weather model (an estimate on a grid of about 8 km) at each camera, "
          "summed over the day and averaged over cameras · flooding reports = citizen reports on Traffy Fondue put in the "
          "flooding category by keywords (e.g. flood, standing water) · r = correlation over 7 days (1 = rise and fall "
          "together every day, 0 = unrelated)")

    # effects are % vs dry at the same camera, hour and day type (analysis D on occupancy); shown on the dry mean as % of road
    e = tables["rain_effect_occupancy"]
    e = e[e["sample"] == "all hours"].set_index("rain_level")
    D = findings["D_findings"]
    base = 100 * D["occupancy_dry_mean"]
    rows = [("none", base, base, base, int((ok["rain_level"] == "none").sum()))]
    rows += [(lv, base * (1 + r.effect_pct / 100), base * (1 + r.ci_lo / 100), base * (1 + r.ci_hi / 100), r.n_slots)
             for lv, r in e.iterrows()]
    b = pd.DataFrame(rows, columns=["lv", "occ", "lo", "hi", "n"])
    rain_names = {"none": t("ไม่มีฝน", "no rain"), "light": t("ฝนตกเล็กน้อย\n(< 2.5 มม./ชม.)", "light\n(< 2.5 mm/h)"),
                  "moderate": t("ฝนตกปานกลาง\n(2.5-7.6 มม./ชม.)", "moderate\n(2.5-7.6 mm/h)"),
                  "heavy": t("ฝนตกหนัก\n(≥ 7.6 มม./ชม.)", "heavy\n(≥ 7.6 mm/h)")}
    b["name"] = b["lv"].map(rain_names).str.replace("\n", "<br>")
    b["label"] = [f"{v:.1f}%" for v in b["occ"]]
    bi = b.set_index("lv")
    heavy, light, mod = bi.loc["heavy"], bi.loc["light"], bi.loc["moderate"]

    st.divider()
    st.subheader(t("ฝนตกแล้วรถหนาแน่นขึ้นไหม", "Does rain make traffic denser?"))
    fig = go.Figure(go.Bar(x=b["name"], y=b["occ"], text=b["label"], textposition="inside", insidetextanchor="start",
                           textfont=dict(color="#FFFFFF", size=14),
                           marker_color=[SERIES[0] if lv == "none" else "#9AA5C4" for lv in b["lv"]],
                           error_y=dict(type="data", symmetric=False, array=b["hi"] - b["occ"], arrayminus=b["occ"] - b["lo"],
                                        color="#52514e", thickness=1.2, width=6),
                           customdata=np.stack([b["n"], b["lo"], b["hi"]], axis=1),
                           hovertemplate="%{x}<br>" + t("รถทับพื้นที่ถนน", "road covered") + " %{y:.1f}%"
                                         + "<br>" + t("ค่าจริงน่าจะอยู่ระหว่าง", "likely between") + " %{customdata[1]:.1f}-%{customdata[2]:.1f}%"
                                         + "<br>%{customdata[0]:,} " + t("ภาพ", "frames") + "<extra></extra>"))
    fig.update_yaxes(title=t("รถทับพื้นที่ถนนในภาพ (%)", "road in frame covered by vehicles (%)"), ticksuffix="%",
                     range=[0, b["hi"].max() * 1.25])
    st.plotly_chart(style(fig, 380, False).update_layout(
        title=t("ถนนเต็มแค่ไหนตอนฝนตก เทียบกับตอนไม่มีฝน", "How full the road is when it rains vs when it is dry")), width="stretch")
    cnt = tables["rain_effect"].query("sample == 'all hours'").set_index("rain_level")["effect_pct"]
    base_cnt = ok.loc[ok["rain_level"] == "none", "total_vehicles"].mean() * cnt["heavy"] / 100
    basis("ความสูง = รถทับพื้นที่ถนนในภาพกี่ % (พื้นที่ถนนของแต่ละกล้องหาจากภาพด้วยโมเดลแยกถนน) · ระดับฝนตามปริมาณฝนรายชั่วโมงจากแบบจำลอง "
          "(เล็กน้อย < 2.5, ปานกลาง 2.5-7.6, หนัก ≥ 7.6 มม./ชม.) · เทียบตอนฝนตกกับไม่ตก**ที่กล้องเดียวกัน ชั่วโมงเดียวกัน ประเภทวันเดียวกัน** "
          "เพื่อไม่ให้ผลของเวลาและมุมกล้องมาปน แล้วแสดงบนค่าเฉลี่ยตอนไม่มีฝน · เส้นดำ = ช่วงความเชื่อมั่น 95% จากการสุ่มซ้ำทีละกล้อง-วัน "
          "ถ้าเส้นคลุมระดับ \"ไม่มีฝน\" แปลว่ายังสรุปไม่ได้ว่าต่างกัน · นับเป็นจำนวนรถแทนก็ได้คำตอบเดียวกัน "
          f"(ฝนตกหนักรถมากขึ้นราว {base_cnt:.1f} คันต่อภาพ ไม่แน่ชัดเช่นกัน) · ถนนที่รถเต็มทุกเลนวัดได้ราว 40% ไม่ถึง 100%",
          "height = % of the road in frame covered by vehicles (each camera's road area found by a road segmentation model) · "
          "rain levels from the model's hourly rain (light < 2.5, moderate 2.5-7.6, heavy ≥ 7.6 mm/h) · rainy vs dry is "
          "compared **at the same camera, hour and day type**, so time of day and camera view do not leak in, and shown on "
          "the dry mean · black line = 95% interval from resampling camera-days; if it covers the \"no rain\" level, there "
          f"is no clear difference · counting vehicles instead gives the same answer (heavy rain about {base_cnt:.1f} more "
          "vehicles per frame, also uncertain) · a road full in every lane reads about 40%, not 100%")
    st.html('<div style="background:#1A2340;color:#FFFFFF;border-radius:24px;padding:22px 26px;margin:0 0 14px">'
            f'<div style="font-size:14px;font-weight:600;color:#D4AF6A">{html.escape(t("คำตอบ", "Answer"))}</div>'
            f'<div style="font-family:Fraunces,serif;font-size:30px;font-weight:700;margin:2px 0 10px">{html.escape(t("แทบไม่เปลี่ยน", "Barely"))}</div>'
            '<div style="font-size:15px;line-height:1.7;color:#E6E9F2">'
            + html.escape(t(f"ไม่มีฝน: รถทับพื้นที่ถนนราว {base:.0f}% · ฝนตกเล็กน้อยหรือปานกลาง: เท่าเดิม ({light['occ']:.1f}% และ {mod['occ']:.1f}%)",
                            f"No rain: vehicles cover about {base:.0f}% of the road · light or moderate rain: the same "
                            f"({light['occ']:.1f}% and {mod['occ']:.1f}%)")) + '<br>'
            + html.escape(t(f"ฝนตกหนัก: {heavy['occ']:.1f}% แน่นขึ้นเล็กน้อย แต่ยังไม่แน่ชัด เพราะฝนตกหนักมีแค่ {heavy['n']:,} ภาพ",
                            f"Heavy rain: {heavy['occ']:.1f}%, a little fuller, but uncertain: only {heavy['n']:,} frames had heavy rain"))
            + '</div></div>')
    hv = ok.loc[ok["rain_level"] == "heavy", "date"].value_counts()
    top_n, top_day = int(hv.iloc[0]), date_label(hv.index[0])
    st.html(travel_cards([
        dict(kicker=t("ทำไมฝนไม่ค่อยเปลี่ยนตัวเลข", "Why rain barely moves the number"),
             headline=t("ภาพบอกว่าถนนแน่นแค่ไหน ไม่ได้บอกว่ามีคนเดินทางกี่คน", "The images show how full the road is, not how many people travel"),
             note=t("ฝนทำให้รถวิ่งช้าและต่อคิวชิดกัน ถนนจึงถูกทับมากขึ้น แต่ถ้าคนออกเดินทางน้อยลงตอนฝนตก สองอย่างนี้อาจหักล้างกันจนตัวเลขเกือบเท่าเดิม",
                    "Rain slows traffic and queues close up, so more road is covered; if fewer people travel in rain, the two can "
                    "cancel out")),
        dict(kicker=t("ประเภทรถ", "Vehicle types"),
             headline=t("ฝนตกแล้วรถจักรยานยนต์น้อยลงเล็กน้อย", "Slightly fewer motorcycles in rain"),
             note=t("สัดส่วนรถจักรยานยนต์ในภาพลดลงเล็กน้อยตอนฝนตกเล็กน้อยหรือปานกลาง เทียบที่กล้องเดียวกัน ชั่วโมงเดียวกัน",
                    "The motorcycle share drops a little in light or moderate rain, at the same camera and hour")),
        dict(kicker=t("ข้อจำกัด", "Limits"),
             headline=t("ข้อมูลฝนหยาบ และผลขึ้นกับพายุไม่กี่วัน", "Coarse rain data, and a few storm days decide the result"),
             note=t(f"ฝนมาจากแบบจำลองที่ละเอียดราว 8 กม. จึงพลาดพายุเฉพาะจุด · ฝนตกหนัก {top_n} จาก {heavy['n']:,} ภาพอยู่ในช่วงเที่ยง{top_day}วันเดียว "
                    "และถ้าตัดวันเสาร์หรือวันอาทิตย์ออก ผลของฝนตกหนักเล็กลงเหลือไม่ถึงครึ่ง",
                    f"Rain comes from a model with a grid of about 8 km, so it misses local storms · {top_n} of the {heavy['n']:,} "
                    f"heavy-rain frames are from one midday ({top_day}); leaving out Saturday or Sunday shrinks the heavy-rain "
                    "effect to less than half")),
        dict(kicker=t("ลองวัดฝนจากภาพแล้ว", "We also tried rain from the images"),
             headline=t("ตรวจถนนเปียกจากภาพได้ แต่สรุปผลต่อการจราจรไม่ได้", "A wet road can be seen, but its effect on traffic cannot be pinned down"),
             note=t("ถนนเปียกเกือบทั้งหมดอยู่ในพายุ 3 วัน และโมเดลนับรถพลาดมากขึ้นตอนฝนตก จึงไม่ได้ใช้ (รายละเอียดในหน้าวิธีการสร้าง)",
                    "Wet roads fall almost all in 3 storm days, and the counting model misses more vehicles in rain, so it is not "
                    "used (details on the method page)")),
    ]))


@st.cache_data
def episode_effects():
    """What an episode does to the count: observed vs expected (median of the other days of the same type at the
    same camera and time) for every episode, and an average profile from 60 min before to 90 min after its start."""
    s = ok[["camera_id", "time_slot", "date", "hhmm", "day_type", "total_vehicles", "level"]]
    exp = []
    for (cam, _), g in s.groupby(["camera_id", "day_type"]):
        piv = g.pivot_table(index="date", columns="hhmm", values="total_vehicles")
        for d in piv.index:
            m = piv.drop(index=d).median()
            exp.append(pd.DataFrame({"camera_id": cam, "date": d, "hhmm": m.index, "expected": m.values}))
    s = s.merge(pd.concat(exp), on=["camera_id", "date", "hhmm"], how="left").set_index(["camera_id", "time_slot"]).sort_index()
    ep = tables["episodes"].assign(start=lambda d: pd.to_datetime(d["start"]), end=lambda d: pd.to_datetime(d["end"]))
    summary, profile = [], []
    for e in ep.itertuples():
        cam = s.loc[e.camera_id]
        inside = cam.loc[e.start:e.end]
        summary.append({"kind": e.kind, "report": e.report_nearby, "hour": e.start.hour, "camera_id": e.camera_id,
                        "start": e.start, "end": e.end, "peak_z": e.peak_z,
                        "minutes": (e.end - e.start).total_seconds() / 60 + 10, "observed": inside["total_vehicles"].mean(),
                        "expected": inside["expected"].mean(), "max_level": inside["level"].max()})
        for off in range(-60, 100, 10):
            ts = e.start + pd.Timedelta(minutes=off)
            if ts in cam.index:
                r = cam.loc[ts]
                profile.append({"kind": e.kind, "offset": off, "observed": r["total_vehicles"], "expected": r["expected"]})
    profile = pd.DataFrame(profile).groupby(["kind", "offset"])[["observed", "expected"]].mean().reset_index()
    return pd.DataFrame(summary), profile


def page_anomalies():
    hero(t("รถหนาแน่นผิดปกติ", "Unusual congestion"))
    st.markdown(t("**รถหนาแน่นผิดปกติ** = จุดนั้นมีรถเยอะกว่า**เวลาเดียวกันของวันอื่น**อย่างชัดเจน นานอย่างน้อย 20 นาที "
                  "เช่น อุบัติเหตุ รถเสีย น้ำท่วม หรือมีงาน · ต่างจาก \"หนาแน่นมาก\" ในหน้าแผนที่ ที่รวมชั่วโมงเร่งด่วนซึ่งรถเยอะทุกวันอยู่แล้ว",
                  "**Unusual congestion** = a location has clearly more vehicles than **at the same time on other days**, for at "
                  "least 20 minutes, e.g. a crash, a breakdown, flooding or an event · unlike \"very busy\" on the map, which "
                  "includes the everyday rush hour"))
    h = findings["H_findings"]
    summ, prof = episode_effects()
    b = summ[summ["kind"] == "busy"]
    obs, exp_ = b["observed"].mean(), b["expected"].mean()
    minutes = b["minutes"].median()
    n_red, n_long = int((b["max_level"] == 3).sum()), int((b["minutes"] >= 60).sum())
    n_rush, peak_h = int(b["hour"].isin([7, 8, 16, 17, 18]).sum()), int(b["hour"].mode()[0])
    st.html(fact_tiles([
        (t("รถในภาพ", "Vehicles in frame"), t(f"{exp_:.0f} → {obs:.0f} คัน", f"{exp_:.0f} → {obs:.0f}"),
         t(f"เวลาเดียวกันของวันอื่น → ตอนเกิดเหตุ ({len(b)} ครั้ง ที่กล้อง {h['cameras_with_busy_episode']} ตัว)",
           f"same time on other days → during ({len(b)} episodes at {h['cameras_with_busy_episode']} cameras)")),
        (t("นานแค่ไหน", "How long"), t(f"ราว {minutes:.0f} นาที", f"about {minutes:.0f} min"),
         t(f"{n_long} ครั้งนาน 1 ชั่วโมงขึ้นไป", f"{n_long} lasted an hour or more")),
        (t("รุนแรงแค่ไหน", "How severe"), t(f"{n_red} จาก {len(b)} ครั้ง", f"{n_red} of {len(b)}"),
         t("ถึงระดับหนาแน่นมากของแผนที่", "reach the map's very busy level")),
        (t("เกิดตอนไหน", "When"), t(f"บ่อยสุด {peak_h:02d}:00", f"mostly {peak_h:02d}:00"),
         t(f"{n_rush} จาก {len(b)} ครั้งในชั่วโมงเร่งด่วน", f"{n_rush} of {len(b)} in rush hours"))]))
    basis("เหตุผิดปกติ = ค่าเฉลี่ย 30 นาทีของจำนวนรถสูงกว่า \"ปกติ\" (ค่ามัธยฐานของวันอื่นประเภทเดียวกัน ณ เวลาเดียวกัน) "
          "อย่างน้อย 3 เท่าของค่าเบี่ยงเบนแบบทนทานของกล้องนั้น (z ≥ 3) ติดกัน 20 นาทีขึ้นไป · รถในภาพ = จำนวนรถเฉลี่ยตอนปกติ (วันอื่น เวลาเดียวกัน) และระหว่างเกิดเหตุ · "
          "นานแค่ไหน = ค่ากลางของทุกเหตุการณ์ · รุนแรง = ช่วงเกิดเหตุถึงระดับ :red[●] หนาแน่นมากของแผนที่ · ชั่วโมงเร่งด่วน = เริ่ม 07-09 หรือ 16-19",
          "unusual = the 30-minute average count is at least 3 robust standard deviations of that camera (z ≥ 3) above "
          "\"usual\" (median of the other days of the same type at the same time), for 20 minutes or more · vehicles in frame = "
          "mean count when usual (other days, same time) and during the episode · how long = median over episodes · severe = reaches the map's :red[●] very busy "
          "level · rush hours = starting 07-09 or 16-19")

    # this page only: the 4 tabs share the full width with larger labels
    # st.html styles stay inside their own block, so the page-wide rule goes through st.markdown
    st.markdown('<style>[data-testid="stTabs"] [role="tablist"]{width:100%}'
                '[data-testid="stTabs"] [role="tab"]{flex:1;justify-content:center;padding:10px 4px}'
                '[data-testid="stTabs"] [role="tab"] p{font-size:17px;font-weight:600}</style>', unsafe_allow_html=True)
    tabs = st.tabs([t("เกิดอะไรขึ้น", "What happens"), t("ตัวอย่างจริง", "Real examples"), t("ลามไหม", "Does it spread"),
                     t("เรื่องร้องเรียน", "Complaints")])
    with tabs[0]:
        episode_overview(b, summ, prof, minutes, h)
    with tabs[1]:
        anomaly_examples()
    with tabs[2]:
        anomaly_spread()
    with tabs[3]:
        complaints_vs_cameras()


def anomaly_examples():
    st.subheader(t("ตัวอย่างจริง: เวลาเดียวกัน วันปกติ เทียบกับวันเกิดเหตุ", "Real examples: the same time on a usual day vs the day of the episode"))
    shown = anomalies[anomalies["usual_time"].notna()]

    def pairs(rows):
        for i in range(0, len(rows), 2):
            cols = st.columns(2, gap="large")
            for col, a in zip(cols, rows.iloc[i:i + 2].itertuples()):
                name = cams.set_index("camera_id").loc[a.camera_id, "name_th" if TH else "location_en"]
                col.markdown(f"**{a.camera_id} · {name}**")
                l_, r_ = col.columns(2)
                l_.image(str(DATA / "anomalies" / f"{a.rank:02d}_usual.jpg"), width="stretch",
                         caption=t(f"ปกติ · {date_label(a.usual_time)} {a.peak_time:%H:%M} · **{int(a.usual_count)} คัน**",
                                   f"usual · {a.usual_time:%a %d} {a.peak_time:%H:%M} · **{int(a.usual_count)} vehicles**"))
                r_.image(str(DATA / "anomalies" / f"{a.rank:02d}_peak.jpg"), width="stretch",
                         caption=t(f"วันเกิดเหตุ · {date_label(a.peak_time)} {a.peak_time:%H:%M} · **{a.peak_count} คัน**",
                                   f"episode · {a.peak_time:%a %d %H:%M} · **{a.peak_count} vehicles**"))
    pairs(shown.head(4))
    with st.expander(t(f"ดูอีก {len(shown) - 4} ตัวอย่าง", f"{len(shown) - 4} more examples")):
        pairs(shown.iloc[4:])
    basis("เรียงจากเหตุการณ์ที่รุนแรงที่สุด · ซ้าย = วันปกติของกล้องเดียวกัน เวลาเดียวกัน · ขวา = ภาพตอนรถมากที่สุดของเหตุการณ์ · กรอบ = รถที่โมเดลนับได้",
          "strongest episodes first · left = a usual day at the same camera and time · right = the frame at the episode's "
          "peak · boxes = vehicles the model counted")


def episode_overview(b, summ, prof, minutes, h):
    p = prof[prof["kind"] == "busy"].set_index("offset")
    before, peak_at = p.loc[p.index < 0, "observed"].mean(), int(p["observed"].idxmax())
    peak, usual_peak, after = p.loc[peak_at, "observed"], p.loc[peak_at, "expected"], p.loc[p.index.max(), "observed"]
    usual_before = p.loc[p.index < 0, "expected"].mean()
    # back = first 10-minute step after the peak where the count is no higher than the hour before the start
    down = p.loc[(p.index > peak_at) & (p["observed"] <= before)]
    back = int(down.index[0]) if len(down) else None
    back_txt = t(f"ราว {back} นาที", f"about {back} min") if back is not None else t("เกิน 1.5 ชั่วโมง", "over 1.5 hours")
    st.html('<div style="font-family:Fraunces,serif;font-size:21px;font-weight:700;color:#1A2340;margin:8px 0 10px;line-height:1.4">'
            + html.escape(t(f"รถเพิ่มจาก {before:.0f} เป็น {peak:.0f} คันภายใน {peak_at} นาที แล้วลดกลับมาเท่าก่อนเกิดเหตุใน{back_txt}",
                            f"Vehicles go from {before:.0f} to {peak:.0f} within {peak_at} minutes, then fall back to the "
                            f"pre-episode level in {back_txt}")) + '</div>')
    st.html(fact_tiles([
        (t("ก่อนเกิดเหตุ", "Before"), t(f"{before:.0f} คัน", f"{before:.0f}"), t("เฉลี่ย 1 ชั่วโมงก่อนเริ่ม", "mean of the hour before")),
        (t(f"ตอนพีค (นาทีที่ {peak_at})", f"Peak (minute {peak_at})"), t(f"{peak:.0f} คัน", f"{peak:.0f}"),
         t(f"มากกว่าก่อนเกิดเหตุ {peak - before:.0f} คัน", f"{peak - before:.0f} more than before")),
        (t("กลับเท่าก่อนเกิดเหตุ", "Back to the earlier level"), back_txt, t("นับจากเวลาที่เหตุเริ่ม", "from the start of the episode"))]))
    p = p.reset_index()
    fig = go.Figure()
    fig.add_vrect(x0=0, x1=minutes, fillcolor=SERIES[1], opacity=0.08, line_width=0)
    fig.add_trace(go.Scatter(x=p["offset"], y=p["expected"], name=t("ปกติ ณ เวลานั้น (วันอื่น)", "usual at that time (other days)"),
                             line=dict(color="#8a8984", width=2.5, dash="dot"),
                             hovertemplate="%{x:+d} " + t("นาที", "min") + ": %{y:.1f} " + t("คัน", "vehicles") + "<extra></extra>"))
    fig.add_trace(go.Scatter(x=p["offset"], y=p["observed"], name=t("ที่เห็นจริงวันเกิดเหตุ", "seen on the day"),
                             line=dict(color=SERIES[1], width=3), mode="lines+markers",
                             hovertemplate="%{x:+d} " + t("นาที", "min") + ": %{y:.1f} " + t("คัน", "vehicles") + "<extra></extra>"))
    fig.update_xaxes(title=t("นาที ก่อน (−) / หลัง (+) เริ่มเกิดเหตุ", "minutes before (−) / after (+) the start"),
                     tickvals=list(range(-60, 100, 30)), zeroline=True, zerolinecolor="#52514e")
    fig.update_yaxes(title=t("รถในภาพ (คัน)", "vehicles in frame"), range=[0, peak * 1.2])
    st.plotly_chart(style(fig, 400).update_layout(
        title=t(f"ก่อน ระหว่าง และหลังเกิดเหตุ (เฉลี่ยจาก {len(b)} เหตุการณ์)", f"Before, during and after (average of {len(b)} episodes)")),
        width="stretch")
    basis("แกนนอน = นาทีนับจากเวลาที่เหตุเริ่ม (ติดลบ = ก่อนเกิดเหตุ) ตั้งแต่ 1 ชั่วโมงก่อนถึง 1.5 ชั่วโมงหลัง · "
          "เส้นทอง = จำนวนรถในภาพจริงวันเกิดเหตุ เฉลี่ยทุกเหตุการณ์ · เส้นประ = ปกติ: ค่ากลางของวันอื่นประเภทเดียวกัน ณ กล้องเดียวกัน เวลาเดียวกัน "
          "· แถบสีทองจาง = ระยะเวลาเกิดเหตุแบบค่ากลาง ราว 30 นาที (ครึ่งหนึ่งสั้นกว่านี้ อีกครึ่งนานกว่า) "
          "· กลับเท่าก่อนเกิดเหตุ = 10 นาทีแรกหลังพีคที่จำนวนรถไม่เกินค่าเฉลี่ย 1 ชั่วโมงก่อนเริ่ม · ใช้ระดับก่อนเกิดเหตุแทนเส้นประ เพราะก่อนเกิดเหตุเส้นทองก็สูงกว่าเส้นประอยู่แล้ว: วันที่เกิดเหตุมักเป็นวันที่รถเยอะกว่าปกติทั้งช่วง",
          "x axis = minutes from the episode start (negative = before), 1 hour before to 1.5 hours after · gold line = vehicles "
          "in frame on the day, averaged over episodes · dotted line = usual: median of the other days of the same type at "
          "the same camera and time · light gold band = the median episode length, about 30 minutes (half are shorter, half longer) · before the start the "
          "gold line is already above the dotted one: episode days tend to be busier than usual all along, so \"back\" means back "
          "to the mean of the hour before the start (the first 10-minute step after the peak at or below it)")

    byh = b.groupby("hour").size().reindex(range(6, 21), fill_value=0)
    fig = px.bar(x=[f"{v:02d}:00" for v in byh.index], y=byh.values, color_discrete_sequence=[SERIES[1]], text_auto=True,
                 labels={"x": "", "y": t("จำนวนเหตุการณ์", "episodes")})
    st.plotly_chart(style(fig, 300, False).update_layout(title=t("เกิดบ่อยช่วงไหน", "When do episodes start?")), width="stretch")
    st.caption(t("ถนนที่เต็มทุกเย็นจนเป็นปกติจะไม่ถูกนับเป็นเหตุผิดปกติ ดูได้ในหน้าแผนที่การจราจร",
                 "Roads full every evening as a rule never count as unusual; see the traffic map page"))
    basis("นับจำนวนเหตุการณ์ตามชั่วโมงที่เริ่มเกิด รวม 7 วัน ทุกกล้อง", "episodes counted by the hour they start, 7 days, all cameras")

    with st.expander(t("เหตุการณ์ทั้งหมด", "All episodes")):
        names = cams.set_index("camera_id")["name_th" if TH else "location_en"]
        show = summ.sort_values("peak_z", ascending=False)
        st.dataframe(pd.DataFrame({
            t("กล้อง", "camera"): show["camera_id"],
            t("ชื่อจุด", "place"): show["camera_id"].map(names),
            t("ชนิด", "kind"): show["kind"].map(lambda k: t(MARKS[k][0] + " " + MARKS[k][1], MARKS[k][0] + " " + MARKS[k][2])),
            t("วัน เวลา", "when"): [f"{date_label(a)} {a:%H:%M}–{z + pd.Timedelta('10min'):%H:%M}" for a, z in zip(show["start"], show["end"])],
            t("นาน (นาที)", "minutes"): show["minutes"].round().astype(int),
            t("รถ: วันอื่นเวลาเดียวกัน → ตอนเกิดเหตุ", "vehicles: other days → during"): [f"{u:.0f} → {o:.0f}" for u, o in zip(show["expected"], show["observed"])],
            t("มีคนแจ้งแถวนั้น", "reported nearby"): show["report"].map({True: t("มี", "yes"), False: ""}),
        }), hide_index=True, width="stretch")
        st.caption(t("เรียงจากรุนแรงที่สุด (สูงกว่าปกติมากที่สุดเมื่อเทียบกับความแกว่งปกติของกล้องนั้น)",
                     "strongest first (furthest above usual relative to that camera's normal spread)"))


def site_name(site_row) -> str:
    """Thai or English name of a camera site (first camera of the site)."""
    c = cams[cams["site_id"] == site_row["site_id"]].iloc[0]
    return c["name_th"].split(" (")[0] if TH else c["location_en"]  # site = all directions, so drop "(รถมาจาก ...)"


def full_every_evening():
    st.subheader(t("ถนนที่รถเต็มทุกเย็น (16:30-18:30 วันธรรมดา)", "Roads that are full every evening (weekdays 16:30-18:30)"))
    oc = tables["occupancy_cameras"].drop(columns="location_en").merge(cams[["camera_id", "name_th", "location_en"]], on="camera_id")
    oc["name"] = oc["name_th"] if TH else oc["location_en"]
    top = oc.nlargest(15, "pm_occupancy").sort_values("pm_occupancy")
    fig = go.Figure(go.Bar(x=100 * top["pm_occupancy"], y=top["name"], orientation="h",
                           marker_color=np.where(top["chronic"], SERIES[1], "#9AA5C4"), customdata=top["pm_count"].round(0),
                           texttemplate="%{x:.0f}%", textposition="outside",
                           hovertemplate="%{y}<br>" + t("รถกินพื้นที่ถนน %{x:.0f}% · รถ %{customdata:.0f} คันในภาพ",
                                                        "%{x:.0f}% of the road covered · %{customdata:.0f} vehicles in frame") + "<extra></extra>"))
    fig.update_xaxes(title=t("รถกินพื้นที่ถนนกี่ % (ค่าเฉลี่ย 16:30-18:30 วันธรรมดา)", "% of the road covered by vehicles (mean, weekdays 16:30-18:30)"),
                     range=[0, 60])
    fig.update_yaxes(title=None)
    st.plotly_chart(style(fig, 480, False).update_layout(
        title=t("15 ถนนที่เต็มที่สุดช่วงเย็น (ค่าเฉลี่ย 16:30-18:30 วันธรรมดา) · สีทอง = เต็มทุกเย็นจนเป็นปกติ",
                "The 15 fullest roads in the evening (mean, weekdays 16:30-18:30) · gold = full every evening")),
        width="stretch")
    first = oc.loc[oc["pm_occupancy"].idxmax()]
    basis(f"แท่ง = รถทับพื้นที่ถนนในภาพกี่ % เฉลี่ยทุกภาพ (ทุก 10 นาที) ช่วง 16:30-18:30 ของวันธรรมดา 5 วัน (พื้นที่ถนนของแต่ละกล้องหาจากภาพด้วยโมเดลแยกถนน "
          "จึงเทียบข้ามถนนได้) · :gold[■] เต็มทุกเย็นจนเป็นปกติ = อยู่ใน 1 ใน 4 ที่เต็มที่สุดของ 100 จุด และช่วงเย็นรถเพิ่มจากค่าเฉลี่ยของตัวเอง "
          f"ไม่เกินค่ากลางของทุกจุด · ถนนเต็มสุดได้ราว 40-50% ไม่ถึง 100% เพราะนับเฉพาะครึ่งล่างของรถและมีช่องว่างระหว่างคัน · "
          f"จำนวนรถอย่างเดียวบอกไม่ได้: {first['name']} มีรถแค่ {first['pm_count']:.0f} คัน แต่เต็ม {100 * first['pm_occupancy']:.0f}%",
          "bar = % of the road in frame covered by vehicles, mean of every frame (every 10 minutes) at 16:30-18:30 on the 5 weekdays (each camera's road area comes from a "
          "road segmentation model, so roads compare fairly) · :gold[■] full every evening = in the fullest quarter of the 100 "
          "places, and the evening rise over its own average is at most the median of all places · a jammed road reads about "
          "40-50%, not 100%, because only the lower half of each vehicle counts and vehicles leave gaps · a count alone does not "
          f"show it: {first['name']} has only {first['pm_count']:.0f} vehicles but is {100 * first['pm_occupancy']:.0f}% full")


def anomaly_spread():
    st.subheader(t("ลามไปถึงกล้องข้างเคียงไหม", "Does it spread to nearby cameras?"))
    sp, nb = tables["episode_spread"], tables["episode_neighbours"]
    counts = sp["spread"].value_counts()
    n_local, n_spread = int(counts.get("local", 0)), int(counts.get("spread", 0))
    busy_nb = nb[nb["neighbour_status"] == "busy"]
    seen = nb[nb["neighbour_status"] != "no image"]
    st.html('<div style="font-family:Fraunces,serif;font-size:21px;font-weight:700;color:#1A2340;margin:4px 0 10px;line-height:1.4">'
            + html.escape(t("เกือบทุกครั้งเป็นเหตุเฉพาะจุด ไม่ลามไปกล้องข้างเคียง", "Almost always local: it does not spread to nearby cameras"))
            + '</div>')
    st.html(fact_tiles([
        (t("อยู่ที่กล้องเดียว", "Stays at one camera"), t(f"{n_local} จาก {n_local + n_spread} ครั้ง", f"{n_local} of {n_local + n_spread}"),
         t("กล้องข้างเคียงยังปกติ", "nearby cameras stay normal")),
        (t("กล้องข้างเคียงที่ติดด้วย", "Nearby cameras also busy"), t(f"{len(busy_nb)} จาก {len(seen)} กล้อง", f"{len(busy_nb)} of {len(seen)}"),
         t(f"ใน {n_spread} ครั้ง · น้อยเกินกว่าจะสรุปว่าลามจริง", f"in {n_spread} episodes · too few to call it spreading"))]))
    # how to read the map, in three steps, with the strongest real case as the example
    ex = busy_nb.merge(sp.reset_index(names="episode")[["episode", "start", "peak_z"]], on="episode").sort_values("peak_z", ascending=False).iloc[0]
    nm = cams.set_index("camera_id")["name_th" if TH else "location_en"]
    ex_dist = t("แยกเดียวกัน", "same intersection") if ex["same_site"] else t(f"ห่าง {ex['road_m']:,.0f} ม. ตามถนน", f"{ex['road_m']:,.0f} m by road")
    steps = [("1", "#7080A8", t("เส้นน้ำเงิน = กล้องที่อยู่ใกล้กัน", "Blue line = cameras close to each other"),
              t("ห่างไม่เกิน 1.5 กม. ตามถนน หรืออยู่แยกเดียวกัน ถ้ารถติดจะลาม ก็ควรลามไปตามเส้นเหล่านี้",
                "within 1.5 km by road or on the same intersection; if a jam spreads, it should spread along these")),
             ("2", "#C9973A", t("วงกลม = กล้องที่เกิดเหตุ", "Circle = a camera with an episode"),
              t("ยิ่งใหญ่ยิ่งเกิดบ่อย · ทอง = ทุกครั้งเกิดที่กล้องเดียว · แดง = เคยมีกล้องข้างๆ ติดด้วย",
                "bigger = more often · gold = always alone · red = a neighbour was busy too at least once")),
             ("3", "#d03b3b", t("เส้นแดง = กล้องข้างๆ ติดผิดปกติพร้อมกัน", "Red line = the neighbour was unusually busy at the same time"),
              t(f"เช่น {nm[ex['camera_id']]} {date_label(pd.Timestamp(ex['start']))} {pd.Timestamp(ex['start']):%H:%M} "
                f"กล้อง{nm[ex['neighbour_id']]} ({ex_dist}) ก็ติดด้วย",
                f"e.g. {nm[ex['camera_id']]}, {pd.Timestamp(ex['start']):%a %d %H:%M}: {nm[ex['neighbour_id']]} ({ex_dist}) was busy too"))]
    st.html('<div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:4px 0 10px">'
            + "".join(f'<div style="background:#F7F8FB;border:1.5px solid #E4E7EF;border-radius:16px;padding:12px 16px">'
                      f'<div style="display:flex;gap:10px;align-items:center"><span style="width:24px;height:24px;border-radius:50%;'
                      f'background:{c};color:#FFF;font-weight:700;font-size:13px;display:inline-flex;align-items:center;'
                      f'justify-content:center">{n_}</span><span style="font-size:15px;font-weight:700;color:#1A2340">{html.escape(h_)}</span></div>'
                      f'<div style="font-size:13px;color:#5A6072;margin-top:6px;line-height:1.5">{html.escape(d_)}</div></div>'
                      for n_, c, h_, d_ in steps) + '</div>')
    # the camera network: cameras linked when within 1.5 km by road (or on the same intersection), as in analysis I;
    # red links = a neighbour was also unusually busy during an episode
    ep_cam = sp.reset_index(names="episode")[["episode", "camera_id", "spread"]]
    pos = cams.set_index("camera_id")[["latitude", "longitude"]]
    pairs = tables["camera_pairs"]
    links = pairs[(pairs["road_m"] <= 1500) | pairs["same_site"]]
    lat, lon = [], []
    for r in links.itertuples():
        lat += [pos.at[r.camera_a, "latitude"], pos.at[r.camera_b, "latitude"], None]
        lon += [pos.at[r.camera_a, "longitude"], pos.at[r.camera_b, "longitude"], None]
    fig = go.Figure(go.Scattermap(lat=lat, lon=lon, mode="lines", line=dict(color="#7080A8", width=1.6), opacity=0.6,
                                  hoverinfo="skip", name=t("เชื่อมกัน (ไม่เกิน 1.5 กม. ตามถนน)", "linked (within 1.5 km by road)")))
    fig.add_trace(go.Scattermap(lat=cams["latitude"], lon=cams["longitude"], mode="markers", marker=dict(size=6, color="#5A6072"),
                                text=cams["label"], hovertemplate="%{text}<extra></extra>", showlegend=False))
    for r in busy_nb.itertuples():
        a, z = pos.loc[r.camera_id], pos.loc[r.neighbour_id]
        fig.add_trace(go.Scattermap(lat=[a["latitude"], z["latitude"]], lon=[a["longitude"], z["longitude"]], mode="lines",
                                    line=dict(color="#d03b3b", width=4), hoverinfo="skip", showlegend=bool(r.Index == busy_nb.index[0]),
                                    name=t("ติดพร้อมกันตอนเกิดเหตุ", "also busy during an episode")))
    per_cam = ep_cam[ep_cam["spread"] != "no neighbour with images"].groupby("camera_id")["spread"] \
        .agg(n="size", spread=lambda v: int((v == "spread").sum())).reset_index().merge(cams[["camera_id", "latitude", "longitude", "label"]])
    for spread_, (lab, col) in {False: (t("อยู่ที่กล้องเดียว", "stayed local"), "#C9973A"),
                                True: (t("ลามไปกล้องข้างเคียง", "spread"), "#d03b3b")}.items():
        d = per_cam[(per_cam["spread"] > 0) == spread_]
        fig.add_trace(go.Scattermap(lat=d["latitude"], lon=d["longitude"], mode="markers", name=lab,
                                    marker=dict(size=7 + 3 * d["n"], color=col), text=d["label"],
                                    customdata=np.stack([d["n"], d["spread"]], axis=1), below="",
                                    hovertemplate="%{text}<br>" + t("เหตุผิดปกติ %{customdata[0]} ครั้ง · ลาม %{customdata[1]} ครั้ง",
                                                                    "%{customdata[0]} episodes · %{customdata[1]} spread") + "<extra></extra>"))
    fig.update_layout(map=dict(style="carto-positron", center=dict(lat=13.765, lon=100.54), zoom=11.3),
                      height=560, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.02, x=0))
    st.plotly_chart(fig, width="stretch", config={"scrollZoom": False})
    basis(f"เส้นน้ำเงิน = เครือข่ายกล้อง: กล้องสองตัวเชื่อมกันเมื่อห่างไม่เกิน 1.5 กม. ตามถนน หรืออยู่แยกเดียวกัน ({len(links)} เส้น) · จุดเทาเล็ก = กล้อง "
          "· วงกลม = กล้องที่มีเหตุรถหนาแน่นผิดปกติ ขนาดตามจำนวนครั้ง · :red[●] แดง = อย่างน้อยหนึ่งครั้งลามไปกล้องข้างเคียง · "
          ":gold[●] ทอง = ทุกครั้งอยู่ที่กล้องเดียว · เส้นแดง = กล้องข้างเคียงที่รถหนาแน่นผิดปกติด้วย (เกณฑ์เดียวกัน ในช่วงเกิดเหตุ ±10 นาที) "
          "· กล้องข้างเคียง = ห่างไม่เกิน 1.5 กม. ตามถนน (ระยะขับรถจาก OpenStreetMap) หรือมุมอื่นของแยกเดียวกัน "
          f"· ไม่นับ {int(counts.get('no neighbour with images', 0))} ครั้งที่ไม่มีกล้องข้างเคียงที่มีภาพ "
          "· กล้องที่ติดด้วยส่วนหนึ่งเป็นมุมอื่นของแยกเดียวกัน (ถนนเดียวกัน ไม่ใช่การลาม) และอาจติดพร้อมกันเพราะสาเหตุเดียวกัน เช่น พายุ "
          "จึงยังสรุปไม่ได้ว่าลาม · วิธีทดสอบกับการสุ่มเวลาอยู่ในหน้าวิธีการสร้าง (การวิเคราะห์ I)",
          f"blue lines = the camera network: two cameras are linked when within 1.5 km by road or on the same intersection "
          f"({len(links)} links) · small grey dots = cameras · circles = cameras with unusual congestion, sized by the number of episodes · :red[●] red = at least one spread to "
          "a neighbour · :gold[●] gold = always stayed at one camera · red lines = spread from this camera to a neighbour also "
          "unusually busy (same rule, within the episode ±10 minutes) · neighbour = within 1.5 km by road (driving distance on "
          f"OpenStreetMap) or another view of the same intersection · {int(counts.get('no neighbour with images', 0))} "
          "episodes without an imaged neighbour are left out · some busy neighbours are other views of the same intersection "
          "(the same road, not spread) and some may be busy at the same time for a shared cause such as a storm, so spreading "
          "is not shown · the test against random times is on the method page (analysis I)")


def complaints_vs_cameras():
    st.subheader(t("จุดที่คนร้องเรียน ตรงกับจุดที่รถหนาแน่นผิดปกติไหม", "Do complaint hotspots match the unusually busy places?"))
    j, site = findings["J_findings"], tables["complaint_sites"]
    few = site[site["agree"] == "busy, few complaints"].sort_values("busy_episodes", ascending=False)
    st.html('<div style="font-family:Fraunces,serif;font-size:21px;font-weight:700;color:#1A2340;margin:4px 0 10px;line-height:1.4">'
            + html.escape(t("ไม่ตรงกัน: จุดที่คนแจ้งรถติด กับจุดที่กล้องเห็นรถหนาแน่นผิดปกติ เป็นคนละที่", "They do not match: where people report jams is not where the cameras see unusual congestion")) + '</div>')
    st.html(fact_tiles([
        (t("เรื่องร้องเรียนรถติด", "Jam reports"), t(f"{j['reports']['jam']} เรื่อง", f"{j['reports']['jam']}"), t("ใน 7 วัน", "in 7 days")),
        (t("อยู่ใกล้กล้อง (ไม่เกิน 1 กม.)", "Near a camera (within 1 km)"),
         t(f"{100 * j['jam_reports_within_1km_of_a_camera']:.0f} ใน 100 เรื่อง", f"{100 * j['jam_reports_within_1km_of_a_camera']:.0f} in 100"),
         t("ที่เหลือมาจากถนนที่ไม่มีกล้อง", "the rest come from roads without a camera")),
        (t("ผิดปกติบ่อย แต่แทบไม่มีคนแจ้ง", "Often unusual, rarely reported"), t(f"{len(few)} จุด", f"{len(few)} places"),
         t("ถ้าดูแค่เรื่องร้องเรียนจะพลาดจุดเหล่านี้", "complaints alone would miss them"))]))
    jam = traffy[traffy["category"] == "traffic_jam"]
    fig = go.Figure(go.Densitymap(lat=jam["lat"], lon=jam["lon"], radius=22, showscale=False, opacity=0.75, hoverinfo="skip",
                                  colorscale=[[0, "rgba(208,59,59,0)"], [0.2, "rgba(236,131,90,0.4)"], [1, "#8E1F1F"]],
                                  name=t("เรื่องร้องเรียนรถติด", "traffic-jam reports")))  # same style as the flooding map
    s2 = site.assign(name=[site_name(r) for _, r in site.iterrows()])
    fig.add_trace(go.Scattermap(lat=s2["latitude"], lon=s2["longitude"], mode="markers",
                                marker=dict(size=5 + 2 * s2["busy_episodes"], color="#B8892F", opacity=0.9),
                                text=s2["name"], customdata=s2["busy_episodes"], name=t("จุดกล้อง", "camera site"),
                                hovertemplate="%{text}<br>" + t("รถหนาแน่นผิดปกติ %{customdata} ครั้งในสัปดาห์",
                                                                "%{customdata} unusual congestion episodes in the week")
                                              + "<extra></extra>", below=""))
    fig.update_layout(map=dict(style="carto-positron", center=dict(lat=13.76, lon=100.54), zoom=10.2),
                      height=480, margin=dict(l=0, r=0, t=40, b=0), showlegend=False,
                      title=dict(text=t(f"เรื่องร้องเรียนรถติด ({len(jam)} เรื่อง) กับจุดที่รถหนาแน่นผิดปกติ",
                                        f"Traffic-jam reports ({len(jam)}) and unusually busy sites"),
                                 x=0, font=dict(size=17, family=HEAD_FONT)))
    st.plotly_chart(fig, width="stretch", config={"scrollZoom": False})
    basis(f"สีแดง = ความหนาแน่นของเรื่องร้องเรียนรถติดใน Traffy ทั้ง {j['reports']['jam']} เรื่องใน 7 วัน (ยิ่งเข้มยิ่งมีคนแจ้งมาก) · "
          "วงกลมทอง = จุดกล้อง ขนาดตามจำนวนครั้งที่รถหนาแน่นผิดปกติ · จุดที่เทียบใช้ความหนาแน่นรัศมีราว 1 กม. รอบกล้อง",
          f"red = density of all {j['reports']['jam']} Traffy traffic-jam reports in 7 days (darker = more reports) · gold "
          "circles = camera sites, sized by the number of unusual congestion episodes · the comparison uses the density within "
          "about 1 km of each camera")
    st.markdown(t("**รถหนาแน่นผิดปกติบ่อย แต่แทบไม่มีคนแจ้ง**", "**Often unusually busy, rarely reported**"))
    st.markdown("\n".join(f"- {site_name(r)} · " + t(f"**{r.busy_episodes} ครั้ง**", f"**{r.busy_episodes} episodes**")
                           for _, r in few.head(5).iterrows())
                + (t(f"\n\nและอีก {len(few) - 5} จุด", f"\n\nand {len(few) - 5} more") if len(few) > 5 else ""))
    basis("รถหนาแน่นผิดปกติบ่อย = สัดส่วนเวลาที่รถหนาแน่นผิดปกติอยู่ใน 1 ใน 4 สูงสุดของ 81 จุดกล้อง · "
          "แทบไม่มีคนแจ้ง = ความหนาแน่นของเรื่องร้องเรียนรถติดรอบจุดนั้นอยู่ครึ่งล่าง",
          "often unusually busy = share of time unusually busy in the top quarter of the 81 camera sites · rarely "
          "reported = traffic-jam report density around the site in the bottom half")
    # what jam reports are about (analysis J, keyword topics)
    tp = tables["jam_topics"].set_index("topic")
    names_ = {"parking": t("รถจอดขวาง / จอดริมทาง", "parked vehicles blocking"), "signal": t("ไฟจราจร", "traffic signals"),
              "works": t("ก่อสร้าง / ซ่อมถนน", "road works"), "transit": t("รถเมล์ แท็กซี่ วิน สามล้อ", "buses, taxis, motorbike taxis"),
              "vendors": t("แผงลอย / ตลาด / ขายของ", "street vendors, markets"), "rules": t("ฝ่าฝืนกฎ / ย้อนศร", "breaking rules, wrong way"),
              "none": t("บอกแค่ว่ารถติด ไม่บอกสาเหตุ", "only says it is jammed")}
    tp = tp.assign(name=tp.index.map(names_)).sort_values("reports")
    tp = pd.concat([tp.loc[["none"]], tp.drop(index="none")])  # "no cause" at the bottom, causes sorted above
    n_jam = int(j["jam_topics"]["reports"])
    st.html('<div style="font-family:Fraunces,serif;font-size:18px;font-weight:700;color:#11141C;margin:14px 0 2px">'
            + html.escape(t("คนแจ้งรถติดเรื่องอะไร", "What do jam reports say?")) + '</div>'
            '<div style="font-size:15px;color:#2B3142;margin-bottom:4px">'
            + html.escape(t("ที่บอกสาเหตุ บ่นเรื่องรถจอดขวางมากที่สุด รองลงมาคือไฟจราจร",
                            "Of the reports that give a cause, parked vehicles come first, then traffic signals")) + '</div>')
    fig = go.Figure(go.Bar(x=tp["reports"], y=tp["name"], orientation="h", text=[t(f"{v} เรื่อง", f"{v}") for v in tp["reports"]],
                           textposition="outside", marker_color=["#C9CED9" if k == "none" else SERIES[0] for k in tp.index],
                           hovertemplate="%{y}: %{x}<extra></extra>"))
    fig.update_xaxes(visible=False, range=[0, tp["reports"].max() * 1.18])
    st.plotly_chart(style(fig, 290, False).update_layout(margin=dict(t=10)), width="stretch")
    basis(f"เรื่องร้องเรียนรถติดใน Traffy ทั้ง {n_jam} เรื่องใน 7 วัน แยกหัวข้อจากคำในข้อความ เช่น จอดรถ จอดขวาง ห้ามจอด / ไฟจราจร สัญญาณไฟ / "
          "ก่อสร้าง ปิดช่องจราจร · หนึ่งเรื่องนับได้หลายหัวข้อ ผลรวมจึงเกินจำนวนเรื่อง · ปรับคำโดยให้ Claude (multimodal LLM) ตรวจตัวอย่าง 40 เรื่อง "
          "ไม่ใช่ค่าจริง ทำซ้ำได้ไม่แน่นอน: ตัดหัวข้ออุบัติเหตุออก เพราะส่วนใหญ่เขียนว่า \"อาจเกิดอุบัติเหตุ\" "
          f"· บางคนแจ้งข้อความเดิมซ้ำทุกวัน (ข้อความไม่ซ้ำกัน {j['jam_topics']['unique_texts']} จาก {n_jam})",
          f"the {n_jam} Traffy traffic-jam reports of the 7 days, put into topics by words in the text, e.g. parking, blocking, "
          "no-parking / traffic light, signal / construction, lane closed · one report can count in several topics, so the "
          "bars add up to more than the reports · keywords tuned on a sample check by Claude (multimodal LLM) of 40 reports, not "
          "ground truth and not exactly repeatable: an accident topic was dropped because most said \"could cause an accident\" "
          f"· some people send the same text every day ({j['jam_topics']['unique_texts']} distinct texts of {n_jam})")
    r, near = j["reports"], 100 * j["jam_reports_within_1km_of_a_camera"]
    with st.expander(t("ทำไมถึงไม่ตรงกัน", "Why don't they match?")):
        st.markdown(t(
            "1. **คนแจ้งบนถนนสายใหญ่ที่มีรถผ่านมาก ไม่ใช่จุดที่ถนนเต็มที่สุด** จุดที่มีคนแจ้งรถติดมากมักเป็นถนนที่มีรถในภาพเยอะ "
            "แต่จุดที่รถกินพื้นที่ถนนมากที่สุดไม่ได้มีคนแจ้งมากกว่า และกล้องจับช่วงที่แน่นกว่าปกติของจุดนั้น ซึ่งเป็นอีกเรื่องหนึ่ง\n"
            f"2. **คนไม่ค่อยใช้ Traffy Fondue แจ้งรถติด** ในสัปดาห์เดียวกัน มีเรื่องรถติด {r['jam']:,} เรื่อง แต่เรื่องอื่น {r['other']:,} เรื่อง "
            "คนมักแจ้งสิ่งที่ส่งคนไปแก้ได้ เช่น ไฟจราจรเสีย จอดรถผิดที่ ทางเท้าพัง\n"
            "3. **คนที่ติดอยู่บนถนนใหญ่มักไม่ได้แจ้ง** คนขับรถแจ้งระหว่างขับไม่ได้ เรื่องที่แจ้งน่าจะมาจากคนในพื้นที่มากกว่า\n"
            f"4. **กล้องกับจุดที่แจ้งอยู่คนละที่** เรื่องรถติดอยู่ใกล้กล้องไม่เกิน 1 กม. เพียง {near:.0f}%\n\n"
            "**นำไปใช้:** เรื่องร้องเรียนใช้แทนกล้องไม่ได้ ควรใช้กล้องหาจุดที่รถหนาแน่นผิดปกติแต่ไม่มีใครแจ้ง "
            "และใช้เรื่องร้องเรียนหาปัญหาบนถนนที่ไม่มีกล้อง",
            "1. **People report on big roads that carry many vehicles, not where the road is fullest.** Places with many jam reports "
            "tend to have many vehicles in frame, but the roads most covered by vehicles get no more reports, and the cameras flag "
            "times busier than a place's own normal, which is something else again.\n"
            f"2. **Traffy Fondue is rarely used for jams.** In the same week there were {r['jam']:,} jam reports but {r['other']:,} "
            "others; people report things someone can be sent to fix, such as a broken signal, illegal parking or a damaged footpath.\n"
            "3. **People stuck on main roads rarely report.** Drivers cannot report while driving; reports likely come more from local residents.\n"
            f"4. **Cameras and reports are in different places.** Only {near:.0f}% of jam reports are within 1 km of a camera.\n\n"
            "**Use:** complaints cannot replace the cameras. Use the cameras to find unusual congestion nobody reports, "
            "and the complaints to find problems on roads without a camera"))


def table(rows, columns):
    st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True, width="stretch")


def method_cleaning():
    sc = tables["status_counts"].set_index("status")["slots"]
    total = int(sc.sum())
    st.markdown(t(
        "**ทำไมต้องทำ:** ภาพจากกล้องมีทั้งภาพเสีย ภาพที่ขาดหาย และเวลาถ่ายไม่ตรงกัน ถ้านับรถจากข้อมูลดิบเลย "
        "ช่วงที่กล้องเสียจะดูเหมือนถนนโล่ง และเทียบกล้องต่างตัวกันไม่ได้\n\n"
        "**ทำอะไรบ้าง**\n"
        "1. **ทำตารางรายชื่อภาพ:** อ่านชื่อไฟล์ทั้ง 61,319 ภาพ ได้รหัสกล้องและเวลาถ่าย แล้วเช็กว่าจำนวนภาพของแต่ละกล้องตรงกับไฟล์ข้อมูลกล้อง\n"
        f"2. **แยกภาพที่ไม่ใช่ภาพถนน:** ภาพขาวล้วน {sc.get('blank', 0):,} ภาพ ภาพแถบสีทดสอบ {sc.get('test_pattern', 0):,} ภาพ "
        f"ภาพเสีย {sc.get('glitch', 0):,} ภาพ ติดป้ายไว้แต่ไม่ลบไฟล์ และไม่เอาไปนับรถ เพราะจะกลายเป็น \"ไม่มีรถ\" ทั้งที่กล้องมองไม่เห็นอะไรเลย\n"
        "3. **ปัดเวลาเป็นช่องละ 10 นาที:** กล้องแต่ละตัวถ่ายไม่พร้อมกัน จึงปัดเวลาให้ตรงกันเพื่อเทียบกันได้ "
        "ระหว่างทำเจอว่าวิธีปัดเศษแบบปกติทำให้ภาพซ้ำช่องกัน 458 ภาพ แก้แล้วไม่มีภาพซ้ำเลย\n"
        f"4. **ทำตารางเต็ม กล้อง × ช่วงเวลา:** ทุกกล้อง ทุก 10 นาที ระหว่าง 06:10-21:00 รวม {total:,} ช่อง "
        f"ช่องที่ไม่มีภาพ {sc.get('missing', 0):,} ช่องยังคงอยู่ในตาราง ส่วนใหญ่มาจากระบบเก็บภาพล่มวันที่ 27 ส.ค. ช่วง 06:00-09:00\n"
        "5. **แก้ข้อมูลกล้อง:** ชื่อภาษาอังกฤษหลายตัวแปลผิดหรือเป็นชื่อที่อื่น จึงแก้ 51 จุดใน 37 กล้อง โดยยึดชื่อภาษาไทยและเช็กกับพิกัด "
        "แล้วเพิ่มว่ากล้องอยู่เขตไหน เป็นทางแยก สะพานลอย หรือริมถนน และรอบกล้องมีสถานที่อะไรบ้าง\n"
        "6. **แบ่งกลางวัน/กลางคืนตามเวลาพระอาทิตย์ตก:** ไม่ใช้ความสว่างของภาพ เพราะกล้องปรับแสงเองจนภาพกลางคืนสว่างใกล้เคียงกลางวัน\n"
        "7. **ใส่ข้อมูลฝนรายชั่วโมง** ให้ทุกช่อง\n\n"
        f"**ผล:** ใช้ได้ {sc.get('ok', 0):,} จาก {total:,} ช่อง ({100 * sc.get('ok', 0) / total:.0f}%)",
        "**Why:** the images include broken frames, gaps and cameras that shoot at different times. Counting straight from "
        "the raw data would make an outage look like an empty road, and cameras could not be compared.\n\n"
        "**What we did**\n"
        "1. **Image index:** read all 61,319 file names into camera and time, and check the number of images per camera "
        "against the camera file.\n"
        f"2. **Flag frames that show no road:** {sc.get('blank', 0):,} white, {sc.get('test_pattern', 0):,} test-pattern "
        f"and {sc.get('glitch', 0):,} broken frames are flagged (files kept) and never counted, because they would read "
        "as \"no vehicles\" when the camera saw nothing.\n"
        "3. **10-minute slots:** cameras shoot at different moments, so times are rounded to a shared 10-minute grid. "
        "Standard rounding put 458 images into the same slot twice; we fixed it, now there are no duplicates.\n"
        f"4. **Full camera × time grid:** every camera every 10 minutes, 06:10-21:00, {total:,} slots. The "
        f"{sc.get('missing', 0):,} slots without an image stay in the table, most from a collection outage on 27 Aug 06:00-09:00.\n"
        "5. **Camera details:** many English names were mistranslated or named another place; 51 fixes on 37 cameras, "
        "trusting the Thai name and checking the coordinates. Added the district, camera type (intersection, footbridge, "
        "roadside) and the places around each camera.\n"
        "6. **Day and night by sunset time,** not by image brightness: cameras brighten night scenes until they look "
        "almost like day.\n"
        "7. **Hourly rain** added to every slot.\n\n"
        f"**Result:** {sc.get('ok', 0):,} of {total:,} slots usable ({100 * sc.get('ok', 0) / total:.0f}%)"))

    with st.expander(t("ภาพที่ไม่ใช่ภาพถนน: หน้าตาและวิธีจับ", "Frames that show no road: what they look like and how we caught them")):
        bad = [("blank", ("ภาพขาวล้วน", "white"), ("ไฟล์เล็กมาก ทุกจุดในภาพเป็นสีขาว", "tiny file, every pixel white")),
               ("test_pattern", ("ภาพแถบสีทดสอบ", "test pattern"), ("หน้าจอ \"ไม่มีสัญญาณ\" ของโปรแกรมวิดีโอ ขนาดภาพ 246×205 เสมอ", "a video program's \"no signal\" screen, always 246×205")),
               ("glitch", ("ภาพเสีย", "broken"), ("ภาพส่วนใหญ่เป็นสีเทาเรียบ ๆ เพราะถอดรหัสวิดีโอพลาด", "mostly flat grey from a video decoding error"))]
        for col, (key, name, how) in zip(st.columns(3), bad):
            col.image(str(DATA / "method" / f"bad_{key}.jpg"), caption=f"{t(*name)} ({sc.get(key, 0):,})")
            col.caption(t(*how))
        st.markdown(t(
            "**กฎจับภาพเสีย:** ตอนแรกใช้เกณฑ์ \"ภาพเทามาก\" ค่าเดียว แต่กล้องที่ถ่ายถนนสีเทาเรียบ ๆ ก็ถูกจับผิดไปด้วย "
            "จึงใช้ 2 เงื่อนไขพร้อมกัน: (1) พื้นที่สีเรียบในภาพเป็นสีเทากลางพอดี และ (2) มีพื้นที่เทาเรียบมากกว่าปกติของกล้องตัวนั้น 5 เท่า "
            "ภาพที่ถูกจับทั้ง 36 ภาพให้ Claude (AI ที่ดูภาพได้) ตรวจแล้ว เป็นภาพเสียจริงทุกภาพ",
            "**Broken-frame rule:** a single \"very grey\" threshold also caught cameras that film smooth grey roads, so two "
            "conditions must both hold: (1) the flat areas of the frame are exactly mid-grey, and (2) there are 5× more flat "
            "grey areas than that camera normally has. All 36 flagged frames were checked by Claude (a multimodal LLM); all are broken."))

    with st.expander(t("ช่องที่ไม่มีภาพมาจากไหน", "Where the missing slots come from")):
        miss = slots[slots["status"] == "missing"]
        outage = (miss["date"] == pd.Timestamp("2026-08-27").date()) & (miss["hhmm"] <= "09:00")
        table([(t("ระบบเก็บภาพล่ม 27 ส.ค. 06:10-09:00 (กล้องเกือบทุกตัวหายพร้อมกัน)", "collection outage 27 Aug 06:10-09:00 (almost every camera at once)"), int(outage.sum())),
               (t("ขาดกระจาย ๆ ส่วนใหญ่หายแค่ 1 ช่อง", "scattered, mostly a single slot"), int((~outage).sum()))],
              [t("สาเหตุ", "cause"), t("ช่อง", "slots")])
        st.caption(t("ช่องเหล่านี้ยังอยู่ในตาราง แต่ไม่มีจำนวนรถ จึงไม่ถูกนับเป็นถนนโล่ง และในแผนที่จะแสดงเป็นสีเทา",
                     "These slots stay in the table without a count, so they never read as an empty road; the map shows them in grey"))

    with st.expander(t("ตัวอย่างการแก้ข้อมูลกล้อง", "Examples of camera fixes")):
        table([("913", t("ชื่ออังกฤษเป็นคำว่า connect BMAcctv", "English name is the placeholder connect BMAcctv"), "S.A.B. Intersection",
                t("แปลจากชื่อไทย", "translated from the Thai name")),
               ("542", t("ชื่ออังกฤษเป็นแยกชิดลม (คนละที่)", "English names Chit Lom Intersection (another place)"), "Lang Suan Intersection",
                t("ชื่อไทยคือทางแยกหลังสวน พิกัดอยู่ใต้ชิดลมราว 1 กม.", "Thai name is Lang Suan; coordinates ~1 km south of Chit Lom")),
               ("1368", t("ชื่ออังกฤษเป็นแยกลานพระรูป (คนละที่)", "English names Lan Phra Rup Intersection (another place)"), "Phanitchayakan Intersection",
                t("ห่างกล้อง 546 ซึ่งเป็นแยกพาณิชยการแค่ 6 ม.", "6 m from camera 546, which is Phanitchayakan")),
               ("1103", t("มีข้อความ 17/5000 จาก Google Translate ติดมา", "17/5000 left over from Google Translate"), "Ratchada-Ratchaphruek Intersection",
                t("ลบข้อความที่ติดมา", "leftover removed"))],
              [t("กล้อง", "camera"), t("ปัญหา", "problem"), t("แก้เป็น", "fixed to"), t("หลักฐาน", "evidence")])
        st.caption(t("กฎ: ถ้าชื่อไทยกับอังกฤษไม่ตรงกัน ยึดชื่อไทย (หน่วยงานไทยเป็นคนตั้ง) แล้วยืนยันด้วยพิกัด · ไฟล์ดิบไม่ถูกแก้ การแก้ทั้งหมดอยู่ในไฟล์แยก",
                     "Rule: when Thai and English disagree, trust the Thai (written by the Thai agency) and confirm with the coordinates · "
                     "the raw file is never edited; all fixes live in a separate file"))

    with st.expander(t("กลางวัน โพล้เพล้ กลางคืน แบ่งอย่างไร", "How day, dusk and night are split")):
        lp = slots["light_period"].value_counts()
        table([(t("กลางวัน", "day"), "06:10-18:30", int(lp.get("day", 0))),
               (t("โพล้เพล้", "dusk"), "18:40-18:50", int(lp.get("dusk", 0))),
               (t("กลางคืน", "night"), "19:00-21:00", int(lp.get("night", 0)))],
              [t("ช่วง", "period"), t("เวลา", "time"), t("ช่อง", "slots")])
        st.caption(t("ใช้เวลาพระอาทิตย์ขึ้น-ตกของกรุงเทพฯ สัปดาห์นั้น (ตก 18:30 มืดสนิทราว 18:52) และตรงกับความสว่างเฉลี่ยของภาพที่วัดได้",
                     "From Bangkok's sunrise and sunset that week (sunset 18:30, dark by ~18:52), matching the measured image brightness"))


def method_scraping():
    s = findings["scraped_sizes"]
    st.markdown(t("**ทำไมต้องทำ:** ภาพจากกล้องบอกได้แค่ว่ามีรถกี่คัน ต้องมีข้อมูลจากที่อื่นมาช่วยตอบว่ากล้องอยู่ที่ไหน รอบ ๆ มีอะไร "
                  "ฝนตกไหม และมีคนแจ้งปัญหาไหม",
                  "**Why:** the images only say how many vehicles there are. Other data tells where a camera is, what is around "
                  "it, whether it rained and whether anyone reported a problem."))
    table([
        (t("OpenStreetMap: เขต", "OpenStreetMap: districts"), t(f"ขอบเขต {s['districts']} เขต", f"{s['districts']} district boundaries"),
         t("บอกว่ากล้องแต่ละตัวอยู่เขตไหน ใช้ในแผนที่และตารางรายเขต", "which district each camera is in (map, district table)")),
        (t("OpenStreetMap: สถานที่", "OpenStreetMap: places"),
         t(f"{s['places']:,} แห่ง (สถานีรถไฟฟ้า/รถไฟ {s['rail_stations']} แห่ง โรงเรียน ห้าง ตลาด โรงพยาบาล ฯลฯ)",
           f"{s['places']:,} places ({s['rail_stations']} rail stations, schools, malls, markets, hospitals ...)"),
         t("นับสถานที่รอบกล้องในรัศมี 500 ม. ใช้ดูว่าสิ่งรอบข้างเกี่ยวกับรถไหม (การวิเคราะห์ F)",
           "places within 500 m of each camera; do surroundings matter? (analysis F)")),
        (t("OpenStreetMap: ถนน", "OpenStreetMap: roads"), t(f"ถนนสายหลัก {s['road_km']:,} กม.", f"{s['road_km']:,} km of main roads"),
         t("วัดระยะระหว่างกล้องตามถนน ดูว่ารถหนาแน่นผิดปกติลามไปกล้องข้างเคียงไหม (การวิเคราะห์ I)",
           "distance between cameras along the roads; does unusual congestion spread? (analysis I)")),
        ("Open-Meteo", t(f"สภาพอากาศรายชั่วโมง {s['weather_hours']:,} แถว (ทุกกล้อง × 168 ชั่วโมง)",
                         f"{s['weather_hours']:,} hourly weather rows (every camera × 168 hours)"),
         t("ฝนตกแล้วรถหนาแน่นขึ้นไหม (การวิเคราะห์ D, หน้าสภาพอากาศ)", "does rain change traffic? (analysis D, weather page)")),
        (t("ปฏิทินวันหยุด Google", "Google holiday calendar"), t(f"วันหยุดและวันสำคัญปี 2026 {s['holidays']} วัน", f"{s['holidays']} holidays and observances in 2026"),
         t("ยืนยันว่าสัปดาห์ 25-31 ส.ค. ไม่มีวันหยุด จึงเทียบวันธรรมดาได้ตรง ๆ (ตรวจทุกครั้งที่รัน)",
           "confirms 25-31 Aug has no public holiday, so weekdays compare directly (checked on every run)")),
        ("Traffy Fondue", t(f"เรื่องร้องเรียน {s['traffy_reports']:,} เรื่อง (รถติด/น้ำท่วม {s['traffy_jam_flood']:,} เรื่อง)",
                            f"{s['traffy_reports']:,} citizen reports ({s['traffy_jam_flood']:,} traffic jam / flooding)"),
         t("เช็กว่ารถหนาแน่นผิดปกติที่กล้องเห็นเป็นเหตุการณ์จริงไหม และจุดที่คนร้องเรียนตรงกับจุดที่รถหนาแน่นไหม (การวิเคราะห์ H, J)",
           "are the unusual congestion episodes real events, and do complaint hotspots match them? (analyses H, J)")),
    ], [t("แหล่ง", "source"), t("ได้ข้อมูลอะไร", "what we got"), t("ใช้ทำอะไร", "used for")])
    st.caption(t("ดึงด้วยโค้ดของเราผ่าน API และไฟล์ปฏิทิน เก็บไฟล์ดิบไว้ทุกครั้ง จึงรันซ้ำได้ผลเดิม · 4 ผู้ให้บริการ 6 ชุดข้อมูล (โจทย์ขั้นต่ำ 3)",
                 "Collected by our code through APIs and a calendar file, raw responses kept so runs repeat exactly · "
                 "4 providers, 6 datasets (the brief asks for 3)"))

    with st.expander(t("ดึงข้อมูลแต่ละแหล่งอย่างไร", "How each source was collected")):
        table([
            ("OpenStreetMap", "Overpass API",
             t("ส่งคำค้นขอขอบเขตเขตทั้งหมดของกรุงเทพฯ และสถานที่ในกรอบรอบกล้องทุกตัว (เผื่อขอบ ~3 กม.) แล้วรวมสถานที่ซ้ำ (ชื่อเดียวกัน ห่างกันไม่ถึง 400 ม.)",
               "query all Bangkok district boundaries and the places in a box around every camera (~3 km margin); merge duplicates (same name within 400 m)"),
             t(f"ได้ครบ {s['districts']} เขต · กล้องทุกตัวอยู่ใน 1 เขตพอดี", f"all {s['districts']} districts · every camera in exactly one district")),
            (t("OpenStreetMap: ถนน", "OpenStreetMap: roads"), "Overpass API",
             t("ขอถนนสายหลัก (ทางด่วน ถนนสายหลัก สายรอง และทางเชื่อม) ในกรอบรอบกล้อง เผื่อขอบ ~2 กม. แล้วตัดเป็นช่วงระหว่างจุดต่อพร้อมความยาว",
               "main roads (motorway to tertiary, with ramps) in a box around the cameras (~2 km margin), split into segments with their length"),
             t("กล้องทุกตัวอยู่ห่างถนนไม่เกิน 60 ม. · ชื่อถนนตรงกับชื่อในข้อมูลกล้องครบทุกตัวที่มีชื่อถนน",
               "every camera within 60 m of a road · road names match the camera data for every camera that has one")),
            ("Open-Meteo", "Historical Weather API",
             t("ขอข้อมูลรายชั่วโมงของพิกัดกล้องทั้ง 100 ตัวในคำขอเดียว: ฝน อุณหภูมิ ความชื้น เมฆ ลม", "hourly data for all 100 camera locations in one request: rain, temperature, humidity, cloud, wind"),
             t("ครบ 100 × 168 ชั่วโมง ไม่มีค่าหาย · กล้องตกอยู่ใน 9 ช่องตาราง (ห่างกันราว 8 กม.)", "all 100 × 168 hours, nothing missing · cameras fall into 9 grid cells (~8 km apart)")),
            (t("ปฏิทิน Google", "Google Calendar"), t("ไฟล์ .ics", ".ics file"),
             t("ดาวน์โหลดไฟล์ปฏิทินแล้วอ่านเองด้วยโค้ดของเรา (ลอง Nager.Date API ก่อน แต่ไม่มีข้อมูลของไทย)",
               "download the calendar file and parse it with our own code (Nager.Date API was tried first; it has no Thai data)"),
             t("ไม่มีวันหยุดในสัปดาห์ที่ศึกษา วันหยุดที่ใกล้ที่สุดคือ 12 ส.ค.", "no holiday in the study week; the nearest is 12 Aug")),
            ("Traffy Fondue", "public API",
             t("ดึงทีละ 1,000 เรื่อง แปลงเวลาเป็นเวลาไทย เก็บเฉพาะ 25-31 ส.ค. ไม่เก็บที่อยู่และรูป",
               "1,000 reports per page, times converted to Bangkok time, only 25-31 Aug kept; no addresses or photos stored"),
             t(f"{s['traffy_reports']:,} เรื่อง · อยู่ห่างกล้องไม่เกิน 500 ม. {s['traffy_near_camera']:,} เรื่อง",
               f"{s['traffy_reports']:,} reports · {s['traffy_near_camera']:,} within 500 m of a camera")),
        ], [t("แหล่ง", "source"), t("ช่องทาง", "access"), t("ทำอย่างไร", "how"), t("ตรวจแล้วได้", "checked")])

    with st.expander(t("ข้อมูลสองแหล่งสอดคล้องกันไหม: ฝนกับเรื่องร้องเรียนน้ำท่วม", "Do two sources agree? Rain and flooding reports")):
        rf = tables["rain_flood_daily"]
        rf["day"] = rf["date"].map(date_label)
        r = np.corrcoef(rf["rain_mm"], rf["flooding_reports"])[0, 1]
        fig = go.Figure()
        fig.add_bar(x=rf["day"], y=rf["rain_mm"], name=t("ฝน (มม.)", "rain (mm)"), marker_color=SERIES[0])
        fig.add_scatter(x=rf["day"], y=rf["flooding_reports"], name=t("เรื่องร้องเรียนน้ำท่วม", "flooding reports"),
                        yaxis="y2", mode="lines+markers", line=dict(color=SERIES[1], width=3))
        fig.update_layout(yaxis=dict(title=t("ฝนเฉลี่ยทั้งวัน (มม.)", "daily rain (mm)")),
                          yaxis2=dict(title=t("เรื่อง", "reports"), overlaying="y", side="right", showgrid=False))
        st.plotly_chart(style(fig, 320), width="stretch")
        st.caption(t(f"ฝนจากแบบจำลองอากาศ กับเรื่องที่ประชาชนแจ้ง เป็นข้อมูลคนละแหล่งกันเลย แต่ขึ้นลงตามกัน (r = {r:.2f}) "
                     "จึงช่วยยืนยันว่าข้อมูลทั้งสองแหล่งเชื่อถือได้ · มีแค่ 7 วัน จึงเป็นหลักฐานประกอบ ไม่ใช่ข้อพิสูจน์",
                     f"Rain from a weather model and reports from citizens are completely separate sources, yet they rise and "
                     f"fall together (r = {r:.2f}), which supports both · only 7 days, so this is supporting evidence, not proof"))

    with st.expander(t("แยกประเภทเรื่องร้องเรียน Traffy อย่างไร", "How Traffy reports were categorised")):
        st.markdown(t(
            "ช่องประเภทเรื่องจาก Traffy ว่างทุกเรื่อง จึงแยกเองจากคำในข้อความ และใช้แค่ 2 ประเภท:\n\n"
            "- **น้ำท่วม:** น้ำท่วม, ท่วมขัง, น้ำขัง, น้ำรอการระบาย · สุ่มอ่าน 15 เรื่อง ถูกราว 13 เรื่อง\n"
            "- **รถติด:** รถติด, จราจรติด, ติดขัด · สุ่มอ่าน 15 เรื่อง ถูกราว 12 เรื่อง\n\n"
            "คำว่า \"จราจร\" อย่างเดียวไม่นับ เพราะไปตรงกับ \"ผิวจราจร\" (ถนนพัง) และ \"กฎจราจร\" ด้วย "
            "การแยกด้วยคำจึงเหมาะกับการดูแนวโน้มและจำนวนรวม ไม่เหมาะกับการตัดสินทีละเรื่อง",
            "Traffy's own category field is empty for every report, so we categorised them from the words in the text, and "
            "use only two categories:\n\n"
            "- **Flooding:** น้ำท่วม, ท่วมขัง, น้ำขัง, น้ำรอการระบาย · about 13 of 15 random reports correct\n"
            "- **Traffic jam:** รถติด, จราจรติด, ติดขัด · about 12 of 15 correct\n\n"
            "The word \"จราจร\" (traffic) alone is not enough: it also matches road-surface and traffic-law complaints. Word "
            "rules suit trends and totals, not judging single reports."))


def method_model():
    st.markdown(t(
        "**ปัญหา:** ภาพ CCTV ชุดนี้ไม่มีป้ายกำกับ (ไม่มีใครวาดกรอบบอกว่ารถอยู่ตรงไหน) และการวาดกรอบเองด้วยมือหลายพันภาพใช้เวลามากเกินไป "
        "เราจึงใช้วิธี ครูสอนนักเรียน:\n\n"
        "1. **โมเดลครู (teacher)** คือโมเดลตรวจจับวัตถุขนาดใหญ่ 2 ตัวที่ถูกฝึกมาแล้วจากภาพทั่วไปจำนวนมาก (ชุดข้อมูล COCO) "
        "ได้แก่ YOLO26-x และ RF-DETR-L เราให้ทั้งสองตัวหารถในภาพ แล้วเก็บเฉพาะกรอบที่ทั้งคู่เห็นตรงกัน "
        "หรือกรอบที่ตัวใดตัวหนึ่งมั่นใจสูงมาก ครูแม่นแต่ช้าและหนัก\n"
        "2. **ป้ายกำกับอัตโนมัติ:** ให้ครูวาดกรอบรถ (รถยนต์ รถจักรยานยนต์ รถบัส รถบรรทุก) ให้ประมาณ 6,000 ภาพ แทนการวาดด้วยมือ\n"
        "3. **โมเดลนักเรียน (student)** คือ RF-DETR-Small ที่เราเทรนเองจากป้ายกำกับของครู ตัวเล็กและเร็ว "
        "(ประมาณ 0.03 วินาทีต่อภาพ) ใช้นับรถจริงทั้ง 60,467 ภาพ\n\n"
        "**ทำไมไม่ใช้ครูนับเลย:** ครูช้ากว่ามากเมื่อต้องนับทุกภาพ และโจทย์กำหนดให้ต้องเทรนโมเดลใหม่เอง",
        "**The problem:** these CCTV images have no labels (nobody has drawn boxes around the vehicles), and drawing thousands "
        "of boxes by hand would take too long. So we used teacher-student training:\n\n"
        "1. **The teacher** is two large object detectors already trained on a big set of everyday photos (COCO): "
        "**YOLO26-x** and RF-DETR-L. Both look for vehicles, and we keep the boxes they agree on, or that one of them "
        "is very sure about. The teacher is accurate but slow and heavy.\n"
        "2. **Automatic labels:** the teacher draws the vehicle boxes (car, motorcycle, bus, truck) on about 6,000 frames, "
        "instead of people drawing them.\n"
        "3. **The student** is RF-DETR-Small, trained by us on the teacher's labels. It is small and fast (about 0.03 "
        "seconds per image) and counts all 60,467 frames.\n\n"
        "**Why not let the teacher count everything?** It is much slower over every frame, and the project requires "
        "training a new model."))

    with st.expander(t("ครูเลือกกรอบไหนเก็บไว้", "Which boxes the teacher keeps")):
        table([(t("ทั้งสองโมเดลเห็นตรงกัน", "both models find it"), t("YOLO มั่นใจ ≥ 0.10 และ RF-DETR ≥ 0.20", "YOLO score ≥ 0.10 and RF-DETR ≥ 0.20")),
               (t("YOLO26-x เห็นตัวเดียว", "only YOLO26-x finds it"), t("มั่นใจ ≥ 0.25", "score ≥ 0.25")),
               (t("RF-DETR-L เห็นตัวเดียว", "only RF-DETR-L finds it"), t("มั่นใจ ≥ 0.50", "score ≥ 0.50"))],
              [t("กรณี", "case"), t("เก็บไว้ถ้า", "kept if")])
        st.caption(t("สองโมเดลเห็นตรงกันเป็นหลักฐานที่ดี จึงยอมรับแม้มั่นใจไม่สูง · ทดสอบบน 200 ภาพ ครูแบบรวมเจอรถที่โมเดลส่วนใหญ่เห็นตรงกัน 99.9% "
                     "ขณะที่ RF-DETR-L ตัวเดียวเจอ 93.5% และ YOLO26-x ตัวเดียวเจอ 98.2%",
                     "Two models agreeing is strong evidence, so agreed boxes are kept even at low confidence · on 200 test frames "
                     "the combined teacher found 99.9% of the vehicles most models agree on, RF-DETR-L alone 93.5%, YOLO26-x alone 98.2%"))

    with st.expander(t("แบ่งกล้องไว้เทรนกับไว้ทดสอบอย่างไร", "How cameras were split for training and testing")):
        table([(t("เทรน", "train"), 70, 58, "4,486", t("ใช้สอนโมเดล", "training")),
               (t("ตรวจระหว่างเทรน", "validation"), 10, 8, "500", t("ดูความคืบหน้าและเลือกเกณฑ์ความมั่นใจ", "monitoring, choosing the threshold")),
               (t("ทดสอบ", "test"), 20, 15, "1,000", t("ใช้วัดผลครั้งสุดท้ายเท่านั้น", "final evaluation only"))],
              [t("กลุ่ม", "split"), t("กล้อง", "cameras"), t("จุดติดตั้ง", "sites"), t("ภาพ", "frames"), t("ใช้ทำอะไร", "use")])
        st.caption(t("แบ่งตามจุดติดตั้ง กล้อง 2 ตัวบนสะพานลอยเดียวกันจึงอยู่กลุ่มเดียวกันเสมอ กล้องทดสอบจึงเป็นมุมที่โมเดลไม่เคยเห็นจริง ๆ · "
                     "ภาพที่เลือกมา: กลางวัน 30% กลางวันฝนตก 30% โพล้เพล้ 10% กลางคืน 30% และเพิ่มภาพที่มีรถบัส เพราะรถบัสมีน้อย",
                     "Split by site, so two cameras on one footbridge always share a group and test views are truly unseen · "
                     "frames: 30% day, 30% rainy day, 10% dusk, 30% night, plus extra frames with buses, which are rare"))

    st.subheader(t("เทียบโมเดลนักเรียนที่ลอง", "Student models we tried"))
    sc = tables["student_comparison"]
    show = pd.DataFrame({
        t("โมเดล", "model"): sc["run_id"],
        t("ความแม่นในการหารถ (AP50)", "detection accuracy (AP50)"): sc["AP50"],
        t("นับพลาดเฉลี่ย (คันต่อภาพ)", "count error (vehicles per frame)"): sc["count_MAE_total"],
        t("นับขาด/เกิน (%)", "under/over count (%)"): sc["count_bias_pct"],
        t("เวลา (วินาทีต่อภาพ)", "time (seconds per image)"): sc["sec_per_img"],
    }).sort_values(t("นับพลาดเฉลี่ย (คันต่อภาพ)", "count error (vehicles per frame)"))
    st.dataframe(show, hide_index=True, width="stretch")
    st.caption(t("ประเมินบนกล้อง 20 ตัวที่ไม่เคยใช้เทรน เทียบกับป้ายกำกับอัตโนมัติของโมเดลครู (ไม่มีป้ายกำกับที่วาดด้วยมือ) · "
                 "AP50 ยิ่งใกล้ 1 ยิ่งดี · โมเดลที่ใช้นับรถจริงคือ rfdetr_s_ckpt · yolo26s_pretrained คือโมเดลที่ยังไม่ได้เทรนกับภาพชุดนี้ ใช้เป็นตัวเทียบ",
                 "Evaluated on 20 cameras never used in training, against the teacher's automatic labels (no hand labels exist) · "
                 "AP50 closer to 1 is better · the counting model is rfdetr_s_ckpt · yolo26s_pretrained is not trained on these "
                 "images and serves as the baseline"))
    with st.expander(t("ความแม่นแยกตามประเภทรถ", "Accuracy by vehicle type")):
        per = sc.sort_values("AP50", ascending=False)
        st.dataframe(pd.DataFrame({t("โมเดล", "model"): per["run_id"],
                                   **{n(c): per[f"AP50_{c}"] for c in CLASSES}}), hide_index=True, width="stretch")
        best, base = sc.set_index("run_id").loc["rfdetr_s_ckpt"], sc.set_index("run_id").loc["yolo26s_pretrained"]
        st.caption(t(f"ค่า AP50 ยิ่งใกล้ 1 ยิ่งดี · การเทรนช่วยมากที่สุดกับรถจักรยานยนต์ ({base['AP50_motorcycle']:.2f} → {best['AP50_motorcycle']:.2f}) "
                     "· รถบัสและรถบรรทุกแม่นน้อยที่สุด เพราะมีน้อยในภาพ และครูเองก็สับสนรถตู้สีขาวกับรถบัสบ้าง",
                     f"AP50 closer to 1 is better · training helped motorcycles most ({base['AP50_motorcycle']:.2f} → "
                     f"{best['AP50_motorcycle']:.2f}) · buses and trucks are the least accurate: they are rare, and the "
                     "teacher sometimes labels white vans as buses"))


def method_validation():
    v = findings["count_validation"]
    ind = {r["run"]: r for r in v["independent_detector"] if r["subset"] == "all 200 frames"}
    stu, tea = ind["student (RF-DETR-S)"], ind["teacher (ens_v1)"]
    aud = {r["bucket"]: r for r in v["visual_audit"]}
    al = aud["all"]
    st.markdown(t(
        "**ทำไมต้องทำ:** ตารางเทียบโมเดลในแท็บก่อนหน้าวัดว่านักเรียนเลียนแบบครูได้ดีแค่ไหน แต่ถ้าครูพลาด นักเรียนก็พลาดตาม "
        "จึงตรวจเพิ่มอีก 3 วิธีที่ไม่ได้อาศัยครู\n\n"
        f"**1. เทียบกับโมเดลอิสระ:** ใช้ Grounding DINO ซึ่งเป็นโมเดลอีกแบบที่ไม่ได้อยู่ในครู หารถใน {stu['frames']} ภาพ "
        f"รถที่โมเดลอิสระเจอ โมเดลของเราเจอด้วย **{100 * stu['share_of_gdino_found']:.0f}%** "
        f"ส่วนครูเจอ {100 * tea['share_of_gdino_found']:.0f}% แปลว่าโมเดลของเราดีเท่าครู",
        "**Why:** the comparison in the previous tab measures how well the student copies the teacher; if the teacher "
        "is wrong, the student is wrong too. So we checked three more ways that do not rely on the teacher.\n\n"
        f"**1. An independent detector:** Grounding DINO, a different kind of model that is not part of the teacher, "
        f"looked for vehicles in {stu['frames']} frames. Our model also found **{100 * stu['share_of_gdino_found']:.0f}%** "
        f"of the vehicles it found, the teacher {100 * tea['share_of_gdino_found']:.0f}%: our model is as good as the teacher."))
    with st.expander(t("ตารางเทียบกับโมเดลอิสระแบบเต็ม", "Full comparison with the independent detector")):
        names = {"student (RF-DETR-S)": ("โมเดลของเรา (RF-DETR-S)", "our model (RF-DETR-S)"), "teacher (ens_v1)": ("ครู", "teacher"),
                 "RF-DETR-L alone": ("RF-DETR-L ตัวเดียว", "RF-DETR-L alone"), "YOLO26-x 1280 alone": ("YOLO26-x ตัวเดียว", "YOLO26-x alone")}
        table([(t(*names[k]), f"{r['boxes']:,}", f"{100 * r['share_of_gdino_found']:.0f}%", f"{r['count_corr_with_gdino']:.2f}")
               for k, r in ind.items()],
              [t("โมเดล", "model"), t("กรอบทั้งหมด", "boxes"), t("เจอรถที่โมเดลอิสระเจอ", "finds the independent detector's vehicles"),
               t("จำนวนต่อภาพขึ้นลงตามกัน (r)", "per-frame counts agree (r)")])
        st.caption(t("โมเดลตัวเดียวตีกรอบน้อยกว่า จึงพลาดรถที่โมเดลอิสระเจอมากกว่า · ครูที่รวมสองโมเดลและโมเดลของเราเจอรถครบกว่าตัวเดียวชัดเจน · "
                     "โมเดลอิสระก็พลาดได้ ตัวเลขนี้จึงใช้เทียบกันระหว่างโมเดล ไม่ใช่ความแม่นจริง",
                     "Single models draw fewer boxes and miss more of the independent detector's vehicles · the combined "
                     "teacher and our model find clearly more · the independent detector also makes mistakes, so these numbers "
                     "compare models; they are not true accuracy"))

    st.markdown(t(
        f"**2. ให้ Claude (AI ที่ดูภาพได้) ตรวจภาพตัวอย่าง:** {al['frames']:.0f} ภาพจากกล้องที่ไม่เคยใช้เทรน ทั้งกลางวัน ฝนตก โพล้เพล้ และกลางคืน "
        f"โมเดลตีกรอบผิด (ไม่ใช่รถ) แค่ {al['false_boxes']:.0f} จาก {al['student_boxes']:.0f} กรอบ "
        f"แต่**นับขาดราว {abs(100 * al['count_bias']):.0f}%** หรือประมาณ 1 ใน 5 คัน ส่วนใหญ่เป็นรถจอด รถไกล ๆ "
        "และรถจักรยานยนต์ตอนกลางคืน",
        f"**2. Sample check by Claude (a multimodal LLM):** {al['frames']:.0f} frames from cameras never used in training, by day, in rain, at dusk "
        f"and at night. Only {al['false_boxes']:.0f} of {al['student_boxes']:.0f} boxes were not a vehicle, but the "
        f"model **missed about {abs(100 * al['count_bias']):.0f}%** of the vehicles, about 1 in 5, mostly parked or "
        "distant vehicles and motorcycles at night."))
    buckets = [("day_dry", ("กลางวัน", "day")), ("day_rain", ("กลางวันฝนตก", "day, rain")),
               ("dusk", ("โพล้เพล้", "dusk")), ("night", ("กลางคืน", "night")), ("all", ("รวม", "all"))]
    table([(t(*lab), f"{aud[k]['frames']:.0f}", f"{aud[k]['true_seen']:.0f}", f"{aud[k]['student_boxes']:.0f}",
            f"{aud[k]['false_boxes']:.0f}", f"{aud[k]['missed']:.0f}", f"{abs(100 * aud[k]['count_bias']):.0f}%") for k, lab in buckets],
          [t("ช่วง", "condition"), t("ภาพ", "frames"), t("รถที่ Claude เห็น", "vehicles Claude saw"), t("กรอบของโมเดล", "model boxes"),
           t("กรอบผิด", "false boxes"), t("รถที่นับขาด", "missed"), t("นับขาด", "undercount")])
    st.image(str(DATA / "method" / "audit_night.jpg"),
             caption=t("ตัวอย่างภาพกลางคืนที่ Claude ตรวจ: ซ้ายภาพจริง ขวากรอบจากโมเดล", "A night frame from the check: left the image, right the model's boxes"))
    st.caption(t("ช่วงละ 6 ภาพ ตัวเลขจึงเป็นค่าคร่าว ๆ · รถที่เล็กหรือเบลอจนตัดสินไม่ได้ไม่นับทั้งสองฝั่ง · ไม่ใช่ค่าจริง และตรวจซ้ำอาจได้ตัวเลขต่างไปบ้าง",
                 "6 frames per condition, so the numbers are rough · vehicles too small or blurred to judge are left out on both sides · not true accuracy, and a second check could give somewhat different numbers"))

    th = v["threshold_sensitivity"]
    st.markdown(t(
        "**3. ลองเปลี่ยนเกณฑ์ความมั่นใจของโมเดล:** โมเดลให้คะแนนความมั่นใจกับทุกกรอบ เราใช้กรอบที่ได้ 0.40 ขึ้นไป "
        "ถ้าเปลี่ยนเป็น 0.30 หรือ 0.50 จำนวนรถเปลี่ยนไปราว 20% แต่ข้อสรุปไม่เปลี่ยน เวลาพีคเหมือนเดิมทุกค่า "
        "และจุดที่รถเพิ่มมากที่สุดตอนเย็นยังเป็นชุดเดิม",
        "**3. Changing the model's confidence threshold:** the model scores every box; we keep boxes scoring 0.40 or more. "
        "At 0.30 or 0.50 the number of vehicles changes by about 20%, but the findings do not: the peak times are the "
        "same at every threshold, and so are the locations with the strongest evening rush."))
    st.dataframe(pd.DataFrame({
        t("เกณฑ์", "threshold"): [k.split()[-1] for k in th],
        t("รถต่อภาพ", "vehicles per frame"): [r["vehicles per frame"] for r in th.values()],
        t("พีคเย็นวันธรรมดา", "weekday evening peak"): [r["weekday evening peak"] for r in th.values()],
        t("พีคเช้าวันธรรมดา", "weekday morning peak"): [r["weekday morning peak"] for r in th.values()],
        t("พีควันหยุด", "weekend peak"): [r["weekend peak"] for r in th.values()],
        t("19:00 น้อยกว่าพีคเย็น", "19:00 below evening peak"): [f"{100 * float(r['19:00 below evening peak']):.0f}%" for r in th.values()],
        t("3 จุดที่เย็นรถเพิ่มมากที่สุด (รหัสกล้อง)", "top-3 evening rush (camera id)"): [r["top-3 evening-rush cameras"] for r in th.values()],
        t("10 อันดับแรกตรงกับ 0.40", "top-10 same as at 0.40"): [r["top-10 overlap with 0.40"] for r in th.values()],
    }), hide_index=True, width="stretch")
    st.info(t(
        "**สรุป:** ตัวเลขใช้เทียบกล้องเดียวกันต่างเวลาได้ดี แต่จำนวนรถจริงมากกว่าที่นับได้ราว 1 ใน 5 และตอนมืดนับขาดมากกว่ากลางวัน "
        "ตัวเลขหลังมืดจึงควรอ่านคร่าว ๆ",
        "**In short:** the counts compare a camera with itself over time well, but there are about 1 in 5 more vehicles "
        "than counted, and more are missed after dark, so figures after dark are rough."))


def method_table():
    st.markdown(t(
        f"**ตารางวิเคราะห์** รวมทุกอย่างไว้ในตารางเดียว 1 แถว = กล้อง 1 ตัว ใน 1 ช่วง 10 นาที "
        f"รวม {len(slots):,} แถว ({len(cams)} กล้อง × 90 ช่วงต่อวัน × 7 วัน) แต่ละแถวมีสถานะภาพ จำนวนรถแต่ละประเภท ฝน "
        "เขต ประเภทกล้อง และสถานที่รอบกล้อง ทุกหน้าของแดชบอร์ดใช้ตารางนี้\n\n"
        "- **ช่องที่ไม่มีภาพใช้ได้จะเว้นว่าง ไม่ใส่ 0** เพื่อไม่ให้ค่าเฉลี่ยต่ำกว่าจริง\n"
        "- **จำนวนรถ = จำนวนรถที่เห็นในภาพ** บอกว่าถนนแน่นแค่ไหน แต่ไม่ได้บอกความเร็ว หรือจำนวนรถที่วิ่งผ่านต่อชั่วโมง\n"
        "- **เทียบแต่ละกล้องกับค่าเฉลี่ยของตัวเอง:** กล้องแต่ละตัวมองเห็นถนนยาวไม่เท่ากัน กล้องที่เห็นถนนยาวจะนับรถได้เยอะเสมอ "
        "จึงใช้ \"เท่าของปกติ\" แทน เช่น 1.0 = ปกติของจุดนั้น, 2.0 = รถเยอะเป็นสองเท่าของปกติ\n"
        "- **ทุกกล้องมีน้ำหนักเท่ากัน** เวลาคิดค่าทั้งเมือง กล้องที่เห็นรถเยอะจะไม่กลบกล้องอื่น\n"
        "- **ระดับบนแผนที่และหน้าภาพรวม** (โล่ง ปกติ หนาแน่น หนาแน่นมาก) วัดจากถนนเต็มแค่ไหน (รถทับพื้นที่ถนนในภาพกี่ส่วน "
        "พื้นที่ถนนหาจากภาพด้วยโมเดลแยกถนน) เทียบกับสัปดาห์ของจุดนั้นเอง: โล่ง = 1 ใน 3 ของเวลาที่โล่งที่สุด · หนาแน่น = แน่นกว่า 80% ของเวลา · "
        "หนาแน่นมาก = 5% ของเวลาที่ถนนเต็มที่สุดของจุดนั้น\n"
        "- **รถหนาแน่นผิดปกติ** ใช้จำนวนรถ เทียบกับเวลาเดียวกันของวันอื่น: สูงกว่าค่ามัธยฐานของวันอื่นอย่างน้อย 3 เท่าของค่าเบี่ยงเบนแบบทนทาน นาน 20 นาทีขึ้นไป",
        f"**The analysis table** puts everything in one table: one row = one camera in one 10-minute slot, "
        f"**{len(slots):,} rows** ({len(cams)} cameras × 90 slots a day × 7 days). Each row has the image status, vehicles "
        "per class, rain, district, camera type and nearby places. Every page of this dashboard reads it.\n\n"
        "- **Slots without a usable image are left empty, not 0,** so averages are not pulled down.\n"
        "- **A count = vehicles visible in the frame:** how crowded the road looks, not speed or vehicles per hour.\n"
        "- **Each camera is compared with its own average:** cameras see stretches of road of different length, and one "
        "that sees a long stretch always counts more. So we use \"times normal\": 1.0 = normal for that spot, 2.0 = twice "
        "its normal.\n"
        "- **Every camera has equal weight** in city-wide figures, so busy views do not drown out the rest.\n"
        "- **Levels on the map and overview** (light, normal, busy, very busy) measure how full the road is (share of the "
        "road in frame covered by vehicles; road area from a road segmentation model) against the same place's own week: "
        "light = the emptiest third of the time · busy = fuller than 80% of the time · very busy = the fullest 5% of that place's week\n"
        "- **Unusual congestion** uses the vehicle count against the same time on other days: at least 3 robust standard "
        "deviations above the other days' median, for 20 minutes or more."))

    with st.expander(t("ในตารางมีอะไรบ้าง", "What the table holds")):
        table([(t("เวลา", "time"), t("ช่วง 10 นาที วันที่ วันธรรมดา/วันหยุด ชั่วโมง กลางวัน/โพล้เพล้/กลางคืน", "10-minute slot, date, weekday/weekend, hour, day/dusk/night"),
                t("ขั้น 3, 4, 6", "steps 3, 4, 6")),
               (t("ภาพ", "image"), t("ไฟล์ภาพ สถานะ (ใช้ได้/ไม่มีภาพ/ขาว/แถบสี/เสีย) ความสว่าง ความคมชัด", "file, status (ok/missing/blank/test pattern/broken), brightness, contrast"),
                t("ขั้น 1, 2, 6", "steps 1, 2, 6")),
               (t("จำนวนรถ", "vehicles"), t("รถยนต์ รถจักรยานยนต์ รถบัส รถบรรทุก รวม", "car, motorcycle, bus, truck, total"), t("โมเดลนับรถ", "counting model")),
               (t("อากาศ", "weather"), t("ฝนชั่วโมงนั้นและ 3 ชั่วโมงก่อน ระดับฝน อุณหภูมิ ความชื้น เมฆ ลม", "rain this hour and the past 3 hours, rain level, temperature, humidity, cloud, wind"),
                "Open-Meteo"),
               (t("กล้อง", "camera"), t("ชื่อ เขต ถนน ประเภทกล้อง พิกัด จุดติดตั้ง สถานีรถไฟฟ้าใกล้สุด จำนวนโรงเรียน ห้าง ตลาด ฯลฯ ใน 500 ม.",
                                         "name, district, road, camera type, coordinates, site, nearest rail station, schools, malls, markets ... within 500 m"),
                t("ขั้น 5 + OpenStreetMap", "step 5 + OpenStreetMap"))],
              [t("กลุ่ม", "group"), t("ข้อมูล", "fields"), t("มาจาก", "from")])

    with st.expander(t("ตัวอย่างการคิด \"เท่าของปกติ\"", "Worked example of \"times normal\"")):
        cid = int(cams.sort_values("pm_rel", ascending=False).iloc[0]["camera_id"])
        c = ok[ok["camera_id"] == cid]
        normal = c["total_vehicles"].mean()
        pm = c[(c["day_type"] == "weekday") & c["hhmm"].between("16:30", "18:30")]["total_vehicles"].mean()
        name = cams.set_index("camera_id").loc[cid, "name_th" if TH else "location_en"]
        st.markdown(t(
            f"กล้อง {cid} ({name}) ทั้งสัปดาห์เห็นรถเฉลี่ย {normal:.1f} คัน ต่อภาพ นี่คือ \"ปกติ\" ของจุดนี้ "
            f"ช่วงเย็นวันธรรมดา 16:30-18:30 เห็นเฉลี่ย {pm:.1f} คัน จึงเท่ากับ {pm:.1f} ÷ {normal:.1f} = {pm / normal:.1f} เท่าของปกติ "
            "เป็นจุดที่ตอนเย็นรถเพิ่มมากที่สุดในกล้องทั้งหมด\n\n"
            "ถ้าเทียบด้วยจำนวนคันตรง ๆ จุดนี้จะดูไม่โดดเด่น เพราะกล้องบางตัวเห็นถนนยาวกว่าและนับได้ 30 คันต่อภาพเป็นปกติ",
            f"Camera {cid} ({name}) sees {normal:.1f} vehicles per frame on average over the week: that is its "
            f"\"normal\". On weekday evenings 16:30-18:30 it sees {pm:.1f}, so {pm:.1f} ÷ {normal:.1f} = "
            f"**{pm / normal:.1f}× normal**, the strongest evening rush of all cameras.\n\n"
            "In raw vehicles it would not stand out, because some cameras see a longer stretch and count 30 per frame as normal."))


def method_analyses():
    st.markdown(t("ทุกการวิเคราะห์ใช้ตารางวิเคราะห์ตารางเดียวกัน กดแต่ละข้อเพื่อดูวิธีและผลหลัก",
                  "Every analysis reads the same analysis table. Open each one for the method and the main result."))
    A, B, C, D, E, F, H, I, J, K = (findings[f"{k}_findings"] for k in "ABCDEFHIJK")
    nm = cams.set_index("camera_id")["name_th" if TH else "location_en"]

    with st.expander(t("A · ช่วงไหนรถเยอะ (หน้าภาพรวม)", "A · When is traffic busiest? (overview)")):
        wm, we_, wp = A["weekday_morning_peak"], A["weekday_evening_peak"], A["weekend_peak"]
        st.markdown(t(
            "**วิธี:** เฉลี่ย \"เท่าของปกติ\" ของแต่ละกล้องในแต่ละช่วง 10 นาที แล้วเฉลี่ยทุกกล้อง แยกวันธรรมดากับวันหยุด\n\n"
            f"**ผล:** วันธรรมดาพีคเช้า {wm['time']} ({wm['rel']:.2f} เท่า) พีคเย็น {we_['time']} ({we_['rel']:.2f} เท่า) "
            f"วันหยุดพีค {wp['time']} ({wp['rel']:.2f} เท่า) · เช้าวันหยุด 06:00-09:00 รถน้อยกว่าวันธรรมดา "
            f"{100 * (1 - A['weekend_to_weekday_ratio_06_09h']):.0f}% แต่ช่วงเที่ยงแทบเท่ากัน",
            "**Method:** average each camera's \"times normal\" per 10-minute slot, then average all cameras, weekdays and weekend apart.\n\n"
            f"**Result:** weekday morning peak {wm['time']} ({wm['rel']:.2f}×), evening peak {we_['time']} ({we_['rel']:.2f}×), "
            f"weekend peak {wp['time']} ({wp['rel']:.2f}×) · weekend mornings 06:00-09:00 have "
            f"{100 * (1 - A['weekend_to_weekday_ratio_06_09h']):.0f}% less traffic than weekdays, but midday is about the same"))

    with st.expander(t("B · ที่ไหนรถเพิ่มมากช่วงเร่งด่วน (หน้าภาพรวม, แผนที่)", "B · Where does the rush build up? (overview, map)")):
        top = B["strongest_evening_rush_cameras"]
        low = B["weakest_evening_rush_cameras"]
        st.markdown(t(
            "**วิธี:** ดูว่าช่วงเช้า (07:00-09:00) และเย็น (16:30-18:30) ของวันธรรมดา แต่ละกล้องรถเป็นกี่เท่าของปกติ แล้วรวมเป็นรายเขตและรายถนน\n\n"
            "**ผล:** เย็นรถเพิ่มมากที่สุด " + ", ".join(f"{nm[int(k)]} ({r['pm_rel']:.1f} เท่า)" for k, r in list(top.items())[:3])
            + " · ตอนเย็นรถแทบไม่เพิ่มเลย " + ", ".join(f"{nm[int(k)]} ({r['pm_rel']:.1f} เท่า)" for k, r in list(low.items())[:2]),
            "**Method:** each camera's weekday morning (07:00-09:00) and evening (16:30-18:30) level vs its normal, then by district and road.\n\n"
            "**Result:** strongest evening rush " + ", ".join(f"{nm[int(k)]} ({r['pm_rel']:.1f}×)" for k, r in list(top.items())[:3])
            + " · hardly any evening rush at " + ", ".join(f"{nm[int(k)]} ({r['pm_rel']:.1f}×)" for k, r in list(low.items())[:2])))

    with st.expander(t("C · จุดไหนมีรูปแบบคล้ายกัน (หน้าแผนที่, สำรวจรายกล้อง)", "C · Which places behave alike? (map, camera explorer)")):
        sizes = {int(k): v["cameras"] for k, v in C["clusters"].items()}
        sil = C["k_selection"][str(C["k"])]["silhouette"]
        st.markdown(t(
            "**วิธี:** อธิบายแต่ละกล้องด้วย \"รูปร่าง\" ของกราฟรายชั่วโมง (ไม่ใช่จำนวนรถ) แล้วจัดกลุ่มด้วย k-means ลองตั้งแต่ 2-6 กลุ่ม "
            f"เลือก {C['k']} กลุ่ม เพราะคะแนนแทบเท่ากับ 2 กลุ่ม แต่แยกกลุ่มที่อธิบายได้ชัดออกมาเพิ่มอีกกลุ่ม\n\n"
            "**ผล:** " + " · ".join(f"{cluster_name(k)} {v} กล้อง" for k, v in sorted(sizes.items(), key=lambda x: -x[1]))
            + f"\n\nคะแนนความแยกกลุ่ม (silhouette) แค่ {sil:.2f} แปลว่ากล้องไม่ได้แบ่งเป็นกลุ่มชัดเจน กลุ่มเป็นแค่ตัวสรุปรูปแบบที่พบบ่อย",
            "**Method:** describe each camera by the *shape* of its hourly curve (not its size) and group with k-means, "
            f"trying 2-6 groups; {C['k']} were chosen because the score ties with 2 and an extra, clearly interpretable group appears.\n\n"
            "**Result:** " + " · ".join(f"{cluster_name(k)} {v} cameras" for k, v in sorted(sizes.items(), key=lambda x: -x[1]))
            + f"\n\nThe separation score (silhouette) is only {sil:.2f}: cameras do not fall into sharp groups; the groups summarise common shapes."))

    with st.expander(t("D · ฝนทำให้รถหนาแน่นขึ้นไหม (หน้าสภาพอากาศ)", "D · Does rain change traffic? (weather page)")):
        eff = [r for r in D["rain_effect_occupancy"] if r["sample"] == "all hours"]
        dry = 100 * D["occupancy_dry_mean"]
        cnt = {r["rain_level"]: r for r in D["rain_effect"] if r["sample"] == "all hours"}
        st.markdown(t(
            "**วิธี:** ฝนมักตกช่วงบ่าย ถ้าเทียบภาพฝนตกกับไม่ตกตรง ๆ จะกลายเป็นเทียบบ่ายกับช่วงอื่น จึงเทียบ "
            "กล้องเดียวกัน ชั่วโมงเดียวกัน ประเภทวันเดียวกัน ระหว่างตอนฝนตกกับไม่ตก และหาช่วงความเชื่อมั่น 95% ด้วยการสุ่มซ้ำทีละกล้อง-วัน "
            f"· วัดความหนาแน่นด้วยรถทับพื้นที่ถนนในภาพ (ตอนไม่มีฝนเฉลี่ย {dry:.1f}%) และทำซ้ำด้วยจำนวนรถเพื่อตรวจ",
            "**Method:** rain falls mostly in the afternoon, so rainy vs dry frames would mostly compare afternoons with "
            "other hours. We compare the same camera, hour and day type with and without rain, with 95% intervals from resampling "
            f"camera-days · crowding is measured as the share of road covered (dry mean {dry:.1f}%), repeated with vehicle counts as a check."))
        table([(n(r["rain_level"]), f"{r['n_slots']:,}", f"{dry * (1 + r['effect_pct'] / 100):.1f}%",
                f"{r['effect_pct']:+.1f}% ({r['ci_lo']:+.1f} … {r['ci_hi']:+.1f})", f"{cnt[r['rain_level']]['effect_pct']:+.1f}%") for r in eff],
              [t("ระดับฝน", "rain"), t("ช่อง", "slots"), t("รถทับพื้นที่ถนน", "road covered"),
               t("เปลี่ยนจากไม่มีฝน (ช่วงความเชื่อมั่น 95%)", "change vs dry (95% interval)"), t("ตรวจด้วยจำนวนรถ", "check with counts")])
        lo = D["leave_one_day_out_occupancy"]
        st.caption(t(f"ฝนเล็กน้อยและปานกลางแทบไม่เปลี่ยน ฝนหนักแน่นขึ้นเล็กน้อย ({dry:.1f}% → {dry * (1 + eff[-1]['effect_pct'] / 100):.1f}%) "
                     f"แต่มีแค่ {eff[-1]['n_slots']} ช่อง ส่วนใหญ่ช่วงเที่ยงวันเสาร์ 29 วันเดียว และช่วงความเชื่อมั่นคร่อม 0 · "
                     f"ตัดวันเสาร์หรืออาทิตย์ออก ผลฝนหนักเหลือ {lo['2026-08-29']['heavy']:+.1f}% และ {lo['2026-08-30']['heavy']:+.1f}%",
                     f"Light and moderate rain barely change anything; heavy rain is a little fuller ({dry:.1f}% → "
                     f"{dry * (1 + eff[-1]['effect_pct'] / 100):.1f}%), but there are only {eff[-1]['n_slots']} slots, mostly one "
                     f"Saturday midday, and the interval includes 0 · leaving out Saturday or Sunday gives "
                     f"{lo['2026-08-29']['heavy']:+.1f}% and {lo['2026-08-30']['heavy']:+.1f}%"))
        wr = D["wet_road_effect"][0]
        st.markdown(t(
            "**ลองวัดถนนเปียกจากภาพด้วย:** ข้อมูลฝนมาจากแบบจำลองสภาพอากาศที่ละเอียดแค่ 8 กม. จึงลองให้โมเดลภาพ (SigLIP 2) บอกว่าถนนในภาพเปียกไหม "
            "ชั่วโมงละภาพทุกกล้อง เทียบกับภาพปกติของกล้องเดียวกัน ไม่ได้ติดป้ายกำกับเอง\n\n"
            f"**ผล:** ถนนเปียก {100 * wr['wet_frames'] / wr['frames']:.0f}% ของภาพ เกือบทั้งหมดเป็นพายุบ่ายที่ตกพร้อมกันทั้งเมือง 3 วัน (วันเสาร์ 29 ถึงวันจันทร์ 31 สิงหาคม) "
            "บอกได้ว่าพายุมาเมื่อไหร่ และพบว่าแบบจำลองสภาพอากาศให้ฝนบางวันที่ภาพไม่เห็น · ตอนถนนเปียกนับรถได้น้อยลง "
            f"{-wr['effect_pct']:.0f}% แต่สรุปไม่ได้ว่ารถน้อยลงจริง เพราะโมเดลนับรถพลาดมากขึ้นตอนฝนตก และวันฝนตกมีแค่ 3 วัน",
            "**We also tried measuring a wet road from the image:** rain comes from a weather model with an 8 km grid, so an image "
            "model (SigLIP 2) scored whether the road in frame is wet, one frame per camera per hour, against that camera's own usual "
            "frames, with no hand labels.\n\n"
            f"**Result:** the road is wet in {100 * wr['wet_frames'] / wr['frames']:.0f}% of frames, almost all in city-wide afternoon storms "
            "on 3 days (Sat 29 - Mon 31 Aug); it shows when storms hit, and that the weather model gives rain on some days the images do not "
            f"show · on a wet road {-wr['effect_pct']:.0f}% fewer vehicles are counted, but this does not show less traffic: the counting "
            "model misses more vehicles in rain, and only 3 days were wet"))

    with st.expander(t("E · บนถนนมีรถอะไรบ้าง (หน้าแผนที่, สำรวจรายกล้อง)", "E · What is on the road? (map, camera explorer)")):
        sh = E["overall_share"]
        hm = E["highest_motorcycle_share"]
        st.markdown(t(
            "**วิธี:** สัดส่วนรถแต่ละประเภทจากผลรวมจำนวนรถ แยกตามชั่วโมงและตามกล้อง\n\n"
            "**ผล:** " + " · ".join(f"{n(c)} {100 * sh[c]:.0f}%" for c in CLASSES)
            + " · รถจักรยานยนต์มากที่สุดที่ " + ", ".join(f"{nm[int(k)]} ({r['motorcycle']:.0f}%)" for k, r in list(hm.items())[:2])
            + " · รถบรรทุกมากช่วงสาย ๆ และหลบช่วงเร่งด่วน",
            "**Method:** each vehicle type's share of the total count, by hour and by camera.\n\n"
            "**Result:** " + " · ".join(f"{n(c)} {100 * sh[c]:.0f}%" for c in CLASSES)
            + " · most motorcycles at " + ", ".join(f"{nm[int(k)]} ({r['motorcycle']:.0f}%)" for k, r in list(hm.items())[:2])
            + " · trucks peak mid-morning and avoid the rush hours"))

    with st.expander(t("F · สิ่งรอบข้างเกี่ยวไหม (เอกสาร ANALYSIS.md)", "F · Do surroundings matter? (ANALYSIS.md)")):
        label = {"morning_rush": ("ช่วงเช้ารถเพิ่ม", "morning rush"), "motorcycle_share": ("สัดส่วนรถจักรยานยนต์", "motorcycle share"),
                 "night_ratio": ("กลางคืนยังมีรถ", "night traffic"), "weekend_ratio": ("วันหยุดยังมีรถ", "weekend traffic"),
                 "evening_rush": ("ช่วงเย็นรถเพิ่ม", "evening rush"),
                 "malls": ("ห้าง", "malls"), "markets": ("ตลาด", "markets"), "hospitals": ("โรงพยาบาล", "hospitals"),
                 "schools": ("โรงเรียน", "schools"), "universities": ("มหาวิทยาลัย", "universities"),
                 "log_dist_rail": ("ระยะถึงสถานีรถไฟฟ้า", "distance to rail")}
        st.markdown(t(
            "**วิธี:** หาความสัมพันธ์ (Spearman) ระหว่างรูปแบบรถของแต่ละกล้อง 5 แบบ กับสิ่งรอบกล้อง 6 แบบ รวม "
            f"{F['n_tests']} คู่ บนกล้อง {F['n_cameras']} ตัว ถ้าไม่มีอะไรเกี่ยวกันเลย จะบังเอิญผ่านได้ราว 1-2 คู่ ผลจริงผ่าน {len(F['ci_excludes_0'])} คู่",
            "**Method:** rank correlation (Spearman) between 5 traffic patterns per camera and 6 kinds of surroundings, "
            f"{F['n_tests']} pairs on {F['n_cameras']} cameras. By chance about 1-2 would pass; {len(F['ci_excludes_0'])} did."))
        table([(t(*label.get(r["outcome"], (r["outcome"], r["outcome"]))), t(*label.get(r["context"], (r["context"], r["context"]))),
                f"{r['spearman']:+.2f}") for r in F["ci_excludes_0"]],
              [t("รูปแบบรถ", "traffic pattern"), t("สิ่งรอบข้าง", "surroundings"), t("ความสัมพันธ์", "correlation")])
        st.caption(t("ค่าบวก = ยิ่งมีมาก รูปแบบนั้นยิ่งชัด · ทุกคู่สัมพันธ์กันแค่อ่อน ๆ (ไม่เกิน 0.35) จึงบอกแนวโน้ม ไม่ใช่สาเหตุ",
                     "Positive = more of it goes with more of that pattern · all are weak (at most 0.35): tendencies, not causes"))

    with st.expander(t("H · รถหนาแน่นผิดปกติ (หน้ารถหนาแน่นผิดปกติ)", "H · Unusual congestion (unusual congestion page)")):
        ep = tables["episodes"]
        busy = ep[ep["kind"] == "busy"]
        st.markdown(t(
            "**วิธี:** 1) ค่าที่ควรเป็น = ค่ากลางของเวลาเดียวกันในวันอื่นประเภทเดียวกัน (ไม่รวมวันนั้นเอง) "
            "2) ถ้าสูงกว่าที่ควรเป็นมากผิดปกติต่อเนื่องอย่างน้อย 20 นาที นับเป็น 1 ครั้ง "
            "3) เช็กว่าช่วงนั้นมีคนแจ้งรถติดหรือน้ำท่วมใน Traffy ในรัศมี 500 ม. บ่อยกว่าช่วงปกติไหม โดยสุ่มเลื่อนเวลา 2,000 รอบเพื่อดูว่าเป็นความบังเอิญหรือเปล่า\n\n"
            f"**ผล:** {H['episodes']['busy']} ครั้ง ที่ {H['cameras_with_busy_episode']} กล้อง · ช่วงที่รถหนาแน่นผิดปกติมีคนแจ้ง "
            f"บ่อยกว่าช่วงปกติ {H['busy_vs_normal_rate_ratio']:.1f} เท่า (โอกาสเป็นความบังเอิญ {H['permutation_p_value']}) "
            f"· แต่ {len(busy) - int(busy['report_nearby'].sum())} จาก {len(busy)} ครั้งไม่มีใครแจ้งเลย",
            "**Method:** 1) expected level = the median of the same time on other days of the same type (the day itself "
            "left out); 2) clearly above expected for at least 20 minutes = one episode; 3) check whether Traffy jam or "
            "flooding reports within 500 m are more frequent then, shifting each camera's timeline at random 2,000 times "
            "to rule out chance.\n\n"
            f"**Result:** {H['episodes']['busy']} episodes at {H['cameras_with_busy_episode']} cameras · reports are "
            f"{H['busy_vs_normal_rate_ratio']:.1f}× more frequent during episodes (chance probability "
            f"{H['permutation_p_value']}) · but {len(busy) - int(busy['report_nearby'].sum())} of {len(busy)} were never reported"))

    with st.expander(t("I · รถหนาแน่นผิดปกติลามไปกล้องข้างเคียงไหม (หน้ารถหนาแน่นผิดปกติ)",
                       "I · Does unusual congestion spread? (unusual congestion page)")):
        es = I["episode_spread"]
        sp = {r["group"]: r for r in I["spread_by_distance"]}
        near, far = sp["0-500 m"], sp["far (> 5 km straight)"]
        st.markdown(t(
            "**วิธี:** 1) สร้างกราฟถนนจาก OpenStreetMap (ไม่รวมทางด่วน เพราะกล้อง กทม. ถ่ายถนนด้านล่าง) ด้วย networkx "
            "แล้ววางกล้องแต่ละตัวบนถนนที่ใกล้ที่สุด 2) หาระยะระหว่างกล้องตามถนน (เส้นทางสั้นที่สุด) "
            "3) ทุกครั้งที่รถหนาแน่นผิดปกติ ดูว่ากล้องข้างเคียงหนาแน่นผิดปกติช่วงเดียวกันด้วยไหม เทียบกับเวลาอื่นที่สุ่มมา 1,000 รอบ "
            "4) เทียบกับกล้องที่ห่างเกิน 5 กม. เพราะบางช่วงรถหนาแน่นพร้อมกันทั้งเมืองโดยไม่ได้ลามกัน\n\n"
            f"**ผล:** {es.get('local', 0)} จาก {es.get('local', 0) + es.get('spread', 0)} ครั้งอยู่ที่กล้องตัวเดียว กล้องข้างเคียงยังปกติ · "
            f"กล้องข้างเคียงที่ติดด้วยมีไม่กี่ตัว ส่วนใหญ่เป็นมุมอื่นของแยกเดียวกันหรือห่างไม่เกิน 500 ม. ตามถนน "
            f"({100 * near['share_also_busy']:.0f}% ของกล้องในระยะ 500 ม. เทียบกับ {100 * near['chance_share']:.0f}% ถ้าบังเอิญ) · "
            f"**แต่สรุปว่าลามไม่ได้:** ผลมาจากกล้องไม่กี่ตัว กล้องแยกเดียวกันมองถนนเส้นเดียวกัน และกล้องที่ห่างเกิน 5 กม. "
            f"ก็ติดพร้อมกันบ่อยกว่าบังเอิญ ({100 * far['share_also_busy']:.1f}% เทียบกับ {100 * far['chance_share']:.1f}%) "
            "แปลว่ามีสาเหตุร่วมทั้งเมือง เช่น พายุ ปนอยู่ · กล้องบนถนนที่เส้นทางผ่านมากที่สุด (betweenness) ไม่ได้เกิดเหตุบ่อยกว่า",
            "**Method:** 1) a road graph from OpenStreetMap (motorways left out: BMA cameras film the street below) in networkx, "
            "each camera placed on its nearest road; 2) distance between cameras along the roads (shortest path); "
            "3) for each episode, is a neighbouring camera also unusually busy at the same time, compared with 1,000 random "
            "other times; 4) compared with cameras over 5 km away, because some moments are busy citywide without any spread.\n\n"
            f"**Result:** {es.get('local', 0)} of {es.get('local', 0) + es.get('spread', 0)} episodes stay at one camera · "
            "only a few neighbours are busy too, mostly other views of the same intersection or within 500 m by road "
            f"({100 * near['share_also_busy']:.0f}% of cameras within 500 m vs {100 * near['chance_share']:.0f}% by chance) · "
            "**but this does not show spreading:** it rests on a few cameras, same-intersection cameras film the same road, "
            f"and cameras over 5 km away are also busy together more often than chance ({100 * far['share_also_busy']:.1f}% vs "
            f"{100 * far['chance_share']:.1f}%), so citywide shared causes such as storms are mixed in · cameras on the most-used "
            "roads (betweenness) do not have more episodes"))

    with st.expander(t("J · จุดที่คนร้องเรียนตรงกับจุดที่รถหนาแน่นไหม (หน้ารถหนาแน่นผิดปกติ)",
                       "J · Do complaint hotspots match? (unusual congestion page)")):
        r = J["spearman_site_level"]["jam|busy_share|1km"]
        st.markdown(t(
            "**วิธี:** ทำแผนที่ความหนาแน่นของเรื่องร้องเรียนรถติดใน Traffy (kernel density รัศมีราว 1 กม.) แล้วอ่านค่าที่ตำแหน่งกล้อง "
            f"เทียบกับว่ากล้องนั้นรถหนาแน่นผิดปกติบ่อยแค่ไหน บน {J['sites_used']} จุดกล้อง (Spearman) ลองรัศมี 0.5 และ 2 กม. ด้วย\n\n"
            f"**ผล:** ไม่สัมพันธ์กัน (ความสัมพันธ์ {r['rho']:+.2f}) ทุกรัศมี · มี {J['site_groups'].get('busy, few complaints', 0)} จุด "
            "ที่รถหนาแน่นผิดปกติบ่อยแต่มีคนแจ้งน้อย",
            "**Method:** a density map of Traffy traffic-jam reports (kernel density, about 1 km radius), read at each camera "
            f"and compared with how often that camera is unusually busy, across {J['sites_used']} camera sites (Spearman); "
            "0.5 and 2 km radii as a check.\n\n"
            f"**Result:** no relation (correlation {r['rho']:+.2f}) at any radius · "
            f"{J['site_groups'].get('busy, few complaints', 0)} sites are often unusually busy but rarely reported"))

    with st.expander(t("K · ถนนเต็มแค่ไหน (หน้าแผนที่, หน้ารถหนาแน่นผิดปกติ)", "K · How full is the road? (map, unusual congestion page)")):
        seg = findings["road_seg_findings"]
        st.markdown(t(
            "**วิธี:** จำนวนรถขึ้นกับว่ากล้องเห็นถนนกว้างแค่ไหน จึงวัดเพิ่มว่ารถกินพื้นที่ถนนกี่ % ใช้ครึ่งล่างของกรอบรถแต่ละคัน "
            "(ส่วนที่อยู่บนพื้นถนน) หารด้วยพื้นที่ถนนของกล้องนั้น เฉพาะกลางวัน\n"
            "- **พื้นที่ถนน:** ใช้โมเดลแยกถนนจากภาพที่เทรนไว้แล้ว (Mask2Former, Mapillary Vistas) กับภาพตอนรถน้อย 3 ภาพต่อกล้อง\n"
            "- **ตรวจทาน:** วิธีแรกหาพื้นที่ถนนจากตำแหน่งที่รถเคยวิ่งผ่าน ตรวจตัวอย่างโดย Claude แล้วพบว่า 31 จาก 100 กล้องขาดถนนจริง "
            f"(มักเป็นเลนฝั่งไกลที่จับรถได้น้อย) โมเดลแยกถนนเห็นตรงกัน แต่อันดับความเต็มของถนนแทบไม่เปลี่ยน "
            f"(ความสัมพันธ์ {seg['across_cameras_spearman_pm_occupancy_e09_vs_seg']:.2f})\n\n"
            f"**ผล:** ช่วงรถหนาแน่นผิดปกติ ถนนเต็มจริง {K['busy_episodes_really_full']} จาก {K['busy_episodes_with_occupancy']} ครั้ง "
            f"· มี {len(K['chronic_full_cameras'])} ถนนที่เต็มทุกเย็นจนเป็นปกติ ซึ่งการเทียบกับตัวเองมองไม่เห็น "
            "· เรื่องร้องเรียนรถติดไม่ได้ตามถนนที่เต็ม",
            "**Method:** a count depends on how much road a camera sees, so we also measure what % of the road vehicles cover: "
            "the lower half of each vehicle box (the part on the road) over the camera's road area, daytime only.\n"
            "- **Road area:** a pretrained road segmentation model (Mask2Former, Mapillary Vistas) on 3 quiet frames per camera\n"
            "- **Check:** a first road area from where vehicles drove left out real road at 31 of 100 cameras in a sample check by Claude "
            "(mostly far lanes where few vehicles are detected); the segmentation model agrees, but the ranking of how full roads are "
            f"barely changes (correlation {seg['across_cameras_spearman_pm_occupancy_e09_vs_seg']:.2f})\n\n"
            f"**Result:** during unusual congestion the road is really full in {K['busy_episodes_really_full']} of "
            f"{K['busy_episodes_with_occupancy']} episodes · {len(K['chronic_full_cameras'])} roads are full every evening, which "
            "comparing a camera with itself cannot see · jam complaints do not follow full roads"))

    st.caption(t("วิธีละเอียดและผลทั้งหมดอยู่ใน ANALYSIS.md", "Full methods and results in ANALYSIS.md"))


def method_quality():
    qc = tables["quality_checks"]
    passed = int((qc["result"] == "pass").sum())
    st.markdown(t(
        f"**ตรวจอัตโนมัติทุกครั้งที่รัน:** ขั้นสุดท้ายของ pipeline ตรวจ {len(qc)} ข้อ ตั้งแต่ตารางภาพจนถึงข้อมูลของแดชบอร์ดนี้ "
        "เช่น ภาพครบไหม ไม่มีภาพซ้ำ ช่องที่ไม่มีภาพไม่มีจำนวนรถ ทุกกล้องมีเขต สัปดาห์นี้ไม่มีวันหยุด "
        f"ถ้าข้อไหนไม่ผ่าน การรันจะหยุดทันที รอบล่าสุดผ่าน {passed} จาก {len(qc)} ข้อ\n\n"
        "รอบแรกที่เปิดใช้ ระบบเจอเรื่องร้องเรียน Traffy 1 เรื่องที่อยู่นอกกรุงเทพฯ (ปทุมธานี) ตรวจแล้วไม่มีการวิเคราะห์ไหนใช้เรื่องนี้ "
        "จึงเพิ่มเป็นข้อตรวจถาวร",
        f"**Checked automatically on every run:** the last pipeline stage tests {len(qc)} rules, from the image table to "
        "this dashboard's data: all images present, none listed twice, no count where there is no image, every camera has "
        f"a district, no holiday in the week, and more. If any fails, the run stops. Last run: {passed} of {len(qc)} passed.\n\n"
        "On its first run it found one Traffy report outside Bangkok (Pathum Thani); no analysis uses it, and this is "
        "now a permanent check."))
    area = {"images": (("ภาพ", "images"), ("ภาพครบตามไฟล์ข้อมูลกล้อง ไม่ซ้ำ ทุกภาพมีสถานะ เวลาอยู่ในสัปดาห์ที่ศึกษา",
                                            "all images present, none twice, every image has a status, times inside the week")),
            "slot grid": (("ตารางเวลา", "slot grid"), ("ครบ 63,000 ช่อง ไม่ซ้ำ อยู่บนตาราง 10 นาที ภาพห่างจากช่องไม่เกิน 5 นาที ใช้ได้ ≥ 95%",
                                                       "all 63,000 slots, no duplicates, on the 10-minute grid, images ≤ 5 min from their slot, ≥ 95% usable")),
            "cameras": (("กล้อง", "cameras"), ("ครบ 100 ตัว อยู่ในกรุงเทพฯ ทุกตัวมีเขตและชื่อไทยเต็ม", "all 100, inside Bangkok, every one has a district and full Thai name")),
            "scraped": (("ข้อมูลจากเว็บ", "scraped data"), ("ครบ 50 เขต อากาศครบทุกชั่วโมงและค่าสมเหตุสมผล เรื่อง Traffy ไม่ซ้ำ ไม่มีวันหยุดในสัปดาห์",
                                                             "all 50 districts, weather complete and plausible, Traffy tickets unique, no holiday in the week")),
            "analysis table": (("ตารางวิเคราะห์", "analysis table"), ("ทุกช่องที่ใช้ได้มีจำนวนรถ ช่องที่ใช้ไม่ได้ไม่มี จำนวนรถตรงกับผลโมเดล ทุกช่องมีอากาศและข้อมูลกล้อง",
                                                                      "every usable slot has a count and no other slot does, counts match the model, weather and camera data everywhere")),
            "analyses": (("ผลวิเคราะห์", "analyses"), ("ทุกการวิเคราะห์เขียนผลออกมาครบ", "every analysis wrote its results")),
            "dashboard": (("แดชบอร์ด", "dashboard"), ("ข้อมูลตรงกับตารางวิเคราะห์ ระดับบนแผนที่ถูกต้อง ภาพตัวอย่างครบ ขนาดไม่เกิน 200 MB",
                                                       "matches the analysis table, valid map levels, all sample frames present, under 200 MB"))}
    by_area = qc.groupby("area", sort=False)["result"].agg(checks="size", passed=lambda r: int((r == "pass").sum()))
    table([(t(*area.get(a, ((a, a), (a, a)))[0]), f"{r.passed}/{r.checks}", t(*area.get(a, ((a, a), ("", "")))[1]))
           for a, r in by_area.iterrows()],
          [t("ส่วน", "area"), t("ผ่าน", "passed"), t("ตรวจอะไร", "what is checked")])
    with st.expander(t(f"ดูทั้ง {len(qc)} ข้อ", f"All {len(qc)} checks")):
        st.dataframe(pd.DataFrame({t("ส่วน", "area"): qc["area"].map(lambda a: t(*area.get(a, ((a, a), ""))[0])),
                                   t("ข้อตรวจ", "check"): qc["check"],
                                   t("ผล", "result"): qc["result"].map({"pass": t("ผ่าน", "pass"), "FAIL": t("ไม่ผ่าน", "FAIL")}),
                                   t("รายละเอียด", "detail"): qc["detail"].fillna("")}),
                     hide_index=True, width="stretch")

    sc = tables["status_counts"].copy()
    sc["status"] = sc["status"].map(n)
    fig = px.bar(sc, x="slots", y="status", orientation="h", text_auto=",", color_discrete_sequence=[SERIES[0]],
                 labels={"slots": t("จำนวนช่อง (กล้อง × 10 นาที)", "camera × 10-min slots"), "status": ""})
    st.plotly_chart(style(fig, 280, False).update_layout(title=t("สถานะของภาพทั้งหมด", "Status of every slot")), width="stretch")
    cov = slots.assign(usable=slots["status"] == "ok").groupby(["date", "hour"])["usable"].mean().unstack()
    fig = px.imshow(100 * cov, color_continuous_scale=SEQ, aspect="auto", zmin=0, zmax=100,
                    labels=dict(x=t("ชั่วโมง", "hour"), y="", color=t("% ใช้ได้", "% usable")))
    fig.update_yaxes(tickvals=list(cov.index), ticktext=[date_label(d) for d in cov.index])
    st.plotly_chart(style(fig, 320, False).update_layout(
        title=t("สัดส่วนกล้องที่มีภาพใช้ได้ (27 ส.ค. 06-09 น.: ระบบเก็บข้อมูลขัดข้อง)",
                "Share of cameras with a usable frame (27 Aug 06-09h: collection outage)")), width="stretch")


def page_method():
    hero(t("วิธีการสร้าง", "How it was built"))
    st.subheader(t("ภาพรวมขั้นตอน", "Pipeline"))
    n_qc = len(tables["quality_checks"])
    # stages left to right; each card = (title, detail, our model?)
    stages = [
        (t("ข้อมูลดิบ", "Raw data"), [(t("ภาพ CCTV", "CCTV images"), t("61,319 ภาพ · กล้อง 100 ตัว", "61,319 images · 100 cameras"), False),
                                      ("Web scraping", t("เขต ถนน สถานที่ (OSM) · สภาพอากาศ (Open-Meteo) · วันหยุด · Traffy",
                                                         "OSM districts, roads, places · Open-Meteo weather · holidays · Traffy"), False)]),
        (t("เตรียมข้อมูล", "Prepare"), [(t("ทำความสะอาด", "Cleaning"), t("คัดภาพเสีย · ตารางทุก 10 นาที", "flag bad frames · 10-minute grid"), False),
                                        (t("พื้นที่ถนนในภาพ", "Road area in frame"), "Mask2Former " + t("(สำเร็จรูป)", "(pretrained)"), False)]),
        (t("นับรถ", "Count vehicles"), [(t("โมเดลครู", "Teacher"), "YOLO26-x + RF-DETR-L", True),
                                        (t("ป้ายกำกับอัตโนมัติ", "Auto labels"), t("~6,000 ภาพ ไม่ติดป้ายด้วยมือ", "~6,000 frames, no hand labels"), True),
                                        (t("โมเดลนักเรียน", "Student"), t("RF-DETR-Small เทรนเอง · นับ 60,467 ภาพ", "RF-DETR-Small, ours · 60,467 frames"), True)]),
        (t("รวมเป็นตาราง", "Combine"), [(t("ตารางวิเคราะห์", "Analysis table"), t("63,000 ช่อง (กล้อง × 10 นาที)", "63,000 slots (camera × 10 min)"), False)]),
        (t("วิเคราะห์", "Analyse"), [(t("การวิเคราะห์ A-F, H-K", "Analyses A-F, H-K"), t("ช่วงเวลา ที่ไหน ฝน ผิดปกติ ลาม ร้องเรียน ถนนเต็ม",
                                                                                     "when, where, rain, unusual, spread, complaints, full roads"), False),
                                     (t("ตรวจคุณภาพอัตโนมัติ", "Quality checks"), t(f"{n_qc} ข้อ ทุกครั้งที่รัน", f"{n_qc} rules on every run"), False)]),
        (t("ผลลัพธ์", "Result"), [(t("แดชบอร์ดนี้", "This dashboard"), t("6 หน้า ไทย / อังกฤษ", "6 pages, Thai / English"), False)]),
    ]
    cols = ""
    for i, (head, cards) in enumerate(stages, 1):
        body = "".join(f'<div class="pp-c{" pp-m" if m else ""}"><div class="pp-t">{html.escape(ti)}</div>'
                       f'<div class="pp-d">{html.escape(de)}</div></div>' for ti, de, m in cards)
        cols += (f'<div class="pp-s"><div class="pp-h"><span>{i}</span>{html.escape(head)}</div>{body}</div>'
                 + ('<div class="pp-a">→</div>' if i < len(stages) else ""))
    st.html("<style>.pp{display:flex;align-items:stretch;gap:6px;margin:6px 0 4px}"
            ".pp-s{flex:1;min-width:0;display:flex;flex-direction:column;gap:8px}"
            ".pp-h{font-size:13px;font-weight:700;color:#A88A4D;display:flex;align-items:center;gap:6px;margin-bottom:2px}"
            ".pp-h span{width:20px;height:20px;border-radius:50%;background:#1A2340;color:#FFF;font-size:11px;display:inline-flex;"
            "align-items:center;justify-content:center}"
            ".pp-c{background:#F2F4F8;border:1.5px solid #E4E7EF;border-radius:14px;padding:10px 12px;flex:1}"
            ".pp-m{background:#1A2340;border-color:#1A2340}.pp-m .pp-t{color:#FFF}.pp-m .pp-d{color:#C3CADD}"
            ".pp-t{font-size:14px;font-weight:700;color:#1A2340;line-height:1.3}.pp-d{font-size:12px;color:#5A6072;margin-top:3px;line-height:1.45}"
            ".pp-a{align-self:center;color:#B8892F;font-size:22px;font-weight:700}"
            "@media (max-width:900px){.pp{flex-direction:column}.pp-a{transform:rotate(90deg);align-self:center}}</style>"
            f'<div class="pp">{cols}</div>'
            '<div style="font-size:12px;color:#6B7183;margin:4px 0 10px"><span style="display:inline-block;width:10px;height:10px;'
            'background:#1A2340;border-radius:3px;margin-right:6px"></span>'
            + html.escape(t("กล่องสีเข้ม = ส่วนที่เราสร้างโมเดลเอง (ครู-นักเรียน)", "dark boxes = the part where we built our own model (teacher-student)"))
            + '</div>')

    st.subheader(t("แต่ละขั้นตอน", "Each step"))
    st.markdown('<style>[data-testid="stTabs"] [role="tablist"]{width:100%}'
                '[data-testid="stTabs"] [role="tab"]{flex:1;justify-content:center;padding:10px 4px}'
                '[data-testid="stTabs"] [role="tab"] p{font-size:15px;font-weight:600}</style>', unsafe_allow_html=True)
    # tab names stay in English in both languages
    steps = [("1. Data cleaning", method_cleaning),
             ("2. Web scraping", method_scraping),
             ("3. Counting model", method_model),
             ("4. Count accuracy", method_validation),
             ("5. Analysis table", method_table),
             ("6. Analyses", method_analyses),
             ("7. Data quality", method_quality)]
    for tab, (_, draw) in zip(st.tabs([name for name, _ in steps]), steps):
        with tab:
            draw()

    st.divider()
    st.subheader(t("แหล่งข้อมูลและสัญญาอนุญาต", "Sources and licences"))
    st.markdown(t(
        "- ภาพ CCTV: กรุงเทพมหานคร (ชุดข้อมูลของรายวิชา)\n"
        "- ขอบเขตเขต สถานีรถไฟฟ้า สถานที่: © OpenStreetMap contributors (ODbL 1.0)\n"
        "- สภาพอากาศ: Open-Meteo.com (CC BY 4.0)\n"
        "- วันหยุด: ปฏิทินสาธารณะ Google *Holidays in Thailand*\n"
        "- เรื่องร้องเรียนประชาชน: Traffy Fondue (NECTEC / กทม.)\n\n"
        "เอกสารฉบับเต็ม: DATA_CLEANING.md, WEB_SCRAPING.md, VEHICLE_COUNTING.md, ANALYSIS.md",
        "- CCTV images: Bangkok Metropolitan Administration (course dataset)\n"
        "- District boundaries, stations, places: © OpenStreetMap contributors (ODbL 1.0)\n"
        "- Weather: Open-Meteo.com (CC BY 4.0)\n"
        "- Holidays: Google public calendar *Holidays in Thailand*\n"
        "- Citizen reports: Traffy Fondue (NECTEC / BMA)\n\n"
        "Full documentation: DATA_CLEANING.md, WEB_SCRAPING.md, VEHICLE_COUNTING.md, ANALYSIS.md."))


pages = [st.Page(page_overview, title=t("ภาพรวม", "Overview"), icon=":material/dashboard:", default=True, url_path="overview"),
         st.Page(page_map, title=t("แผนที่การจราจร", "Traffic map"), icon=":material/map:", url_path="map"),
         st.Page(page_camera, title=t("สำรวจรายกล้อง", "Camera explorer"), icon=":material/videocam:", url_path="camera"),
         st.Page(page_weather, title=t("สภาพอากาศและฝน", "Weather and rain"), icon=":material/rainy:", url_path="weather"),
         st.Page(page_anomalies, title=t("รถหนาแน่นผิดปกติ", "Unusual congestion"), icon=":material/warning:", url_path="anomalies"),
         st.Page(page_method, title=t("วิธีการสร้าง", "How it was built"), icon=":material/build:", url_path="method")]
st.navigation(pages).run()
