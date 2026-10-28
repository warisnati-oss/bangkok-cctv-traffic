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
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIV = ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f2a3a2", "#e34948", "#a32626"]
GRID = "#e4e3df"

st.set_page_config(page_title="Bangkok CCTV Traffic", page_icon="🚦", layout="wide")

# ---------- language ----------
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


slots, cams, traffy, geo, tables, findings, frames, anomalies = load(max(f.stat().st_mtime for f in DATA.rglob("*.*")))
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
    """Weekday traffic vs each camera's weekly average in three windows, and its busiest hour."""
    wd = ok[ok["day_type"] == "weekday"]
    out = pd.DataFrame({k: wd[wd["hhmm"].between(lo, hi)].groupby("camera_id")["rel"].mean() for k, (lo, hi) in WINDOWS.items()})
    by_hour = wd.groupby(["camera_id", "hour"])["rel"].mean().unstack()
    out["busiest_hour"] = by_hour.idxmax(axis=1)
    out["busiest_rel"] = by_hour.max(axis=1)
    return out.reset_index()


def pct(v) -> str:
    return "" if pd.isna(v) else f"{100 * (v - 1):+.0f}%"


def style(fig, height=360, legend=True):
    # title on top, legend in its own row under it, then the plot
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=90 if legend else 60, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(size=13), hoverlabel=dict(font_size=12),
                      title=dict(y=0.98, yanchor="top", x=0, xanchor="left", font=dict(size=16)),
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
    """City traffic for every day x hour (06-20): mean over cameras of each camera's count vs its own average.
    Cells are put into the same four levels as the map, using percentiles of the week's cells (33/80/95).
    Cells with fewer than 50 cameras imaged are left empty (27 Aug morning outage)."""
    s = ok[ok["hour"] <= 20]
    per_cam = s.groupby(["camera_id", "date", "hour"])["rel"].mean()
    cell = per_cam.groupby(["date", "hour"]).mean().unstack()
    cell = cell.where(per_cam.groupby(["date", "hour"]).size().unstack() >= 50)
    q = np.nanpercentile(cell.values, [33, 80, 95])
    level = pd.DataFrame(np.select([cell >= q[2], cell >= q[1], cell >= q[0]], [3, 2, 1], 0).astype(float),
                         index=cell.index, columns=cell.columns).where(cell.notna())
    return cell, level, q


@st.cache_data
def half_hour_rel() -> pd.DataFrame:
    """Equal-weighted city curve per half hour, as a fraction of the weekday peak."""
    s = ok.assign(hh=ok["time_slot"].dt.floor("30min").dt.strftime("%H:%M"))
    c = s.groupby(["camera_id", "day_type", "hh"])["rel"].mean().groupby(["day_type", "hh"]).mean().unstack(0)
    return c / c["weekday"].max()


def card_grid(cards) -> str:
    """Equal-height cards in a 2-column grid (1 column on narrow screens). Bodies use **bold** and "- " list lines."""
    def body_html(text: str) -> str:
        lines = [re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(x)) for x in text.split("\n")]
        if all(x.startswith("- ") for x in lines):
            return "<ul>" + "".join(f"<li>{x[2:]}</li>" for x in lines) + "</ul>"
        return "<p>" + "<br>".join(lines) + "</p>"
    items = "".join(f'<div class="card"><div class="card-title">{html.escape(ti)}</div>{body_html(b)}</div>' for ti, b in cards)
    return ("<style>.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:4px 0 20px}"
            "@media (max-width:700px){.cards{grid-template-columns:1fr}}"
            ".card{border:1px solid rgba(49,51,63,.2);border-radius:8px;padding:14px 16px;line-height:1.55}"
            ".card-title{font-weight:600;margin-bottom:6px}.card p{margin:0}.card ul{margin:0;padding-left:20px}</style>"
            f'<div class="cards">{items}</div>')


def page_overview():
    st.title(t("🚦 การจราจรกรุงเทพฯ จากกล้อง CCTV 100 ตัว", "🚦 Bangkok traffic seen by 100 CCTV cameras"))
    st.caption(t(f"25-31 ส.ค. 2026 · ภาพทุก 10 นาที เวลา 06:10-21:00 · นับรถได้ {int(ok['total_vehicles'].sum()):,} คัน "
                 f"จาก {len(ok):,} ภาพ ด้วยโมเดล RF-DETR-Small ที่เราเทรนเอง",
                 f"25-31 Aug 2026 · one frame every 10 minutes, 06:10-21:00 · {int(ok['total_vehicles'].sum()):,} vehicles "
                 f"counted in {len(ok):,} frames by our trained RF-DETR-Small model"))

    h = half_hour_rel()
    wd, we = h["weekday"], h["weekend"]
    less = lambda a, b: f"{100 * (1 - a / b):.0f}%"  # noqa: E731
    am_peak, pm_peak, we_peak = wd[:"09:30"].idxmax(), wd["15:00":].idxmax(), we.idxmax()
    top = cams.sort_values("pm_rel", ascending=False).head(3)
    top_names = top["name_th"] if TH else top["location_en"]

    st.subheader(t("ควรเดินทางเมื่อไหร่ เลี่ยงที่ไหน", "When to travel, where to avoid"))
    cards = [
        (t("🌆 เย็นวันธรรมดา: ออก 19:00 รถน้อยลงอย่างน้อยหนึ่งในสาม", "🌆 Weekday evening: leave at 19:00, at least a third less traffic"),
         t(f"รถเยอะที่สุดของสัปดาห์คือ **{pm_peak}** · หลัง 18:30 รถลดลงเร็วมาก: 18:30 น้อยกว่าพีค **{less(wd['18:30'], wd[pm_peak])}**, "
           f"19:00 น้อยกว่า **{less(wd['19:00'], wd[pm_peak])}** · ตอนมืดโมเดลมองเห็นรถได้ไม่ครบเท่ากลางวัน "
           f"ตัวเลขจริงตอน 19:00 จึงน่าจะลดลงราวหนึ่งในสาม",
           f"The busiest time of the week is **{pm_peak}** · after 18:30 traffic falls fast: 18:30 is **{less(wd['18:30'], wd[pm_peak])}** "
           f"below the peak, 19:00 **{less(wd['19:00'], wd[pm_peak])}** below · the model misses more vehicles after dark, "
           f"so the real drop at 19:00 is closer to a third")),
        (t("🌅 เช้าวันธรรมดา: ออกก่อน 07:00", "🌅 Weekday morning: leave before 07:00"),
         t(f"06:30 รถน้อยกว่าพีคเช้า ({am_peak}) **{less(wd['06:30'], wd[am_peak])}** · ถ้าไม่ทัน "
           f"หลัง 09:00 ก็เบาลง **{less(wd['09:00'], wd[am_peak])}**",
           f"06:30 has **{less(wd['06:30'], wd[am_peak])}** less traffic than the morning peak ({am_peak}) · "
           f"after 09:00 it is **{less(wd['09:00'], wd[am_peak])}** lighter")),
        (t("🏖️ วันหยุด: ออกเช้า เลี่ยงช่วงเที่ยง", "🏖️ Weekends: go early, avoid midday"),
         t(f"วันหยุดรถเยอะที่สุดช่วง 11:00-14:30 (พีค {we_peak}) ไม่ใช่ตอนเย็น · 07:00 รถน้อยกว่าพีควันหยุด "
           f"**{less(we['07:00'], we[we_peak])}** · พีควันหยุดยังน้อยกว่าพีควันธรรมดา **{less(we[we_peak], wd[pm_peak])}**",
           f"Weekends peak at 11:00-14:30 ({we_peak}), not in the evening · 07:00 has **{less(we['07:00'], we[we_peak])}** "
           f"less traffic · the weekend peak is **{less(we[we_peak], wd[pm_peak])}** below the weekday peak")),
        (t("📍 จุดที่เย็นวันธรรมดารถเพิ่มมากที่สุด", "📍 Where the weekday evening rush is strongest"),
         "\n".join(f"- {nm} " + t(f"(**{r:.1f} เท่า** ของปกติจุดนั้น)", f"(**{r:.1f}×** its normal)")
                   for nm, r in zip(top_names, top["pm_rel"]))),
    ]
    st.markdown(card_grid(cards), unsafe_allow_html=True)

    # day x hour grid in the map's four levels
    cell, level, _ = hourly_grid()
    names = [t(th, en) for th, en, _, _ in LEVELS]
    colors = [c for _, _, c, _ in LEVELS]
    scale = [[0, colors[0]], [0.25, colors[0]], [0.25, colors[1]], [0.5, colors[1]],
             [0.5, colors[2]], [0.75, colors[2]], [0.75, colors[3]], [1, colors[3]]]
    days = [date_label(d) for d in level.index]
    hours = [f"{hr:02d}:00" for hr in level.columns]
    text = level.map(lambda v: "" if pd.isna(v) else names[int(v)])
    fig = go.Figure(go.Heatmap(z=level.values + 0.5, x=hours, y=days, zmin=0, zmax=4, colorscale=scale, showscale=False,
                               xgap=2, ygap=2, customdata=np.dstack([text.values, (100 * (cell.values - 1)).round(0)]),
                               hovertemplate="%{y} %{x}<br>%{customdata[0]}<br>" + t("รถมากกว่าค่าเฉลี่ย", "vs average")
                               + " %{customdata[1]:+.0f}%<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top")
    st.plotly_chart(style(fig, 360, legend=False).update_layout(
        title=t("ตารางการจราจรทั้งสัปดาห์ (ทุกชั่วโมง 06:00-20:00)", "The whole week, hour by hour (06:00-20:00)"),
        margin=dict(t=90)), width="stretch")
    st.caption(" · ".join(f"{icon} {t(th, en)}" for th, en, _, icon in LEVELS) + t(
        " · ⬜ ไม่มีภาพ (กล้องดับเช้า 27 ส.ค.) · ระดับเทียบกับทั้งสัปดาห์ แบบเดียวกับหน้าแผนที่: หนาแน่นมาก = 5% ของชั่วโมงที่รถเยอะที่สุด",
        " · ⬜ no images (camera outage, 27 Aug morning) · levels compare with the whole week, as on the map: very busy = the busiest 5% of hours"))

    # vehicles per frame by hour
    which = st.radio(t("ดูวัน", "Days"), ["weekday", "weekend"], format_func=n, horizontal=True, key="ov_days")
    s = ok[(ok["day_type"] == which) & (ok["hour"] <= 20)]
    per_cam = s.groupby(["camera_id", "hour"])
    bars = pd.DataFrame({"count": per_cam["total_vehicles"].mean().groupby("hour").mean(),
                         "rel": per_cam["rel"].mean().groupby("hour").mean()}).reset_index()
    _, _, q = hourly_grid()
    bars["level"] = np.select([bars["rel"] >= q[2], bars["rel"] >= q[1], bars["rel"] >= q[0]], [3, 2, 1], 0)
    bars["level_name"] = bars["level"].map(lambda v: names[v])
    bars["hh"] = bars["hour"].map(lambda v: f"{v:02d}:00")
    fig = px.bar(bars, x="hh", y="count", color="level_name", color_discrete_map=dict(zip(names, colors)),
                 category_orders={"level_name": names}, text_auto=".0f",
                 labels={"count": t("รถในภาพ (คันต่อกล้อง)", "vehicles in frame (per camera)"), "hh": "", "level_name": ""})
    fig.update_traces(hovertemplate="%{x}: %{y:.1f} " + t("คัน", "vehicles") + "<extra></extra>")
    st.plotly_chart(style(fig, 360).update_layout(
        title=t(f"รถในภาพเฉลี่ยต่อกล้อง แต่ละชั่วโมง ({n(which)})", f"Average vehicles in frame per camera, by hour ({n(which)})")),
        width="stretch")

    st.subheader(t("ข้อค้นพบอื่น", "Other findings"))
    st.markdown(t(
        "- **ฝน** ไม่ได้ทำให้ภาพดูรถหนาแน่นขึ้นอย่างชัดเจน\n"
        "- **กล้องเห็นรถหนาแน่นผิดปกติ 103 ครั้ง แต่มีคนแจ้ง Traffy Fondue แค่ 7 ครั้ง** กล้องช่วยเห็นปัญหาที่คนไม่ได้แจ้ง",
        "- **Rain** does not make roads look clearly more crowded.\n"
        "- **Cameras caught 103 unusual congestion episodes, but only 7 were reported on Traffy Fondue**: "
        "cameras see problems people don't report."))
    st.caption(t("\"รถน้อยลง X%\" คือจำนวนรถในภาพ ไม่ใช่เวลาเดินทาง ถนนที่รถน้อยลงน่าจะวิ่งได้เร็วขึ้น แต่เราไม่ได้วัดความเร็ว · "
                 "ทุกตัวเลขเฉลี่ยให้กล้องทุกตัวมีน้ำหนักเท่ากัน และเทียบแต่ละกล้องกับค่าเฉลี่ยของตัวเอง เพราะกล้องแต่ละตัวมองเห็นถนนไม่เท่ากัน",
                 "\"X% less traffic\" means fewer vehicles on screen, not travel time; we do not measure speed · every camera "
                 "has equal weight and is compared with its own average, because each camera sees a different stretch of road"))


LEVELS = [("โล่ง", "light", "#0ca30c", "🟢"), ("ปกติ", "normal", "#fab219", "🟡"),
          ("หนาแน่น", "busy", "#ec835a", "🟠"), ("หนาแน่นมาก", "very busy", "#d03b3b", "🔴")]
NO_IMAGE_COLOR = "#b9b8b2"


def level_name(v) -> str:
    return t("ไม่มีภาพ", "no image") if pd.isna(v) else t(LEVELS[int(v)][0], LEVELS[int(v)][1])


def level_colors() -> dict:
    return {t(th, en): c for th, en, c, _ in LEVELS} | {t("ไม่มีภาพ", "no image"): NO_IMAGE_COLOR}


def classify(smooth: pd.Series, cam_ids: pd.Series) -> pd.Series:
    th = cams.set_index("camera_id")[["p33", "p80", "p95"]].reindex(cam_ids.values)
    sm = smooth.values
    lv = np.select([sm >= th["p95"].values, sm >= th["p80"].values, sm >= th["p33"].values], [3, 2, 1], 0).astype(float)
    lv[np.isnan(sm)] = np.nan
    return pd.Series(lv, index=smooth.index)


def levels_at(mode: str, day, hhmm: str) -> pd.DataFrame:
    """Level of every camera at one time: an actual day, or a typical weekday/weekend (mean of those days)."""
    if mode == "real":
        cur = slots[(slots["date"] == day) & (slots["hhmm"] == hhmm)][["camera_id", "smooth", "level", "total_vehicles"]]
    else:
        sub = slots[(slots["day_type"] == mode) & (slots["hhmm"] == hhmm)]
        cur = sub.groupby("camera_id").agg(smooth=("smooth", "mean"), total_vehicles=("total_vehicles", "mean")).reset_index()
        cur["level"] = classify(cur["smooth"], cur["camera_id"])
    return cams.merge(cur, on="camera_id", how="left")


def page_map():
    st.title(t("🗺️ แผนที่การจราจร", "🗺️ Traffic map"))
    st.caption(t(
        "แต่ละจุดเทียบกับ **ภาพทั้งสัปดาห์ของกล้องตัวเอง** (ค่าเฉลี่ย 30 นาที): 🟢 โล่ง = น้อยกว่า 1 ใน 3 ของสัปดาห์ · "
        "🟡 ปกติ · 🟠 หนาแน่น = มากกว่า 80% ของสัปดาห์ · 🔴 หนาแน่นมาก = 5% ที่หนาแน่นที่สุดของสัปดาห์",
        "Each point is compared with **its own camera's week** (30-minute average): 🟢 light = below a third of the week · "
        "🟡 normal · 🟠 busy = above 80% of the week · 🔴 very busy = the busiest 5% of the week"))
    modes = {"real": t("วันและเวลาจริง", "Actual day and time"), "weekday": t("วันธรรมดาทั่วไป", "Typical weekday"),
             "weekend": t("วันหยุดทั่วไป", "Typical weekend")}
    f = st.columns([2, 1.3, 2.2])
    mode = f[0].radio(t("แสดง", "Show"), list(modes), format_func=modes.get, horizontal=True)
    days = sorted(slots["date"].unique())
    day = f[1].selectbox(t("วัน", "Day"), days, index=3, format_func=date_label, disabled=mode != "real")
    times = sorted(slots["hhmm"].unique())
    hhmm = f[2].select_slider(t("เวลา", "Time"), options=times, value="17:20")

    df = levels_at(mode, day, hhmm)
    df["level_name"] = df["level"].map(level_name)
    counts = df["level"].value_counts()
    m = st.columns(5)
    for i, (th_, en_, _, icon) in enumerate(LEVELS):
        m[i].metric(f"{icon} {t(th_, en_)}", t(f"{int(counts.get(float(i), 0))} จุด", f"{int(counts.get(float(i), 0))} cameras"))
    m[4].metric(f"⚪ {t('ไม่มีภาพ', 'no image')}", int(df["level"].isna().sum()))

    df[t("ระดับ", "level")] = df["level_name"]
    df[t("รถ (ค่าเฉลี่ย 30 นาที)", "vehicles (30-min avg)")] = df["smooth"].round(1)
    df[t("เกณฑ์หนาแน่นมาก", "very busy from")] = df["p95"].round(1)
    df[t("เขต", "district")] = df["district"]
    hover = [t("ระดับ", "level"), t("รถ (ค่าเฉลี่ย 30 นาที)", "vehicles (30-min avg)"), t("เกณฑ์หนาแน่นมาก", "very busy from"),
             t("เขต", "district")]
    when = f"{date_label(day)} {hhmm}" if mode == "real" else f"{modes[mode]} {hhmm}"
    order = [t(th_, en_) for th_, en_, _, _ in LEVELS] + [t("ไม่มีภาพ", "no image")]
    fig = camera_map(df, "level_name", when, dict(color_discrete_map=level_colors(), category_orders={"level_name": order}), hover)
    st.plotly_chart(fig, width="stretch")
    st.caption(t("เรานับ **จำนวนรถในภาพ** ไม่ได้วัดความเร็ว: \"หนาแน่นมาก\" คือรถมากที่สุดเมื่อเทียบกับสัปดาห์ของกล้องนั้น "
                 "ส่วนใหญ่เป็นรถต่อคิว แต่ไม่ได้ยืนยันว่ารถหยุดนิ่ง · ขอบเขตเขต © OpenStreetMap contributors",
                 "We count **vehicles on screen**, not speed: \"very busy\" means the most vehicles compared with that camera's "
                 "week, usually queues, but not proof of a standstill · district outlines © OpenStreetMap contributors"))

    with st.expander(t("▶ ดูแผนที่แบบเคลื่อนไหว: ระดับการจราจรเปลี่ยนไปอย่างไรตั้งแต่ 06:00 ถึง 21:00",
                         "▶ Animated map: how traffic levels change from 06:00 to 21:00")):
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
                   + t(" · กด ▶ ใต้แผนที่ แผนที่จะเปลี่ยนทีละ 10 นาที (ใช้วันและโหมดเดียวกับแผนที่ด้านบน) หรือลากแถบเวลาเพื่อเลือกเวลาเอง",
                     " · press ▶ below the map to step through the day 10 minutes at a time (same day and mode as the map above), "
                     "or drag the time slider"))
        st.plotly_chart(fig, width="stretch")

    st.divider()
    st.subheader(t("ลักษณะของแต่ละจุด", "What each location is like"))
    options = {"cluster": t("รูปแบบการจราจรรายวัน", "Daily traffic pattern"),
               "moto": t("สัดส่วนรถจักรยานยนต์", "Motorcycle share"),
               "anom": t("จำนวนครั้งที่รถหนาแน่นผิดปกติ", "Unusual congestion episodes"),
               "count": t("จำนวนรถต่อภาพ (ขึ้นกับมุมกล้อง)", "Vehicles per frame (depends on camera view)")}
    metric = st.selectbox(t("ระบายสีตาม", "Colour by"), list(options), format_func=options.get)
    df = cams.copy()
    col = {"cluster": t("รูปแบบ", "pattern"), "moto": t("% รถจักรยานยนต์", "motorcycle %"),
           "anom": t("รถหนาแน่นผิดปกติ (ครั้ง)", "busy episodes"), "count": t("รถต่อภาพ", "vehicles/frame")}
    df[col["cluster"]] = df["cluster_name"]
    df[col["moto"]] = (100 * df["motorcycle_share"]).round(1)
    df[col["anom"]] = df["busy_episodes"]
    df[col["count"]] = df["mean_count"].round(1)
    df[t("เขต", "district")] = df["district"]
    hover = [t("เขต", "district"), col["cluster"], col["count"]]
    if metric == "cluster":
        kw = dict(color_discrete_map=CLUSTER_COLORS)
    else:
        kw = dict(color_continuous_scale=SEQ)
    st.plotly_chart(camera_map(df, col[metric], options[metric], kw, hover + [col[metric]], height=500), width="stretch")

    win = cams.merge(camera_windows(), on="camera_id")
    names = {"am": t("เช้า 07-09", "morning 07-09"), "mid": t("กลางวัน 11-14", "midday 11-14"),
             "pm": t("เย็น 16:30-18:30", "evening 16:30-18:30"), "night": t("กลางคืน 19-21", "night 19-21")}

    def group_table(key: str, label: str):
        g = (win.dropna(subset=[key]).groupby(key)
             .agg(n=("camera_id", "size"), count=("mean_count", "mean"), am=("am", "mean"), mid=("mid", "mean"), pm=("pm", "mean"),
                  night=("night", "mean"))
             .query("n >= 3").sort_values("count", ascending=False))
        g["count"] = g["count"].round(1)
        for k in ["am", "mid", "pm", "night"]:
            g[k] = g[k].map(pct)
        return g.reset_index().rename(columns={key: label, "n": t("จำนวนกล้อง", "cameras"), "count": t("รถต่อภาพ", "vehicles/frame"), **names})

    st.subheader(t("รายเขต (มีกล้อง ≥ 3 ตัว)", "Districts (≥ 3 cameras)"))
    st.dataframe(group_table("district", t("เขต", "district")), hide_index=True, width="stretch")
    st.subheader(t("รายถนน (มีกล้อง ≥ 3 ตัว)", "Roads (≥ 3 cameras)"))
    st.dataframe(group_table("road", t("ถนน", "road")), hide_index=True, width="stretch")
    st.caption(t("วันธรรมดา · % เทียบกับค่าเฉลี่ยทั้งสัปดาห์ของกล้องในเขต/ถนนนั้น เช่น +40% = ช่วงนั้นรถมากกว่าปกติ 40%",
                 "Weekdays · % vs the cameras' own weekly average, e.g. +40% = 40% more vehicles than their normal"))


def page_camera():
    st.title(t("📷 สำรวจรายกล้อง", "📷 Camera explorer"))
    order = cams.sort_values("camera_id")
    label = st.selectbox(t("กล้อง", "Camera"), order["label"], index=int(np.flatnonzero(order["camera_id"] == 170)[0]))
    cam = order[order["label"] == label].iloc[0]
    cid = int(cam["camera_id"])
    c = st.columns(5)
    c[0].metric(t("รถต่อภาพ (เฉลี่ย)", "Vehicles per frame"), f"{cam['mean_count']:.1f}")
    c[1].metric(t("รูปแบบรายวัน", "Daily pattern"), cam["cluster_name"])
    w = camera_windows().set_index("camera_id").loc[cid]
    c[2].metric(t("ช่วงที่หนาแน่นที่สุด (วันธรรมดา)", "Busiest hour (weekdays)"), f"{int(w['busiest_hour']):02d}:00",
                t(f"{pct(w['busiest_rel'])} จากค่าเฉลี่ย", f"{pct(w['busiest_rel'])} vs average"), delta_color="off",
                help=t(f"เช้า 07-09 {pct(w['am'])} · กลางวัน 11-14 {pct(w['mid'])} · เย็น 16:30-18:30 {pct(w['pm'])} · กลางคืน 19-21 {pct(w['night'])}",
                       f"morning 07-09 {pct(w['am'])} · midday 11-14 {pct(w['mid'])} · evening 16:30-18:30 {pct(w['pm'])} · night 19-21 {pct(w['night'])}"))
    c[3].metric(t("สัดส่วนรถจักรยานยนต์", "Motorcycle share"), f"{100 * cam['motorcycle_share']:.0f}%")
    c[4].metric(t("รถหนาแน่นผิดปกติ", "Unusual congestion"), t(f"{cam['busy_episodes']} ครั้ง", f"{cam['busy_episodes']} episodes"))
    st.caption(t(f"วันธรรมดา เทียบกับค่าเฉลี่ยทั้งสัปดาห์ของกล้องนี้: เช้า 07-09 **{pct(w['am'])}** · กลางวัน 11-14 **{pct(w['mid'])}** · "
                 f"เย็น 16:30-18:30 **{pct(w['pm'])}** · กลางคืน 19-21 **{pct(w['night'])}**",
                 f"Weekdays vs this camera's weekly average: morning 07-09 **{pct(w['am'])}** · midday 11-14 **{pct(w['mid'])}** · "
                 f"evening 16:30-18:30 **{pct(w['pm'])}** · night 19-21 **{pct(w['night'])}**"))
    detail = cam["location_detail_en"] if pd.notna(cam["location_detail_en"]) else ""
    st.caption(t(f"{cam['district_th']} · สถานีรถไฟฟ้าที่ใกล้ที่สุด "
                 f"{cam['nearest_rail_name']} ({cam['nearest_rail_m']:.0f} ม.) · ภาพที่ใช้ได้ {cam['usable_frames']} ภาพ",
                 f"{cam['location_en']} · {detail} · district {cam['district_en']} · nearest rail station "
                 f"{cam['nearest_rail_name']} ({cam['nearest_rail_m']:.0f} m) · {cam['usable_frames']} usable frames"))

    s = slots[slots["camera_id"] == cid]
    so = s[s["status"] == "ok"]
    left, right = st.columns([3, 2])
    with left:
        prof = so.groupby(["day_type", "hhmm"])["total_vehicles"].mean().reset_index()
        prof["t"] = pd.to_datetime(prof["hhmm"], format="%H:%M")
        prof["day_type"] = prof["day_type"].map(n)
        fig = px.line(prof, x="t", y="total_vehicles", color="day_type", color_discrete_map=DAY_TYPE_COLORS,
                      labels={"t": "", "total_vehicles": t("รถต่อภาพ (เฉลี่ย)", "vehicles per frame (mean)"), "day_type": ""})
        fig.update_xaxes(tickformat="%H:%M"); fig.update_traces(hovertemplate="%{x|%H:%M}: %{y:.1f}")
        st.plotly_chart(style(fig, 330).update_layout(title=t("วันโดยเฉลี่ย", "Average day")), width="stretch")
    with right:
        mix = so[CLASSES].sum()
        names = [n(c_) for c_ in mix.index]
        fig = px.bar(x=mix.values, y=names, orientation="h", color=names, color_discrete_map=CLASS_COLORS,
                     labels={"x": t("จำนวนรถที่นับได้ (ทั้งสัปดาห์)", "vehicles counted (week)"), "y": ""},
                     text=[f"{100 * v / mix.sum():.0f}%" for v in mix.values])
        st.plotly_chart(style(fig, 330, legend=False).update_layout(title=t("สัดส่วนประเภทรถ", "Vehicle mix")), width="stretch")

    unit = t("คัน", "vehicles")
    fig = go.Figure(go.Scatter(x=s["time_slot"], y=s["total_vehicles"], mode="lines", line=dict(color=SERIES[0], width=1.4),
                               connectgaps=False, hovertemplate="%{x|%d %H:%M}: %{y} " + unit + "<extra></extra>"))
    ep = tables["episodes"]
    for e in ep[ep["camera_id"] == cid].itertuples():
        fig.add_vrect(x0=e.start, x1=pd.Timestamp(e.end) + pd.Timedelta("10min"),
                      fillcolor=SERIES[1] if e.kind == "busy" else SERIES[2], opacity=0.25, line_width=0)
    fig.update_yaxes(title=t("จำนวนรถในภาพ", "vehicles in frame"))
    st.plotly_chart(style(fig, 300, legend=False).update_layout(
        title=t("ทั้งสัปดาห์ (ช่องว่าง = ไม่มีภาพที่ใช้ได้; ส้ม = รถหนาแน่นผิดปกติ, เขียว = รถโล่งผิดปกติ)",
                "The whole week (gaps = no usable image; orange = unusually busy, green = unusually empty)")), width="stretch")

    st.subheader(t("ภาพตัวอย่าง (กรอบจากโมเดลนับรถของเรา)", "Sample frames (boxes from our counting model)"))
    fr_all = frames[frames["camera_id"] == cid]
    day_opts = sorted(fr_all["day"].unique())

    def day_option(d: str) -> str:
        return date_label(d) + (t(" · วันหยุด", " · weekend") if pd.Timestamp(d).day_of_week >= 5 else "")
    default = day_opts.index("2026-08-26") if "2026-08-26" in day_opts else 0
    pick = st.selectbox(t("เลือกวัน", "Day"), day_opts, index=default, format_func=day_option)
    st.caption(t("รถยนต์ = ฟ้า · รถจักรยานยนต์ = ส้ม · รถบัส = เขียว · รถบรรทุก = เหลือง · ใช้ภาพที่ใกล้เวลาที่สุดภายใน ±30 นาที",
                 "car blue · motorcycle orange · bus green · truck yellow · nearest usable frame within ±30 minutes"))
    fr = fr_all[fr_all["day"] == pick].set_index("target_time")
    cols = st.columns(4)
    for col, tt in zip(cols, ["08:00", "12:00", "17:20", "20:00"]):
        if tt not in fr.index:
            col.info(t(f"{tt}: ไม่มีภาพที่ใช้ได้", f"{tt}: no usable frame"))
            continue
        r = fr.loc[tt]
        col.image(str(DATA / "frames" / r["file"]), width="stretch",
                  caption=t(f"{r['time_slot']:%H:%M} · {r['total']} คัน (รถยนต์ {r['car']}, จยย. {r['motorcycle']}, บัส {r['bus']}, บรรทุก {r['truck']})",
                            f"{r['time_slot']:%H:%M} · {r['total']} vehicles (car {r['car']}, moto {r['motorcycle']}, bus {r['bus']}, truck {r['truck']})"))


def page_weather():
    st.title(t("🌧️ สภาพอากาศและฝน", "🌧️ Weather and rain"))
    st.caption(t("สภาพอากาศรายชั่วโมงจาก Open-Meteo (ค่าประมาณจากแบบจำลอง ความละเอียด ~8 กม.) · เรื่องร้องเรียนน้ำท่วมจาก Traffy Fondue",
                 "Hourly weather from Open-Meteo (model estimate, ~8 km grid); flooding reports from Traffy Fondue (citizen reports)."))
    hourly = slots.assign(hour_ts=slots["time_slot"].dt.floor("h")).drop_duplicates(["camera_id", "hour_ts"])
    daily_rain = (hourly.groupby("date")["precip_mm"].sum() / slots["camera_id"].nunique()).reset_index(name="rain_mm")
    daily_rain["day"] = daily_rain["date"].map(day_label)
    fl = traffy[traffy["category"] == "flooding"].copy()
    fl["date"] = fl["timestamp"].dt.date
    daily_fl = fl.groupby("date").size().reindex(daily_rain["date"]).fillna(0).reset_index(name="flooding_reports")
    daily_fl["day"] = daily_fl["date"].map(day_label)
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
    st.caption(t("ปริมาณฝนกับจำนวนเรื่องร้องเรียนน้ำท่วมเปลี่ยนไปในทิศทางเดียวกัน (r = 0.74 ใน 7 วัน) ข้อมูลสองแหล่งที่เป็นอิสระต่อกันสอดคล้องกัน",
                 "Daily rain and flooding reports move together (r = 0.74 over 7 days): two independent sources agree."))

    eff = tables["rain_effect"]
    e = eff[eff["sample"] == "all hours"].set_index("rain_level")
    # effects are % vs dry at the same camera, hour and day type; shown on the dry average so they read as vehicles
    base = ok.loc[ok["rain_level"] == "none", "total_vehicles"].mean()
    rows = [("none", base, 0.0, base, base, int((ok["rain_level"] == "none").sum()))]
    rows += [(lv, base * (1 + r.effect_pct / 100), r.effect_pct, base * (1 + r.ci_lo / 100), base * (1 + r.ci_hi / 100), r.n_slots)
             for lv, r in e.iterrows()]
    b = pd.DataFrame(rows, columns=["lv", "count", "pct", "lo", "hi", "n"])
    rain_names = {"none": t("ไม่มีฝน", "no rain"), "light": t("ฝนตกเล็กน้อย\n(< 2.5 มม./ชม.)", "light\n(< 2.5 mm/h)"),
                  "moderate": t("ฝนตกปานกลาง\n(2.5-7.6 มม./ชม.)", "moderate\n(2.5-7.6 mm/h)"),
                  "heavy": t("ฝนตกหนัก\n(≥ 7.6 มม./ชม.)", "heavy\n(≥ 7.6 mm/h)")}
    b["name"] = b["lv"].map(rain_names).str.replace("\n", "<br>")
    b["label"] = [t(f"{c:.1f} คัน", f"{c:.1f}") + ("" if lv == "none" else f" ({p:+.0f}%)") for lv, c, p in zip(b["lv"], b["count"], b["pct"])]
    heavy = b.set_index("lv").loc["heavy"]

    st.divider()
    st.subheader(t("ฝนตกแล้วรถหนาแน่นขึ้นไหม", "Does rain make traffic denser?"))
    st.info(t(f"**แทบไม่เปลี่ยน** · ฝนตกเล็กน้อยหรือปานกลาง รถในภาพเท่าเดิม (−2% ถึง 0%) · ฝนตกหนัก รถเพิ่มประมาณ **{heavy['pct']:+.0f}%** "
              f"หรือ **{heavy['count'] - base:+.1f} คันต่อภาพ** ซึ่งน้อยมาก และยังไม่แน่ชัด เพราะช่วงที่ฝนตกหนักมีแค่ {heavy['n']:,} ภาพ",
              f"**Barely** · in light and moderate rain the count stays the same (−2% to 0%) · in heavy rain it rises about "
              f"**{heavy['pct']:+.0f}%**, **{heavy['count'] - base:+.1f} vehicles per frame**: small, and uncertain because "
              f"only {heavy['n']:,} frames had heavy rain"))
    fig = go.Figure(go.Bar(x=b["name"], y=b["count"], text=b["label"], textposition="outside",
                           marker_color=[SERIES[0] if lv == "none" else "#7fb0e8" for lv in b["lv"]],
                           error_y=dict(type="data", symmetric=False, array=b["hi"] - b["count"], arrayminus=b["count"] - b["lo"],
                                        color="#52514e", thickness=1.2, width=6),
                           customdata=np.stack([b["n"], b["lo"], b["hi"]], axis=1),
                           hovertemplate="%{x}<br>%{y:.1f} " + t("คันต่อภาพ", "vehicles per frame")
                                         + "<br>" + t("ค่าจริงน่าจะอยู่ระหว่าง", "likely between") + " %{customdata[1]:.1f}-%{customdata[2]:.1f}"
                                         + "<br>%{customdata[0]:,} " + t("ภาพ", "frames") + "<extra></extra>"))
    fig.update_yaxes(title=t("รถในภาพเฉลี่ย (คันต่อกล้อง)", "average vehicles in frame (per camera)"),
                     range=[0, b["hi"].max() * 1.25])
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(style(fig, 380, False).update_layout(
            title=t("รถในภาพตอนฝนตก เทียบกับตอนไม่มีฝน", "Vehicles in frame when it rains vs when it is dry")), width="stretch")
        st.caption(t("เทียบที่กล้องเดียวกัน ชั่วโมงเดียวกัน ประเภทวันเดียวกัน (วันธรรมดา/วันหยุด) เพื่อไม่ให้ผลของเวลามาปน · "
                     "เส้นดำ = ช่วงที่ค่าจริงน่าจะอยู่ (95%) ถ้าเส้นคลุมระดับ \"ไม่มีฝน\" แปลว่ายังสรุปไม่ได้ว่าต่างกัน",
                     "Compared at the same camera, hour and day type (weekday/weekend) so time of day does not leak in · "
                     "black line = where the true value likely lies (95%); if it covers the \"no rain\" level, there is no clear difference"))
    with c2:
        st.subheader(t("ผลนี้บอกอะไร", "What this shows"))
        st.markdown(t(
            "- **ไม่พบผลชัดเจน** ของฝนต่อความหนาแน่นที่เห็นในภาพ: ฝนตกเล็กน้อย −1.7%, ฝนตกปานกลาง 0%, ฝนตกหนัก +5% "
            "(ความไม่แน่นอนสูง และกลับทิศเมื่อตัดวันหยุดสุดสัปดาห์ออกหนึ่งวัน)\n"
            "- จำนวนรถในภาพคือ **ภาพนิ่งของความหนาแน่น**: ตอนฝนตกรถวิ่งช้าลง จึงเห็นรถในภาพมากขึ้น "
            "ซึ่งอาจบังผลที่จริงๆ แล้วคนเดินทางน้อยลง\n"
            "- ตอนฝนตกเล็กน้อยหรือปานกลาง **สัดส่วนรถจักรยานยนต์ลดลง** ประมาณ 0.7 จุด\n"
            "- ใกล้จุดที่มีเรื่องร้องเรียนน้ำท่วม จำนวนรถสูงกว่าปกติ 3.8% (รถติดรอบจุดน้ำท่วม)\n"
            "- ข้อมูลฝนละเอียดแค่ ~8 กม. จึงพลาดพายุเฉพาะจุด เรามีแผนสร้างตัวตรวจจับถนนเปียกรายกล้อง",
            "- **No clear effect** of rain on how crowded roads look: light −1.7%, moderate 0%, heavy +5% "
            "(wide uncertainty; flips sign when a weekend day is left out).\n"
            "- A count is a **snapshot of crowding**: slower traffic in rain puts more vehicles on screen, "
            "which can hide fewer trips.\n"
            "- In light/moderate rain the **motorcycle share drops** ~0.7 points.\n"
            "- Near citizen flooding reports, counts are 3.8% higher (congestion around floods).\n"
            "- The weather grid (~8 km) misses local storms; a per-camera wet-road detector is planned."))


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
        summary.append({"kind": e.kind, "report": e.report_nearby, "hour": e.start.hour,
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
    st.title(t("⚠️ รถหนาแน่นผิดปกติ", "⚠️ Unusual congestion"))
    st.markdown(t("**รถหนาแน่นผิดปกติ** = จุดนั้นมีรถเยอะกว่า**เวลาเดียวกันของวันอื่น**อย่างชัดเจน นานอย่างน้อย 20 นาที "
                  "เช่น อุบัติเหตุ รถเสีย น้ำท่วม หรือมีงาน · ต่างจาก \"หนาแน่นมาก\" ในหน้าแผนที่ ที่รวมชั่วโมงเร่งด่วนซึ่งรถเยอะทุกวันอยู่แล้ว",
                  "**Unusual congestion** = a location has clearly more vehicles than **at the same time on other days**, for at "
                  "least 20 minutes, e.g. a crash, a breakdown, flooding or an event · unlike \"very busy\" on the map, which "
                  "includes the everyday rush hour"))
    h = findings["H_findings"]
    summ, prof = episode_effects()
    b = summ[summ["kind"] == "busy"]
    obs, exp_ = b["observed"].mean(), b["expected"].mean()
    ratio, minutes = obs / exp_, b["minutes"].median()
    st.info(t(f"**เมื่อเกิดเหตุผิดปกติ รถในภาพเพิ่มจากปกติประมาณ {exp_:.0f} คัน เป็น {obs:.0f} คัน ({ratio:.1f} เท่า)** "
              f"และกินเวลาประมาณ **{minutes:.0f} นาที** ก่อนกลับสู่ปกติ (จาก {len(b)} เหตุการณ์ใน 7 วัน ที่กล้อง {h['cameras_with_busy_episode']} ตัว)",
              f"**When something unusual happens, the count goes from about {exp_:.0f} to {obs:.0f} vehicles ({ratio:.1f}×)** "
              f"and it lasts about **{minutes:.0f} minutes** before returning to normal ({len(b)} episodes in 7 days at "
              f"{h['cameras_with_busy_episode']} cameras)"))

    c = st.columns(4)
    c[0].metric(t("รถเพิ่มขึ้น", "More vehicles"), t(f"{ratio:.1f} เท่า", f"{ratio:.1f}×"),
                t(f"+{obs - exp_:.0f} คันต่อภาพ", f"+{obs - exp_:.0f} per frame"), delta_color="off", delta_arrow="off")
    c[1].metric(t("นานแค่ไหน", "How long"), t(f"~{minutes:.0f} นาที", f"~{minutes:.0f} min"),
                t(f"{100 * (b['minutes'] >= 60).mean():.0f}% นานเกิน 1 ชั่วโมง", f"{100 * (b['minutes'] >= 60).mean():.0f}% last over an hour"),
                delta_color="off", delta_arrow="off")
    c[2].metric(t("รุนแรงแค่ไหน", "How severe"), f"{100 * (b['max_level'] == 3).mean():.0f}%",
                t("ถึงระดับ 🔴 หนาแน่นมาก", "reach 🔴 very busy"), delta_color="off", delta_arrow="off")
    rush = b["hour"].isin([7, 8, 16, 17, 18]).mean()
    c[3].metric(t("เกิดในชั่วโมงเร่งด่วน", "Happen in rush hours"), f"{100 * rush:.0f}%",
                t(f"บ่อยที่สุดช่วง {b['hour'].mode()[0]:02d}:00", f"most often at {b['hour'].mode()[0]:02d}:00"),
                delta_color="off", delta_arrow="off")

    p = prof[prof["kind"] == "busy"]
    fig = go.Figure()
    fig.add_vrect(x0=0, x1=minutes, fillcolor=SERIES[1], opacity=0.08, line_width=0,
                  annotation_text=t("ช่วงเกิดเหตุ (ค่ากลาง)", "episode (median)"), annotation_position="top left")
    fig.add_trace(go.Scatter(x=p["offset"], y=p["expected"], name=t("ปกติ ณ เวลานั้น (วันอื่น)", "usual at that time (other days)"),
                             line=dict(color="#8a8984", width=2.5, dash="dot"),
                             hovertemplate="%{x:+d} " + t("นาที", "min") + ": %{y:.1f} " + t("คัน", "vehicles") + "<extra></extra>"))
    fig.add_trace(go.Scatter(x=p["offset"], y=p["observed"], name=t("ที่เห็นจริงวันเกิดเหตุ", "seen on the day"),
                             line=dict(color=SERIES[1], width=3), mode="lines+markers",
                             hovertemplate="%{x:+d} " + t("นาที", "min") + ": %{y:.1f} " + t("คัน", "vehicles") + "<extra></extra>"))
    fig.update_xaxes(title=t("นาที ก่อน (−) / หลัง (+) เริ่มเกิดเหตุ", "minutes before (−) / after (+) the start"),
                     tickvals=list(range(-60, 100, 30)), zeroline=True, zerolinecolor="#52514e")
    fig.update_yaxes(title=t("รถในภาพเฉลี่ย (คัน)", "average vehicles in frame"), rangemode="tozero")
    st.plotly_chart(style(fig, 400).update_layout(
        title=t(f"ก่อน ระหว่าง และหลังเกิดเหตุ (เฉลี่ยจาก {len(b)} เหตุการณ์)", f"Before, during and after (average of {len(b)} episodes)")),
        width="stretch")

    st.subheader(t("ตัวอย่างจริง: เวลาเดียวกัน วันปกติ เทียบกับวันเกิดเหตุ", "Real examples: the same time on a usual day vs the day of the episode"))
    for row in range(0, len(anomalies), 2):
        cols = st.columns(4)
        for k, a in enumerate(anomalies.iloc[row:row + 2].itertuples()):
            if pd.isna(a.usual_time):
                continue
            name = cams.set_index("camera_id").loc[a.camera_id, "name_th" if TH else "location_en"]
            cols[2 * k].image(str(DATA / "anomalies" / f"{a.rank:02d}_usual.jpg"), width="stretch",
                              caption=t(f"ปกติ · {date_label(a.usual_time)} {a.peak_time:%H:%M} · **{int(a.usual_count)} คัน**",
                                        f"usual · {a.usual_time:%a %d} {a.peak_time:%H:%M} · **{int(a.usual_count)} vehicles**"))
            cols[2 * k + 1].image(str(DATA / "anomalies" / f"{a.rank:02d}_peak.jpg"), width="stretch",
                                  caption=t(f"วันเกิดเหตุ · {date_label(a.peak_time)} {a.peak_time:%H:%M} · **{a.peak_count} คัน**",
                                            f"episode · {a.peak_time:%a %d %H:%M} · **{a.peak_count} vehicles**"))
            cols[2 * k].caption(f"📍 {a.camera_id} · {name}")

    left, right = st.columns(2)
    with left:
        byh = b.groupby("hour").size().reindex(range(6, 21), fill_value=0)
        fig = px.bar(x=[f"{v:02d}:00" for v in byh.index], y=byh.values, color_discrete_sequence=[SERIES[1]], text_auto=True,
                     labels={"x": "", "y": t("จำนวนเหตุการณ์", "episodes")})
        st.plotly_chart(style(fig, 320, False).update_layout(title=t("เกิดบ่อยช่วงไหน", "When do episodes start?")), width="stretch")
    with right:
        st.subheader(t("เป็นเหตุการณ์จริงไหม", "Are these real events?"))
        rep = b.groupby("report").apply(lambda g: 100 * (g["observed"].mean() / g["expected"].mean() - 1))
        n_busy, n_rep = h["episodes"]["busy"], h["busy_episodes_with_report"]
        st.markdown(t(
            f"- ตอนเกิดเหตุ มีคนแจ้งรถติดหรือน้ำท่วมใน **Traffy Fondue** แถวนั้น **บ่อยกว่าปกติ {h['busy_vs_normal_rate_ratio']:.0f} เท่า** "
            f"จึงน่าจะเป็นเหตุการณ์จริง ไม่ใช่โมเดลนับผิด\n"
            f"- ครั้งที่มีคนแจ้ง รถเพิ่มมากกว่า: **+{rep.get(True, np.nan):.0f}%** เทียบกับ +{rep.get(False, np.nan):.0f}% ครั้งที่ไม่มีคนแจ้ง\n"
            f"- แต่ **{n_busy - n_rep} จาก {n_busy} ครั้งไม่มีใครแจ้งเลย** กล้องจึงช่วยเห็นปัญหาที่ไม่มีคนแจ้ง",
            f"- During episodes, a **Traffy Fondue** jam or flooding report nearby is **{h['busy_vs_normal_rate_ratio']:.0f}× more likely**, "
            f"so these are real events, not counting errors\n"
            f"- Reported episodes are heavier: **+{rep.get(True, np.nan):.0f}%** vs +{rep.get(False, np.nan):.0f}% for unreported ones\n"
            f"- But **{n_busy - n_rep} of {n_busy} were never reported**: the cameras see problems nobody reports"))
        e_ = summ[summ["kind"] == "empty"]
        st.caption(t(f"รถโล่งผิดปกติ (ตรงข้าม): {len(e_)} ครั้ง รถลดลงประมาณ {100 * (1 - e_['observed'].mean() / e_['expected'].mean()):.0f}% "
                     "เช่น ปิดถนน หรือมุมกล้องเปลี่ยน",
                     f"Unusually empty (the opposite): {len(e_)} episodes, about {100 * (1 - e_['observed'].mean() / e_['expected'].mean()):.0f}% "
                     "fewer vehicles, e.g. a road closure or a moved camera"))

    st.caption(t("วิธีคำนวณ: ค่าเฉลี่ย 30 นาทีสูงกว่าค่ามัธยฐานของวันอื่นประเภทเดียวกันในเวลาเดียวกัน อย่างน้อย 3 เท่าของค่าเบี่ยงเบนแบบทนทาน "
                 f"นานอย่างน้อย 20 นาที · มีคนแจ้งแถวนั้น = เรื่องใน Traffy ห่างไม่เกิน 500 ม. และ ±1 ชั่วโมง (p = {h['permutation_p_value']}, "
                 "ทดสอบแบบสุ่มเลื่อนเวลา) · \"ปกติ\" ในกราฟ = ค่ามัธยฐานของวันอื่นประเภทเดียวกัน ณ เวลาเดียวกัน",
                 "Method: the 30-minute average is at least 3 robust standard deviations above the median of the other days "
                 "of the same type at the same time, for ≥ 20 minutes · reported nearby = Traffy report within 500 m and ±1 hour "
                 f"(p = {h['permutation_p_value']}, circular-shift permutation test) · \"usual\" in the chart = median of the other "
                 "days of the same type at the same time"))
    with st.expander(t("เหตุการณ์ทั้งหมด", "All episodes")):
        ep = tables["episodes"]
        show = ep[["camera_id", "location", "kind", "start", "end", "slots", "peak_z", "rain", "report_nearby"]].copy()
        show["kind"] = show["kind"].map(n); show["rain"] = show["rain"].map(n)
        st.dataframe(show.sort_values("peak_z", ascending=False), hide_index=True, width="stretch")


def page_method():
    st.title(t("🛠️ วิธีการสร้าง", "🛠️ How it was built"))
    lab = {k: t(th, en) for k, (th, en) in {
        "imgs": ("ภาพ CCTV 61,319 ภาพ\\nกล้อง 100 ตัว", "61,319 CCTV images\\n100 cameras"),
        "clean": ("ทำความสะอาดข้อมูล ขั้น 1-7\\nคัดภาพเสีย, ตาราง 10 นาที", "Cleaning steps 1-7\\nflag bad frames, 10-min grid"),
        "scrape": ("Web scraping\\nเขตและสถานที่ (OSM)\\nสภาพอากาศ (Open-Meteo)\\nวันหยุด · Traffy",
                   "Web scraping\\nOSM districts & places\\nOpen-Meteo weather\\nholidays · Traffy reports"),
        "teacher": ("โมเดลครู\\nYOLO26-x + RF-DETR-L", "Teacher\\nYOLO26-x + RF-DETR-L"),
        "labels": ("ป้ายกำกับอัตโนมัติ\\n~6,000 ภาพ", "Auto labels\\n~6,000 frames"),
        "student": ("โมเดลนักเรียน\\nRF-DETR-Small (เทรนเอง)", "Student model\\nRF-DETR-Small (trained)"),
        "counts": ("จำนวนรถ\\n60,467 ภาพ", "Vehicle counts\\n60,467 frames"),
        "table": ("ตารางวิเคราะห์\\n63,000 ช่อง", "Analysis table\\n63,000 slots"),
        "ana": ("การวิเคราะห์ A-H", "Analyses A-H"), "dash": ("แดชบอร์ดนี้", "This dashboard")}.items()}
    st.subheader(t("ภาพรวมขั้นตอน", "Pipeline"))
    st.graphviz_chart(
        'digraph G { rankdir=TB; nodesep=0.5; ranksep=0.45; '
        'node [shape=box, style="rounded,filled", fillcolor="#f0efec", color="#b9b8b2", fontsize=16, margin="0.25,0.12"];'
        ' edge [color="#7d7c77", arrowsize=0.8];'
        + "".join(f' {k} [label="{v}"];' for k, v in lab.items())
        + ' teacher [fillcolor="#e3eefb"]; labels [fillcolor="#e3eefb"]; student [fillcolor="#e3eefb"];'
        + " imgs -> clean -> table; imgs -> teacher -> labels -> student -> counts -> table; scrape -> table; table -> ana -> dash;"
        + " {rank=same; clean; teacher; scrape} }",
        width="stretch")

    st.divider()
    st.subheader(t("โมเดลนับรถ: โมเดลครูกับโมเดลนักเรียนคืออะไร", "Counting model: what are the teacher and the student?"))
    st.markdown(t(
        "**ปัญหา:** ภาพ CCTV ชุดนี้ไม่มีป้ายกำกับ (ไม่มีใครวาดกรอบบอกว่ารถอยู่ตรงไหน) และการวาดกรอบเองด้วยมือหลายพันภาพใช้เวลามากเกินไป "
        "เราจึงใช้วิธี **ครูสอนนักเรียน**:\n\n"
        "1. **โมเดลครู (teacher)** คือโมเดลตรวจจับวัตถุขนาดใหญ่ 2 ตัวที่ถูกฝึกมาแล้วจากภาพทั่วไปจำนวนมาก (ชุดข้อมูล COCO) "
        "ได้แก่ **YOLO26-x** และ **RF-DETR-L** เราให้ทั้งสองตัวหารถในภาพ แล้วเก็บเฉพาะกรอบที่ทั้งคู่เห็นตรงกัน "
        "หรือกรอบที่ตัวใดตัวหนึ่งมั่นใจสูงมาก ครูแม่นแต่ช้าและหนัก\n"
        "2. **ป้ายกำกับอัตโนมัติ:** ให้ครูวาดกรอบรถ (รถยนต์ รถจักรยานยนต์ รถบัส รถบรรทุก) ให้ประมาณ 6,000 ภาพ แทนการวาดด้วยมือ\n"
        "3. **โมเดลนักเรียน (student)** คือ **RF-DETR-Small** ที่เราเทรนเองจากป้ายกำกับของครู ตัวเล็กและเร็ว "
        "(ประมาณ 0.03 วินาทีต่อภาพ) ใช้นับรถจริงทั้ง 60,467 ภาพ\n\n"
        "**ทำไมไม่ใช้ครูนับเลย:** ครูช้ากว่ามากเมื่อต้องนับทุกภาพ และโจทย์กำหนดให้ต้องเทรนโมเดลใหม่เอง",
        "**The problem:** these CCTV images have no labels (nobody has drawn boxes around the vehicles), and drawing thousands "
        "of boxes by hand would take too long. So we used **teacher-student** training:\n\n"
        "1. **The teacher** is two large object detectors already trained on a big set of everyday photos (COCO): "
        "**YOLO26-x** and **RF-DETR-L**. Both look for vehicles, and we keep the boxes they agree on, or that one of them "
        "is very sure about. The teacher is accurate but slow and heavy.\n"
        "2. **Automatic labels:** the teacher draws the vehicle boxes (car, motorcycle, bus, truck) on about 6,000 frames, "
        "instead of people drawing them.\n"
        "3. **The student** is **RF-DETR-Small**, trained by us on the teacher's labels. It is small and fast (about 0.03 "
        "seconds per image) and counts all 60,467 frames.\n\n"
        "**Why not let the teacher count everything?** It is much slower over every frame, and the project requires "
        "training a new model."))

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
                 "AP50 ยิ่งใกล้ 1 ยิ่งดี · โมเดลที่ใช้นับรถจริงคือ rfdetr_s_ckpt",
                 "Evaluated on 20 cameras never used in training, against the teacher's automatic labels (no hand labels exist) · "
                 "AP50 closer to 1 is better · the counting model is rfdetr_s_ckpt"))

    st.divider()
    st.subheader(t("คุณภาพข้อมูล", "Data quality"))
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


pages = [st.Page(page_overview, title=t("ภาพรวม", "Overview"), icon="🚦", default=True, url_path="overview"),
         st.Page(page_map, title=t("แผนที่การจราจร", "Traffic map"), icon="🗺️", url_path="map"),
         st.Page(page_camera, title=t("สำรวจรายกล้อง", "Camera explorer"), icon="📷", url_path="camera"),
         st.Page(page_weather, title=t("สภาพอากาศและฝน", "Weather and rain"), icon="🌧️", url_path="weather"),
         st.Page(page_anomalies, title=t("รถหนาแน่นผิดปกติ", "Unusual congestion"), icon="⚠️", url_path="anomalies"),
         st.Page(page_method, title=t("วิธีการสร้าง", "How it was built"), icon="🛠️", url_path="method")]
st.navigation(pages).run()
