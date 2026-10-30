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
                t(f"{100 * (b['minutes'] >= 60).mean():.0f}% นาน 1 ชั่วโมงขึ้นไป", f"{100 * (b['minutes'] >= 60).mean():.0f}% last an hour or more"),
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
        f"**ผล:** ใช้ได้ **{sc.get('ok', 0):,} จาก {total:,} ช่อง ({100 * sc.get('ok', 0) / total:.0f}%)**",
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
        f"**Result:** **{sc.get('ok', 0):,} of {total:,} slots usable ({100 * sc.get('ok', 0) / total:.0f}%)**"))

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
            "ภาพที่ถูกจับทั้ง 36 ภาพเปิดดูด้วยตาแล้ว เป็นภาพเสียจริงทุกภาพ",
            "**Broken-frame rule:** a single \"very grey\" threshold also caught cameras that film smooth grey roads, so two "
            "conditions must both hold: (1) the flat areas of the frame are exactly mid-grey, and (2) there are 5× more flat "
            "grey areas than that camera normally has. All 36 flagged frames were checked by eye; all are broken."))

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
        ("Open-Meteo", t(f"สภาพอากาศรายชั่วโมง {s['weather_hours']:,} แถว (ทุกกล้อง × 168 ชั่วโมง)",
                         f"{s['weather_hours']:,} hourly weather rows (every camera × 168 hours)"),
         t("ฝนตกแล้วรถหนาแน่นขึ้นไหม (การวิเคราะห์ D, หน้าสภาพอากาศ)", "does rain change traffic? (analysis D, weather page)")),
        (t("ปฏิทินวันหยุด Google", "Google holiday calendar"), t(f"วันหยุดและวันสำคัญปี 2026 {s['holidays']} วัน", f"{s['holidays']} holidays and observances in 2026"),
         t("ยืนยันว่าสัปดาห์ 25-31 ส.ค. ไม่มีวันหยุด จึงเทียบวันธรรมดาได้ตรง ๆ (ตรวจทุกครั้งที่รัน)",
           "confirms 25-31 Aug has no public holiday, so weekdays compare directly (checked on every run)")),
        ("Traffy Fondue", t(f"เรื่องร้องเรียน {s['traffy_reports']:,} เรื่อง (รถติด/น้ำท่วม {s['traffy_jam_flood']:,} เรื่อง)",
                            f"{s['traffy_reports']:,} citizen reports ({s['traffy_jam_flood']:,} traffic jam / flooding)"),
         t("เช็กว่ารถหนาแน่นผิดปกติที่กล้องเห็นเป็นเหตุการณ์จริงไหม (การวิเคราะห์ H)",
           "are the unusual congestion episodes real events? (analysis H)")),
    ], [t("แหล่ง", "source"), t("ได้ข้อมูลอะไร", "what we got"), t("ใช้ทำอะไร", "used for")])
    st.caption(t("ดึงด้วยโค้ดของเราผ่าน API และไฟล์ปฏิทิน เก็บไฟล์ดิบไว้ทุกครั้ง จึงรันซ้ำได้ผลเดิม · 4 ผู้ให้บริการ 5 ชุดข้อมูล (โจทย์ขั้นต่ำ 3)",
                 "Collected by our code through APIs and a calendar file, raw responses kept so runs repeat exactly · "
                 "4 providers, 5 datasets (the brief asks for 3)"))

    with st.expander(t("ดึงข้อมูลแต่ละแหล่งอย่างไร", "How each source was collected")):
        table([
            ("OpenStreetMap", "Overpass API",
             t("ส่งคำค้นขอขอบเขตเขตทั้งหมดของกรุงเทพฯ และสถานที่ในกรอบรอบกล้องทุกตัว (เผื่อขอบ ~3 กม.) แล้วรวมสถานที่ซ้ำ (ชื่อเดียวกัน ห่างกันไม่ถึง 400 ม.)",
               "query all Bangkok district boundaries and the places in a box around every camera (~3 km margin); merge duplicates (same name within 400 m)"),
             t(f"ได้ครบ {s['districts']} เขต · กล้องทุกตัวอยู่ใน 1 เขตพอดี", f"all {s['districts']} districts · every camera in exactly one district")),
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
        f"**2. เปิดดูภาพเองแล้วนับเทียบ:** {al['frames']:.0f} ภาพจากกล้องที่ไม่เคยใช้เทรน ทั้งกลางวัน ฝนตก โพล้เพล้ และกลางคืน "
        f"โมเดลตีกรอบผิด (ไม่ใช่รถ) แค่ **{al['false_boxes']:.0f} จาก {al['student_boxes']:.0f} กรอบ** "
        f"แต่**นับขาดราว {abs(100 * al['count_bias']):.0f}%** หรือประมาณ 1 ใน 5 คัน ส่วนใหญ่เป็นรถจอด รถไกล ๆ "
        "และรถจักรยานยนต์ตอนกลางคืน",
        f"**2. Checked by eye:** {al['frames']:.0f} frames from cameras never used in training, by day, in rain, at dusk "
        f"and at night. Only **{al['false_boxes']:.0f} of {al['student_boxes']:.0f} boxes** were not a vehicle, but the "
        f"model **missed about {abs(100 * al['count_bias']):.0f}%** of the vehicles, about 1 in 5, mostly parked or "
        "distant vehicles and motorcycles at night."))
    buckets = [("day_dry", ("กลางวัน", "day")), ("day_rain", ("กลางวันฝนตก", "day, rain")),
               ("dusk", ("โพล้เพล้", "dusk")), ("night", ("กลางคืน", "night")), ("all", ("รวม", "all"))]
    table([(t(*lab), f"{aud[k]['frames']:.0f}", f"{aud[k]['true_seen']:.0f}", f"{aud[k]['student_boxes']:.0f}",
            f"{aud[k]['false_boxes']:.0f}", f"{aud[k]['missed']:.0f}", f"{abs(100 * aud[k]['count_bias']):.0f}%") for k, lab in buckets],
          [t("ช่วง", "condition"), t("ภาพ", "frames"), t("รถที่เห็นด้วยตา", "vehicles seen by eye"), t("กรอบของโมเดล", "model boxes"),
           t("กรอบผิด", "false boxes"), t("รถที่นับขาด", "missed"), t("นับขาด", "undercount")])
    st.image(str(DATA / "method" / "audit_night.jpg"),
             caption=t("ตัวอย่างภาพกลางคืนที่ตรวจด้วยตา: ซ้ายภาพจริง ขวากรอบจากโมเดล", "A night frame from the check: left the image, right the model's boxes"))
    st.caption(t("ช่วงละ 6 ภาพ ตัวเลขจึงเป็นค่าคร่าว ๆ · รถที่เล็กหรือเบลอจนตัดสินไม่ได้ไม่นับทั้งสองฝั่ง",
                 "6 frames per condition, so the numbers are rough · vehicles too small or blurred to judge are left out on both sides"))

    th = v["threshold_sensitivity"]
    st.markdown(t(
        "**3. ลองเปลี่ยนเกณฑ์ความมั่นใจของโมเดล:** โมเดลให้คะแนนความมั่นใจกับทุกกรอบ เราใช้กรอบที่ได้ 0.40 ขึ้นไป "
        "ถ้าเปลี่ยนเป็น 0.30 หรือ 0.50 จำนวนรถเปลี่ยนไปราว 20% แต่**ข้อสรุปไม่เปลี่ยน** เวลาพีคเหมือนเดิมทุกค่า "
        "และจุดที่รถเพิ่มมากที่สุดตอนเย็นยังเป็นชุดเดิม",
        "**3. Changing the model's confidence threshold:** the model scores every box; we keep boxes scoring 0.40 or more. "
        "At 0.30 or 0.50 the number of vehicles changes by about 20%, but **the findings do not**: the peak times are the "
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
        "การ์ดในหน้าภาพรวมจึงเขียนว่าหลัง 19:00 รถน้อยลง \"อย่างน้อยหนึ่งในสาม\" แทนตัวเลขที่นับได้ตรง ๆ",
        "**In short:** the counts compare a camera with itself over time well, but there are about 1 in 5 more vehicles "
        "than counted, and more are missed after dark. That is why the overview card says traffic at 19:00 is \"at least "
        "a third\" lower instead of quoting the raw count."))


def method_table():
    st.markdown(t(
        f"**ตารางวิเคราะห์** รวมทุกอย่างไว้ในตารางเดียว 1 แถว = กล้อง 1 ตัว ใน 1 ช่วง 10 นาที "
        f"รวม **{len(slots):,} แถว** ({len(cams)} กล้อง × 90 ช่วงต่อวัน × 7 วัน) แต่ละแถวมีสถานะภาพ จำนวนรถแต่ละประเภท ฝน "
        "เขต ประเภทกล้อง และสถานที่รอบกล้อง ทุกหน้าของแดชบอร์ดใช้ตารางนี้\n\n"
        "- **ช่องที่ไม่มีภาพใช้ได้จะเว้นว่าง ไม่ใส่ 0** เพื่อไม่ให้ค่าเฉลี่ยต่ำกว่าจริง\n"
        "- **จำนวนรถ = จำนวนรถที่เห็นในภาพ** บอกว่าถนนแน่นแค่ไหน แต่ไม่ได้บอกความเร็ว หรือจำนวนรถที่วิ่งผ่านต่อชั่วโมง\n"
        "- **เทียบแต่ละกล้องกับค่าเฉลี่ยของตัวเอง:** กล้องแต่ละตัวมองเห็นถนนยาวไม่เท่ากัน กล้องที่เห็นถนนยาวจะนับรถได้เยอะเสมอ "
        "จึงใช้ \"เท่าของปกติ\" แทน เช่น 1.0 = ปกติของจุดนั้น, 2.0 = รถเยอะเป็นสองเท่าของปกติ\n"
        "- **ทุกกล้องมีน้ำหนักเท่ากัน** เวลาคิดค่าทั้งเมือง กล้องที่เห็นรถเยอะจะไม่กลบกล้องอื่น\n"
        "- **ระดับบนแผนที่** (โล่ง ปกติ หนาแน่น หนาแน่นมาก) เทียบกับสัปดาห์ของกล้องตัวนั้นเอง: หนาแน่นมาก = 5% ของช่วงเวลาที่รถเยอะที่สุดของจุดนั้น",
        f"**The analysis table** puts everything in one table: one row = one camera in one 10-minute slot, "
        f"**{len(slots):,} rows** ({len(cams)} cameras × 90 slots a day × 7 days). Each row has the image status, vehicles "
        "per class, rain, district, camera type and nearby places. Every page of this dashboard reads it.\n\n"
        "- **Slots without a usable image are left empty, not 0,** so averages are not pulled down.\n"
        "- **A count = vehicles visible in the frame:** how crowded the road looks, not speed or vehicles per hour.\n"
        "- **Each camera is compared with its own average:** cameras see stretches of road of different length, and one "
        "that sees a long stretch always counts more. So we use \"times normal\": 1.0 = normal for that spot, 2.0 = twice "
        "its normal.\n"
        "- **Every camera has equal weight** in city-wide figures, so busy views do not drown out the rest.\n"
        "- **Map levels** (light, normal, busy, very busy) are relative to that camera's own week: very busy = its busiest 5% of times."))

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
            f"กล้อง **{cid}** ({name}) ทั้งสัปดาห์เห็นรถเฉลี่ย **{normal:.1f} คัน** ต่อภาพ นี่คือ \"ปกติ\" ของจุดนี้ "
            f"ช่วงเย็นวันธรรมดา 16:30-18:30 เห็นเฉลี่ย **{pm:.1f} คัน** จึงเท่ากับ {pm:.1f} ÷ {normal:.1f} = **{pm / normal:.1f} เท่าของปกติ** "
            "เป็นจุดที่ตอนเย็นรถเพิ่มมากที่สุดในกล้องทั้งหมด\n\n"
            "ถ้าเทียบด้วยจำนวนคันตรง ๆ จุดนี้จะดูไม่โดดเด่น เพราะกล้องบางตัวเห็นถนนยาวกว่าและนับได้ 30 คันต่อภาพเป็นปกติ",
            f"Camera **{cid}** ({name}) sees **{normal:.1f} vehicles** per frame on average over the week: that is its "
            f"\"normal\". On weekday evenings 16:30-18:30 it sees **{pm:.1f}**, so {pm:.1f} ÷ {normal:.1f} = "
            f"**{pm / normal:.1f}× normal**, the strongest evening rush of all cameras.\n\n"
            "In raw vehicles it would not stand out, because some cameras see a longer stretch and count 30 per frame as normal."))


def method_analyses():
    st.markdown(t("ทุกการวิเคราะห์ใช้ตารางวิเคราะห์ตารางเดียวกัน กดแต่ละข้อเพื่อดูวิธีและผลหลัก",
                  "Every analysis reads the same analysis table. Open each one for the method and the main result."))
    A, B, C, D, E, F, H = (findings[f"{k}_findings"] for k in "ABCDEFH")
    nm = cams.set_index("camera_id")["name_th" if TH else "location_en"]

    with st.expander(t("A · ช่วงไหนรถเยอะ (หน้าภาพรวม)", "A · When is traffic busiest? (overview)")):
        wm, we_, wp = A["weekday_morning_peak"], A["weekday_evening_peak"], A["weekend_peak"]
        st.markdown(t(
            "**วิธี:** เฉลี่ย \"เท่าของปกติ\" ของแต่ละกล้องในแต่ละช่วง 10 นาที แล้วเฉลี่ยทุกกล้อง แยกวันธรรมดากับวันหยุด\n\n"
            f"**ผล:** วันธรรมดาพีคเช้า {wm['time']} ({wm['rel']:.2f} เท่า) พีคเย็น **{we_['time']} ({we_['rel']:.2f} เท่า)** "
            f"วันหยุดพีค {wp['time']} ({wp['rel']:.2f} เท่า) · เช้าวันหยุด 06:00-09:00 รถน้อยกว่าวันธรรมดา "
            f"{100 * (1 - A['weekend_to_weekday_ratio_06_09h']):.0f}% แต่ช่วงเที่ยงแทบเท่ากัน",
            "**Method:** average each camera's \"times normal\" per 10-minute slot, then average all cameras, weekdays and weekend apart.\n\n"
            f"**Result:** weekday morning peak {wm['time']} ({wm['rel']:.2f}×), evening peak **{we_['time']} ({we_['rel']:.2f}×)**, "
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
        eff = [r for r in D["rain_effect"] if r["sample"] == "all hours"]
        st.markdown(t(
            "**วิธี:** ฝนมักตกช่วงบ่าย ถ้าเทียบภาพฝนตกกับไม่ตกตรง ๆ จะกลายเป็นเทียบบ่ายกับช่วงอื่น จึงเทียบ "
            "**กล้องเดียวกัน ชั่วโมงเดียวกัน ประเภทวันเดียวกัน** ระหว่างตอนฝนตกกับไม่ตก และหาช่วงความเชื่อมั่น 95% ด้วยการสุ่มซ้ำ",
            "**Method:** rain falls mostly in the afternoon, so rainy vs dry frames would mostly compare afternoons with "
            "other hours. We compare **the same camera, hour and day type** with and without rain, with 95% intervals from resampling."))
        table([(n(r["rain_level"]), f"{r['n_slots']:,}", f"{r['effect_pct']:+.1f}%", f"{r['ci_lo']:+.1f}% … {r['ci_hi']:+.1f}%") for r in eff],
              [t("ระดับฝน", "rain"), t("ช่อง", "slots"), t("รถเปลี่ยนไป", "change in vehicles"), t("ช่วงความเชื่อมั่น 95%", "95% interval")])
        st.caption(t("ฝนเล็กน้อยและปานกลางแทบไม่เปลี่ยน ฝนหนักเพิ่มราว 5% แต่มีแค่ 126 ช่องและช่วงความเชื่อมั่นคร่อม 0 จึงยังสรุปไม่ได้",
                     "Light and moderate rain barely change anything; heavy rain adds about 5%, but there are only 126 slots and the interval includes 0"))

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
            f"**บ่อยกว่าช่วงปกติ {H['busy_vs_normal_rate_ratio']:.1f} เท่า** (โอกาสเป็นความบังเอิญ {H['permutation_p_value']}) "
            f"· แต่ **{len(busy) - int(busy['report_nearby'].sum())} จาก {len(busy)} ครั้งไม่มีใครแจ้งเลย**",
            "**Method:** 1) expected level = the median of the same time on other days of the same type (the day itself "
            "left out); 2) clearly above expected for at least 20 minutes = one episode; 3) check whether Traffy jam or "
            "flooding reports within 500 m are more frequent then, shifting each camera's timeline at random 2,000 times "
            "to rule out chance.\n\n"
            f"**Result:** {H['episodes']['busy']} episodes at {H['cameras_with_busy_episode']} cameras · reports are "
            f"**{H['busy_vs_normal_rate_ratio']:.1f}× more frequent** during episodes (chance probability "
            f"{H['permutation_p_value']}) · but **{len(busy) - int(busy['report_nearby'].sum())} of {len(busy)} were never reported**"))

    st.caption(t("วิธีละเอียดและผลทั้งหมดอยู่ใน ANALYSIS.md", "Full methods and results in ANALYSIS.md"))


def method_quality():
    qc = tables["quality_checks"]
    passed = int((qc["result"] == "pass").sum())
    st.markdown(t(
        f"**ตรวจอัตโนมัติทุกครั้งที่รัน:** ขั้นสุดท้ายของ pipeline ตรวจ {len(qc)} ข้อ ตั้งแต่ตารางภาพจนถึงข้อมูลของแดชบอร์ดนี้ "
        "เช่น ภาพครบไหม ไม่มีภาพซ้ำ ช่องที่ไม่มีภาพไม่มีจำนวนรถ ทุกกล้องมีเขต สัปดาห์นี้ไม่มีวันหยุด "
        f"ถ้าข้อไหนไม่ผ่าน การรันจะหยุดทันที รอบล่าสุด**ผ่าน {passed} จาก {len(qc)} ข้อ**\n\n"
        "รอบแรกที่เปิดใช้ ระบบเจอเรื่องร้องเรียน Traffy 1 เรื่องที่อยู่นอกกรุงเทพฯ (ปทุมธานี) ตรวจแล้วไม่มีการวิเคราะห์ไหนใช้เรื่องนี้ "
        "จึงเพิ่มเป็นข้อตรวจถาวร",
        f"**Checked automatically on every run:** the last pipeline stage tests {len(qc)} rules, from the image table to "
        "this dashboard's data: all images present, none listed twice, no count where there is no image, every camera has "
        f"a district, no holiday in the week, and more. If any fails, the run stops. Last run: **{passed} of {len(qc)} passed**.\n\n"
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
                                   t("ผล", "result"): qc["result"].map({"pass": "✅", "FAIL": "❌"}),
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
    st.title(t("🛠️ วิธีการสร้าง", "🛠️ How it was built"))
    lab = {k: t(th, en) for k, (th, en) in {
        "imgs": ("ภาพ CCTV 61,319 ภาพ\\nกล้อง 100 ตัว", "61,319 CCTV images\\n100 cameras"),
        "clean": ("ทำความสะอาดข้อมูล\\nคัดภาพเสีย, ตาราง 10 นาที", "Cleaning\\nflag bad frames, 10-min grid"),
        "scrape": ("Web scraping\\nเขตและสถานที่ (OSM)\\nสภาพอากาศ (Open-Meteo)\\nวันหยุด · Traffy",
                   "Web scraping\\nOSM districts & places\\nOpen-Meteo weather\\nholidays · Traffy reports"),
        "teacher": ("โมเดลครู\\nYOLO26-x + RF-DETR-L", "Teacher\\nYOLO26-x + RF-DETR-L"),
        "labels": ("ป้ายกำกับอัตโนมัติ\\n~6,000 ภาพ", "Auto labels\\n~6,000 frames"),
        "student": ("โมเดลนักเรียน\\nRF-DETR-Small (เทรนเอง)", "Student model\\nRF-DETR-Small (trained)"),
        "counts": ("จำนวนรถ\\n60,467 ภาพ", "Vehicle counts\\n60,467 frames"),
        "table": ("ตารางวิเคราะห์\\n63,000 ช่อง", "Analysis table\\n63,000 slots"),
        "ana": ("การวิเคราะห์ A-F, H", "Analyses A-F, H"),
        "qc": ("ตรวจคุณภาพอัตโนมัติ\\n40 ข้อ", "Automatic quality checks\\n40 rules"),
        "dash": ("แดชบอร์ดนี้", "This dashboard")}.items()}
    st.subheader(t("ภาพรวมขั้นตอน", "Pipeline"))
    st.graphviz_chart(
        'digraph G { rankdir=TB; nodesep=0.5; ranksep=0.45; '
        'node [shape=box, style="rounded,filled", fillcolor="#f0efec", color="#b9b8b2", fontsize=16, margin="0.25,0.12"];'
        ' edge [color="#7d7c77", arrowsize=0.8];'
        + "".join(f' {k} [label="{v}"];' for k, v in lab.items())
        + ' teacher [fillcolor="#e3eefb"]; labels [fillcolor="#e3eefb"]; student [fillcolor="#e3eefb"];'
        + " imgs -> clean -> table; imgs -> teacher -> labels -> student -> counts -> table; scrape -> table; table -> ana -> qc -> dash;"
        + " {rank=same; clean; teacher; scrape} }",
        width="stretch")

    st.subheader(t("แต่ละขั้นตอน", "Each step"))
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


pages = [st.Page(page_overview, title=t("ภาพรวม", "Overview"), icon="🚦", default=True, url_path="overview"),
         st.Page(page_map, title=t("แผนที่การจราจร", "Traffic map"), icon="🗺️", url_path="map"),
         st.Page(page_camera, title=t("สำรวจรายกล้อง", "Camera explorer"), icon="📷", url_path="camera"),
         st.Page(page_weather, title=t("สภาพอากาศและฝน", "Weather and rain"), icon="🌧️", url_path="weather"),
         st.Page(page_anomalies, title=t("รถหนาแน่นผิดปกติ", "Unusual congestion"), icon="⚠️", url_path="anomalies"),
         st.Page(page_method, title=t("วิธีการสร้าง", "How it was built"), icon="🛠️", url_path="method")]
st.navigation(pages).run()
