"""Web scraping source 5: citizen reports from Traffy Fondue (Bangkok's public complaint platform).

Downloads every report filed 25-31 Aug 2026 (Bangkok time) from the Traffy
Fondue public API, classifies it from its Thai description with keyword
rules (the API's own category field is empty), and links each report to the
nearest camera.

API notes:
    - paged with limit/offset (max 1000 per page)
    - start/end filter on the UTC date, so we request from 24 Aug (UTC) and
      then keep reports whose Bangkok-time date is 25-31 Aug
Privacy: addresses and photo links are not stored; only ticket id, time,
coordinates, description, status and our category.

Output:
    data/external/raw/traffy_2026-08-24_31.json
    data/external/traffy_reports.{parquet,csv}

Source: Traffy Fondue public API (publicapi.traffy.in.th), NECTEC / BMA.
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT = Path(__file__).resolve().parents[2]
CAMERAS = PROJECT / "data" / "processed" / "cameras_clean.parquet"
RAW_DIR = PROJECT / "data" / "external" / "raw"
OUT = PROJECT / "data" / "external" / "traffy_reports"

API_URL = "https://publicapi.traffy.in.th/share/teamchadchart/search"
REQUEST_START, REQUEST_END = "2026-08-24", "2026-08-31"   # UTC dates
LOCAL_START, LOCAL_END = "2026-08-25", "2026-08-31"       # Bangkok dates kept
PAGE = 1000

# first matching category wins, so specific ones come first.
# Patterns avoid generic words that caused false matches: "จราจร" alone also
# appears in "ผิวจราจร" (road surface) and "กฎจราจร" (traffic law).
# No "accident" category: in a sample of 15, only ~3 matches described an actual
# accident; most were "this could cause an accident" complaints.
CATEGORIES = [
    ("flooding",         r"น้ำท่วม|ท่วมขัง|น้ำขัง|น้ำรอการระบาย|น้ำเอ่อ|ท่วมถนน|ท่วมซอย"),
    ("traffic_jam",      r"รถติด|จราจรติด|การจราจรติด|ติดขัด|รถไม่เคลื่อน|รถติดยาว"),
    ("traffic_signal",   r"ไฟจราจร|สัญญาณไฟจราจร|ไฟแดง|ไฟเขียว"),
    ("illegal_parking",  r"จอดรถ|จอดขวาง|จอดซ้อนคัน|จอดกีดขวาง|จอดทับ"),
    ("road_damage",      r"ถนนพัง|ถนนชำรุด|หลุม|ผิวถนน|ผิวทาง|ผิวจราจร|ถนนยุบ|ถนนแตก|ฝาท่อ|ฝาบ่อ"),
    ("sidewalk",         r"ทางเท้า|ฟุตบาท|บาทวิถี"),
    ("street_light",     r"ไฟฟ้าดับ|ไฟส่องสว่าง|ไฟทาง|ไฟดับ|ไฟถนน|เสาไฟ"),
    ("waste",            r"ขยะ"),
    ("noise_pollution",  r"เสียงดัง|ฝุ่น|ควัน|กลิ่น"),
]
NEAR_CAMERA_M = 500


def fetch_all() -> list[dict]:
    results, offset, total = [], 0, None
    while total is None or offset < total:
        for attempt in range(1, 4):
            try:
                resp = requests.get(API_URL, params={"limit": PAGE, "offset": offset,
                                                     "start": REQUEST_START, "end": REQUEST_END}, timeout=120)
                resp.raise_for_status()
                page = resp.json()
                break
            except requests.RequestException as e:
                print(f"offset {offset} attempt {attempt}: {e}")
                time.sleep(10 * attempt)
        else:
            raise RuntimeError(f"failed at offset {offset}")
        total = page["total"]
        results.extend(page["results"])
        offset += PAGE
        time.sleep(1)   # be polite to the public API
    return results


def categorize(text: str) -> str:
    for name, pattern in CATEGORIES:
        if re.search(pattern, text or ""):
            return name
    return "other"


def nearest_camera(df: pd.DataFrame, cams: pd.DataFrame) -> pd.DataFrame:
    lat1, lon1 = np.radians(df["lat"].values)[:, None], np.radians(df["lon"].values)[:, None]
    lat2, lon2 = np.radians(cams["latitude"].values), np.radians(cams["longitude"].values)
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    dist = 6_371_000 * 2 * np.arcsin(np.sqrt(a))
    idx = dist.argmin(axis=1)
    return pd.DataFrame({"nearest_camera_id": cams["camera_id"].values[idx],
                         "nearest_camera_m": dist[np.arange(len(df)), idx].round(0)}, index=df.index)


def main():
    raw = fetch_all()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / f"traffy_{REQUEST_START}_{REQUEST_END[-2:]}.json").write_text(json.dumps(raw, ensure_ascii=False))

    df = pd.DataFrame([{
        "ticket_id": r["ticket_id"],
        "timestamp_utc": r["timestamp"],
        "lon": float(r["coords"][0]), "lat": float(r["coords"][1]),
        "description": (r.get("description") or "").strip(),
        "state": r.get("state"),
    } for r in raw if r.get("coords")])
    df = df.drop_duplicates("ticket_id")
    df["timestamp"] = (pd.to_datetime(df.pop("timestamp_utc"), utc=True, format="ISO8601")
                       .dt.tz_convert("Asia/Bangkok").dt.tz_localize(None))
    df = df[df["timestamp"].dt.normalize().between(LOCAL_START, LOCAL_END)].copy()
    df["category"] = df["description"].map(categorize)

    cams = pd.read_parquet(CAMERAS, columns=["camera_id", "latitude", "longitude"])
    df[["nearest_camera_id", "nearest_camera_m"]] = nearest_camera(df, cams)
    df["near_camera"] = df["nearest_camera_m"] <= NEAR_CAMERA_M
    df = df.sort_values("timestamp").reset_index(drop=True)

    df.to_parquet(OUT.with_suffix(".parquet"), index=False)
    df.to_csv(OUT.with_suffix(".csv"), index=False, encoding="utf-8-sig")

    print(f"{len(raw):,} downloaded -> {len(df):,} reports filed {LOCAL_START}..{LOCAL_END} (Bangkok time)")
    print("by category:", df["category"].value_counts().to_dict())
    print(f"within {NEAR_CAMERA_M} m of a camera: {df['near_camera'].sum():,}")
    print("by date:", df.groupby(df["timestamp"].dt.date).size().to_dict())
    print(f"saved to {OUT.parent}")


if __name__ == "__main__":
    main()
