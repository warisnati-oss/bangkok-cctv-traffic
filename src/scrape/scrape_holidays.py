"""Web scraping source 4: Thai public holidays and observances (Google public calendar, iCalendar).

Downloads Google's public "Holidays in Thailand" calendar (.ics), parses every
event and keeps 2026. Used to check whether the study week (25-31 Aug 2026)
contains holidays, long weekends or observances that could change traffic.

Output:
    data/external/raw/thai_holidays.ics
    data/external/thai_holidays_2026.{parquet,csv}   date, name, kind (public_holiday / observance)
"""
import re
from pathlib import Path

import pandas as pd
import requests

PROJECT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT / "data" / "external" / "raw"
OUT = PROJECT / "data" / "external" / "thai_holidays_2026"

ICS_URL = ("https://calendar.google.com/calendar/ical/"
           "en.th%23holiday%40group.v.calendar.google.com/public/basic.ics")
YEAR = 2026
STUDY_START, STUDY_END = "2026-08-25", "2026-08-31"


def parse_ics(text: str) -> pd.DataFrame:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n[ \t]", "", text)            # unfold continuation lines (RFC 5545)
    rows = []
    for block in re.findall(r"BEGIN:VEVENT(.*?)END:VEVENT", text, flags=re.S):
        fields = dict(re.findall(r"^([A-Z-]+)(?:;[^:\n]*)?:(.*)$", block, flags=re.M))
        desc = fields.get("DESCRIPTION", "")
        rows.append({
            "date": pd.to_datetime(fields["DTSTART"][:8], format="%Y%m%d"),
            "end_date": pd.to_datetime(fields.get("DTEND", fields["DTSTART"])[:8], format="%Y%m%d"),
            "name": fields.get("SUMMARY", "").replace("\\,", ","),
            "kind": "public_holiday" if desc.startswith("Public holiday") else "observance",
        })
    return pd.DataFrame(rows)


def main():
    resp = requests.get(ICS_URL, timeout=60)
    resp.raise_for_status()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "thai_holidays.ics").write_text(resp.text)

    events = parse_ics(resp.text)
    events = (events[events["date"].dt.year == YEAR]
              .drop_duplicates(["date", "name"]).sort_values("date").reset_index(drop=True))
    assert len(events) > 0, "no events parsed for 2026"

    events.to_parquet(OUT.with_suffix(".parquet"), index=False)
    events.to_csv(OUT.with_suffix(".csv"), index=False, encoding="utf-8-sig")

    print(f"{len(events)} events in {YEAR} "
          f"({(events['kind'] == 'public_holiday').sum()} public holidays)")
    in_week = events[(events["end_date"] > STUDY_START) & (events["date"] <= STUDY_END)]
    print(f"events touching {STUDY_START}..{STUDY_END}: {len(in_week)}")
    print(in_week.to_string(index=False) if len(in_week) else "  none")
    near = events[(events["date"] >= "2026-07-15") & (events["date"] <= "2026-10-31")]
    print("nearest events:\n" + near.to_string(index=False))
    print(f"saved to {OUT.parent}")


if __name__ == "__main__":
    main()
