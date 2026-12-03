# Web Scraping: Additional Data Sources

This document records every external data source the project collects, how it is collected, and how it is used.

## Requirement (from the project brief)

Each group must collect additional data via web scraping or APIs. This is a separate required task and does not count toward the Data Engineering component. One of the following:

- **Simple web scraping / APIs:** at least **3** additional data sources, or
- **Interactive websites** (Playwright, Selenium, Crawlee): at least **1** additional source.

## Status

| # | Source | Type | Status | Used for |
|---|---|---|---|---|
| 1 | Bangkok district boundaries (OpenStreetMap, Overpass API) | API | **Done** | `district_en` / `district_th` per camera |
| 2 | Hourly historical weather (Open-Meteo Archive API) | API | **Done** | Rain, temperature etc. per camera slot (step 7) |
| 3 | Transit stations and points of interest (OpenStreetMap, Overpass API) | API | **Done** | Nearest rail station and nearby schools, malls etc. per camera |
| 4 | Thai public holidays and observances (Google public calendar, iCalendar file) | File download + parsing | **Done** | Confirms the study week has no holidays (tested automatically on every pipeline run) |
| 5 | Citizen reports (Traffy Fondue public API) | API | **Done** | Flooding and traffic-jam reports by time and location |
| 6 | Main road network (OpenStreetMap, Overpass API) | API | **Done** | Road graph between cameras: which cameras are neighbours by road (analysis I) |

Count toward the requirement: **6 datasets from 4 different providers** (OpenStreetMap, Open-Meteo, Google Calendar, Traffy Fondue). The requirement is 3. Sources 1, 3 and 6 all come from OpenStreetMap; even counting them as one, there are 4 sources.

---

## Source 1: Bangkok District Boundaries (OpenStreetMap)

### What and why
The camera metadata (`cctv_info.csv`) gives coordinates but no administrative area. District boundaries let us:
- label each camera with its **district (khet)**,
- group, filter and map results by district on the dashboard,
- join any other district-level data later.

### Source
| | |
|---|---|
| Provider | OpenStreetMap, via the public **Overpass API** |
| Endpoint | `https://overpass-api.de/api/interpreter` (mirror: `https://overpass.private.coffee/api/interpreter`) |
| Method | HTTP POST with an Overpass QL query, JSON response |
| License | ODbL 1.0, © OpenStreetMap contributors (attribution required on the dashboard) |
| Retrieved | 2026-10-22 (timestamp stored in the output file's `metadata.retrieved_utc`) |

### Query
```
[out:json][timeout:180];
area["ISO3166-2"="TH-10"][admin_level=4]->.bkk;
rel(area.bkk)["boundary"="administrative"]["admin_level"="6"];
out geom;
```
- `ISO3166-2 = TH-10` is Bangkok. Its districts are tagged `admin_level=6` in OSM.
- `out geom` returns each boundary relation with the coordinates of its member ways.

### Collection details
- **User-Agent** identifies the request as a course project, as the Overpass usage policy asks.
- **Retries and fallback:** the public server often returns `502 Bad Gateway` or `504` when busy. The script retries each server 3 times with increasing waits (10 s, 20 s, 30 s), then switches to the mirror. On the first real run, the main server failed twice and succeeded on the third try.
- One request returns all 50 districts (~645 KB), so there is no paging or rate-limit concern.

### Processing
1. Save the raw response unchanged, for reproducibility.
2. For each district relation, join its `outer` ways into closed polygons with `shapely.ops.polygonize` and subtract any `inner` ways (holes). Store each as a MultiPolygon.
3. Keep `osm_id`, `district_th` (OSM `name`) and `district_en` (OSM `name:en`, minus the " District" suffix), and compute `area_km2`.

### Validation
| Check | Result |
|---|---|
| Number of districts | **50**, matching Bangkok's official count (the script fails if not 50) |
| Total area | **1,577 km²** vs. official ~1,569 km² (0.5% difference, from the approximate degree-to-km conversion) |
| Every camera in exactly one district | **Yes, 100 of 100** (step 5 fails if a camera falls in 0 or 2 or more districts) |
| Spot checks | Bank of Thailand camera → Phra Nakhon; Chatuchak Park camera → Chatuchak; On Nut Road → Suan Luang |

The boundaries also independently confirmed several manual name corrections from cleaning step 5. Camera 572 is in **Taling Chan** (its Thai name says "Taling Chan on-ramp"; the original English said Jor Por Ror, which is in the old city). Cameras 529 and 1188 are in **Thawi Watthana** (Thai: Phutthamonthon Sai 2 Road; the original English named central-Bangkok intersections).

### Result
- Cameras cover **20 of the 50 districts**. The most covered are Chatuchak (16), Dusit (13), Phra Nakhon (10), Thon Buri (7) and Din Daeng (7).

### Files
| File | Content |
|---|---|
| `src/scrape/scrape_districts.py` | Scraper |
| `data/external/raw/osm_bangkok_districts.json` | Raw Overpass response |
| `data/external/bangkok_districts.geojson` | 50 district polygons with Thai/English names and area |
| `data/processed/cameras_clean.{parquet,csv}` | Columns `district_en`, `district_th` (added in cleaning step 5) |

### How to rerun
```bash
myenv-macos/bin/python dsde_project/src/scrape/scrape_districts.py
myenv-macos/bin/python dsde_project/src/step5_clean_cameras.py   # re-assign districts
```
Requires `requests` and `shapely` (`shapely` was added to `myenv-macos` for this).

---

## Source 2: Hourly Historical Weather (Open-Meteo)

### What and why
The week of the dataset was in the rainy season, and rain is the most likely outside factor affecting traffic. The camera data has no weather information, so we fetch hourly weather for every camera location to:
- compare traffic in rain vs. no rain, and around storms,
- give context to the image features (dark, low-contrast and wet-road frames),
- later, check an image-based wet-road detector against it.

### Source
| | |
|---|---|
| Provider | **Open-Meteo Historical Weather API** (free, no API key) |
| Endpoint | `https://archive-api.open-meteo.com/v1/archive` |
| Method | HTTP GET, JSON response; all 100 camera coordinates in **one request** (comma-separated `latitude`/`longitude` lists) |
| Period | 2026-08-25 to 2026-08-31, hourly, `timezone=Asia/Bangkok` |
| Variables | `temperature_2m`, `relative_humidity_2m`, `precipitation`, `rain`, `cloud_cover`, `weather_code`, `wind_speed_10m` |
| Data type | Weather-model / reanalysis data (Open-Meteo's best-match model), **not** rain-gauge measurements |
| License | CC BY 4.0, "Weather data by Open-Meteo.com" (attribution required on the dashboard) |
| Retrieved | 2026-10-22 |

### Collection details
- Retries 3 times (waits of 10 s, 20 s, 30 s) on network or server errors.
- **Checks:** 100 locations returned; 100 × 168 hours = 16,800 rows; no missing values. The script stops otherwise.
- The API snaps each coordinate to its model grid cell. The 100 cameras fall into **9 grid cells** (~8 km apart). The cell centre is stored as `grid_lat` / `grid_lon`.
- **Time convention:** values are labelled by the **end** of the hour. `precipitation` at 14:00 is the total for 13:00–14:00. Instantaneous variables (temperature etc.) are the value at 14:00.

### Result: what the week looked like
| date | mean precipitation (mm/day, across cells) |
|---|---|
| Tue 25 Aug | 3.5 |
| Wed 26 Aug | 2.6 |
| Thu 27 Aug | 10.2 |
| Fri 28 Aug | 12.2 |
| Sat 29 Aug | **20.8** (wettest) |
| Sun 30 Aug | 6.3 |
| Mon 31 Aug | 14.8 |

- Weekly totals by cell range from **64 to 80 mm**: the east of the city is wetter than the west.
- Heaviest rain falls mostly in the **afternoons** (12:00–17:00). Temperature 25.5–33.5 °C.

### Validation against the camera images
We compared images from hours the model marks as rainy (≥ 3 mm/h, daytime) with images from dry hours (0 mm):
- **Most rainy-hour frames show wet roads, rain haze or grey skies** (e.g. cameras 225, 150, 256, 26, 1070), and most dry-hour frames look dry. **The data agrees with the images at city level.**
- **But not at every single camera.** Some "rainy" frames look dry (cameras 277, 556, 915) and some "dry" frames look wet (camera 119). Bangkok's afternoon storms are very local, and an 8 km grid cannot resolve them.

**Limitations, and how we use the data:**
- Use it for **city- or area-level** patterns ("traffic on rainy afternoons"), not as proof that it rained at one specific camera at one specific time.
- The model reports small amounts (0.1–0.5 mm) in many hours. At the 0.1 mm/h threshold, 61% of slots count as "light" rain. The **moderate/heavy** classes (≥ 2.5 mm/h, ~5% of slots) mark the real rain events.
- This is the motivation for a later **image-based wet-road detector**, which would give rain information per camera every 10 minutes.

### How it is joined (cleaning step 7, `step7_join_weather.py`)
- Each slot is matched to the hour it falls in: `hour_end = ceil(time_slot, 1 h)`, so slot 13:10 → 14:00 (rain of 13:00–14:00).
- Added columns: `precip_mm`, `precip_3h_mm` (this hour plus the two before, since roads stay wet after rain), `rain_level` (none < 0.1 / light < 2.5 / moderate < 7.6 / heavy ≥ 7.6 mm/h, the standard hourly rain-rate classes), `temperature_c`, `humidity_pct`, `cloud_cover_pct`, `wind_kmh`, `weather_code`, `weather_grid`.
- Share of slots: none 33.9%, light 61.3%, moderate 4.6%, heavy 0.2%.

### Files
| File | Content |
|---|---|
| `src/scrape/scrape_weather.py` | Scraper |
| `data/external/raw/open_meteo_archive.json` | Raw API response |
| `data/external/weather_hourly.{parquet,csv}` | One row per camera per hour (16,800 rows) |
| `src/step7_join_weather.py` | Join onto slots |
| `data/processed/slot_features_weather.{parquet,csv}` | Slot table plus weather columns (63,000 rows) |

### How to rerun
```bash
myenv-macos/bin/python dsde_project/src/scrape/scrape_weather.py    # needs cameras_clean from step 5
myenv-macos/bin/python dsde_project/src/step7_join_weather.py
```

---

## Source 3: Transit Stations and Points of Interest (OpenStreetMap)

### What and why
Traffic at a camera depends on what is around it: rail stations, schools, malls, markets and hospitals attract people and vehicles at specific times. This source describes each camera's surroundings, so the analysis can ask questions like "do cameras near schools peak at school run times?"

### Source
| | |
|---|---|
| Provider | OpenStreetMap, via the **Overpass API** (same servers and retry/fallback logic as source 1) |
| Area | Bounding box `13.66,100.36,13.86,100.67`: all cameras plus ~3 km margin |
| Query | every `railway=station/halt`, `public_transport=station`, `amenity=school/college/university/hospital/marketplace/ferry_terminal/bus_station`, and `shop=mall`; `out center tags` (one point per place) |
| License | ODbL 1.0, © OpenStreetMap contributors |
| Retrieved | 2026-10-23 |

### Processing
**Classification.** OSM tagging of stations in Bangkok is inconsistent (71 stations had no type), so each place is classified by rules:

| category | rule | count |
|---|---|---|
| `rail_transit` | station/halt that is BTS, MRT, Airport Rail Link, Red Line or monorail (`station=subway/light_rail/monorail`, or network/operator/name matches) | 147 |
| `srt_rail` | other train stations (State Railway of Thailand) | 33 |
| `ferry_pier` | `amenity=ferry_terminal` or `ferry=yes` | 147 |
| `bus_terminal` | `amenity=bus_station` | 64 |
| `school` | `amenity=school` | 611 |
| `university` | `amenity=university/college` | 139 |
| `hospital` | `amenity=hospital` | 158 |
| `market` | `amenity=marketplace` | 275 |
| `mall` | `shop=mall` | 225 |

**De-duplication.** Many stations are mapped twice (a `railway=station` point and a `public_transport=station` area). Places in the same category with the same name within 400 m are merged: 1,835 → **1,799**.

**Known noise:** a few entries are not real stations (e.g. one named "MRTA", the transit authority's office) or remain duplicates under different spellings (Thai-only "ราชเทวี" next to "Ratchathewi"). This hardly affects nearest-station distances or counts.

### Per-camera features (added in cleaning step 5, `cameras_clean`)
| column | meaning |
|---|---|
| `nearest_rail_m`, `nearest_rail_name` | distance to and name of the nearest BTS/MRT/ARL/Red Line station |
| `n_rail_500m`, `n_school_500m`, `n_university_500m`, `n_hospital_500m`, `n_mall_500m`, `n_market_500m`, `n_ferry_pier_500m` | number of each kind of place within 500 m |

Result: the median distance to the nearest rail station is **499 m**, and **50 of 100 cameras** are within 500 m of one. The farthest are on the western edge (camera 529, Phutthamonthon Sai 2: 4.9 km).

**Validation:** camera 432 is **138 m from Sam Yan MRT station**, independently confirming the step-5 correction of its English name from "Pathum Wan" to "Sam Yan". Camera 177 (Chatuchak Park) is 138 m from Mo Chit BTS.

### Files
| File | Content |
|---|---|
| `src/scrape/scrape_poi.py` | Scraper |
| `data/external/raw/osm_poi.json` | Raw Overpass response |
| `data/external/osm_poi.{parquet,csv}` | 1,799 places: category, Thai/English name, coordinates, OSM id |

---

## Source 4: Thai Public Holidays (Google Public Calendar)

### What and why
Holidays and long weekends change traffic a lot. Before comparing weekdays with the weekend, we need to know whether the study week was a normal week.

### Source
| | |
|---|---|
| Provider | Google Calendar's public **"Holidays in Thailand"** calendar |
| URL | `https://calendar.google.com/calendar/ical/en.th%23holiday%40group.v.calendar.google.com/public/basic.ics` |
| Format | iCalendar (`.ics`, RFC 5545) text file, parsed with our own code |
| Retrieved | 2026-10-23 |

We first tried the Nager.Date holiday API. It does not cover Thailand (it returns `204 No Content`), so we switched to the Google calendar.

### Processing
- Unfold continued lines, split into events, and read each event's date (`DTSTART`/`DTEND`), name (`SUMMARY`) and type (`DESCRIPTION`: "Public holiday" or "Observance").
- Keep 2026: **28 events, 22 public holidays**.

### Result
- **No holiday or observance falls in 25–31 Aug 2026.** The nearest are the Queen Mother's Birthday (12 Aug, 13 days before) and the anniversary of King Bhumibol's death (13 Oct).
- So the study week was an **ordinary working week** (Tue–Fri and Mon working days, Sat–Sun weekend). Weekday vs. weekend comparisons are not distorted by a holiday.
- **How the data is used:** no analysis needs a holiday column, because the week has none. Instead, the calendar is a precondition that is tested.
  - The data quality checks (`src/check_data_quality.py`, the last pipeline stage) read `thai_holidays_2026.parquet` on every run.
  - The run fails if any holiday or observance falls in 25–31 Aug.
  - So the claim "an ordinary week" is re-verified from the scraped data, not just stated once.

### Files
| File | Content |
|---|---|
| `src/scrape/scrape_holidays.py` | Downloader and parser |
| `data/external/raw/thai_holidays.ics` | Raw calendar file |
| `data/external/thai_holidays_2026.{parquet,csv}` | `date`, `end_date`, `name`, `kind` |

---

## Source 5: Citizen Reports (Traffy Fondue)

### What and why
**Traffy Fondue** is Bangkok's official public platform where residents report city problems (flooding, traffic, broken roads, rubbish etc.) with a time, location and description. It gives a **ground-level, human view** of what happened during the study week, especially **flooding** and **traffic jams**, to set beside the camera images and the weather model.

### Source
| | |
|---|---|
| Provider | Traffy Fondue (NECTEC / Bangkok Metropolitan Administration) |
| Endpoint | `https://publicapi.traffy.in.th/share/teamchadchart/search` |
| Method | HTTP GET, JSON; paged with `limit` (1,000) and `offset`; filtered by `start`/`end` date |
| Retrieved | 2026-10-23 |

### Collection details
- **Time zone:** the API's date filter works on **UTC dates**, but Bangkok is UTC+7. We request from 24 Aug (UTC), convert every timestamp to Bangkok time, and keep reports filed **25–31 Aug, Bangkok time**: 8,506 downloaded → **7,243 kept**.
- 9 pages, with a 1-second pause between requests and up to 3 retries per page.
- **Privacy:** addresses and photo links are not stored. We keep only ticket id, time, coordinates, description, status and our category.

### Categories (keyword rules)
The API's own category field (`problem_type_abdul`) is **empty** for every report, so we classify the Thai description with keyword rules. The first matching category wins:

| category | example keywords | reports |
|---|---|---|
| `flooding` | น้ำท่วม, ท่วมขัง, น้ำขัง, น้ำรอการระบาย | 198 |
| `traffic_jam` | รถติด, จราจรติด, ติดขัด | 370 |
| `traffic_signal` | ไฟจราจร, ไฟแดง | 140 |
| `illegal_parking` | จอดรถ, จอดขวาง | 503 |
| `road_damage` | ถนนชำรุด, หลุม, ผิวจราจร, ฝาท่อ | 573 |
| `sidewalk`, `street_light`, `waste`, `noise_pollution` | ทางเท้า; ไฟส่องสว่าง; ขยะ; เสียงดัง/ฝุ่น | 766 / 467 / 528 / 627 |
| `other` | none of the above | 3,071 |

**Rules were refined after checking samples:**
- The word จราจร ("traffic") alone also matched ผิวจราจร (road surface) and กฎจราจร (traffic law), so the traffic category requires jam words (รถติด, ติดขัด).
- An `accident` category was dropped. In a sample of 15 matches, only about 3 described an accident that had happened; most were "this could cause an accident" complaints.

**Precision check** (15 random reports per category, read by us): `flooding` about **13/15** correct (the rest were potholes that collect water), `traffic_jam` about **12/15** correct. Keyword categories are approximate. They are good for trends and counts, not for judging single reports.

### Result
- 1,000–1,300 reports per weekday and 670–770 per weekend day. **1,127 reports** are within 500 m of a camera.
- **Flooding reports follow the rain:**

| date | rain (mm, Open-Meteo) | flooding reports | share of all reports |
|---|---|---|---|
| Tue 25 Aug | 3.5 | 33 | 2.5% |
| Wed 26 Aug | 2.6 | 15 | 1.2% |
| Thu 27 Aug | 10.2 | 22 | 2.1% |
| Fri 28 Aug | 12.2 | 28 | 2.4% |
| Sat 29 Aug | **20.8** | **42** | 4.0% |
| Sun 30 Aug | 6.3 | 24 | 3.6% |
| Mon 31 Aug | 14.8 | 34 | 4.4% |

Correlation between daily rain and flooding reports: **r = 0.73** (as computed on the dashboard). These are two completely independent sources (a weather model and citizens' reports), so this supports both datasets. With only 7 days it is indicative, not proof. Flooding reports peak in the afternoon (14:00–17:00), matching the afternoon rain.

One report lies outside Bangkok (Pathum Thani, 14.06 N 100.14 E). It is far from every camera, so no analysis uses it; the pipeline's quality checks confirm this on every run.

### Files
| File | Content |
|---|---|
| `src/scrape/scrape_traffy.py` | Scraper and keyword classifier |
| `data/external/raw/traffy_2026-08-24_31.json` | Raw API responses |
| `data/external/traffy_reports.{parquet,csv}` | 7,243 reports: time (Bangkok), coordinates, description, status, `category`, `nearest_camera_id`, `nearest_camera_m`, `near_camera` (≤ 500 m) |

---

## Source 6: Main Road Network (OpenStreetMap)

### What and why
The roads between the cameras, so that "nearby" can mean **near by road** rather than in a straight line (two cameras 300 m apart may be on different roads). Used by analysis I (`ANALYSIS.md`) to test whether unusual congestion spreads to neighbouring cameras.

### Source
Same provider and endpoints as source 1 (Overpass API, ODbL 1.0). Query: every way with `highway` = motorway, trunk, primary, secondary, tertiary or their `_link` ramps inside the cameras' bounding box plus 2 km (13.68-13.84 N, 100.37-100.65 E); `out body; >; out skel qt;` returns the ways and their nodes.

### Processing
Each way is split into node-to-node edges with their length (haversine). `oneway`, `bridge`, `layer`, names (Thai and English) and `ref` are kept; ways tagged `oneway=-1` are reversed. Analysis I leaves motorways out (BMA cameras film the street below) and keeps the largest connected part.

### Validation
| Check | Result |
|---|---|
| Size | 10,956 roads, 66,630 edges, 2,358 km (surface roads used by analysis I: 2,006 km) |
| Cameras on a road | every camera within 46 m of a road node (median 6 m) |
| Road names | the snapped road matches the road in the camera's location for all 57 cameras that name one (after spelling aliases such as Rajavithi = Ratchawithi) |
| Every run | quality check: nodes inside Bangkok, every edge has both ends and a positive length |

### Files
| File | Content |
|---|---|
| `src/scrape/scrape_roads.py` | Scraper |
| `data/external/raw/osm_roads.json` | Raw Overpass response (9 MB) |
| `data/external/osm_road_nodes.parquet` | node_id, latitude, longitude |
| `data/external/osm_road_edges.parquet` | u, v, length_m, way_id, highway, name, name_en, ref, oneway, bridge, layer |

---

## Rerunning all scrapers
From the `ai-project` folder, in this order (sources 2, 5 and 6 need `cameras_clean` from step 5; step 5 needs sources 1 and 3):
```bash
P=myenv-macos/bin/python
$P dsde_project/src/scrape/scrape_districts.py
$P dsde_project/src/scrape/scrape_poi.py
$P dsde_project/src/scrape/scrape_holidays.py
$P dsde_project/src/step5_clean_cameras.py
$P dsde_project/src/scrape/scrape_weather.py
$P dsde_project/src/scrape/scrape_traffy.py
$P dsde_project/src/scrape/scrape_roads.py
```
