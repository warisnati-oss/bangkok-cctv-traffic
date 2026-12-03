# Dashboard: Bangkok Traffic from 100 CCTV Cameras

**Live:** https://bkk-cctv-traffic.streamlit.app · **Code:** `dashboard/app.py` · **Data:** `dashboard/data/` (73 MB)

A Streamlit app in Thai (default) and English (sidebar toggle). It is written for people who are not data scientists:
every page answers one question in plain words, numbers are vehicles or traffic levels rather than ratios, and the
statistics behind them sit in small print or on the method page.

## How it is built

- `src/dashboard/build_dashboard_data.py` (the last stage of `run_pipeline.py`) packs everything the app needs into
  `dashboard/data/`. The app never opens the 1.6 GB image set or runs a model, so it deploys on Streamlit Community
  Cloud's free tier.

| File | Content |
|---|---|
| `slots.parquet` | 63,000 camera × 10-minute slots: status, counts per class, weather, smoothed count, occupancy (smoothed and vs the camera's mean), traffic level |
| `cameras.parquet` | 100 cameras: location, full Thai name, district, road, daily-pattern cluster, level thresholds, vehicle mix, unusual-congestion episodes |
| `districts.geojson` | Bangkok district outlines (OpenStreetMap) |
| `traffy.parquet` | Traffy Fondue traffic-jam and flooding reports |
| `tables/` | results of analyses A-F and H-K (including the share of road covered per camera, the road segmentation check, the neighbour status of every busy episode and the complaint density per camera site), the student-model comparison, the count checks (vc_e07), the sizes of the scraped data and the latest quality-check results (`quality_checks.csv`, written by `check_data_quality.py`) |
| `method/` | images for the method page: one white, one test-pattern and one broken frame, and a night frame from the visual count check |
| `frames/` | 2,701 sample frames with the model's boxes: every camera, every day, at 08:00, 12:00, 17:20 and 20:00 (nearest usable frame within 30 minutes) |
| `anomalies/` | the 12 strongest unusual-congestion episodes: frame at the peak and the same time on a usual day |

- The app caches the data keyed on the files' modification time, so a rebuild shows up without restarting.
- Before the app sees new data, the pipeline's last stage (`src/check_data_quality.py`) checks the dashboard files
  (same rows and vehicle total as the analysis table, valid traffic levels, every sample frame present).
- Deployment: GitHub repository → Streamlit Community Cloud, main file `dashboard/app.py`, Python 3.12, pinned
  versions in `dashboard/requirements.txt`, theme in `.streamlit/config.toml` (SEATS design system: Midnight/Brass colours, Plus Jakarta Sans + IBM Plex Sans Thai body, Fraunces + Noto Serif Thai headings; fonts self-hosted in `dashboard/static/fonts/`, served with `enableStaticServing`). Keep a single config at the repo root: a second one next to `app.py` overrides it.

## The traffic level

The map and the overview use four levels instead of raw counts, because every camera sees a different stretch of
road (a count of 20 is a jam on one camera and a quiet moment on another). For each camera:

1. **occupancy** = share of the camera's road area covered by vehicle footprints (road area from vc_e12, the same for
   day and night; the cameras do not move), smoothed over 30 minutes (3 frames, centred, at least 2 usable);
2. it is compared with **that camera's own week** of smoothed values (thresholds from usable frames only; a missing or
   white frame between two usable ones keeps a level from their mean, so short white-image bursts such as 08:00 on
   28-29 Aug do not grey out the map):

| Level | Thai | Rule |
|---|---|---|
| light | โล่ง | below the camera's 33rd percentile |
| normal | ปกติ | 33rd-80th percentile |
| busy | หนาแน่น | 80th-95th percentile |
| very busy | หนาแน่นมาก | the camera's busiest 5% ("the busiest times of this place in the week") |

Occupancy measures road covered, not speed, so "very busy" usually means queues but is not proof of a standstill.
The % is not shown to readers. Until 2 Dec 2026 the levels used the vehicle count the same way; occupancy gives
almost the same levels (within one level 98% of the time) but reads as "how full the road is". One city-wide set of
cuts (vc_e13) was tried and not used: it changes what "busy" means.

## Which measure where

| Question | Measure | Where |
|---|---|---|
| How busy is this place now / at what time? | occupancy vs the place's own week (the four levels above) | map, overview, camera page, district/road tables |
| Which roads are really full? | occupancy compared across roads (analysis K) | unusual congestion page: "really full" line, roads full every evening; map page: "how full the road is on weekday evenings" |
| Is something unusual happening? | vehicle count vs the same time on other days (analysis H, robust z >= 3 for >= 20 min) | unusual congestion page |
| How many vehicles? | vehicle count | camera page charts, frames, vehicle mix |

## Pages

**🚦 Overview: when to travel, where to avoid**
- A row of four fact tiles: period, frame interval, vehicles counted, counting model.
- Four advice cards computed from the data on load, as plain advice without percentages: a big headline (when to
  leave), a half-hour timeline coloured from the city curve (green / yellow / red = below two thirds / two thirds or
  more / at least 90% of the fullest time in the strip, 80% at weekends), red "avoid" and green "fine" time chips and a
  one-line note. Weekday evening, weekday morning, weekends (storm note), and the 3 places that fill up most on weekday
  evenings. A "basis" box under the cards gives the cut-offs.
- Every chart and map has a "basis" box (เกณฑ์ที่ใช้) under it, collapsed by default (click to open): the principle and cut-offs behind its colours or numbers.
- A day × hour grid (styled HTML: rounded cells, full day names, weekend days in brass, hatched gaps, hover shows day, hour and level) of the whole week in the four traffic levels (city average of occupancy vs each camera's average, levels from the week's
  percentiles; hours with fewer than 50 cameras imaged are left blank, e.g. the 27 Aug morning outage).
- How full the roads are by hour: % of the road covered by vehicles (city mean, about 12-21%), weekday and weekend side by side on the same scale, values on the bars, coloured by level (each place against its own average). An expander "Why the numbers look low" explains the measure and shows one camera (1132) at about 10 / 20 / 40% with the road area in blue and covered road in orange (method/occ_*.jpg, made by build_dashboard_data.py).

**🗺️ Traffic map**
- Every camera coloured by its level at a chosen time: an actual day and time, a typical weekday or a typical weekend,
  plus an animation through the day. A row of pills (level colour, name, number of places) replaces the map legend;
  hover shows the % of road covered now next to the place's usual (weekly mean) value.
- "What each location is like": colour by daily pattern (cluster; the basis box says what each group's day looks
  like), motorcycle share, unusual-congestion episodes or how full the road is on weekday evenings (analysis K, %
  of road covered, comparable across roads; replaced vehicles per frame, which is not).
- Roads full every evening, weekdays 16:30-18:30 (analysis K, moved here from the unusual congestion page): (no summary box) the roads in the fullest quarter whose evening is no busier than their own
  normal, so unusual congestion never flags them, and a bar chart of the 15 fullest roads in the evening (% of the road
  covered by vehicles).
- "Which districts / roads are busy when" tables (≥ 3 cameras, styled HTML, road names in Thai) with the four weekday windows: morning 07-09,
  midday 11-14, evening 16:30-18:30, night 19-21. Each cell is a level, no numbers: road fullness vs each camera's own
  average, averaged over the cameras, cut with the overview week grid's cut-offs (so the two read the same); sorted by
  the evening. Per-camera levels averaged and rounded were tried first and came out almost all "normal".

**📷 Camera explorer**
- One camera (full Thai names from `data/manual/camera_names_th.csv`; district, nearest rail station and usable frames
  under the picker): five fact tiles (average vehicles, daily pattern, busiest weekday hour, motorcycle share,
  unusual-congestion episodes), then four cards for the weekday windows: the window's level (same cut-offs as the map
  page's district table) and a half-hour strip inside it.
- Average day: % of road covered (30-minute average), weekday vs weekend, over background bands of this camera's own
  level cut-offs (p33/p80/p95, as on the map); vehicle mix.
- This place's whole week as the overview's day x hour grid (hourly mean occupancy in the camera's own levels), with
  ▲ / ▼ in hours of unusually busy / empty episodes, then one card per episode: date and time, vehicles vs usual
  (median of the other days of the same type, leave-one-day-out, as in analysis H), duration, Traffy report nearby.
  Replaced a line chart of the week's counts with shaded episodes, which was hard to read.
- Sample frames with boxes for any day at 08:00, 12:00, 17:20 and 20:00; box colours shown as small swatches.

**🌧️ Weather and rain**
- Rain per day next to citizen flooding reports per day, with a callout line (r computed on load, 0.73).
- Where flooding was reported: a heatmap of the 198 Traffy flooding reports (darker = more), cameras as dark dots on
  top, scroll zoom off. Only 41 are within 1 km of a camera, so a per-camera count (tried first) left most out; numbered
  clusters were also tried. The traffic-jam report map lives on the unusual congestion page (analysis J), not here.
- "Does rain make traffic denser?": % of the road in frame covered by vehicles with no rain, light, moderate and heavy
  rain at the same camera, hour and day type (analysis D on occupancy, `rain_effect_occupancy.csv`, shown on the dry mean
  of 15.2%, values inside the bars). The basis box notes that counts give the same answer. Below it a dark "Answer:
  barely" card (heavy rain 16.4%, uncertain) and four finding cards: the images show crowding not trips, slightly fewer
  motorcycles (counts), limits (8 km rain grid; most heavy-rain frames are one midday, computed on load), and the
  wet-road attempt (vc_e11) not used. No % ratios on the page. Switched from counts to occupancy on 3 Dec 2026.

**⚠️ Unusual congestion**
- Definition in one line: clearly more vehicles than at the same time on other days, for at least 20 minutes.
- Four fact tiles in counts, not ratios: vehicles in frame at the same time on other days → during (about 9 → 21; the episode tab's 14 → 22 is the same day just before → peak), how long (about 30 minutes),
  how severe (78 of 103 reach "very busy"), when (mostly 17:00; 52 of 103 in rush hours).
- The rest sits in four tabs, so the page is no longer a long scroll:
  - What happens: a one-line summary and three tiles measured against the hour before the episode, not the usual
    line (episode days are busier than usual all along): before about 14, peak about 22 at minute 10, back to the
    earlier level in about 50 minutes. Then the before / during / after chart of all 103 episodes (observed vs usual,
    no labels inside the chart), when episodes start, and a Thai table of all episodes (place, kind, time, minutes,
    vehicles usual → during, reported nearby) in an expander. The "are these real events?" cards were removed here;
    that evidence (Traffy reports nearby, road really full) stays on the method page under analyses H and K.
  - Real examples: the 4 strongest usual-day vs episode-day pairs with the camera name above each pair, 8 more in an
    expander.
  - Does it spread, Complaints: the sections below. (Roads full every evening moved to the map page.)
- Does it spread (analysis I), cut down on 3 Dec 2026 because the spreading evidence rests on a handful of cameras:
  the answer "almost always local", two tiles (77 of 90 stay at one camera; 17 of 411 nearby cameras also busy, in 13
  episodes, too few to call it spreading) and one network map: every camera pair within 1.5 km by road or on the same intersection drawn as a blue link (206 links, `camera_pairs.csv` from analysis I), episode cameras as circles, red links where a neighbour was also busy. The basis
  box says why this is not spreading (other views of the same intersection, shared causes such as storms). The
  distance chart, the random-times test and the one-episode map were removed here; the test stays on the method page.
- Spread tab also opens with three "how to read this map" cards (blue links, circles, red links) with the strongest
  real case as the example, picked from the data.
- Complaints tab: a one-line answer ("they do not match") and three tiles (370 jam reports, 34 in 100 within 1 km of a
  camera, 12 places often unusual but rarely reported), then the map full width with the top-5 list below it.
- Complaints vs cameras (analysis J): density map of Traffy traffic-jam reports (red, the same style as the flooding map)
  with camera sites sized by their number of episodes, and the top 5 sites that are often unusually busy but rarely
  reported (and how many more). "What do jam reports say?": a bar of
  keyword topics of the 370 jam reports (analysis J, `jam_topics.csv`): almost half only say it is jammed; parked
  vehicles blocking the road lead the named causes. An expander "Why don't
  they match?" gives four likely reasons (reason 1 from analysis K: reports follow roads with many vehicles, not full roads) and how to use both sources together.

**🛠️ How it was built**
- Pipeline as six stage columns left to right (raw data, prepare, count vehicles, combine, analyse, result; styled HTML cards, our own teacher-student model in dark boxes; stacks vertically on narrow screens), then one tab per step across the full width (tab names in English in both languages). Analysis D shows the occupancy result with the count result as a check column; analysis I states that spreading is not shown. Each tab opens with why the
  step exists, what was done and the result; the detail sits in expanders so the tab stays short. Numbers are read
  from the data files except a few fixed facts from DATA_CLEANING.md (61,319 images, 458 duplicates, 51 fixes).
  1. Data cleaning: the seven steps and the usable share; expanders: one example each of a white, test-pattern and
     broken frame with the rule that caught it, the causes of missing slots, four camera-name fixes, the day / dusk /
     night split.
  2. Web scraping: the six datasets, what each gave and where it is used; expanders: how each was collected and
     checked, daily rain vs citizen flooding reports (bar + line, r computed on load), the Traffy keyword rules.
  3. Counting model: the teacher-student method; expanders: the teacher's box rule, the camera split; the student
     comparison table, with AP50 per vehicle type in an expander.
  4. Count accuracy: the three vc_e07 checks with full tables (independent detector, visual check by condition with a
     night example, threshold sensitivity including the 19:00 drop) and why the overview card says "at least a third".
  5. Analysis table: one row per camera and slot, empty instead of 0, each camera relative to its own average;
     expanders: the column groups and a worked "times normal" example (the camera with the strongest evening rush).
  6. Analyses (D also describes the wet-road attempt and why it is not used; the pipeline chart has the road area step): one expander per analysis A-F and H-K with the method in plain words, the main result and the page that
     shows it.
  7. Data quality: the automatic checks summarised by area, all rules in an expander, slot status and usable-frame
     coverage.
- Sources and licences below the tabs.

## Design decisions

- **Plain language over statistics.** Early versions used "traffic relative to normal (1.0 = normal)", ratios and
  confidence intervals on the main pages; readers found them hard to interpret. They were replaced by traffic levels,
  vehicles per frame and direct answers.
- **All four time windows, not just two peaks**, wherever the app summarises a day.
- **Sample-frame day picker shows the date and "weekend" only.** Daily rain amounts were tried there and removed: they
  distracted from choosing a day, and rain is covered on the weather page.

## Run locally

```bash
.venv/bin/python src/dashboard/build_dashboard_data.py     # or: python run_pipeline.py --only dashboard
.venv-dashboard/bin/streamlit run dashboard/app.py
```
