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
| `slots.parquet` | 63,000 camera × 10-minute slots: status, counts per class, weather, smoothed count, traffic level |
| `cameras.parquet` | 100 cameras: location, full Thai name, district, road, daily-pattern cluster, level thresholds, vehicle mix, unusual-congestion episodes |
| `districts.geojson` | Bangkok district outlines (OpenStreetMap) |
| `traffy.parquet` | Traffy Fondue traffic-jam and flooding reports |
| `tables/` | results of analyses A-F and H, the student-model comparison, the count checks (vc_e07), the sizes of the scraped data and the latest quality-check results (`quality_checks.csv`, written by `check_data_quality.py`) |
| `method/` | images for the method page: one white, one test-pattern and one broken frame, and a night frame from the visual count check |
| `frames/` | 2,701 sample frames with the model's boxes: every camera, every day, at 08:00, 12:00, 17:20 and 20:00 (nearest usable frame within 30 minutes) |
| `anomalies/` | the 12 strongest unusual-congestion episodes: frame at the peak and the same time on a usual day |

- The app caches the data keyed on the files' modification time, so a rebuild shows up without restarting.
- Before the app sees new data, the pipeline's last stage (`src/check_data_quality.py`) checks the dashboard files
  (same rows and vehicle total as the analysis table, valid traffic levels, every sample frame present).
- Deployment: GitHub repository → Streamlit Community Cloud, main file `dashboard/app.py`, Python 3.12, pinned
  versions in `dashboard/requirements.txt`, theme in `.streamlit/config.toml`.

## The traffic level

The map and the overview use four levels instead of raw counts, because every camera sees a different stretch of
road (a count of 20 is a jam on one camera and a quiet moment on another). For each camera:

1. the count is smoothed over 30 minutes (3 frames, centred, at least 2 usable);
2. it is compared with **that camera's own week** of smoothed values:

| Level | Thai | Rule |
|---|---|---|
| light | โล่ง | below the camera's 33rd percentile |
| normal | ปกติ | 33rd-80th percentile |
| busy | หนาแน่น | 80th-95th percentile |
| very busy | หนาแน่นมาก | the camera's busiest 5% |

Counts measure how crowded the road looks, not speed, so "very busy" usually means queues but is not proof of a standstill.

## Pages

**🚦 Overview: when to travel, where to avoid**
- Four advice cards computed from the data on load (equal weight per camera, each camera relative to its own average):
  weekday evening (busiest 17:00-17:30; at 19:00 the count is 45% lower; the card
  headline says "at least a third", since the model misses more vehicles after dark, see VEHICLE_COUNTING.md vc_e07), weekday morning (leave before 07:00),
  weekends (busiest 11:00-14:30, not the evening), and the three locations with the strongest evening rush.
- A day × hour grid of the whole week in the four traffic levels (city average per hour, levels from the week's
  percentiles; hours with fewer than 50 cameras imaged are left blank, e.g. the 27 Aug morning outage).
- Vehicles in frame per camera by hour, weekday or weekend, coloured by level.

**🗺️ Traffic map**
- Every camera coloured by its level at a chosen time: an actual day and time, a typical weekday or a typical weekend,
  plus an animation through the day.
- "What each location is like": colour by daily pattern (cluster), motorcycle share, unusual-congestion episodes or
  vehicles per frame.
- District and road tables (≥ 3 cameras) with the four time windows: morning 07-09, midday 11-14, evening 16:30-18:30,
  night 19-21.

**📷 Camera explorer**
- One camera (full Thai names from `data/manual/camera_names_th.csv`): average vehicles, daily pattern, busiest
  weekday hour, motorcycle share, unusual-congestion episodes, the four time windows.
- Average day (weekday vs weekend), vehicle mix, the whole week with unusual episodes shaded.
- Sample frames with boxes for any day at 08:00, 12:00, 17:20 and 20:00.

**🌧️ Weather and rain**
- Rain per day next to citizen flooding reports per day (they move together, r = 0.74).
- "Does rain make traffic denser?": vehicles in frame with no rain, light, moderate and heavy rain at the same camera,
  hour and day type (from analysis D, shown as vehicles on the dry average). Answer: barely; heavy rain +5% (+0.6
  vehicles per frame), uncertain.

**⚠️ Unusual congestion**
- Definition in one line: clearly more vehicles than at the same time on other days, for at least 20 minutes.
- What an episode does: the count goes from about 9 to 21 vehicles (2.4×) for about 30 minutes; 84% of episodes reach
  "very busy"; half happen in rush hours, most often at 17:00.
- Before / during / after chart: all 103 episodes aligned at their start, observed count vs the usual count at that
  time (median of the other days of the same type, leave-one-day-out).
- Real examples (usual day vs episode day, same time), when episodes start, and whether they are real: Traffy reports
  nearby are 3× more likely during episodes, but 96 of 103 were never reported.

**🛠️ How it was built**
- Pipeline diagram, then one tab per step (tab names in English in both languages). Each tab opens with why the
  step exists, what was done and the result; the detail sits in expanders so the tab stays short. Numbers are read
  from the data files except a few fixed facts from DATA_CLEANING.md (61,319 images, 458 duplicates, 51 fixes).
  1. Data cleaning: the seven steps and the usable share; expanders: one example each of a white, test-pattern and
     broken frame with the rule that caught it, the causes of missing slots, four camera-name fixes, the day / dusk /
     night split.
  2. Web scraping: the five sources, what each gave and where it is used; expanders: how each was collected and
     checked, daily rain vs citizen flooding reports (bar + line, r computed on load), the Traffy keyword rules.
  3. Counting model: the teacher-student method; expanders: the teacher's box rule, the camera split; the student
     comparison table, with AP50 per vehicle type in an expander.
  4. Count accuracy: the three vc_e07 checks with full tables (independent detector, visual check by condition with a
     night example, threshold sensitivity including the 19:00 drop) and why the overview card says "at least a third".
  5. Analysis table: one row per camera and slot, empty instead of 0, each camera relative to its own average;
     expanders: the column groups and a worked "times normal" example (the camera with the strongest evening rush).
  6. Analyses: one expander per analysis A-F and H with the method in plain words, the main result and the page that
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
