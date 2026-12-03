# Data Cleaning and Preparation

This document records every cleaning step applied to the Bangkok CCTV dataset: what problem each step solves, how it was detected, what we decided and why, and the result.

## Overview

**Raw input:** 61,319 images from 100 BMA traffic cameras (25–31 Aug 2026, 06:00–21:00, one image every ~10 minutes), plus `cctv_info.csv` with camera metadata.

**Main output:** `slot_analysis.parquet`, one row per camera per 10-minute slot (63,000 rows), with an image status, basic features, weather, vehicle counts and camera attributes. `cameras_clean.parquet` holds the cleaned camera metadata (100 rows); join on `camera_id`.

```
cctv_images/ ──► step 1 index ──► step 2 flag invalid ──► step 3 time slot ──► step 4 full grid ──► step 6 features ──► step 7 + weather* ──► step 8 + counts**
                 image_index      image_index_flagged     image_index_slotted   slot_grid           slot_features       slot_features_weather   slot_analysis

cctv_info.csv ─┬─► step 5 clean cameras ──► cameras_clean
corrections ───┤
districts, POI* ┘   (* scraped: districts and places from OpenStreetMap, weather from Open-Meteo; see WEB_SCRAPING.md)
                    (** vehicle counts from the trained model; see VEHICLE_COUNTING.md)
```

All scripts are in `src/`. Every output is saved as both Parquet (for code and the dashboard) and CSV (UTF-8 with BOM, so Thai text displays in Excel) in `data/processed/`. Original images and CSV are never modified.

**Final data quality (63,000 camera-slots):**

| status | slots | share | meaning |
|---|---|---|---|
| `ok` | 60,467 | 96.0% | usable camera frame |
| `missing` | 1,961 | 3.1% | no image captured (80% of these are one outage on 27 Aug, 06:00–09:00) |
| `blank` | 504 | 0.8% | pure white placeholder image |
| `glitch` | 36 | 0.06% | corrupted frame, mostly flat gray |
| `test_pattern` | 32 | 0.05% | color-bar "no signal" screen |

After every run, `check_data_quality.py` re-tests 43 rules on all tables, from the image index to the dashboard data, and stops the pipeline if one fails (see [Automatic data quality checks](#automatic-data-quality-checks)).

---

## Step 1: Build the image index
**Script:** `step1_build_index.py` → `image_index`

**Problem:** the images are 61,319 files in 100 folders. Analysis needs a table.

**Method:** parse each filename, `{camera_id}_{location}_{detail}_{YYYYMMDD}_{HHMMSS}.jpg`, into `camera_id`, `timestamp` and `file_path`. The table stores the path to each image, not the image itself.

**Checks:**
- All 61,319 filenames parse. The folder name always matches the camera ID in the filename.
- Image count per camera matches `image_count` in `cctv_info.csv` for all 100 cameras. The script stops if any differ.

**Notes:** Thai text in filenames is truncated (~27 characters), so cameras are always identified by `camera_id`, never by name.

---

## Step 2: Flag images that are not real camera frames
**Script:** `step2_flag_invalid.py` → `image_index_flagged`

**Problem:** some files contain no traffic scene. Counting vehicles on them would record a false zero.

**Decision:** flag, don't delete. Each image gets a `status`, and the files stay untouched. This keeps gaps visible and lets us report camera reliability.

| status | count | how it was found | detection rule |
|---|---|---|---|
| `blank` | 504 | files under 5 KB; header shows they are **PNG files named `.jpg`** (400×266). Checked all 504: every pixel is 255 (pure white) | image is one solid color |
| `test_pattern` | 33 | 246×205 JPEGs; visually a color-bar screen from a `gst-launch` window (video software showing "no signal"). All 33 are pixel-identical and come only from cameras 432 (17) and 1804 (16) | size is 246×205 |
| `glitch` | 36 | found later, while checking low-contrast images in step 6: valid 352×288 JPEGs where most of the frame is **flat gray (RGB 130,130,130)** with only fragments of the scene, a video-decoding error. Only on cameras 169 (27) and 206 (9) | see below |
| `corrupt` | 0 | safety net | file cannot be opened |
| `ok` | 60,746 | | everything else |

**Glitch rule.** A single threshold failed. Cameras 256, 370 and 371 film smooth gray roads and score as "very gray" on every frame, and some glitches score lower than those real frames. The final rule requires both:
1. Among 8×8 pixel blocks that are perfectly uniform, the most common color is **pure mid-gray** (R=G=B, 127–132) covering more than 0.3% of the frame. Real frames' uniform blocks are white sky, not gray.
2. The share of near-flat gray blocks is **more than 5× that camera's normal level** (its 90th percentile), so the rule adapts to each camera's view.

Validation: all 36 flagged frames were checked by Claude (a multimodal LLM) and all are glitches. Random samples of the other frames from cameras 169 and 206 are normal. An earlier version also flagged 3 real frames (cameras 413 and 1078). Tightening condition 1 to *pure* gray removed them.

**Not caught:** one streaked frame on camera 630 (2026-08-27 16:20). It stays `ok`.

**Other notes:** camera 395 produces 348×261 images (different camera model). These are valid and kept.

---

## Step 3: Assign 10-minute time slots
**Script:** `step3_time_slot.py` → `image_index_slotted`

**Problem:** cameras capture at different seconds and minutes (on 26 Aug between 08:00 and 08:10, 100 images had 100 different timestamps). To compare cameras, aggregate across the city or join other data, every image needs a shared time label.

**Why 10 minutes:** cameras capture every ~10 minutes (median gap 10.0 min), so each slot holds at most one image per camera. Hourly values can be built by summing slots.

**Decision: round to the nearest 10 minutes, ties going up.** The label is the time closest to when the photo was taken (at most 5 minutes off).

**Problem found while implementing:** pandas `round()` sends exact ties (e.g. 07:05:00) to the "even" slot. So 06:55:00 went **up** to 07:00 and 07:05:00 went **down** to 07:00. Two photos taken 10 minutes apart got the same slot, causing **458 duplicates**. They came from 5 cameras (68, 126, 224, 603, 1060) that sometimes capture at exactly :x5:00.

**Fix:** `time_slot = floor(timestamp + 5 min)`, which is normal rounding where ties always go up. Result: **zero duplicates**. The script stops if any camera has two images in one slot.

**Added columns:** `time_slot`, and `slot_offset_sec` (actual time minus slot, −300 to +297 s).

---

## Step 4: Build the full camera × time-slot grid
**Script:** `step4_build_grid.py` → `slot_grid`

**Problem:** a missing image simply doesn't appear in the index. If we aggregate as-is, an outage looks like zero traffic.

**Method:** build every combination of 100 cameras × 90 slots per day × 7 days = **63,000 rows**, then left-join the images. Slots without an image get `status = missing`.

**Decision: each day runs 06:10–21:00 (06:00 slot dropped).** Cameras start between 06:00 and 06:06, and rounding sends 06:05+ captures to 06:10. So the 06:00 slot was only ~40% filled because cameras hadn't started yet, not because images were lost. Keeping it would have inflated the missing count by ~320 and biased city-wide 06:00 totals low. Dropping it excludes 280 images (0.5%), which remain in the step-3 index.

**Gaps found (1,961 missing slots):**

| cause | missing slots |
|---|---|
| **System-wide outage, 27 Aug 06:00–09:00** (slots 06:10–08:50; about 97 of 100 cameras missing in most slots) | 1,536 |
| Scattered misses, almost all a single slot (longest: camera 196, 50 min on 30 Aug from 11:40) | 425 |

(27 Aug has 1,563 missing slots in total: the 1,536 from the outage plus 27 scattered later in the day.)

Other days have only 31–111 missing slots each.

---

## Step 5: Clean the camera metadata
**Script:** `step5_clean_cameras.py` → `cameras_clean`
**Manual corrections:** `data/manual/camera_corrections.csv`

### 5.1 Manual corrections (51 fixes across 37 cameras)
All 100 rows were reviewed, comparing the Thai and English names and checking them against the coordinates.

**Rule:** when Thai and English disagree, **trust the Thai and confirm with the coordinates.** Reasons:
- BMA is a Thai agency, so the Thai is the original.
- The English shows signs of careless machine translation: `17/5000` (Google Translate's character counter) pasted into one name, the placeholder `connect BMAcctv`, and sentences like "The car comes from Tha Phra intersection."

**How corrections are applied:** the CSV lists `camera_id, field, old_value, new_value`. The script replaces a value only if it still equals `old_value`, otherwise it stops. The raw CSV is never edited.

| camera | problem | correction | evidence |
|---|---|---|---|
| 913, 915, 938, 939 | English is the placeholder `connect BMAcctv` | translated from Thai: S.A.B. Intersection, Wongwian Yai, Ramkhamhaeng-Rama 9 Intersection, Mahatthai Intersection | Thai name (after removing the `TF-xx-nn-` code) |
| 1589 | English empty | Maen Si Intersection | Thai แยกแม้นศรี |
| 542 | English names another place (Chit Lom Intersection) | Lang Suan Intersection | Thai ทางแยกหลังสวน; coordinates ~1 km south of Chit Lom, on Lang Suan Road |
| 572 | English names another place (Jor Por Ror Intersection) | Borommaratchachonnani Elevated Road (Taling Chan on-ramp) | Thai ทางคู่ขนานลอยฟ้า-บรมราชชนนี / ช่วงทางขึ้นตลิ่งชัน; 4.4 km from the real Jor Por Ror camera (569); OSM district = Taling Chan |
| 529 | English names another place (Henri Dunant Intersection) | Phutthamonthon Sai 2 Road Junction (inbound) | Thai จุดตัดถนนพุทธมณฑลสาย2; coordinates on the far west edge; OSM district = Thawi Watthana |
| 1188 | English names another place (Ratchathewi Intersection) | Phutthamonthon Sai 2 Road Junction | same as 529 |
| 432 | English names another place (Pathum Wan Intersection) | Sam Yan Intersection; old direction removed | Thai ทางแยกสามย่าน; coordinates at Sam Yan, not Pathum Wan |
| 619 | English names another place (Pathum Wan Intersection) | Henri Dunant Intersection | Thai ทางแยกอังรีดูนังค์ |
| 1039 | English names another place (police box on Rama 4 Road) | Near Naris Damrat Bridge (Khlong Mahanak); Towards Lan Luang Intersection | Thai ใกล้สะพานนริศดำรัส-คลองมหานาค; coordinates in the old city, far from Rama 4; OSM district = Pom Prap Sattru Phai |
| 1368 | English names another place (Lan Phra Rup Intersection) | Phanitchayakan Intersection | Thai แยกพาณิชยการ; 6 m from camera 546, which is Phanitchayakan in both languages |
| 500 | English: Pra Tu Num Intersection | Mit Samphan Intersection | Thai ทางแยกมิตรสัมพันธ์ (nearby intersection; **verify on map**) |
| 1362 | English: Nakhon Chai Si Intersection | Samsen Intersection | Thai แยกสามเสน (**verify on map**) |
| 126, 127 | English: "Near Soi Lat Phrao 30 on Lat Phrao Road" | Footbridge near Soi Ratchadaphisek 30 on Ratchadaphisek Road | Thai สะพานลอยซอยรัชดาภิเษก-30; coordinates on Ratchadaphisek Road (same line as cameras 135 and 224); direction runs along Ratchadaphisek |
| 32 | English road wrong ("on Phetkasem Road"); direction differs | Bang Yi Rue Intersection on Thoet Thai Road; From Talat Phlu Intersection | Thai ด้านถนนเทอดไท / รถมาจากแยกตลาดพลู; Phetkasem Road does not pass this point |
| 26 | English location and direction differ from Thai | Buk Khalo Intersection (Charoen Nakhon Road side); From Charoen Nakhon Intersection | Thai แยกบุคคโล-ด้านถนนเจริญนคร / รถมาจากแยกเจริญนคร |
| 1071 | English road and direction differ | Kamphaeng Phet Intersection (Phahon Yothin Road side); From Lat Phrao Intersection | Thai แยกกำแพงเพชร-ด้านถนนพหลโยธิน / รถมาจากแยกลาดพร้าว |
| 123, 124, 125 | Three cameras at Ratchada-Lat Phrao with identical English names; directions of 123 and 125 swapped | named by the road each faces; directions taken from Thai (123: from Ratchada-Sutthisan, 124: from Chok Chai 4, 125: from Ratchayothin) | Thai ด้านถนนรัช… / ด้านถนนลาด… and รถมาจาก… |
| 604 | direction differs | Towards Sala Daeng Intersection | Thai ท้ายรถมุ่งหน้าแยกศาลาแดง |
| 1060 | direction reversed ("from Rama 1 Road") | Towards Rama 1 Road | Thai รถมุ่งหน้าไปถนนพระรามที่1 |
| 68 | direction differs | From Maen Si Intersection | Thai รถมาจากแยกแม้นศรี |
| 36 | direction differs | From Taksin Intersection | Thai รถมาจากแยกตากสิน |
| 141 | direction opposite | From Ha Yaek Lat Phrao (outbound) | Thai รถมาจากห้าแยกลาดพร้าว-ขาออก |
| 1804 | no direction in English | Towards Suan Luang Intersection | Thai ท้ายรถมุ่งหน้าแยกสวนหลวง |
| 1028 | "Red Bridge Intersection" is a literal translation of Saphan Daeng | Saphan Daeng Intersection | same name as camera 18, which is 5 m away |
| 546 | spelling differs from its neighbor 1368 | Phanitchayakan Intersection | unified so both cameras group together |
| 1103 | `17/5000` pasted into the name; machine-translated direction | Ratchada-Ratchaphruek Intersection; From Tha Phra Intersection | Google Translate leftover |
| 1132, 1078 | "flyover" mistranslates สะพานลอย (footbridge) | Footbridge in front of Wat Suwan | Thai สะพานลอย |
| 1815 | machine-translated direction | From Phang Mueang Intersection | Thai หน้ารถมาจากแยกผังเมือง |
| 595, 88 | typos ("Juncion", "Intersection Intersection") | fixed | |

### 5.2 Automatic cleaning
- Collapse repeated spaces.
- English placeholder `connect BMAcctv` and the value `0` become empty.
- **System-code prefixes removed from Thai names** on 7 cameras: `TF-KS-01-`, `TF-KP-03/04-`, `TF-PP-01-` (913, 915, 938, 939), `TF2-JJ-S66-02-`, `TF2-JJ-V81-` (126, 224), `BR-05-01-` (603). They are kept as the flag `has_system_code`.
- **A direction that only repeats the location name is set to empty** (no real direction information). We chose not to fill these in by hand. 20 cameras have no direction.
- English directions are capitalized, with trailing periods removed.
- `ip_address` dropped (internal network address, not useful).
- **Not fixable:** Thai names truncated at ~27 characters. English is used as the main name.

### 5.3 Added columns
| column | method | result |
|---|---|---|
| `site_id` | cameras within 100 m of each other are one site. Same-site cameras are at most 51 m apart, and the next-nearest pair is 151 m, so 100 m separates them cleanly | **81 sites**, 17 with 2–3 cameras (e.g. 136/137 on one footbridge facing opposite directions) |
| `camera_type` | keywords in the Thai/English name (สะพานลอย / Footbridge; แยก / Intersection / Junction) | 47 intersection, 35 footbridge, 18 roadside |
| `road` | extracted from the English name ("... on X Road", "(X Road side)"); spelling variants unified (Ratchapruek → Ratchaphruek) | found for 57 cameras; intersections left empty because they sit on several roads |
| `district_en`, `district_th` | point-in-polygon against the 50 Bangkok district boundaries scraped from OpenStreetMap (see `WEB_SCRAPING.md`) | every camera in exactly one district; cameras cover 20 of 50 districts |
| `nearest_rail_m`, `nearest_rail_name`, `n_rail_500m`, `n_school_500m`, `n_university_500m`, `n_hospital_500m`, `n_mall_500m`, `n_market_500m`, `n_ferry_pier_500m` | distances and counts within 500 m, using stations and places scraped from OpenStreetMap (see `WEB_SCRAPING.md`, source 3) | median distance to nearest BTS/MRT/ARL/Red Line station 499 m; 50 cameras within 500 m of one |

---

## Step 6: Basic features (no model)
**Script:** `step6_basic_features.py` → `slot_features`

**Time features (all 63,000 slots):** `date`, `day_of_week`, `is_weekend` (Sat 29 and Sun 30 Aug), `hour`, `light_period`.

**`light_period` decision.** We first considered telling day from night by image brightness, but day (~137) and night (~110) frames were too close, because cameras brighten dark scenes automatically and street lights add light. So day/night is based on **time**, using Bangkok's calculated sun times for 25–31 Aug 2026:

| | time |
|---|---|
| sunrise | 06:06 |
| sunset | 18:34 → 18:30 over the week |
| end of civil twilight | 18:56 → 18:52 |

These match the measured average image brightness (26 Aug, all cameras): flat at ~118 until 18:20, then 114 at 18:30, 109 at 18:40, 101 at 18:50, and flat at ~97 from 19:00.

| light_period | slots | avg brightness |
|---|---|---|
| `day` 06:10–18:30 | 52,500 | 118 |
| `dusk` 18:40–18:50 | 1,400 | 101 |
| `night` 19:00–21:00 | 9,100 | 97 |

Dusk is kept separate because it is a mixed lighting period that overlaps the evening rush hour.

**Image features (only `ok` frames):**
- `brightness`: mean grayscale value (0 = black, 255 = white). Used as a lighting and image-quality measure, not for day/night.
- `contrast`: standard deviation of grayscale values (low = flat, foggy or washed out). Checking the lowest-contrast frames is how the `glitch` frames in step 2 were found.

Extreme values were checked by Claude (a multimodal LLM): the darkest frame (29) is a real rainy night and the brightest (201) is real sun glare, so both stay `ok`.

---

## Step 7: Join weather
**Script:** `step7_join_weather.py` → `slot_features_weather`

Joins the scraped hourly weather (Open-Meteo, see `WEB_SCRAPING.md`) onto every slot. Weather hours are labelled by the end of the hour, so each slot gets the hour it falls in (`hour_end = ceil(time_slot, 1 h)`; slot 13:10 → rain of 13:00–14:00). Adds `precip_mm`, `precip_3h_mm`, `rain_level`, `temperature_c`, `humidity_pct`, `cloud_cover_pct`, `wind_kmh`, `weather_code`, `weather_grid`. Every slot gets weather (checked).

---

## Step 8: Join vehicle counts (analysis table)
**Script:** `step8_join_counts.py` → `slot_analysis`

Joins the vehicle counts produced by the trained model (see `VEHICLE_COUNTING.md`) and the camera attributes from step 5 onto every slot. Adds `car`, `motorcycle`, `bus`, `truck`, `total_vehicles`, `count_mean_score`, plus district, road, camera type, site, nearest rail station and nearby places.

Slots without a usable image (`missing`, `blank`, `glitch`, `test_pattern`) keep **empty** counts, never 0, so averages skip them. The script checks that every usable slot has a count and no unusable slot does. Result: 63,000 slots, 60,467 with counts, 50 columns.

---

## Automatic data quality checks
**Script:** `check_data_quality.py` → `data/quality_report/quality_report.{md,csv}` (the last stage of `run_pipeline.py`)

**Problem:**
- Each step above checks its own output once, when it is written.
- When an earlier step or a scraped source changes and the pipeline is rerun, a later table can break quietly: rows lost in a join, a camera without weather, a dashboard file that is gone.

**Method:**
- After every run, 43 rules are tested on every table, from the raw image index to the dashboard data.
- Each result goes into a report. If any rule fails, the script exits with an error, so `run_pipeline.py` stops before anyone uses broken data.

| area | what is checked (examples) |
|---|---|
| images | every image indexed once (61,319 = `image_count` in `cctv_info.csv`); only known statuses; timestamps inside the week |
| slot grid | exactly 100 × 630 = 63,000 slots, one per camera and slot; on the 10-minute grid from 06:10 to 21:00; no image more than 5 minutes from its slot; ≥ 95% usable |
| cameras | the same 100 cameras as `cctv_info.csv`, all inside Bangkok, each with a district and a full Thai name; road missing only for intersections |
| scraped data | 50 districts; places inside Bangkok; weather for all 168 hours at every camera, with plausible values; Traffy tickets unique and inside the week; reports outside Bangkok never matched to a camera; road nodes inside Bangkok and every road edge complete; **no public holiday in 25-31 Aug** (from the scraped holiday calendar, so the weekday/weekend comparisons hold) |
| analysis table | 63,000 rows (nothing lost in joins); status unchanged from the grid; counts on every usable slot and on no other; counts whole and ≥ 0; total = sum of classes; counts equal the model output; weather and camera attributes on every slot; no camera with > 30% empty frames |
| analyses | every analysis wrote its `findings.json`; every camera within 60 m of a road and every busy episode classified by the network analysis; complaint density above 0 at every camera and adding up to the number of reports |
| dashboard | `slots.parquet` equals the analysis table; traffic level 0-3 exactly where a smoothed count exists; 100 cameras with Thai names; every sample frame file exists; data < 200 MB |

**What the checks found on the first run:**
- The first run flagged 4 rules. Three were wrong rules:
  - Road is empty for 43 cameras on purpose (intersections sit on several roads, step 5.3).
  - The analysis-table rule repeated that road check.
  - The sample-frame rule read the wrong column.
- The fourth was a real data issue: **one Traffy report lies outside Bangkok** (Pathum Thani). It is more than 500 m from every camera, so no analysis uses it, and the rule now confirms that.

**Result:** 43 of 43 checks pass. The report is in `data/quality_report/quality_report.md`.

---

## How to run
Everything above runs in order with one command from `dsde_project/` (about 5 minutes; see the README):
```bash
python run_pipeline.py              # steps 1-8, analyses, dashboard data, quality checks
python run_pipeline.py --list       # the stages
python run_pipeline.py --scrape     # also re-download the external data
python run_pipeline.py --count      # also re-count vehicles (RF-DETR environment, ~35 min)
```
Without `--scrape` and `--count` the saved external data and vehicle counts are reused, so a run reproduces the documented numbers exactly. Each step can also be run on its own (`python src/step5_clean_cameras.py` etc.); every script reads the previous step's output from `data/processed/`.
