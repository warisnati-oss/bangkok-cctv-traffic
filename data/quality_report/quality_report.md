# Data quality report

Generated 2026-12-03 17:36 by `src/check_data_quality.py`: **44 of 44 checks passed**.

| area | check | result | detail |
|---|---|---|---|
| images | every image is indexed (rows = sum of image_count in cctv_info.csv) | ✅ pass | 61,319 images |
| images | no image is listed twice | ✅ pass |  |
| images | every image has a known status | ✅ pass | ['blank', 'glitch', 'ok', 'test_pattern'] |
| images | every timestamp is inside 25-31 Aug 2026 | ✅ pass | 2026-08-25 06:00:00 to 2026-08-31 21:01:19 |
| slot grid | 100 cameras x 630 slots = 63,000 rows | ✅ pass | 63,000 rows |
| slot grid | one row per camera and slot | ✅ pass |  |
| slot grid | slots lie on the 10-minute grid | ✅ pass |  |
| slot grid | slots run from 06:10 to 21:00 every day | ✅ pass |  |
| slot grid | an image is never more than 5 minutes from its slot | ✅ pass | max 300 s |
| slot grid | at least 95% of slots have a usable image | ✅ pass | 96.0% |
| cameras | 100 cameras, each once | ✅ pass |  |
| cameras | same cameras as cctv_info.csv | ✅ pass |  |
| cameras | every camera lies inside Bangkok | ✅ pass |  |
| cameras | every camera has a district | ✅ pass |  |
| cameras | road is missing only for intersection cameras or names without a road | ✅ pass | road known for 57 cameras |
| cameras | every camera has a full Thai name | ✅ pass |  |
| scraped | OpenStreetMap: all 50 Bangkok districts | ✅ pass | 50 |
| scraped | OpenStreetMap places lie inside Bangkok | ✅ pass | 1,799 places |
| scraped | OpenStreetMap roads: nodes inside Bangkok, every edge has both ends and a length | ✅ pass | 10,956 roads, 2,358 km |
| scraped | weather: every camera has all 168 hours, once each | ✅ pass | 16,800 rows |
| scraped | weather values are physically plausible | ✅ pass | rain max 13.9 mm/h, 25.1-33.5 C |
| scraped | Traffy reports: unique tickets inside the study week | ✅ pass | 7,243 reports |
| scraped | Traffy reports outside Bangkok are never matched to a camera | ✅ pass | 1 report(s) outside Bangkok, none near a camera |
| scraped | holiday calendar covers 2026 (>= 15 public holidays) | ✅ pass | 22 public holidays |
| scraped | no public holiday or observance in 25-31 Aug (an ordinary week, so weekday/weekend comparisons hold) | ✅ pass | none in the week |
| analysis table | 63,000 rows, one per camera and slot (nothing lost in the joins) | ✅ pass | 63,000 rows |
| analysis table | status unchanged from the slot grid | ✅ pass |  |
| analysis table | every usable slot has a count, no unusable slot has one | ✅ pass |  |
| analysis table | counts are whole numbers >= 0 | ✅ pass |  |
| analysis table | total = car + motorcycle + bus + truck | ✅ pass |  |
| analysis table | counts match the model output exactly (vc_e06) | ✅ pass | 751,953 vehicles in 60,467 frames |
| analysis table | every slot has weather | ✅ pass |  |
| analysis table | every slot has camera attributes | ✅ pass |  |
| analysis table | brightness is measured for every usable image | ✅ pass |  |
| analysis table | no camera has more than 30% empty frames (a stuck camera or a failed detector) | ✅ pass | max 19.7% (camera 370) |
| analyses | every analysis wrote its findings.json | ✅ pass | 10 analyses |
| analyses | network: every camera on a road within 60 m, every busy episode classified | ✅ pass | max snap 46 m, 103 episodes |
| analyses | complaint density: every camera has a value above 0, and the density adds up to the report count | ✅ pass | density total / reports = 1.002 |
| analyses | occupancy: share of road covered is between 0 and 1 for every camera used | ✅ pass | 100 cameras |
| dashboard | slots.parquet = the analysis table (63,000 rows, same vehicle total) | ✅ pass |  |
| dashboard | traffic level is 0-3 exactly where a smoothed occupancy exists, and occupancy is 0-1 | ✅ pass |  |
| dashboard | cameras.parquet has all 100 cameras with Thai names | ✅ pass |  |
| dashboard | every sample frame listed in frames/index.csv exists | ✅ pass | 2,701 frames, 0 missing |
| dashboard | dashboard data stays small enough to deploy (< 200 MB) | ✅ pass | 74 MB |
