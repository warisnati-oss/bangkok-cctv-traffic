# Image Features Beyond the Count

Experiments that read more from the frames than the number of vehicles. None uses hand labels: occupancy reuses the saved vehicle boxes, the wet road uses a zero-shot image model. The wet road (vc_e11) is used in analysis D; occupancy, with the road area from vc_e12, is used in analysis K.

| id | question | data | model | result |
|---|---|---|---|---|
| vc_e09_occupancy | How full is the road, whatever its width? | vc_e06 boxes, all 60,467 usable frames | none (boxes only) | measurable and stable; ranks cameras differently from the count |
| vc_e08_wet_road_pilot | Is the road in the frame wet? | 200 frames in 4 groups | SigLIP 2 (zero-shot) | ranks frames sensibly, but a fixed cut calls 46% of dry night frames wet |
| vc_e10_wet_road_relative | Does scoring only the road, or comparing each camera with itself, fix that? | the 200 + 104 frames near flooding reports + 1,600 baseline frames | SigLIP 2 | comparing with the camera's own baseline fixes night glare (2% of dry frames called wet); road-only does not help |
| vc_e11_wet_road_hourly | When and where was the road wet during the week? | one frame per camera per hour, 10,090 frames | SigLIP 2 | 13% wet, in a few sharp city-wide afternoon storms; used in analysis D |
| vc_e12_road_segmentation | Is the vc_e09 road area right? | 3 quiet daytime frames per camera | Mask2Former (Mapillary Vistas, zero-shot) | vc_e09 leaves out road at 31 cameras; occupancy barely changes (Spearman 0.95), the model's road area is used in analysis K |
| vc_e13_occupancy_levels | Which occupancy counts as light / normal / busy / very busy? | smoothed occupancy, all 60,467 frames | none | best cuts 9/23/38%, but they change what "busy" means; **not used**, the dashboard keeps its per-camera levels |

---

## vc_e09: Occupancy, how full the road is
`src/vehicle_counting/vc_e09_occupancy.py` → `data/vehicle_counting/vc_e09_occupancy/` (CPU, a few seconds)

**Why:** a count depends on how much road the camera sees. 30 vehicles can be a jam on a narrow street or light traffic on a wide one, which is why the analyses compare each camera with itself. Occupancy is the share of the camera's road area covered by vehicles. A full road is near 1 whatever its width, so occupancy could compare cameras with each other.

**Method:**
1. A grid of 64 × 36 cells over each frame, scaled to that frame's size.
2. A vehicle's **footprint** is the lower half of its box (score ≥ 0.40, the counting threshold), the part that stands on the road. The whole box of a bus would also cover sky and buildings.
3. A camera's **road area** = cells covered by a footprint in at least 5% of its daytime frames. It is built from the week itself, not drawn by hand.
4. **Occupancy** of a frame = share of the road cells covered by a footprint.

**Checks:**

| check | result |
|---|---|
| road area found for every camera (≥ 50 cells) | 100 of 100; median 43% of the frame (11% to 85%) |
| road area stable: built from 25-28 Aug vs 29-31 Aug, overlap (IoU) | median 0.84; 10% of cameras below 0.65, lowest 0.37 (camera 206, a small road area of 288 cells) |
| within a camera, occupancy follows the count (Spearman, daytime) | median 0.79, lowest 0.39 (camera 124) |
| occupancy by count decile (pooled, each camera's own deciles) | rises steadily from 0.06 to 0.32; no levelling off at the top, so the road is rarely full at the counting resolution |
| across cameras, weekday 16:30-18:30 occupancy vs count | Spearman 0.64: related, but cameras rank differently |
| sample check of the road area on the busiest frame of all 100 cameras (`sheets/cam_*.jpg`, `results/claude_sample_check.csv`) | good at 52; **leaves out visible road at 31** (lanes the detector rarely fires on, often the far carriageway, or the near road at the bottom of the frame); spills onto a footpath, building or trees at 17 |

The sample check was done by Claude (multimodal LLM) looking at the overlay images; it is not ground truth and may not repeat exactly.

**Where the count and occupancy disagree** (weekday 16:30-18:30):
- *Few vehicles, full road:* Gesagomon Intersection (18 vehicles, 48% of the road covered), Ratchada-Lat Phrao from Ratchadaphisek Road (15 vehicles, 41%).
- *Many vehicles, road half empty:* Phayathai Road at Soi Rang Nam (38 vehicles, 26%), Rajavithi Road at Soi 6 (31, 27%), Surasak Intersection (28, 27%). These cameras see a long, wide stretch.
- *Both high:* Thiam Ruam Mit Road at the police box (40 vehicles, 47%).

A first check of 12 cameras found no missing road; the check of all 100 did, which is why vc_e12 was run.

**Conclusion:** occupancy can be measured from the existing boxes for every camera, and the road area is stable across the week. It adds information the count does not have: which roads are actually full rather than just long or wide. It is in image space, so near road cells weigh as much as far ones that hold more vehicles; comparisons between cameras are rough.

**Use:** analysis K (`ANALYSIS.md`), with the road area of vc_e12. Not on the dashboard yet.

---

## vc_e08: Wet road, zero-shot pilot
`src/vehicle_counting/vc_e08_wet_road_pilot.py` → `data/vehicle_counting/vc_e08_wet_road_pilot/` (Apple MPS, a few minutes)

**Why:** rain in the analyses comes from a weather model on an ~8 km grid (9 values for 100 cameras), and it calls 61% of the slots "light rain". Whether the road in the frame is actually wet would be a much more local measure, and could redo the rain analysis (D) at each camera.

**Method:** SigLIP 2 (`google/siglip2-so400m-patch16-384`) compares each frame with four "wet road" and four "dry road" text prompts (one dry prompt describes a dry road at night under street lights, against glare). Wet score = mean wet logit minus mean dry logit; called wet when > 0. Nothing is trained or labelled.

**Pilot set:** 200 frames in 4 groups of 50, at most one frame per camera per group, groups set by the weather model:

| group (weather model) | frames | called wet | median score |
|---|---|---|---|
| dry day: no rain in the last 3 hours | 50 | 14% | -1.17 |
| dry night: no rain in the last 3 hours | 50 | 46% | -0.12 |
| rain day: ≥ 2.5 mm in that hour | 50 | 30% | -0.87 |
| light-rain day: 0.1-2.4 mm | 50 | 30% | -0.53 |

AUC of the wet score, rain day vs dry day: **0.60** (0.5 = no better than chance).

**Sample check by Claude** (multimodal LLM) of 24 frames per group spread over the score range (`sheets/*.jpg`). This is not ground truth and may not repeat exactly:
- **The weather model is often wrong at the camera.** In the "rain day" group most frames look dry (grey road, no reflections). Only the frames with the highest scores (+2.6 to +4.3) look wet, with shiny surfaces and reflections.
- **The low scores look dry** in every group.
- **False "wet" calls in daytime have low scores** (+0.1 to +0.5, mostly haze). One is a corrupted frame (+3.6).
- **At night the top scores (+0.9 to +3.4) show shiny, reflective roads.** From the image alone it cannot be told whether that is street-light glare or rain the weather model missed.

**Conclusion:** the score ranks frames in a sensible order: clearly wet roads at the top, dry roads at the bottom. But the weather model is too coarse to check it, so the low AUC says as much about the weather labels as about the detector. A threshold of 0 is too low, and no threshold can be chosen without labels the project does not have. The wet road is therefore **not used** in the analyses.

**What would make it usable:** a larger set checked by Claude to choose a threshold (with the same caveat), or citizen flooding reports near the camera as a second weak label; daytime only at first, because of night glare.

---

## vc_e10: Wet road, road only and compared with the camera itself
`src/vehicle_counting/vc_e10_wet_road_relative.py` → `data/vehicle_counting/vc_e10_wet_road_relative/`

**Why:** in vc_e08 haze, broken frames and shiny road surfaces raised the score, and at night 46% of dry frames were called wet. Two changes were tried:
1. **Road only:** everything outside the camera's road area (from vc_e09) is greyed out and the frame cropped to it.
2. **Compared with the camera itself** (as the counts are): score minus the camera's baseline = the 25th percentile of 10 random daytime (or 6 night) frames of that camera. Most hours are dry, so the low quarter is a dry road.

A new weak label was added: daytime frames of cameras within 1 km of a Traffy **flooding report**, from 2 hours before to 30 minutes after it (104 frames).

| variant | dry day | dry night | light-rain day | rain day | flood report | AUC rain vs dry day | AUC dry night vs dry day |
|---|---|---|---|---|---|---|---|
| full image, cut at 0 (vc_e08) | 14% | 46% | 30% | 30% | 27% | 0.60 | 0.74 |
| road only, cut at 0 | 16% | 50% | 32% | 22% | 24% | 0.58 | 0.78 |
| **full image, vs own camera, cut 2.5** | **2%** | **2%** | 20% | 18% | 16% | 0.64 | 0.41 |
| road only, vs own camera, cut 2.5 | 2% | 0% | 20% | 12% | 15% | 0.61 | 0.45 |

(share called wet; AUC 0.5 = no difference; dry night vs dry day near 0.5 = no night bias)

**Choosing the cut without labels:** with a cut of 1.0, 76 frames were called wet. A sample check by Claude (multimodal LLM) of all 76, plus 36 random frames called dry, gave the table below (`results/claude_sample_check.csv`). This is not ground truth and may not repeat exactly. Because of it the cut was raised to 2.5.

| set | frames | look wet | look dry | unclear |
|---|---|---|---|---|
| called wet, relative score 1.0-2.3 | 36 | 8 | 28 | 0 |
| called wet, relative score ≥ 2.5 | 40 | 36 | 1 (broken frame) | 3 |
| called dry, random | 36 | 3 | 33 | 0 |

**Findings:**
- **Comparing each camera with itself fixes the night glare** (46% → 2% of dry night frames called wet) and halves false calls in daytime.
- **Road only does not help:** the sky and haze carry rain cues too (grey light, blur).
- **The weak labels are poor, not the detector:** the sample check shows most frames in the "rain day" and "flood report" groups have dry roads, so AUCs against them stay low (0.55-0.64) whatever the detector does.

---

## vc_e11: Wet road over the whole week
`src/vehicle_counting/vc_e11_wet_road_hourly.py` → `data/vehicle_counting/vc_e11_wet_road_hourly/` (Apple MPS, ~45 min)

**Method:** the vc_e10 setting (full image, vs the camera's own baseline, wet if > 2.5) on the :30 frame of every hour, day and night (dusk left out: neither baseline fits it): 10,090 frames.

**Results:**
- **13% of frames wet.** By the weather model's rain level: none 2.5%, light 19%, moderate 17%, heavy 0% (13 frames).
- **By day:** Tue 25 2%, Wed 26 1%, Thu 27 0.5%, Fri 28 4%, Sat 29 31%, Sun 30 25%, Mon 31 26%.
- **By hour:** city-wide storms, wet at most cameras at once: Sat 29 13:00-18:00 (99% of cameras at 15:00), Sun 30 15:00-18:00, Mon 31 17:00-20:00; short events Tue 25 16:00 and Fri 28 18:00-20:00.
- **Against the weather model:** the timing of the big storms roughly matches, sometimes about 2 hours apart (Mon 31: model peak 15:00, images 17:00-18:00). But the model's 10 mm on Thu 27 does not show in the images at all, and the model reports light rain in most hours.
- **Space:** when one camera is wet, another is wet 75% of the time within 2 km and 68% beyond 5 km. Wet frames come mostly from storms covering the whole city.

**Checks without labels:** dry weather-model hours are almost never wet (2.5%). Wet days match days with many flooding reports (Sat 29 is both the wettest and has the most reports, 42). Wet frames cluster in time and space, as rain does.

**Use:** analysis D now also compares traffic on a wet vs a dry road at each camera (`ANALYSIS.md` section D).

---

## vc_e12: Road area from a segmentation model
`src/vehicle_counting/vc_e12_road_segmentation.py` → `data/vehicle_counting/vc_e12_road_segmentation/` (Apple MPS, ~25 min)

**Why:** occupancy divides by the road area. The sample check of vc_e09 found it leaves out visible road at 31 cameras and spills off the road at 17, so a second, independent road area was needed.

**Method:** Mask2Former (Swin-L) trained on **Mapillary Vistas**, a street-level dataset with many viewpoints (`facebook/mask2former-swin-large-mapillary-vistas-semantic`), zero-shot, nothing trained. Road = road, lane markings, crosswalks, bike and service lanes, manholes, plus vehicles and riders (they stand on the road). Run on **3 quiet daytime frames per camera on 3 different days**; a grid cell is road when at least half of it is road in at least 2 of the 3 frames. Each camera's emptiest 5% of frames is skipped: a first run took the emptiest frame and got broken images (fog, green or smeared frames that cleaning did not catch) at 3 cameras, with no road found.

**Checks:**

| check | result |
|---|---|
| road area found (≥ 50 cells) | 100 of 100 |
| overlap with vc_e09 (IoU) | median 0.77; 10% of cameras below 0.53 |
| share of the model's road that vc_e09 leaves out | median 15% |
| share of vc_e09's road the model calls not road | median 9% |
| agrees with the vc_e09 sample check? cameras marked "leaves out road" | 30% left out vs 8% at "good" cameras; AUC **0.89** |
| cameras marked "spills off the road" | 12% outside vs 9%; AUC 0.68 |
| occupancy with the new road area vs vc_e09, within a camera | Spearman median 0.985 |
| evening occupancy ranking of cameras, new vs vc_e09 | Spearman 0.95 |

The model was not checked against labels; the AUCs compare it with the sample check by Claude, which is not ground truth either. They agree, from two independent methods.

**Sample check by Claude** (multimodal LLM, not ground truth, may not repeat exactly) of the overlays of 15 cameras with the lowest overlap or earlier problems (`sheets/cam_*.jpg`; green = both, blue = model only, red = vc_e09 only): the blue areas are real road in nearly all (far carriageways at cameras 529, 170, 206, 126; the near road at 370), the red areas are mostly a building or footpath (82, 211). The model is wrong at 3: part of the camera housing is called road (119), the road on a flyover deck behind a barrier is missed (1815), and the chosen frame is a night image although the slot is daytime (395, probably a wrong camera clock).

**Conclusion:** the model's road area is better than vc_e09's, mostly because it includes lanes where vehicles are rarely detected. It changes occupancy little (rankings 0.95 alike), because those lanes are mostly empty in the boxes too, but it removes a known bias, so analysis K uses it.

---

## vc_e13: Traffic levels from occupancy
`src/vehicle_counting/vc_e13_occupancy_levels.py` → `data/vehicle_counting/vc_e13_occupancy_levels/` (CPU, seconds)

**Why:** the dashboard's levels compared each camera with its own week, which is hard to read and makes every camera "very busy" equally often. Occupancy can be compared across cameras, so one set of cuts can be used for all. Day and night use the same road area (the cameras do not move); the count model misses more vehicles at night, which affects counts and occupancy alike.

**Three ways to set the cuts** (smoothed over 30 minutes):

| scheme | light / normal / busy / very busy from | share of time | cameras never very busy |
|---|---|---|---|
| A: city mean -0.5 / +0.5 / +1.5 SD | 0 / 10 / 21 / 31% | 37 / 39 / 14 / 10% | 26 |
| **B: city 33rd / 80th / 95th percentiles** | 0 / 9 / 23 / **38%** | 33 / 47 / 15 / 5% | 40 |
| C: from frames | 0 / 15 / 25 / 35% | 60 / 24 / 10 / 7% | 34 |

**Sample check by Claude** (multimodal LLM, not ground truth, may not repeat exactly) of 20 frames across the range: ~10% empty road, ~20% flowing traffic, ~30% busy or one lane queued, ~40% queues in nearly every lane, 50% and more often a bus or truck right in front of the camera. A full road reads only ~40% because only the lower half of each box counts, vehicles leave gaps and far vehicles are missed.

**Chosen B:** its very-busy cut (38%) agrees with C and with the frames that show queues in every lane, and it keeps the old balance of colours. Check of the 7 cameras very busy more than 30% of the time (sample check by Claude): real queues at signals at 6; camera 123 is zoomed in, so its occupancy runs high.

**Then dropped (2 Dec 2026).** City-wide cuts change what "busy" means: the old per-camera levels ("busier than usual here") and city-wide occupancy agree only about half the time, and no single set of cuts reproduces them (best agreement 54%, by calling almost everything "normal"; frames the old levels call very busy range from 14% to 46% road covered). Occupancy compared with each camera's own week instead gives almost the same levels as the count (same level 64-65%, within one level 98%, with the vc_e09 or vc_e12 road area), so it adds nothing for the map. Also, during the weekend afternoon storms occupancy stayed high while counts fell (rain: slower traffic and fewer motorcycles, or blurred, larger boxes; not separated). The dashboard keeps the count-based per-camera levels; occupancy is used only in analysis K, to compare roads with each other.

## Files and how to rerun
From `dsde_project/src/vehicle_counting/`:
```bash
P=../../../myenv-macos/bin/python
$P vc_e09_occupancy.py       # CPU, needs vc_e06 detections.parquet
$P vc_e08_wet_road_pilot.py  # downloads google/siglip2-so400m-patch16-384 (~2.7 GB) once; MPS or CPU, a few minutes
$P vc_e10_wet_road_relative.py   # needs vc_e08 frames and vc_e09 road masks; ~10 min
$P vc_e11_wet_road_hourly.py     # needs vc_e10 baselines; ~45 min; read by analysis D
$P vc_e12_road_segmentation.py   # downloads Mask2Former Mapillary (~0.9 GB) once; needs vc_e09; ~25 min; read by analysis K
$P vc_e13_occupancy_levels.py    # needs vc_e12; seconds; read by the dashboard build
```
