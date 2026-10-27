# Analysis: Bangkok Traffic Patterns (25-31 Aug 2026)

This document reports the data-science analyses (A-H) on the final analysis table `data/processed/slot_analysis.parquet`: 63,000 camera × 10-minute slots, of which 60,467 have vehicle counts, joined with weather, time and camera surroundings.

## How to read the numbers

- **A count is a snapshot**: the vehicles visible on one frame every 10 minutes. It measures **how crowded** the camera's stretch of road is, not how many vehicles pass per hour (flow). If traffic slows down, more vehicles are on screen at once.
- **Every camera sees a different stretch of road**, so raw counts are not comparable between cameras. Most analyses use the **relative traffic index**: a frame's count divided by that camera's average over the week (1.0 = the camera's normal level, 1.4 = 40% busier than normal). City-wide figures average the index over cameras, so every camera weighs the same.
- Counts come from our trained model (`VEHICLE_COUNTING.md`); per-frame counts are noisy (±1.9 vehicles) but totals and averages are reliable (bias -2.4%). Motorcycles at night and buses/trucks are the least reliable.
- **One week of data:** only one weekend and seven days of weather. Results describe this week; they are evidence, not proof of general rules.

## Key findings

1. **Two weekday rush hours, and the evening is bigger:** a morning peak at **07:40** (30% above normal) and an evening peak at **17:20** (45% above normal). 46% of cameras have their busiest hour at 16:00-18:00, 34% at 07:00-09:00.
2. **Weekend mornings are half as busy:** 06:00-09:00 traffic at weekends is **56%** of weekday levels; by midday (11:00-14:00) weekends catch up (97%). Saturday and Sunday are the quietest days (0.91 and 0.85 vs 1.01-1.11 on weekdays).
3. **The evening rush is strongest on the commuter corridors:** Phahon Yothin / Vibhavadi in the north and Narathiwas Road in the Sathon business district (up to 2.4× normal at 16:30-18:30). The **old town** (Phra Nakhon, Khlong San) has the mildest rush and is the only area where the morning is busier than the evening.
4. **Three typical daily patterns** (clustering of 100 cameras): *pure commuter* (6 cameras, extreme 07h and 17h peaks, empty nights and weekends, far from rail), *evening peak* (36, closest to rail stations and malls, busy into the night), *all-day busy* (58, mild peaks, most schools and markets). Patterns form a continuum, so these are typical shapes, not sharp categories.
5. **No clear effect of rain on how crowded roads look:** light rain -1.7%, moderate 0%, heavy +5% (95% CI -0.7 to +12%), with the same camera, hour and day type compared. The heavy-rain estimate flips sign when a weekend day is left out. In light/moderate rain the motorcycle share falls by ~0.7 percentage points.
6. **Vehicle mix:** cars 74%, motorcycles 16%, trucks 8%, buses 2%. Motorcycles peak in the morning rush (23% at 08:00); trucks peak at midday (11% at 10:00) and dip in the rush hours (5-6%). Motorcycle share ranges from **~0% at three cameras (including an elevated road)** to **54% at the Ratchada-Sutthisan intersection**.
7. **Surroundings matter moderately:** more malls nearby → weaker morning rush (Spearman -0.35) and busier nights; more markets → more motorcycles (+0.30); farther from rail → stronger morning rush, quieter nights and weekends (±0.23). Associations, not causes.
8. **Traffic is dominated by its daily routine:** no forecasting model beat "the camera's usual level at this time" by more than ~0.5% one or three hours ahead. A deviation from normal fades within about an hour (its weight in the forecast drops from 0.17 at 10 minutes to 0.02 at 3 hours).
9. **Unusual congestion detected from the cameras matches citizen reports:** during automatically detected "unusually busy" periods (103 episodes at 48 cameras), a Traffy traffic-jam or flooding report within 500 m and ±1 hour is **3.2× more likely** than at normal times (5.9% vs 1.9% of slots, p = 0.008). Most anomalies (96 of 103) had no report, so the cameras see far more congestion than citizens report.

---

## A. When is traffic busiest?
`src/analysis/an_A_temporal.py` → `data/analysis/an_A_temporal/`

**Method:** for each 10-minute slot of the day, the relative index is averaged per camera, then across cameras (95% CI by bootstrapping cameras), separately for weekdays and the weekend.

![City-wide traffic through the day](images/analysis/A1_citywide_curve.png)

| | time | relative traffic |
|---|---|---|
| weekday morning peak | 07:40 | 1.30 |
| weekday evening peak | 17:20 | **1.45** |
| weekend peak | 12:50 | 1.12 |
| weekday lowest (in the 06:10-21:00 window) | 21:00 | 0.54 |

- **Each camera's own busiest weekday hour:** 17:00 at 31 cameras, 08:00 at 20, 07:00 at 13, 16:00 at 10. Median morning peak 08:00, evening 17:00.
- **Weekend ÷ weekday by hour:** 0.53 at 06:00, 0.51 at 07:00, 0.65 at 08:00, 0.96-0.99 at 11:00-13:00, 0.69 at 17:00, 0.63 at 18:00. The weekend is quieter mainly in the morning and the evening rush.

![Traffic by day](images/analysis/A3_per_day.png)
*Mean relative traffic 09:00-21:00 (from 09:00 so that 27 Aug, which lost 06:00-09:00 to a data outage, is comparable).*

**A weekend afternoon dip:** on Saturday 29 Aug traffic drops sharply at 15:00 (from 0.98 to 0.72) at 93% of cameras, and on Sunday it declines gradually from 15:00. It is not a data problem (all cameras have frames, no excess zero counts, normal image brightness) and not the rain (Saturday's heavy rain was at 13:00, and Sunday was nearly dry). The cause is unknown.

---

## B. Where?
`src/analysis/an_B_spatial.py` → `data/analysis/an_B_spatial/`

**Busiest camera views** (mean vehicles per frame, depends on how much road a camera sees): Phayathai Road near Soi Rang Nam (30.8), Thiam Ruam Mit Road (30.7), Rajavithi Road (27.4), Buk Khalo intersection (24.0), Narathiwas Road under the overpass (24.0).

![Weekday evening rush by camera](images/analysis/B2_map_evening_rush.png)
*Relative traffic at 16:30-18:30 on weekdays: red = much busier than the camera's normal level.*

**Strongest evening rush** (weekday 16:30-18:30 vs the camera's average): Narathiwas Road at Makro (2.42×), Phahon Yothin at Nawati Somdet Ya Hospital (2.21×), Vibhavadi Rangsit at PTT (2.18×), Narathiwas Soi 20 (2.00×), Ratchaphruek Road (1.93×). **Weakest:** the Borommaratchachonnani elevated road (0.83×), U Thong Nok intersection (0.88×), Phra Athit Road (0.90×), Sao Chingcha (0.97×).

| road (≥ 3 cameras) | cameras | mean vehicles/frame | morning rush | evening rush |
|---|---|---|---|---|
| Phetchaburi Road | 3 | 16.5 | 1.02 | 1.29 |
| Lat Phrao Road | 4 | 15.1 | 1.13 | 1.29 |
| Narathiwas Road | 3 | 11.6 | 1.21 | **1.91** |
| Ratchadaphisek Road | 11 | 11.3 | **1.32** | 1.29 |
| Phahon Yothin Road | 8 | 9.1 | 1.29 | 1.43 |

![Morning vs evening by district](images/analysis/B3_districts_am_pm.png)

**Commute direction: inconclusive.** At 12 sites two cameras face opposite directions. If commuting drove the pattern, one camera of each pair should be busier in the morning and the other in the evening. Only 1 of 12 pairs shows this, and only marginally (1.04 vs 0.98); at most sites both cameras peak in the evening. **But** a camera "facing towards X" usually still sees both carriageways, so its count mixes both directions. The data cannot separate directions, so this test does not show that commute direction is absent.

![Opposite-direction camera pairs](images/analysis/B4_direction_pairs.png)

---

## C. What kinds of locations exist?
`src/analysis/an_C_clusters.py` → `data/analysis/an_C_clusters/`

**Method:** each camera is described by the **shape** of its traffic, not its size: weekday relative traffic for each hour 06-21 plus weekend/weekday ratios for morning and afternoon (18 features, standardised). k-means (50 restarts, fixed seed) for k = 2-6, compared by silhouette score. k = 2 and 3 tied (0.190 / 0.189); k = 3 was used because it separates an extra, clearly interpretable group (rule: the largest k within 0.005 of the best score, smallest cluster ≥ 5 cameras). **Silhouette scores are low (~0.19)**: daily patterns form a continuum, so the clusters summarise typical shapes rather than natural types.

![Cluster curves](images/analysis/C1_cluster_curves.png)

| cluster | cameras | morning 07-09h | midday 11-14h | evening 16-18h | night 19-21h | weekend ÷ weekday (morning) | median distance to rail | malls / markets / schools within 500 m (mean) |
|---|---|---|---|---|---|---|---|---|
| **0 "pure commuter"** | 6 | 1.28 | 0.96 | **1.80** | **0.42** | **0.54** | **1,399 m** | 0.0 / 0.2 / 0.8 |
| **1 "evening peak"** | 36 | 1.05 | 1.02 | 1.34 | 0.85 | 0.77 | **394 m** | **1.5** / 1.1 / 1.2 |
| **2 "all-day busy"** | 58 | 1.24 | 1.16 | 1.16 | 0.50 | 0.74 | 534 m | 1.0 / **1.5** / **1.7** |

- **Pure commuter:** Narathiwas Road (Sathon business district, cameras 196, 206) and the Rama 5 / Chitralada government area in Dusit (230, 233, 1063, 1362). Very sharp peaks at 07h (1.8×) and 17h (2.1×), almost empty by 21:00 (0.17×), quiet weekends, no rail station nearby.
- **Evening peak:** mostly Chatuchak, Thon Buri, Huai Khwang and Phaya Thai; closest to rail stations and malls; stays busy in the evening (0.85× at 19-21h).
- **All-day busy:** includes most old-town cameras (Phra Nakhon) and many Chatuchak and Dusit cameras; busy from 07:00 to 17:00 with only mild peaks.

![Cluster map](images/analysis/C2_cluster_map.png)

---

## D. Does rain change traffic?
`src/analysis/an_D_rain.py` → `data/analysis/an_D_rain/`

**Method:** rain falls mostly in the afternoon, so comparing rainy and dry frames directly would mostly compare afternoons with other hours. We compare **the same camera, at the same hour, on the same day type (weekday/weekend)**: log(1 + vehicles) minus its camera-hour-day-type average, regressed on the rain level (light < 2.5 mm/h, moderate < 7.6, heavy ≥ 7.6; hourly Open-Meteo data). 95% CIs from a bootstrap that resamples whole camera-days (700 clusters); a leave-one-day-out check tests stability.

![Rain effect](images/analysis/D1_rain_effect.png)

| rain level | slots | change in vehicles vs dry | 95% CI | daytime only |
|---|---|---|---|---|
| light | 37,035 | -1.7% | -2.6 to -0.8 | +0.6% (-0.4 to +1.5) |
| moderate | 2,867 | 0.0% | -1.7 to +1.7 | +0.8% (-0.9 to +2.6) |
| heavy | 126 | +5.2% | -0.7 to +12.4 | +6.1% (+0.3 to +13.3) |

- **Not robust:** leaving out Saturday or Sunday turns the heavy-rain effect from about +5% to -0.4% / -1.3%. Rain in the previous 3 hours shows no consistent trend (between -1.9% and +1.9% across 5 levels).
- **Interpretation:** we find **no clear change in how crowded roads look** during rain. This does not mean rain has no effect on traffic volume: slower traffic in rain puts more vehicles on screen at once, which could hide fewer trips. Also, the weather data is a model estimate on an ~8 km grid (`WEB_SCRAPING.md`), while Bangkok storms are local, which weakens any effect we could detect.
- **Vehicle mix:** in light and moderate rain the motorcycle share is 0.7-0.8 percentage points lower and the car share slightly higher (same camera and hour), consistent with riders avoiding rain; small.
- **Citizen flooding reports (Traffy):** in slots with a flooding report within 1 km in the previous 2 hours (1,254 slots; 67 cameras have at least one report within 1 km during the week), counts are 3.8% higher than otherwise, consistent with congestion around flooded streets (descriptive, not controlled for rain intensity).
- A possible improvement: an image-based wet-road detector would give rain per camera every 10 minutes instead of an 8 km grid.

---

## E. Vehicle mix
`src/analysis/an_E_mix.py` → `data/analysis/an_E_mix/`

![Vehicle mix by hour](images/analysis/E1_mix_by_hour.png)

| | car | motorcycle | bus | truck |
|---|---|---|---|---|
| whole week | 73.6% | 16.5% | 2.3% | 7.6% |
| day (06:10-18:30) | 72.1% | 17.4% | 2.3% | 8.2% |
| night (19:00-21:00) | 85.7% | 9.2% | 2.2% | 3.0% |

- **Motorcycles** peak in the weekday morning rush (21% at 07:00, 23% at 08:00) and again at 17:00 (19%), and drop at night (~10%). Part of the night drop may be the detector missing riders in the dark, a known weakness.
- **Trucks** peak at midday (11.4% at 10:00) and are lowest in the rush hours (5.5% at 07:00, 6.1% at 17:00), consistent with time restrictions on trucks in inner Bangkok.
- **Between locations**, motorcycle share ranges from ~0% (Borommaratchachonnani elevated road, Phutthamonthon Sai 2 junction, Mahatthai intersection; for the elevated road this fits motorcycles not being allowed there, for the others we did not verify the reason) to 54% at Ratchada-Sutthisan and 50% at Silom-Narathiwas. Median by camera type: intersections 18.9%, roadside 15.2%, footbridges 11.5%.
- **Highest truck share:** the Phutthamonthon Sai 2 junctions on the western edge (31% and 19%) and Ratchaphruek Road (18%).

![Motorcycle share by camera](images/analysis/E2_motorcycle_share_cameras.png)

---

## F. Does the surroundings matter?
`src/analysis/an_F_context.py` → `data/analysis/an_F_context/`

**Method:** for each camera, five traffic measures (morning rush, evening rush, night level, weekend ÷ weekday, motorcycle share) against six surroundings measures from OpenStreetMap (log distance to the nearest rail station; schools, universities, malls, markets, hospitals within 500 m). Spearman rank correlation with 95% CIs from bootstrapping cameras. **30 tests on 100 cameras**: about 1-2 would pass by chance; 7 did.

![Surroundings vs traffic pattern](images/analysis/F1_correlations.png)

| traffic measure | surroundings | Spearman r | 95% CI |
|---|---|---|---|
| morning rush | malls | -0.35 | -0.52 to -0.16 |
| motorcycle share | markets | +0.30 | +0.10 to +0.48 |
| night level | hospitals | +0.24 | +0.05 to +0.42 |
| weekend ÷ weekday | distance to rail | -0.23 | -0.42 to -0.03 |
| night level | malls | +0.23 | +0.04 to +0.41 |
| morning rush | distance to rail | +0.23 | +0.02 to +0.42 |
| night level | distance to rail | -0.23 | -0.41 to -0.03 |

**Reading:** locations far from rail behave like car-commuter roads (stronger morning rush, quieter nights and weekends); locations near rail, malls and hospitals stay busy in the evening and at weekends; markets bring motorcycles. This agrees with the clusters in C. All correlations are moderate and describe association, not cause (e.g. malls and rail stations are often in the same places).

---

## G. Can traffic be forecast a little ahead?
`src/analysis/an_G_forecast.py` → `data/analysis/an_G_forecast/`

**Task:** predict the number of vehicles in a camera's frame **10 minutes, 1 hour and 3 hours ahead**, using only what is known when the forecast is made: recent counts at the camera, the camera's usual level for the target time (from training days only), the same slot yesterday, time of day, weekend flag and rain at the target hour.

**Honest test on unseen later days:** fold 1 trains on Tue 25-Sat 29 and tests on Sun 30; fold 2 trains on Tue 25-Sun 30 and tests on Mon 31. Error = mean absolute error (MAE) in vehicles per frame. Per-frame counts themselves differ from the teacher by ~1.9 vehicles, so part of any error is measurement noise.

**Models**, iterated three times and all reported:
- **v1: gradient boosting** (`HistGradientBoostingRegressor`) on all features. Worse than the baselines. The day of week of each test day never occurs in its training days, and temperature effectively identifies the day, so the model memorises days.
- **v2:** gradient boosting without day of week and temperature, predicting the deviation from the camera's usual level. Also worse: features describing day-specific deviations get **negative** permutation importance, meaning they help on training days but hurt on the new day.
- **v3: blend:** usual level + α × (current count - usual level now), with α fitted on training days. The final design; we stopped here so as not to tune to the two test days.

![Forecast error by horizon](images/analysis/G1_mae_by_horizon.png)

| horizon | blend (v3) | gradient boosting (v2) | last count | same slot yesterday | camera's usual level | fitted α |
|---|---|---|---|---|---|---|
| 10 min | 4.34 | 4.61 | **4.23** | 5.19 | 4.46 | 0.17 |
| 1 hour | **4.48** | 4.80 | 4.91 | 5.20 | 4.50 | 0.07 |
| 3 hours | **4.47** | 4.73 | 5.90 | 5.03 | **4.47** | 0.02 |

*MAE in vehicles per frame, mean of the two folds. Mean count is 12.5 per frame. For hourly averages instead of single frames, the usual-level error is 2.5 vehicles.*

- **Traffic at these cameras is dominated by its daily routine.** One to three hours ahead, nothing beats the camera's usual level for that time of day by more than ~0.5%. The fitted α shows why: how unusual traffic is right now carries some information 10 minutes ahead (0.17), little after an hour (0.07), almost none after 3 hours (0.02).
- **10 minutes ahead, "the last count" is best,** mainly on the Sunday fold, where the weekend usual level is based on a single Saturday.
- **What it means:** a simple forecast from the routine is the right choice here; more data (more weeks, especially weekends) would be needed for machine learning to add value.

![Example 1-hour forecast](images/analysis/G3_example_camera.png)
*Camera 123, Monday 31 Aug. Per-frame counts jump by ±5 vehicles between 10-minute snapshots; forecasts follow the camera's usual curve.*

---

## H. Unusual congestion, checked against citizen reports
`src/analysis/an_H_anomaly.py` → `data/analysis/an_H_anomaly/`

**Method:**
1. **Expected level:** for each camera, 10-minute slot and day type, the **median of the other days of the same type** (the day itself excluded, so an anomaly cannot hide in its own baseline). Observed and expected counts are smoothed over 30 minutes.
2. **Robust score:** z = (observed - expected) ÷ (1.4826 × the camera's median absolute deviation). An **episode** is at least 2 consecutive slots (≥ 20 minutes) with z ≥ 3 (*unusually busy*) or z ≤ -3 (*unusually empty*).
3. **Check against Traffy citizen reports:** is a traffic-jam or flooding report (568 reports) within 500 m and ±60 minutes more likely during busy episodes? Significance by a **permutation test that keeps episodes intact**: each camera's anomaly timeline is shifted by a random offset 2,000 times.

**Result:** 56,847 slots scored; **103 busy episodes at 48 cameras** and 76 empty episodes.

![Reports during anomalies](images/analysis/H1_report_rate.png)

| period | slots | with a nearby traffic-jam/flooding report |
|---|---|---|
| unusually busy | 321 | **5.9%** |
| normal | 56,310 | 1.9% |
| unusually empty | 216 | 0.9% |

- Busy vs normal: **3.2× more likely**, permutation **p = 0.008** (in 95% of the shifted timelines the ratio stays below 2.3). A slot-by-slot shuffle would give p = 0.0005, but it ignores that anomalies come in runs.
- **Most anomalies are not reported:** only 7 of the 103 busy episodes had a report nearby. The cameras detect much more unusual congestion than citizens report, which is what makes camera-based monitoring useful.
- **When:** busy episodes cluster in the evening rush (16:00-18:59: 43 of 103), when roads are already near capacity. By weather: 66 in light rain, 35 dry, 2 moderate rain (light rain covers 61% of all slots, so this is not a rain effect).
- **Visual check:** the frames at the peaks of the strongest episodes show genuine queues compared with the same time on another day.

![Strongest anomaly](images/analysis/H2_top_anomaly_timeline.png)
*Camera 170 (Phahon Yothin), Thursday 27 Aug: the 30-minute average rises far above the other days around 18:00 (shaded). A citizen traffic-jam/flooding report was filed nearby within the hour.*

![Top busy anomalies](images/analysis/H3_top_busy_episodes.png)
*Each pair: the frame at the peak of a busy anomaly (left) and the same time on another day (right).*

---

## Limitations
1. **One week**, one weekend, one season (rainy). Day-to-day patterns may differ in other weeks.
2. **Counts are snapshots** of crowding, not flow; slower traffic raises counts.
3. **Directions are mixed**: cameras see both carriageways, so inbound/outbound cannot be separated.
4. **Weather is a model estimate on an 8 km grid**; local storms are missed.
5. **Count errors**: motorcycles at night may be undercounted; bus/truck are the least reliable classes; ~50 corrupted frames counted as nearly empty (`VEHICLE_COUNTING.md`).
6. **100 cameras** limit the camera-level analyses (C, F); several tests were run, so single correlations should be read with care.
7. **Forecasting (G)** was tested on only two days, and the weekend baseline rests on a single other weekend day.
8. **Traffy reports (H)** are sparse (568 traffic-jam/flooding reports in the week), keyword-categorised (~80% precision), and may be filed late; the anomaly check is supportive evidence, not a full validation.

## How to rerun
From `dsde_project/src/analysis/` (CPU only, each script runs in seconds to ~2 minutes; C must run before E):
```bash
P=../../../myenv-macos/bin/python
$P an_A_temporal.py; $P an_B_spatial.py; $P an_C_clusters.py; $P an_D_rain.py; $P an_E_mix.py; $P an_F_context.py
$P an_G_forecast.py; $P an_H_anomaly.py
```
Each writes charts (`.png`), tables (`.csv`) and `findings.json` to `data/analysis/<analysis>/`.
