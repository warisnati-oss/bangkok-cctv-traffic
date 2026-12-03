# Analysis: Bangkok Traffic Patterns (25-31 Aug 2026)

This document reports the data-science analyses (A-F and H) on the final analysis table `data/processed/slot_analysis.parquet`: 63,000 camera × 10-minute slots, of which 60,467 have vehicle counts, joined with weather, time and camera surroundings.

## How to read the numbers

- **A count is a snapshot**: the vehicles visible on one frame every 10 minutes. It measures **how crowded** the camera's stretch of road is, not how many vehicles pass per hour (flow). If traffic slows down, more vehicles are on screen at once.
- **Every camera sees a different stretch of road**, so raw counts are not comparable between cameras. Most analyses use the **relative traffic index**: a frame's count divided by that camera's average over the week (1.0 = the camera's normal level, 1.4 = 40% busier than normal). City-wide figures average the index over cameras, so every camera weighs the same.
- Counts come from our trained model (`VEHICLE_COUNTING.md`); per-frame counts are noisy (±1.9 vehicles against the teacher), but averages over many frames are stable. In a sample check by Claude (a multimodal LLM), not true accuracy and not exactly repeatable on 24 test frames (vc_e07), the model almost never boxes a non-vehicle but **misses about 1 vehicle in 5** (mostly parked, distant or night-time motorcycles), more at night (~25%) than by day (~11-16%). Because every analysis compares a camera with itself, a constant undercount cancels out; the day-night difference does not, so drops from evening to night are somewhat overstated. The headline findings stay the same when the count threshold is changed (vc_e07).
- **One week of data:** only one weekend and seven days of weather. Results describe this week; they are evidence, not proof of general rules.

## Key findings

1. **Two weekday rush hours, and the evening is bigger:** a morning peak at **07:40** (30% above normal) and an evening peak at **17:20** (45% above normal). 46% of cameras have their busiest hour at 16:00-18:00, 34% at 07:00-09:00.
2. **Weekend mornings are half as busy:** 06:00-09:00 traffic at weekends is **56%** of weekday levels; by midday (11:00-14:00) weekends catch up (97%). Saturday and Sunday are the quietest days (0.91 and 0.85 vs 1.01-1.11 on weekdays).
3. **The evening rush is strongest on the commuter corridors:** Phahon Yothin / Vibhavadi in the north and Narathiwas Road in the Sathon business district (up to 2.4× normal at 16:30-18:30). The **old town** (Phra Nakhon, Khlong San) has the mildest rush and is the only area where the morning is busier than the evening.
4. **Three typical daily patterns** (clustering of 100 cameras): *pure commuter* (6 cameras, extreme 07h and 17h peaks, empty nights and weekends, far from rail), *evening peak* (36, closest to rail stations and malls, busy into the night), *all-day busy* (58, mild peaks, most schools and markets). Patterns form a continuum, so these are typical shapes, not sharp categories.
5. **No clear effect of rain on how full roads are:** with the same camera, hour and day type compared, vehicles cover about 15% of the road whether dry (15.2%), in light rain (15.2%) or moderate rain (15.4%). Heavy rain gives 16.4%, but from only 126 frames (102 of them one Saturday midday), so it is uncertain; counting vehicles instead gives the same answer. In light/moderate rain the motorcycle share falls by ~0.7 percentage points.
6. **Vehicle mix:** cars 74%, motorcycles 16%, trucks 8%, buses 2%. Motorcycles peak in the morning rush (23% at 08:00); trucks peak at midday (11% at 10:00) and dip in the rush hours (5-6%). Motorcycle share ranges from **~0% at three cameras (including an elevated road)** to **54% at the Ratchada-Sutthisan intersection**.
7. **Surroundings matter moderately:** more malls nearby → weaker morning rush (Spearman -0.35) and busier nights; more markets → more motorcycles (+0.30); farther from rail → stronger morning rush, quieter nights and weekends (±0.23). Associations, not causes.
8. **Unusual congestion detected from the cameras matches citizen reports:** during automatically detected "unusually busy" periods (103 episodes at 48 cameras), a Traffy traffic-jam or flooding report within 500 m and ±1 hour is **3.2× more likely** than at normal times (5.9% vs 1.9% of slots, p = 0.008). Most anomalies (96 of 103) had no report, so the cameras see far more congestion than citizens report.
9. **Unusual congestion is almost always local:** 77 of 90 busy episodes with an imaged neighbour stay at one camera, and only 17 of 411 nearby cameras were busy at the same time, mostly other views of the same intersection or within 500 m by road. Far-apart cameras are also busy together more often than chance (shared causes such as storms), so spreading cannot be concluded (road graph from OpenStreetMap, networkx). Cameras on the most-used roads (betweenness) do not have more episodes.
10. **Complaint hotspots are not where the cameras see congestion:** Traffy traffic-jam reports concentrate in the centre (Ramkhamhaeng-Rama 9, Henri Dunant, Sam Yan, Silom-Naradhiwas), but how often a camera is unusually busy does not follow the complaint density (Spearman -0.16, p = 0.15, 81 sites; same at 0.5 and 2 km). 12 sites that are often unusually busy get few jam complaints, e.g. Vajira Intersection and Ratchadaphisek Road at the Criminal Court.
11. **Occupancy (how full the road is) confirms the congestion results:** in 69 of 91 unusual congestion episodes the road is among the city's fullest quarter, and 8 roads (e.g. Buk Khalo, Sam Yan, Ratchada-Ratchaphruek) are full every evening without being busier than their own normal, a jam the camera-relative measures miss. Jam complaints do not follow full roads (Spearman +0.06).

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

**Same estimator on occupancy** (vc_e12: share of the road area covered by vehicles, y = log(0.01 + occupancy); added
3 Dec 2026 because the dashboard answers "is the road busier?" with occupancy; `rain_effect_occupancy.csv`). Dry mean
occupancy 15.2%.

| rain level | change in occupancy vs dry | 95% CI | shown on the dry mean | leave out Sat / Sun |
|---|---|---|---|---|
| light | 0.0% | -1.2 to +1.1 | 15.2% | -1.9% / -2.4% |
| moderate | +1.5% | -0.8 to +4.1 | 15.4% | -1.7% / -2.3% |
| heavy | +8.3% | -1.3 to +17.2 | 16.4% | +3.9% / +1.1% |

Occupancy rises a little more than counts at every rain level (slower, closer queues cover more road), but the answer is
the same: no clear change, and the heavy-rain estimate rests on one Saturday midday (102 of 126 heavy-rain frames).
The dashboard shows the occupancy version; the count version below is kept for comparison and the vehicle mix.

- **Not robust:** leaving out Saturday or Sunday turns the heavy-rain effect on counts from about +5% to -0.4% / -1.3%. Rain in the previous 3 hours shows no consistent trend (between -1.9% and +1.9% across 5 levels).
- **Interpretation:** we find **no clear change in how crowded roads look** during rain. This does not mean rain has no effect on traffic volume: slower traffic in rain puts more vehicles on screen at once, which could hide fewer trips. Also, the weather data is a model estimate on an ~8 km grid (`WEB_SCRAPING.md`), while Bangkok storms are local, which weakens any effect we could detect.
- **Vehicle mix:** in light and moderate rain the motorcycle share is 0.7-0.8 percentage points lower and the car share slightly higher (same camera and hour), consistent with riders avoiding rain; small.
- **Citizen flooding reports (Traffy):** in slots with a flooding report within 1 km in the previous 2 hours (1,254 slots; 67 cameras have at least one report within 1 km during the week), counts are 3.8% higher than otherwise, consistent with congestion around flooded streets (descriptive, not controlled for rain intensity).
- **Rain seen in the images instead (wet road, `IMAGE_FEATURES.md` vc_e10-vc_e11):** a zero-shot image model, compared with each camera's own baseline, calls one frame per camera per hour wet or dry (10,090 frames, 13% wet). It sees a few sharp, city-wide rain events (Sat 29 from 13:00, Sun 30 and Mon 31 from 15:00-17:00, and short ones on Tue 25 and Fri 28 evening), while the weather model spreads light rain over every day: only 19% of its "light rain" hours look wet, and its 10 mm on Thu 27 does not show in the images at all.
  - Same camera, hour and day type, **wet road vs dry: -7.3% vehicles** (95% CI -9.5 to -4.8; daytime only -4.5%, -6.9 to -2.0); motorcycle share 1.7 percentage points lower.
  - **Not a clean traffic effect:** the counting model misses about 5 percentage points more vehicles in rain (vc_e07: recall 0.83 in daytime rain vs 0.88 dry), which alone could explain most of the drop. Leaving out Mon 31 shrinks it to -1.0%, and the wet hours are mostly three afternoons (two of them a weekend). So: the images confirm the rain, but whether rain changes traffic stays open.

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
- **Visual check (by Claude, a multimodal LLM):** the frames at the peaks of the strongest episodes show genuine queues compared with the same time on another day.

![Strongest anomaly](images/analysis/H2_top_anomaly_timeline.png)
*Camera 170 (Phahon Yothin), Thursday 27 Aug: the 30-minute average rises far above the other days around 18:00 (shaded). A citizen traffic-jam/flooding report was filed nearby within the hour.*

![Top busy anomalies](images/analysis/H3_top_busy_episodes.png)
*Each pair: the frame at the peak of a busy anomaly (left) and the same time on another day (right).*

## I. The cameras as a network: does unusual congestion spread?
`src/analysis/an_I_network.py` → `data/analysis/an_I_network/` (road data: `src/scrape/scrape_roads.py`, see `WEB_SCRAPING.md` source 6)

**Why:** analysis H looks at one camera at a time. If a camera is unusually busy, is it a problem at that spot (a breakdown, a car parked in a lane) or a jam along the road that nearby cameras see too? The answer changes what the city should do with an alert.

**Method:**
1. **Road graph** (networkx): 2,006 km of surface roads from OpenStreetMap (motorways left out, because BMA cameras film the street below), 57,524 nodes. Each camera is snapped to the nearest road node, preferring the road named in the camera's location within 60 m: median 6 m away, at most 46 m, and the road name matches for all 57 cameras that have one. **Road distance** between cameras = shortest path along the roads.
2. **Neighbours:** 22 camera pairs are within 500 m by road, 83 within 1 km, 185 within 1.5 km (cameras of the same intersection excluded; 21 such same-site pairs are shown separately). Every pair within 1 km in a straight line is also within 3 km by road.
3. **Spread test:** for each of the 103 busy episodes of H, is a neighbour also unusually busy (any slot with z ≥ 3) in the same window, widened by 10 minutes each side? **Chance level:** the same episode at a random day and start time, 1,000 times. **Reference:** cameras more than 5 km away at the same moments, because some moments are busy across the whole city without any spread.
4. **Betweenness** on the road graph (share of shortest paths passing the camera, from 400 random start nodes), compared with how often a camera has busy episodes.
5. **Correlation graph:** residual = smoothed count minus the expected count of H (each camera's normal day shape removed). The top 5% most correlated camera pairs (r ≥ 0.23) become edges; **Louvain communities** are compared with districts and with the clusters of C, and the graph with random graphs of the same size.

![Spread by distance](images/analysis/I2_spread_by_distance.png)

| nearby cameras | windows | also unusually busy | at random times | × chance | p |
|---|---|---|---|---|---|
| same intersection (other views) | 36 | **11.1%** | 3.0% | 3.7 | 0.013 |
| 0-500 m by road | 33 | **12.1%** | 1.7% | 7.3 | 0.006 |
| 500-1,000 m | 124 | 3.2% | 2.1% | 1.6 | 0.24 |
| 1,000-1,500 m | 218 | 2.3% | 1.8% | 1.2 | 0.34 |
| 1,500-3,000 m | 857 | 4.7% | 2.1% | 2.2 | 0.001 |
| reference: > 5 km away | 6,313 | 3.3% | 2.3% | 1.4 | 0.001 |

**Results:**
- **Unusual congestion stays local.** Of the 90 busy episodes with a working neighbour within 1.5 km, **77 (86%) were seen by that camera only**; 13 reached a neighbour (13 episodes had no neighbour with images).
- **When it spreads, it reaches about 500 m.** Cameras within 500 m by road, or at the same intersection, are unusually busy at the same time **3-4× as often as cameras more than 5 km away** (12% vs 3.3%). From 500 m on, the share is no higher than for far cameras, except a small excess at 1.5-3 km (4.7% vs 3.3%) that was not tested further.
- Busy moments are partly city-wide: even cameras > 5 km apart are busy together 1.4× more often than chance.
- **Betweenness does not predict trouble:** cameras on the roads that most shortest paths use (top: S.A.B. Intersection, Phetchaburi Road at Dishongsaram Temple, Ban Khaek) do not have more busy episodes (Spearman -0.03, p = 0.79).
- **Day-to-day ups and downs are not shared by neighbourhood:** residual correlation is weak (median r = 0.06; 0.15 within 500 m, ~0.06 beyond 1 km; Mantel test of distance vs correlation p = 0.10). The correlation graph is clustered (clustering 0.25 vs 0.05 in random graphs of the same size, similar path length: a small-world shape), but its 7 communities are spread across the city (mean 6.1 km apart inside a community vs 6.7 km for any pair) and match neither districts (adjusted Rand 0.04) nor the clusters of C (0.05).

**What it means:** an alert from one camera is about **that spot and the next few hundred metres**, not a whole corridor. The cameras within 500 m by road are the ones to check; farther cameras add little. One week and 103 episodes are few, so the band estimates are rough (33-36 windows in the closest bands).

![Road neighbours](images/analysis/I1_road_neighbours.png)
*Road neighbours within 1.5 km (lines), colour = betweenness, size = number of busy episodes.*

![Correlation communities](images/analysis/I3_correlation_communities.png)
*Cameras joined when their unusual ups and downs correlate (top 5% of pairs); colour = Louvain community. The communities are not neighbourhoods.*

**Reading (3 Dec 2026):** the spreading evidence is weak and the dashboard no longer claims it. 77 of 90 episodes stay
at one camera; only 17 of 411 neighbour windows were also busy (4 on the same intersection, 8 within 500 m by road).
The within-500 m excess over chance rests on about 8 cameras, same-intersection cameras film the same road, and cameras
over 5 km away are also busy together more often than chance, so citywide shared causes (storms) are mixed in. The
supported result is "almost always local".
---

## J. Do complaint hotspots match measured congestion?
`src/analysis/an_J_complaints.py` → `data/analysis/an_J_complaints/` (needs B and H)

**Question:** H showed that unusual congestion *at a given time* is more often reported. Here the question is *where*: are the places people complain about most the places where the cameras see the most congestion? If they are, complaints could stand in for cameras; if not, each shows something the other misses.

**Method:**
1. **Complaint density (kernel density estimation, course Week 13):** sklearn `KernelDensity`, Gaussian kernel, haversine distance, **1 km bandwidth** (0.5 and 2 km as a sensitivity check). Read off at each camera as reports per km² over the week, for traffic-jam reports (370), flooding reports (198) and all other categories (6,675, a baseline for "how much people report here"). **Jam share** = jam density ÷ (jam + other density). Self-check: the density summed over a wide grid gives back the number of reports (1.002).
2. **Camera-measured congestion**, each camera compared with itself: share of 10-minute slots flagged *unusually busy* by H, number of busy episodes (H), weekday evening rush vs the camera's own average (B), and raw vehicles per frame (depends on how much road the camera sees, reference only).
3. **Spearman correlation at site level:** cameras of one intersection share the same complaint density, so they are averaged first (81 sites). 16 correlations at 1 km, 48 with the sensitivity check: with that many tests, only p well below 0.01 would stand out.

![Complaint density vs busy cameras](images/analysis/J1_complaint_density_vs_busy.png)

| complaint density (1 km) | unusually busy share | busy episodes | evening rush | raw vehicles per frame |
|---|---|---|---|---|
| traffic-jam reports | -0.16 (p 0.15) | -0.05 (0.63) | -0.18 (0.11) | +0.22 (0.049) |
| jam share of all reports | -0.13 (0.24) | -0.08 (0.48) | +0.03 (0.79) | +0.28 (0.012) |
| flooding reports | -0.15 (0.20) | -0.12 (0.30) | -0.27 (0.016) | +0.03 (0.80) |
| all other reports | -0.12 (0.31) | -0.03 (0.78) | -0.30 (0.007) | +0.05 (0.67) |

**Results:**
- **Jam complaints do not mark the congested places.** Where traffic-jam reports are densest (Ramkhamhaeng-Rama 9 Intersection, 3.5 reports per km²; Henri Dunant; Sam Yan; Silom-Naradhiwas; South Sathorn at Soi Convent), cameras are not more often unusually busy; the correlation is slightly negative and not significant at any bandwidth.
- **Places that disagree** (top quarter of one measure, bottom half of the other):
  - *often unusually busy, few complaints* (12 sites): Vajira Intersection (5.5% of slots busy), Ratchadaphisek Road at the Criminal Court (9 episodes), Narathiwas Soi 20, Phahon Yothin Road at Chatuchak Park (7 episodes), Rama 5 Road opposite Chitralada Palace;
  - *many complaints, camera normal* (12 sites): Silom-Naradhiwas, South Sathorn at Soi Convent, Mit Samphan, Lang Suan, Rajavithi Soi 6;
  - *both high* (4 sites): Henri Dunant, Ratchaprarop Soi 3, Phetchaburi Road at Dishongsaram Temple, Phayathai Road at Triamudomsuksa School.
- **Where people report a lot of anything, the evening rush is flatter** (all other reports -0.30, flooding -0.27). It holds for every report type, so it reflects where people are and report, not traffic jams.
- Jam complaints come more often from places where the camera sees many vehicles (+0.22, jam share +0.28). Raw counts depend on the camera view and these p values would not survive the number of tests, so this is a hint only.
- Only 34% of jam reports are within 1 km of a camera: most complaints come from roads the cameras do not cover.

**What it means:** complaints show where people notice and report problems, not where congestion is unusual. BMA should not rank intersections by complaints alone: the 12 busy sites with few complaints would be missed, and the cameras cover them. The reverse also holds: most jam reports come from places without a camera.

![Correlations](images/analysis/J2_correlations.png)


**What jam reports are about** (added 3 Dec 2026, `jam_topics.csv`): keyword topics in the text of the 370 jam reports
(one report can have several). Keywords tuned on a sample check by Claude (multimodal LLM, not ground truth, not
exactly repeatable) of 40 reports; an accident topic was dropped (mostly "could cause an accident").

| topic | reports |
|---|---|
| only says it is jammed, no cause | 171 |
| parked vehicles blocking | 115 |
| traffic signals | 56 |
| buses, taxis, motorbike taxis, tuk-tuks | 27 |
| road works | 27 |
| street vendors, markets | 25 |
| breaking rules, wrong way | 15 |

Almost half name no cause; of those that do, blocking parking leads, then signals: causes a count of vehicles cannot
show. 316 distinct texts of 370 (some people resend the same report daily).
---

## K. How full is the road?
`src/analysis/an_K_occupancy.py` → `data/analysis/an_K_occupancy/` (needs B, H, J and the vc_e12 road areas)

**Question:** the analyses above compare each camera with its own normal. That has two blind spots: a road jammed every evening never looks *unusual*, and a count cannot be compared across cameras that see different amounts of road (30 vehicles on a side street is a jam, on 8 lanes it is not). **Occupancy** = share of the camera's road area covered by vehicles, near 1 when the road is full whatever its width. It is measured from the saved vehicle boxes, with each camera's road area from a road segmentation model (`IMAGE_FEATURES.md`, vc_e09 and vc_e12).

**Method:** daytime frames only (50,000 frames, 100 cameras); a vehicle covers the lower half of its box. Across the city the median daytime frame has **13%** of its road covered; the top quarter starts at **22%** ("really full" below).
1. **Evening rush (B):** weekday 16:30-18:30 occupancy per camera, next to vehicles per frame and the camera's evening rise over its own average.
2. **Unusual congestion (H):** for each busy episode, the mean occupancy during it, ranked among all daytime frames of the city and of that camera.
3. **Complaints (J):** Spearman of jam-report density (1 km) with occupancy at the same 81 sites as J.

![Evening count vs occupancy](images/analysis/K1_evening_count_vs_occupancy.png)

**Results:**
- **Many vehicles is not the same as a full road.** Evening occupancy and vehicles per frame are related (Spearman 0.65) but only 15 of the 25 fullest roads are also among the 25 with the most vehicles. Fullest in the evening: Gesagomon Intersection (49% of the road covered with 18 vehicles), Thiam Ruam Mit Road at the police box (47%, 40 vehicles), Buk Khalo Intersection (46%), Mahai Sawan Road (42%), Ratchada-Lat Phrao (40% with 15 vehicles).
- **Jams the camera-relative measures miss:** 8 cameras are among the fullest quarter in the evening but their evening is no busier than their own normal (rise at or below the median, 1.27): Buk Khalo, Ratchada-Ratchaphruek, Sam Yan, Phra Athit Road, Ratchada-Sutthisan, Rajavithi Soi 6, Ban Khaek and Wat Suwan. Their normal level is already high, so B and H, which compare a camera with its own normal, rank them low.
- **Unusual congestion is real congestion:** in **69 of 91** busy episodes (with an occupancy value) the road is in the city's top quarter of fullness; the median episode ranks at 86% for the city and 94% for its own camera. So H's episodes are mostly roads that are actually full, not only more vehicles than usual on an empty road. The top-quarter cut (22%) is a convention; with other cuts: above the city median (13%) 86 of 91, top third (18%) 79, top tenth (34%) 35.

![Episode occupancy](images/analysis/K2_episode_occupancy_rank.png)

- **Complaints do not follow full roads either:** jam-report density vs evening occupancy +0.06 (p 0.57), vs daytime occupancy +0.04 (0.71), while vs raw vehicles per frame it stays +0.22 (0.049). Jam complaints are somewhat more common along roads that carry many vehicles, not where the road is fullest. Two of the eight "full every day" roads are complaint hotspots (Sam Yan, Rajavithi Soi 6), the others are not.

**What it means:** occupancy strengthens the congestion results: the unusual episodes are real jams, and it adds a second list, roads full every evening, that comparing a camera with itself cannot find. It also rules out the simplest explanation of J: complaints are not simply following the roads that are full.

**Limits:** occupancy is measured in the image, so far road counts as much as near road; boxes from the counting model miss about 1 vehicle in 5 (more for small, far vehicles); daytime only.

---

## Limitations
1. **One week**, one weekend, one season (rainy). Day-to-day patterns may differ in other weeks.
2. **Counts are snapshots** of crowding, not flow; slower traffic raises counts.
3. **Directions are mixed**: cameras see both carriageways, so inbound/outbound cannot be separated.
4. **Weather is a model estimate on an 8 km grid**; local storms are missed.
5. **Count errors**: the model misses about 1 vehicle in 5, more at night than by day, so the fall in traffic after dark is somewhat overstated (corrected for the audit's rates, 19:00 is roughly 35% rather than 45% below the evening peak; the audit has only 24 frames); bus/truck are the least reliable classes; ~50 corrupted frames counted as nearly empty (`VEHICLE_COUNTING.md`, vc_e06-vc_e07).
6. **100 cameras** limit the camera-level analyses (C, F); several tests were run, so single correlations should be read with care.
7. **Traffy reports (H)** are sparse (568 traffic-jam/flooding reports in the week), keyword-categorised (~80% precision), and may be filed late; the anomaly check is supportive evidence, not a full validation.
8. **Network (I):** road distance assumes cameras sit on the road they film and ignores direction; 103 episodes give only ~35 windows in the closest bands.
9. **Complaint density (J):** one week of reports, keyword-categorised; the bandwidth sets how far a report counts (results checked at 0.5, 1 and 2 km); site-level correlations across 81 sites.
10. **Occupancy (K)** is measured in the image (far road weighs as much as near road), daytime only, and depends on the road segmentation model; a sample check by Claude (not ground truth) of 15 of its road areas found visible errors in 3 (`IMAGE_FEATURES.md`, vc_e12).

## How to rerun
From `dsde_project/src/analysis/` (CPU only, each script runs in seconds to ~2 minutes; C must run before E):
```bash
P=../../../myenv-macos/bin/python
$P an_A_temporal.py; $P an_B_spatial.py; $P an_C_clusters.py; $P an_D_rain.py; $P an_E_mix.py; $P an_F_context.py
$P an_H_anomaly.py; $P an_I_network.py; $P an_J_complaints.py   # I and J need H's slot_scores.parquet
$P an_K_occupancy.py   # needs B, H, J and the vc_e12 road areas
```
Each writes charts (`.png`), tables (`.csv`) and `findings.json` to `data/analysis/<analysis>/`.
