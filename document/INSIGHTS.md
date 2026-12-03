# Insights: Bangkok Traffic from 100 CCTV Cameras (25-31 Aug 2026)

What we learned from counting the vehicles in 60,467 CCTV frames, in plain language. Numbers describe this one week;
the method behind each is in [ANALYSIS.md](pipeline_info/ANALYSIS.md) and the dashboard
(https://bkk-cctv-traffic.streamlit.app).

**How to read them:** a count is the number of vehicles visible in one frame, so it measures how crowded a road
looks, not speed or vehicles per hour. Every camera sees a different stretch of road, so each camera is compared with
its own average, and every camera counts equally in city-wide figures.

## 1. When to travel

| | Finding | What it means |
|---|---|---|
| Weekday evening | Roads are fullest at **16:30-18:30**, worst around 17:00, the fullest time of the whole week. After **19:30** roads are clearly emptier | Leave before 16:30 or after 19:30 |
| Weekday morning | Full at **07:30-08:30**, a smaller peak than the evening | Leave before 07:00, or after 09:00 |
| Weekends | No morning rush; roads are full from **10:30 to 18:30** (both weekend afternoons of this week had storms) | Go before 10:30; midday is the weekend's rush hour |
| Night | After 19:30 roads are light almost everywhere, every day | |

Times use how full the road is (share of the road in frame covered by vehicles, each camera against its own weekly average, every camera weighted equally), as on the dashboard. Every weekday shows the same busy hours (around 07:30-08:30 and 16:30-18:30), so the advice is about a routine, not
one particular day.

## 2. Where traffic builds up

- **The evening rush is strongest on commuter roads:** Narathiwas Ratchanakharin (in front of Makro, 2.4× its normal
  level at 16:30-18:30), Phahon Yothin near Nawati Somdet Ya Hospital (2.2×) and Vibhavadi Rangsit in front of PTT (2.2×).
- **The old town is the mildest:** Phra Nakhon and Khlong San have the weakest rush, and are the only areas where
  the morning is busier than the evening.
- **Most places are busy all day, not only at rush hour.** The cameras fall into three daily patterns: 58 all-day busy,
  36 evening peak (closest to rail stations and malls, busy into the night) and only 6 pure commuter roads with sharp
  morning and evening peaks and empty weekends.
- **Many vehicles is not the same as a full road.** Measured as the share of the road covered by vehicles, the fullest
  roads in the evening are Gesagomon Intersection (half the road covered with only 18 vehicles), Thiam Ruam Mit Road and
  Buk Khalo Intersection. 8 roads, e.g. Buk Khalo, Sam Yan and Ratchada-Ratchaphruek, are full every evening but no
  busier than their own normal, so comparing a camera with itself does not flag them.

## 3. What is on the road

- Cars 74%, motorcycles 16%, trucks 8%, buses 2%.
- Motorcycles peak in the morning rush (23% at 08:00); trucks at midday (11% at 10:00) and they avoid the rush hours.
- The mix varies a lot by place: at the Ratchada-Sutthisan and Silom-Narathiwas intersections **more than half** of
  the vehicles are motorcycles; on an elevated road almost none.

## 4. Rain barely changes how crowded roads look

- At the same camera, hour and day type, light and moderate rain leave the road as full as when dry (vehicles cover
  about 15% of the road in frame either way). Heavy rain: **16.4% instead of 15.2%** of the road covered, uncertain
  (only 126 frames of heavy rain, 102 of them one Saturday midday). Counting vehicles instead gives the same answer
  (heavy rain +0.6 vehicles per frame, also uncertain).
- Rain seen in the camera images (wet road) is much sharper than the weather model: a few city-wide afternoon storms
  (Sat-Mon) instead of drizzle every day. With a wet road the count is about 7% lower, but the counting model also misses
  more vehicles in rain, so this does not show that fewer people travel.
- Rain and citizen flooding reports rise and fall together day by day (r = 0.73): two independent sources agree.
- Why so little effect: fewer trips and slower driving pull in opposite directions in a snapshot count, and the
  weather data (~8 km grid) misses local storms.

## 5. Unusual congestion: cameras see what nobody reports

- "Unusual congestion" = clearly more vehicles than at the same time on other days, for at least 20 minutes
  (e.g. a crash, a breakdown, flooding, an event). We found **103 episodes at 48 cameras** in 7 days.
- **What an episode does:** the count jumps from about **9 to 21 vehicles (2.4×)** and lasts about **30 minutes**
  (8% last an hour or more). 78 of 103 reach the "very busy" level. Half happen in rush hours, most often at 17:00, when the road
  is already full.
- **They are real events:** during episodes a citizen traffic-jam or flooding report on Traffy Fondue within 500 m is
  **3× more likely** than at other times (not chance: p = 0.008). Reported episodes are heavier (+183% vs +136%).
- **The road is really full:** in 69 of 91 episodes the road is among the fullest quarter of the city's daytime frames,
  so an episode is a real jam, not only more vehicles than usual on an empty road.
- **But 96 of 103 episodes were never reported.** Automatic detection from existing cameras could flag incidents for
  the city long before, or without, a citizen report.
- **Almost always local:** 77 of 90 episodes (with an imaged neighbour) stay at one camera; only 17 of 411 nearby
  cameras were busy at the same time, mostly other views of the same intersection or within 500 m. That is too few to
  say congestion spreads (shared causes such as storms also make far-apart cameras busy together), so an alert is
  about that spot.
- **Complaints point to different places:** traffic-jam reports cluster in the centre (Ramkhamhaeng-Rama 9, Henri Dunant,
  Sam Yan, Silom), but the places the cameras see unusually busy most often are not the ones with the most complaints.
  12 often-busy sites get few complaints (e.g. Vajira Intersection, Ratchadaphisek Road at the Criminal Court).
  Ranking intersections by complaints alone would miss them.

## Who can use this

- **Commuters:** on weekday evenings leave before 16:30 or after 19:30, in the morning before 07:00; at weekends go before 10:30.
- **The city (BMA):** the existing CCTV network can count traffic and detect unusual congestion automatically; most
  of what it detects is never reported by citizens, and almost all of it is local (one spot). The commuter corridors in section 2 are the first places to look at
  for evening traffic measures.

## Limits

- One week in August (rainy season), with one weekend and no public holidays; results describe this week.
- One frame every 10 minutes: counts show crowding, not speed or flow.
- Counts come from our model trained on automatic labels (no hand labels). In a sample check by Claude (a multimodal LLM), not true accuracy and not exactly repeatable, it almost never counts
  something that is not a vehicle but misses about 1 vehicle in 5 (parked, distant, night-time motorcycles).
  Comparisons of each camera with itself are not affected, and the findings stay the same when the model's
  threshold is changed. The exception is day against night: the model misses more at night, so vehicle counts
  after dark are somewhat low and a day-night comparison of counts overstates the drop. Buses and trucks are the
  least reliable classes.
- Weather is a model estimate on an ~8 km grid; Traffy reports are few and often filed late.
