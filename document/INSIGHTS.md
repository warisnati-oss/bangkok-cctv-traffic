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
| Weekday evening | The busiest time of the whole week is **17:00-17:30**. After 18:30 traffic falls fast: **32% lower at 18:30, 45% lower at 19:00** | Leaving at 19:00 instead of 17:00 means at least a third fewer vehicles on the road (the model misses more after dark, see Limits) |
| Weekday morning | The morning peak (07:30) is smaller than the evening one. **06:30 has 23% fewer vehicles**, after 09:00 12% fewer | Leave before 07:00 |
| Weekends | Busiest at **11:00-14:30, not in the evening**. 07:00 has 51% fewer vehicles than the weekend peak, and the weekend peak is 21% below the weekday peak | Go out early; midday is the weekend's rush hour |
| Night | After 19:00 roads are light almost everywhere, every day | |

Every weekday shows the same busy hours (around 07:00-08:00 and 16:00-18:00), so the advice is about a routine, not
one particular day.

## 2. Where traffic builds up

- **The evening rush is strongest on commuter roads:** Narathiwas Ratchanakharin (in front of Makro, 2.4× its normal
  level at 16:30-18:30), Phahon Yothin near Nawati Somdet Ya Hospital (2.2×) and Vibhavadi Rangsit in front of PTT (2.2×).
- **The old town is the mildest:** Phra Nakhon and Khlong San have the weakest rush, and are the only areas where
  the morning is busier than the evening.
- **Most places are busy all day, not only at rush hour.** The cameras fall into three daily patterns: 58 all-day busy,
  36 evening peak (closest to rail stations and malls, busy into the night) and only 6 pure commuter roads with sharp
  morning and evening peaks and empty weekends.

## 3. What is on the road

- Cars 74%, motorcycles 16%, trucks 8%, buses 2%.
- Motorcycles peak in the morning rush (23% at 08:00); trucks at midday (11% at 10:00) and they avoid the rush hours.
- The mix varies a lot by place: at the Ratchada-Sutthisan and Silom-Narathiwas intersections **more than half** of
  the vehicles are motorcycles; on an elevated road almost none.

## 4. Rain barely changes how crowded roads look

- At the same camera, hour and day type, light and moderate rain leave the count unchanged (-2% to 0%). Heavy rain
  adds about **5% (+0.6 vehicles per frame)**, and that estimate is uncertain (only 126 frames of heavy rain).
- Rain and citizen flooding reports rise and fall together day by day (r = 0.74): two independent sources agree.
- Why so little effect: fewer trips and slower driving pull in opposite directions in a snapshot count, and the
  weather data (~8 km grid) misses local storms.

## 5. Unusual congestion: cameras see what nobody reports

- "Unusual congestion" = clearly more vehicles than at the same time on other days, for at least 20 minutes
  (e.g. a crash, a breakdown, flooding, an event). We found **103 episodes at 48 cameras** in 7 days.
- **What an episode does:** the count jumps from about **9 to 21 vehicles (2.4×)** and lasts about **30 minutes**
  (8% last an hour or more). 84% reach the "very busy" level. Half happen in rush hours, most often at 17:00, when the road
  is already full.
- **They are real events:** during episodes a citizen traffic-jam or flooding report on Traffy Fondue within 500 m is
  **3× more likely** than at other times (not chance: p = 0.008). Reported episodes are heavier (+183% vs +136%).
- **But 96 of 103 episodes were never reported.** Automatic detection from existing cameras could flag incidents for
  the city long before, or without, a citizen report.

## Who can use this

- **Commuters:** shift evening trips to after 18:30-19:00 and morning trips to before 07:00; on weekends avoid midday.
- **The city (BMA):** the existing CCTV network can count traffic and detect unusual congestion automatically; most
  of what it detects is never reported by citizens. The commuter corridors in section 2 are the first places to look at
  for evening traffic measures.

## Limits

- One week in August (rainy season), with one weekend and no public holidays; results describe this week.
- One frame every 10 minutes: counts show crowding, not speed or flow.
- Counts come from our model trained on automatic labels (no hand labels). Checked by eye, it almost never counts
  something that is not a vehicle but misses about 1 vehicle in 5 (parked, distant, night-time motorcycles).
  Comparisons of each camera with itself are not affected, and the findings stay the same when the model's
  threshold is changed. The exception is day against night: the model misses more at night, so the drop after
  dark is somewhat overstated (19:00 is roughly 35%, not 45%, below the evening peak). Buses and trucks are the
  least reliable classes.
- Weather is a model estimate on an ~8 km grid; Traffy reports are few and often filed late.
