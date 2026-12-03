# Improvement Plan (before the 6 Dec 2026 submission)

Each item answers a question the current results cannot answer yet. Slides and the video come last, after everything here is done. Order = priority.

## 1. Does an unusual congestion spread to nearby cameras? (network analysis, course Week 14)
**Status (Dec 1): done** as analysis I (`ANALYSIS.md` section I). Mostly local: 86% of episodes at one camera; spread reaches ~500 m by road. Betweenness and residual communities: no link. Dashboard view done.
- **Now:** the 103 unusual congestion episodes are looked at one camera at a time.
- **Cameras are close enough:** nearest other camera is 0.37 km away (median, straight line); 88 cameras have a neighbour within 1 km (143 pairs); a quarter share an intersection (< 20 m).
- **Road graph:** cameras as nodes, edges between cameras that are next to each other on the road network (OSM, driving distance, not straight line).
  - Do episodes spread along edges in the same time window? Tells a local incident (e.g. a broken-down car) from a jam along the road, something BMA can act on.
  - Betweenness: are cameras on bottleneck routes busier or more often in unusual congestion?
- **Correlation graph:** edges between cameras whose counts rise and fall together after removing each camera's normal day shape.
  - Community detection: compare the groups with districts and with the current clustering (silhouette about 0.19).
- **Tools:** networkx (centrality, communities, comparison with a random graph), as in the Week 14 material.
- **Not doing:** upstream/downstream direction. Frames are 10 minutes apart, but driving between nearby cameras takes 1–2 minutes, so the order cannot be seen.
- **Check first:** whether the scraped OSM data has road lines or must be fetched again from Overpass; how well cameras on flyovers snap to the right road.

## 2. Do complaint hotspots match measured congestion? (spatial analysis, course Week 13)
**Status (Dec 1): done** as analysis J (`ANALYSIS.md` section J). No match: jam-complaint density does not follow how often cameras are unusually busy (Spearman -0.16, p = 0.15, 81 sites); 12 often-busy sites get few complaints.
- **Now:** 96 of 103 episodes were never reported on Traffy, counted per episode.
- **Work:** kernel density (KDE) of Traffy jam/flood reports, compared with where the cameras see the most congestion.
- **Why:** shows whether places people complain about are the places that are actually congested.

## 3. Dashboard
- SEATS design system applied (Dec 1): colours, fonts, page headers, no emoji.
- **Done (Dec 1):** the unusual-congestion page shows what nearby cameras showed during a chosen episode (I) and complaint density vs camera sites (J); method page has I and J, the OSM roads source, and the dataset and check counts are updated.

## 4. Image-based features (after 1–3)
**Status (Dec 1):** occupancy (vc_e09) measurable, not yet used. Wet road done (vc_e08 pilot → vc_e10 camera-relative score → vc_e11 one frame per camera per hour): 13% of frames wet, in a few city-wide afternoon storms; analysis D now also compares wet vs dry road (-7.3% vehicles, but the count model misses more vehicles in rain). Occupancy done: a sample check of all 100 vc_e09 road areas found missing road at 31 cameras, so vc_e12 (Mask2Former road segmentation) gives the road area; analysis K uses it (69 of 91 busy episodes on a really full road; 8 roads full every evening that the camera-relative measures miss; jam complaints do not follow full roads). Dashboard: not yet, plan first.
- **Wet-road detector:** zero-shot image model (CLIP/SigLIP) scores each frame wet or dry; no hand labels. Replaces the ~8 km hourly rain grid (9 values for 100 cameras), then redo the rain analysis. Checks: citywide dry days give almost no "wet", citywide heavy-rain hours mostly "wet", plus a sample check by Claude. Start with a pilot of about 200 frames; night glare may look wet.
- **Occupancy:** share of road area covered by vehicles from the existing boxes, to tell queued traffic from a wide road. Check first whether it can be measured given different camera angles.

## Not doing
- Better night counting: needs a GPU and a full recount.
- DuckLake lakehouse (Week 9): changes where tables are stored, but answers no new question.
- Kafka streaming (Week 10): the data is one past week, not a stream.
- Spark (Week 11): about 60k rows; pandas handles them in seconds.
