# Dataset Notes: `dataset/cctv_dataset`

Profiled on 2026-10-21. The figures below come from scanning all files.

## Layout

```
dataset/cctv_dataset/
├── cctv_info.csv          # 100 rows, one per camera
└── cctv_images/
    └── {camera_id}/       # 100 folders
        └── {camera_id}_{location_th}_{detail_th}_{YYYYMMDD}_{HHMMSS}.jpg
```

- **61,319 image files, 1.6 GB.**
- Filenames parse cleanly with `^(\d+)_.*_(\d{8})_(\d{6})\.jpg$`: no failures, and the folder name always matches the ID prefix.
- The Thai location text in filenames and in the CSV is **truncated to about 27 characters**. Join on `camera_id`, not on names.

## `cctv_info.csv`

| column | notes |
|---|---|
| `camera_id` | matches the folder names one-to-one |
| `location`, `location_detail` | Thai, truncated |
| `location_en`, `location_detail_en` | English. **4 cameras (915, 913, 938, 939) have the placeholder `connect BMAcctv`** and need names filled in by hand from the Thai |
| `latitude`, `longitude` | lat 13.698–13.824, lon 100.395–100.630. No duplicate coordinates |
| `ip_address` | internal 10.x addresses, all unique. Not useful for analysis |
| `image_count` | 604–631. Matches the actual file counts exactly |

Cameras with a `TF-XX-NN` prefix (915, 913, 938, 939) seem to come from a different source and naming scheme. They also have more offline frames.

## Temporal Coverage

- **7 days: 2026-08-25 (Tue) to 2026-08-31 (Mon).** That's 5 weekdays and 1 weekend (Sat 29 and Sun 30 Aug).
- **06:00–21:00 only.** Nothing overnight, so there's no midnight to 6am data.
- **Sampled every 10 minutes** (median gap 10.0 min, 95th percentile 10.15 min, minimum about 7 min). Timestamps drift by a few seconds, so **round to 10-minute bins** before joining across cameras.
- The ~600 gaps longer than 3 hours are all the expected 21:00 → 06:00 overnight breaks.
- **Collection outage on Aug 27, 06:00–09:00:** only about 18/87/114 images per hour, against about 600 normally. That's why Aug 27 has 7,438 images versus about 8,950 on other days. Mark it as missing, not as zero traffic.

## Image Formats and Invalid Frames

| type | count | what it is | action |
|---|---|---|---|
| JPEG 352×288 | 60,174 | normal CCTV frame | keep |
| JPEG 348×261 | 608 | all from **camera 395** (Sao Chingcha), a different camera model | keep, but note the different resolution and field of view |
| **PNG disguised as `.jpg`**, 400×266, about 1.4 KB | **504** | **blank white "camera offline" placeholder** | drop or mark as missing |
| JPEG 246×205, about 8.7 KB | 33 | **color-bar test pattern** (`gst-launch` window) | drop or mark as missing |

- About **537 invalid frames (0.9%)**. Easy filters: file size under 5 KB, PNG magic bytes, or dimensions other than 352×288 and 348×261.
- All 504 PNGs are pure white (every pixel 255). All 33 test patterns are pixel-identical and come only from cameras **432 (17) and 1804 (16)**.
- The cameras with the most blank frames are 603 (10), 939 (10) and 11 (9).
- **36 video-decoding glitches** (found in step 6): valid 352×288 JPEGs where most of the frame is flat mid-gray (RGB 130) with only fragments of the scene. Only on cameras **169 (27) and 206 (9)**. Flagged as `glitch` in step 2.
- One streaked/smeared frame on camera 630 (2026-08-27 16:20) is not caught by any rule.
- JPEGs of 5–10 KB (mostly camera 370, also 432 and 1804) are **valid but dark or blurry night frames**. Keep them, but expect weaker detection.
- Frames carry a burned-in timestamp overlay (top-right or bottom-right) and a camera-code overlay (bottom-left). Mask these or ignore them when detecting.

## Image Conditions (visual check)

- Low resolution (352×288), so vehicles in the distance are only a few pixels. Detection works best on the near half of the frame.
- Night frames (18:30 onward) show headlight glare and motion blur. Some cameras show wet-road reflections, for example camera 395 on 31 Aug, which was raining. That rain could be used to label weather.
- Every camera has a different angle and road layout. Per-camera ROIs (regions of interest such as lanes or direction) will make counts comparable.

## Implications for the Pipeline

1. **Cleaning step:** detect invalid frames by magic bytes and dimensions, and write a `frame_status` column (`ok` / `offline` / `test_pattern`).
2. **Time grid:** build a camera × 10-minute index from 06:00 to 21:00 for 7 days (100 × 91 × 7 ≈ 63.7k slots), and left-join the frames onto it so gaps are explicit.
3. **Extraction:** run a new detector (the midterm model isn't allowed), e.g. YOLO fine-tuned or applied to vehicle classes, to get vehicle counts and types per frame. Optionally add a brightness or rain flag.
4. **Analysis ideas:** rush-hour profiles, weekday vs. weekend, spatial congestion maps, the effect of rain (with scraped weather), and clustering cameras by their daily traffic profile.
5. **Scraping candidates for joining on time and location:** hourly weather and rain for Bangkok 25–31 Aug 2026, Longdo/BMA traffic incidents, events, holidays, BTS/MRT stations near cameras, and POIs.
