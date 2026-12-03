# Bangkok CCTV Traffic Analysis

2110531 Data Science and Data Engineering Tools (Grad), semester 2026/1.
Solo project by วริศ เนติรัฐกร (6872081621).

I count the vehicles in 61,319 frames from 100 Bangkok CCTV cameras (25-31 Aug 2026, 06:00-21:00, one frame every
10 minutes) with a vehicle detector I trained myself without hand labels. I join the counts with weather, places
and citizen reports scraped from the web, and analyse when and where traffic gets dense, what rain does, and which jams
nobody reports.

**Dashboard:** https://bkk-cctv-traffic.streamlit.app

## What is in the project

| Component | What was done | Documentation |
|---|---|---|
| Data engineering | Index and validate every frame, flag blank / test-pattern / glitched images, put frames on a 10-minute grid, fix camera names and locations, add image features and weather; one-command pipeline ending in 44 automatic data quality checks | [DATA_CLEANING.md](document/pipeline_info/DATA_CLEANING.md) |
| Web scraping (6 datasets, 4 providers) | OpenStreetMap districts, places and main roads (Overpass API), Open-Meteo hourly weather, Thai public holidays (Google Calendar ICS), Traffy Fondue citizen reports | [WEB_SCRAPING.md](document/pipeline_info/WEB_SCRAPING.md) |
| New model | Teacher-student training: two large pretrained detectors (YOLO26-x + RF-DETR-L) label ~6,000 frames automatically; RF-DETR-Small is trained on those labels and count all 60,467 usable frames; counts checked against an independent detector, by a Claude (multimodal LLM) sample check and for threshold sensitivity | [VEHICLE_COUNTING.md](document/pipeline_info/VEHICLE_COUNTING.md), [EXPERIMENT_LOG.md](data/vehicle_counting/EXPERIMENT_LOG.md) |
| Image features | Occupancy = how full the road is: road segmentation (Mask2Former) finds each camera's road area and the share covered by vehicles is measured per frame; it sets the dashboard's traffic levels and is used in analyses D and K. A zero-shot wet-road detector (SigLIP 2) gives rain per camera per hour, used in the rain analysis (D). No hand labels | [IMAGE_FEATURES.md](document/pipeline_info/IMAGE_FEATURES.md) |
| Data science | Daily patterns, places, clustering of cameras, rain effect, vehicle mix, surroundings, unusual congestion checked against citizen reports, whether it spreads along the road network, whether complaint hotspots match measured congestion, and how full the road is (analyses A-F and H-K) | [ANALYSIS.md](document/pipeline_info/ANALYSIS.md) |
| BI dashboard | Streamlit app in Thai and English: overview, traffic map, camera explorer, weather, unusual congestion, method | [DASHBOARD.md](document/pipeline_info/DASHBOARD.md) |
| Insights | The main findings in plain language | [INSIGHTS.md](document/INSIGHTS.md) |

## Folder layout

```
run_pipeline.py          one command for the whole pipeline (see below)
src/
  step1-step8_*.py       data cleaning and preparation
  check_data_quality.py  data quality checks (last pipeline stage)
  scrape/                web scraping
  vehicle_counting/      model experiments vc_e01-vc_e13 (teacher, pseudo labels, student training, counting, count checks, image features)
  analysis/              analyses A-F and H-K
  dashboard/             packs the data the dashboard reads
dashboard/
  app.py                 the Streamlit app
  data/                  small, deployable data (77 MB); the app never reads the raw images
data/
  manual/                hand-checked camera name fixes and full Thai camera names
  external/              scraped data
  processed/             cleaned tables; slot_analysis.parquet is the analysis table (63,000 camera x 10-min slots)
  analysis/              results of analyses A-F and H-K
  quality_report/        result of the data quality checks
  vehicle_counting/      experiment log, evaluation results, vehicle counts and boxes per frame
document/                project notes and the documentation of every phase
dataset/                 (not in git) the course images, see below
```

## Setup

Python 3.12. Two environments, because the detector libraries pin their own versions:

```bash
# pipeline, analyses and dashboard data
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# only to re-run the vehicle-counting experiments or re-count (GPU or Apple MPS recommended)
python -m venv .venv-rfdetr && .venv-rfdetr/bin/pip install -r requirements-models.txt

# the dashboard alone
python -m venv .venv-dashboard && .venv-dashboard/bin/pip install -r dashboard/requirements.txt
```

The raw images (1.6 GB) are not in git. Download the course dataset
(https://drive.google.com/drive/folders/1k2-KxXe4wbDmFGcGXI-pK7TdSXjBHTni) into `dataset/cctv_dataset/`, so that
`dataset/cctv_dataset/cctv_info.csv` and `dataset/cctv_dataset/cctv_images/` sit there.

## Run

```bash
.venv/bin/python run_pipeline.py              # cleaning -> features -> analyses -> dashboard data -> quality checks (~5 min)
.venv/bin/python run_pipeline.py --list       # the stages
.venv/bin/python run_pipeline.py --from an_A  # resume from a stage
.venv/bin/python run_pipeline.py --scrape     # also re-download the web data
.venv/bin/python run_pipeline.py --count      # also re-count vehicles with the trained model
```

By default the scraped data in `data/external/` and the saved vehicle counts are reused, so a run gives exactly the
numbers in the documents and the dashboard. Web sources change over time, so `--scrape` can shift results slightly.
Model training (vc_e01-vc_e05) and the count checks (vc_e07) are not part of the pipeline run; the commands are in
VEHICLE_COUNTING.md. The run stops if a data quality check fails; the report is in `data/quality_report/`.

Dashboard on your machine:

```bash
.venv-dashboard/bin/streamlit run dashboard/app.py
```

## Data sources and licences

- CCTV images: Bangkok Metropolitan Administration (course dataset)
- District boundaries, rail stations, places: © OpenStreetMap contributors (ODbL 1.0)
- Weather: Open-Meteo.com (CC BY 4.0)
- Holidays: Google public calendar "Holidays in Thailand"
- Citizen reports: Traffy Fondue (NECTEC / BMA)
