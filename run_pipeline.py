"""Run the whole project end to end, in order, with one command.

    python run_pipeline.py                 # cleaning -> features -> analyses -> dashboard data -> quality checks
    python run_pipeline.py --scrape        # also re-download the web data (OSM, Open-Meteo, holidays, Traffy)
    python run_pipeline.py --count         # also re-count vehicles in every frame (RF-DETR-Small, hours on a GPU/MPS)
    python run_pipeline.py --from step5    # start at a stage (names from --list)
    python run_pipeline.py --only an_H     # run a single stage
    python run_pipeline.py --list          # show the stages
    python run_pipeline.py --dry-run       # print what would run

Without --scrape the web data already in data/external/ is reused (sources change over time, so a re-scrape
gives slightly different numbers). Without --count the saved counts in data/vehicle_counting/vc_e06_count_all/
are reused; counting needs the trained student checkpoint and the separate environment .venv-rfdetr.
Model training (vc_e01-vc_e05) is not part of this run: those are experiments, see VEHICLE_COUNTING.md.

Stages, inputs and outputs:
    step1-step4   dataset/ images + cctv_info.csv -> image index, invalid-frame flags, 10-minute slot grid
    scrape_*      OpenStreetMap districts and places, Open-Meteo weather, Thai holidays, Traffy Fondue reports, OSM roads
    step5         camera table: fixes, district, nearest places (needs districts + places)
    step6-step7   per-slot image features, weather join
    vc_e06        vehicle counts per frame (optional, --count)
    step8         join counts -> data/processed/slot_analysis.parquet (the analysis table)
    an_A-an_K     analyses -> data/analysis/ (an_K reads the saved road areas of vc_e12)
    dashboard     pack dashboard/data/ for the Streamlit app
    checks        data quality checks on every table -> data/quality_report/ (the run fails if one fails)
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
SRC = PROJECT / "src"
RFDETR_PYTHON = PROJECT / ".venv-rfdetr" / "bin" / "python"

# (name, script, group); group decides when a stage is skipped by default
STAGES = [
    ("step1", "step1_build_index.py", "clean"),
    ("step2", "step2_flag_invalid.py", "clean"),
    ("step3", "step3_time_slot.py", "clean"),
    ("step4", "step4_build_grid.py", "clean"),
    ("scrape_districts", "scrape/scrape_districts.py", "scrape"),
    ("scrape_poi", "scrape/scrape_poi.py", "scrape"),
    ("step5", "step5_clean_cameras.py", "clean"),
    ("scrape_weather", "scrape/scrape_weather.py", "scrape"),
    ("scrape_traffy", "scrape/scrape_traffy.py", "scrape"),
    ("scrape_roads", "scrape/scrape_roads.py", "scrape"),
    ("scrape_holidays", "scrape/scrape_holidays.py", "scrape"),
    ("step6", "step6_basic_features.py", "clean"),
    ("step7", "step7_join_weather.py", "clean"),
    ("vc_e06", "vehicle_counting/vc_e06_count_all.py", "count"),
    ("step8", "step8_join_counts.py", "clean"),
    ("an_A", "analysis/an_A_temporal.py", "analysis"),
    ("an_B", "analysis/an_B_spatial.py", "analysis"),
    ("an_C", "analysis/an_C_clusters.py", "analysis"),
    ("an_D", "analysis/an_D_rain.py", "analysis"),
    ("an_E", "analysis/an_E_mix.py", "analysis"),
    ("an_F", "analysis/an_F_context.py", "analysis"),
    ("an_H", "analysis/an_H_anomaly.py", "analysis"),
    ("an_I", "analysis/an_I_network.py", "analysis"),
    ("an_J", "analysis/an_J_complaints.py", "analysis"),
    ("an_K", "analysis/an_K_occupancy.py", "analysis"),
    ("dashboard", "dashboard/build_dashboard_data.py", "dashboard"),
    ("checks", "check_data_quality.py", "checks"),
]


def main():
    p = argparse.ArgumentParser(description="Run the Bangkok CCTV pipeline end to end.")
    p.add_argument("--scrape", action="store_true", help="re-download the web data")
    p.add_argument("--count", action="store_true", help="re-count vehicles (needs .venv-rfdetr and the checkpoint)")
    p.add_argument("--from", dest="start", metavar="STAGE", help="start at this stage")
    p.add_argument("--only", metavar="STAGE", help="run only this stage")
    p.add_argument("--list", action="store_true", help="list the stages and exit")
    p.add_argument("--dry-run", action="store_true", help="print the plan without running it")
    args = p.parse_args()

    names = [s[0] for s in STAGES]
    if args.list:
        for name, script, group in STAGES:
            print(f"{name:18s} {group:10s} src/{script}")
        return
    for value in (args.start, args.only):
        if value and value not in names:
            sys.exit(f"unknown stage {value!r}; choose from: {', '.join(names)}")

    if args.only:
        plan = [s for s in STAGES if s[0] == args.only]
    else:
        plan = STAGES[names.index(args.start):] if args.start else STAGES
        plan = [s for s in plan if (s[2] != "scrape" or args.scrape) and (s[2] != "count" or args.count)]

    needs_images = {"step1", "step2", "step6", "vc_e06", "an_H", "dashboard", "checks"}
    if any(s[0] in needs_images for s in plan) and not (PROJECT / "dataset" / "cctv_dataset").exists():
        sys.exit("dataset/cctv_dataset/ not found: download the course images first (see README.md)")
    if any(s[0] == "vc_e06" for s in plan) and not RFDETR_PYTHON.exists():
        sys.exit(f"{RFDETR_PYTHON} not found: create the RF-DETR environment first (see README.md)")

    print(f"{len(plan)} stages: {' -> '.join(s[0] for s in plan)}")
    if args.dry_run:
        return
    t_all = time.time()
    for i, (name, script, group) in enumerate(plan, 1):
        python = str(RFDETR_PYTHON) if group == "count" else sys.executable
        print(f"\n=== [{i}/{len(plan)}] {name}: src/{script}", flush=True)
        t0 = time.time()
        result = subprocess.run([python, str(SRC / script)], cwd=SRC / Path(script).parent)
        if result.returncode != 0:
            sys.exit(f"\nstage {name} failed (exit code {result.returncode}); fix it and resume with --from {name}")
        print(f"=== {name} done in {time.time() - t0:.0f} s", flush=True)
    print(f"\nall {len(plan)} stages done in {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
