"""vc_e05: full training of the chosen student, YOLO26-s at 960 px (best in vc_e04), and evaluation.

Same data (vc_e03), same settings as vc_e04 except 30 epochs (default mosaic schedule:
mosaic off for the last 10 epochs) and batch 8 instead of 16: at 960 px, batch 16 needed
~28 GB of the Mac's 32 GB unified memory, the system swapped to disk and training ran at
half speed (first attempt `yolo26s_960_e30`, stopped after ~2 epochs). Evaluated with the vc_e04 code on the 20 unseen test
cameras, so the numbers are directly comparable with the vc_e04 trials.

Usage:  python vc_e05_full_training.py [--epochs 30] [--resume] [--evaluate-only]
        --resume continues an interrupted run from runs/<run>/weights/last.pt (same settings)
Output: data/vehicle_counting/vc_e05_full_training/{runs/yolo26s_960_e30_b8, predictions, results, runs_log.csv}
"""
import argparse
import shutil
import time

import pandas as pd

import vc_e04_evaluate
from common import VC_DATA
from vc_e04_train_yolo import DEVICE, E03, SEED, load_base, predict

OUT = VC_DATA / "vc_e05_full_training"
E04 = VC_DATA / "vc_e04_student_training"
RUN_ID, WEIGHTS, IMGSZ, BATCH = "yolo26s_960_e30_b8", "yolo26s.pt", 960, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--evaluate-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "runs_log.csv"

    if not args.evaluate_only:
        start = time.time()
        if args.resume:
            from ultralytics import YOLO
            YOLO(str(OUT / "runs" / RUN_ID / "weights" / "last.pt")).train(resume=True)
        else:
            model = load_base(WEIGHTS)
            model.train(data=str(E03 / "yolo_dataset" / "data.yaml"), imgsz=IMGSZ, epochs=args.epochs, batch=BATCH,
                        device=DEVICE, workers=4, seed=SEED, project=str(OUT / "runs"), name=RUN_ID,
                        exist_ok=True, plots=True, verbose=False)
        train_min = round((time.time() - start) / 60, 1)
        from ultralytics import YOLO
        best = YOLO(str(OUT / "runs" / RUN_ID / "weights" / "best.pt"))
        sec = predict(best, RUN_ID, IMGSZ, trained=True, out=OUT)
        pd.DataFrame([{"run_id": RUN_ID, "weights": WEIGHTS, "imgsz": IMGSZ, "batch": BATCH, "trained": True,
                       "epochs": args.epochs, "train_minutes": train_min, "sec_per_img": round(sec, 4)}]) \
            .to_csv(log_path, index=False)

    # compare with the vc_e04 trials: copy their predictions + log rows next to the new run
    (OUT / "predictions").mkdir(exist_ok=True)
    for p in (E04 / "predictions").glob("*.parquet"):
        shutil.copy(p, OUT / "predictions" / p.name)
    log = pd.concat([pd.read_csv(log_path), pd.read_csv(E04 / "runs_log.csv")]).drop_duplicates("run_id")
    log.to_csv(log_path, index=False)
    vc_e04_evaluate.main(out=OUT)


if __name__ == "__main__":
    main()
