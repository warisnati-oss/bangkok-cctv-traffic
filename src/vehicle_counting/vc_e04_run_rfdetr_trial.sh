#!/bin/zsh
# vc_e04 RF-DETR-Small 10-epoch trial (separate env), then re-evaluate all students (vc_e04 and vc_e05 tables).
# Run from dsde_project/src/vehicle_counting.
set -e
LOG=../../data/vehicle_counting/vc_e04_student_training/rfdetr_trial.log
echo "=== rfdetr_s start $(date)" > $LOG
../../.venv-rfdetr/bin/python vc_e04_train_rfdetr.py rfdetr_s --epochs 10 >> $LOG 2>&1
echo "=== evaluate $(date)" >> $LOG
../../../myenv-macos/bin/python vc_e04_evaluate.py >> $LOG 2>&1
../../../myenv-macos/bin/python vc_e05_full_training.py --evaluate-only >> $LOG 2>&1
echo "=== done $(date)" >> $LOG
