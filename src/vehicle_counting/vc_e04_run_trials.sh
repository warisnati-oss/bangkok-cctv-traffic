#!/bin/zsh
# vc_e04 short trials: each YOLO candidate 10 epochs, then the untrained baseline, then evaluation.
# Run from dsde_project/src/vehicle_counting.
set -e
P=../../../myenv-macos/bin/python
LOG=../../data/vehicle_counting/vc_e04_student_training/trials.log
mkdir -p ../../data/vehicle_counting/vc_e04_student_training
for run in yolo26s_640 yolo11s_640 yolo26s_960; do
  echo "=== $run start $(date)" >> $LOG
  $P vc_e04_train_yolo.py $run --epochs 10 2>&1 | grep -E "^\{|all  |Error|error" >> $LOG
done
echo "=== yolo26s_pretrained $(date)" >> $LOG
$P vc_e04_train_yolo.py yolo26s_pretrained 2>&1 | grep -E "^\{|Error" >> $LOG
$P vc_e04_evaluate.py >> $LOG 2>&1
echo "=== done $(date)" >> $LOG
