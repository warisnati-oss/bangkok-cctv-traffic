# Vehicle Counting

This document explains how we turned 60,467 CCTV images into vehicle counts: which models we tried, how we compared them without hand-labelled data, what we decided at each step and why, and the limitations of the result.

## Summary

- **Output:** for every usable frame, the number of **cars, motorcycles, buses and trucks**, joined onto the analysis table `data/processed/slot_analysis.parquet` (pipeline step 8).
- **Method: teacher → student.**
  1. Two large pretrained detectors combined (the **teacher**: YOLO26-x at 1280 px + RF-DETR-L) label a sample of frames automatically.
  2. A small model (the **student**) is trained on those labels: **RF-DETR-Small**, fine-tuned for 10 epochs.
  3. The student counts all frames in ~33 minutes.
- **Why this approach:** the course requires training our own model (the midterm model may not be reused), we had no time to label images by hand, and the teacher is ~10x slower than the student.
- **Result on 20 cameras never used in training:** the student matches the teacher's counts within **1.9 vehicles per frame** on average (frames hold 12.7 vehicles on average), with an overall bias of **-2.4%**. Fine-tuning cut the error from 3.1 to 1.9 vehicles per frame and the undercount from 13.8% to 2.4%, compared with the same kind of model without training.
- **Totals:** 751,953 vehicles counted, 12.4 per frame: cars 73.6%, motorcycles 16.5%, trucks 7.6%, buses 2.3%.

```
                    vc_e01 / vc_e02                vc_e03                    vc_e04 / vc_e05              vc_e06
 200 frames ──► compare teacher models ──► teacher labels 6,000 frames ──► train + compare students ──► student counts
                choose YOLO26-x + RF-DETR-L     (auto labels, no hand     choose RF-DETR-Small          all 60,467 frames
                combined = "ens_v1"              labelling)                                                  │
                                                                                                             ▼
                                                                              step 8: slot_analysis.parquet (+ weather, cameras)
```

Experiments are named `vc_eXX` (vc = vehicle counting). Scripts are in `src/vehicle_counting/`, results in `data/vehicle_counting/<experiment>/`, and a running log in `data/vehicle_counting/EXPERIMENT_LOG.md`.

---

## How we evaluate without ground truth

No hand labels exist, so no result here is a true accuracy. We used two kinds of evidence:

1. **Numbers computed by code:** how often models agree (boxes overlapping by IoU ≥ 0.5), how many of the vehicles that most models agree on each model finds ("consensus recall"), and, for students, how closely they reproduce the teacher on cameras they never saw.
2. **Visual review of samples:** image sheets of the boxes in question (usually the boxes only one model found), cropped and enlarged, judged one by one as *vehicle / not a vehicle / unclear*. The review was done by the AI assistant (Claude) that wrote the code, by looking at the images. It is approximate: tiny or blurred vehicles were often marked "unclear".

All student scores measure **agreement with the teacher**, not with reality. A student cannot fix errors the teacher makes consistently.

---

## vc_e01: Choosing the teacher

**Test set:** 200 frames, 2 per camera, in fixed groups: 50 dry day, 50 rainy day (moderate rain), 25 dusk, 75 night.

**Candidates** (all pretrained, no training):

| model | type | notes |
|---|---|---|
| YOLO11-x | standard detector (COCO classes) | at 352 (native), 640 and 1280 px |
| YOLO26-x | standard detector (COCO classes) | at 352, 640, 1280 px, and 1280 px with test-time augmentation (TTA) |
| RF-DETR-L | transformer detector (COCO classes) | highest published COCO score among real-time models |
| Grounding DINO base | open-vocabulary (finds what a text prompt names) | prompt with the 4 COCO vehicle classes, and a "Thai" prompt adding pickup truck, tuk-tuk, van |
| MM-Grounding-DINO tiny | open-vocabulary | **excluded**: in our `transformers` version (5.13.1) its boxes were broken (width ~0.4% of the image), although all weights loaded |

Each model's boxes were cut at its library's usual threshold (YOLO 0.25, RF-DETR 0.5, Grounding DINO 0.35). The **consensus set** is the 1,086 boxes found by at least 3 of the 4 model families.

| run | boxes | consensus recall | share found by this model only | time per image |
|---|---|---|---|---|
| YOLO26-x 1280 px + TTA | 2,016 | 0.995 | 0.221 | 0.49 s |
| **YOLO26-x 1280 px** | 1,619 | **0.982** | 0.159 | 0.22 s |
| **RF-DETR-L** | 1,279 | 0.935 | 0.069 | **0.05 s** |
| YOLO26-x 640 px | 1,426 | 0.925 | 0.083 | 0.07 s |
| YOLO11-x 1280 px | 1,315 | 0.880 | 0.113 | 0.22 s |
| Grounding DINO (4 classes) | 1,212 | 0.836 | 0.122 | 0.63 s |
| YOLO11-x 352 px | 1,086 | 0.763 | 0.076 | 0.03 s |

**Visual review:** 40 random boxes found by only one model, per model. Real vehicles: RF-DETR-L 31/40, YOLO26-x TTA 28/40, YOLO26-x 27/40, Grounding DINO 24/40, YOLO11-x 21/40.

![Five models on a crowded intersection](images/vehicle_counting/vc_e01_panels_crowded_intersection.png)
*Crowded intersection (camera 277): YOLO26-x at 1280 px boxes ~39 vehicles including distant ones; RF-DETR-L only 19. YOLO11-x boxes a building as a bus; TTA boxes the timestamp text as a truck.*

**Findings:**
- **Upscaling helps:** at 1280 px YOLO26 finds ~60% more boxes than at the native 352 px, mostly real distant vehicles.
- **YOLO26-x and RF-DETR-L are complementary:** YOLO26 finds distant cars in dense scenes; RF-DETR is the most precise and best on motorcycles, including at night.
- **Grounding DINO is not suitable:** it misses dense distant traffic (4 boxes where YOLO26 found 22 in one frame), labels pedestrians as motorcycles and signs as buses, and is the slowest.
- **Thai vehicle classes do not work reliably:** with the Thai prompt, Grounding DINO labelled ordinary sedans as pickups and white sedans as vans, so we kept the 4 COCO classes.

![Grounding DINO with the Thai-class prompt](images/vehicle_counting/vc_e01_gdino_thai_classes.png)
*Grounding DINO, Thai prompt: green = "pickup truck", white = "van". Many sedans and SUVs are labelled pickup; dense traffic is largely missed.*

---

## vc_e02: Combining two models into one teacher

**Fusion rule `ens_v1`** (applied per frame, ignoring class so one vehicle never gets two boxes):

| case | kept if |
|---|---|
| both models find it (IoU ≥ 0.5) | YOLO score ≥ 0.10 and RF-DETR ≥ 0.20; the box is the score-weighted average, the label from the more confident model |
| only YOLO26-x finds it | YOLO score ≥ 0.25 |
| only RF-DETR-L finds it | RF-DETR score ≥ 0.50 |

Two models agreeing is strong evidence, so agreed boxes are kept even at low confidence. Variants tested on the same 200 frames:

| run | boxes | consensus recall | motorcycles | mean per frame |
|---|---|---|---|---|
| RF-DETR-L alone | 1,279 | 0.935 | 159 | 6.4 |
| YOLO26-x 1280 alone | 1,619 | 0.982 | 101 | 8.1 |
| ens_v3 (agreement only) | 1,868 | 0.990 | 198 | 9.3 |
| ens_v2 (single-model thresholds 0.40 / 0.60) | 2,007 | 0.997 | 223 | 10.0 |
| **ens_v1** | **2,203** | **0.999** | **254** | **11.0** |
| ens_v1 with YOLO TTA | 2,526 | 0.999 | 320 | 12.6 |

**Visual review of what ens_v1 adds** (40 crops per group):
- boxes both models agree on, though each alone would discard them: ~31/40 real, 0 false
- RF-DETR-only boxes: ~30/40 real
- YOLO-only boxes: ~26/40 real

The added boxes are about as accurate as each model's own.

**TTA variant reviewed and rejected:** of its 342 extra boxes, only 148 are new vehicles; 126 lie mostly inside a box ens_v1 already has and 68 partly overlap one (likely double counts). Net gain ~100 real vehicles (+5%) against ~190 double counts and twice the run time.

![Teacher ensemble at night](images/vehicle_counting/vc_e02_ensemble_night.png)
*Rainy night (camera 36): YOLO26-x alone 14 boxes, RF-DETR-L alone 11, ens_v1 23: YOLO's distant cars plus RF-DETR's motorcycle riders.*

**Overlay masking: tried and rejected.** The burned-in timestamp and camera-code text sometimes gets boxed as a vehicle. We built automatic per-camera masks of this text in three versions (white in most frames; white in night frames; white in both day and night frames). Every version removed more real vehicles than text: the night-based mask also covered the glow of headlights at the horizon, and permanent white objects in the road area were masked too (e.g. version 3 removed 13 boxes, of which ~10 were real cars). Text causes only ~0.2% false boxes, so **no mask is used**.

![Boxes removed by the overlay mask, version 3](images/vehicle_counting/vc_e02_mask_removed_boxes.png)
*Boxes the final mask version would have removed: only 3 of 13 are text (crops 0, 5, 10); the rest are real vehicles.*

**Decision: the teacher is ens_v1** (`src/vehicle_counting/teacher.py`).

---

## vc_e03: Automatic training labels

**Camera split by site**, so the two cameras on one footbridge always land in the same group and test views are truly unseen:

| split | cameras | sites | use |
|---|---|---|---|
| train | 70 | 58 | training |
| validation | 10 | 8 | monitoring training, choosing thresholds |
| test | 20 | 15 | final evaluation only |

**Frames:** per camera, 30% day, 30% day during moderate/heavy rain, 10% dusk, 30% night. **Bus boost:** buses are rare (~0.2 per frame), so 2,500 extra daytime frames were labelled and the 496 containing a bus were added, raising training buses from 917 to 1,630.

| split | frames | cars | motorcycles | buses | trucks | vehicles per frame |
|---|---|---|---|---|---|---|
| train | 4,486 | 40,877 | 8,899 | 1,630 | 4,152 | 12.4 |
| validation | 500 | 4,266 | 706 | 148 | 484 | 11.2 |
| test | 1,000 | 9,880 | 1,694 | 219 | 939 | 12.7 |

Labelling took ~40 minutes (0.28 s per frame). Labels are stored in YOLO format; the label files were drawn back onto images to check they align.

![Automatic labels drawn on training images](images/vehicle_counting/vc_e03_label_check.png)
*Automatic labels (car blue, motorcycle red, bus yellow, truck purple). Known label noise inherited from the teacher: some white vans are labelled bus.*

---

## vc_e04 and vc_e05: Training and choosing the student

**Candidates**, all fine-tuned from COCO-pretrained weights on the vc_e03 labels for 10 epochs (short trials), plus the untrained model as a baseline.

**Evaluation (same code for all):** on the 1,000 test frames from the 20 unseen cameras, against the teacher's labels. Each model's score threshold is chosen on the **validation** cameras so its total count matches the teacher's best; the test cameras are never used for tuning. Measures: AP50 (standard detection score at IoU 0.5, 0-1), count error per frame (mean absolute error), count bias (overall over/undercount).

| student | AP50 | count error / frame | count bias | AP50 car | AP50 motorcycle | AP50 bus | AP50 truck | train time | time / frame |
|---|---|---|---|---|---|---|---|---|---|
| YOLO26-s untrained (baseline) | 0.688 | 3.09 | -13.8% | 0.686 | 0.411 | 0.370 | 0.371 | - | 0.023 s |
| YOLO11-s, 640 px | 0.857 | 2.18 | -2.0% | 0.854 | 0.700 | 0.474 | 0.530 | 38 min | 0.027 s |
| YOLO26-s, 640 px | 0.872 | 2.12 | -1.2% | 0.869 | 0.720 | 0.527 | 0.592 | 45 min | 0.026 s |
| YOLO26-s, 960 px | 0.890 | 2.00 | -2.7% | 0.889 | 0.739 | 0.537 | 0.607 | 145 min | 0.035 s |
| YOLO26-s, 960 px, 30 epochs (vc_e05) | 0.874 | 2.01 | +0.6% | 0.872 | 0.720 | 0.511 | 0.590 | 306 min | 0.033 s |
| **RF-DETR-S, 512 px** (saved checkpoint) | **0.898** | **1.89** | -2.4% | **0.900** | **0.794** | **0.687** | **0.706** | 175 min | 0.033 s |

Count error by condition (vehicles per frame):

| student | day | rainy day | dusk | night |
|---|---|---|---|---|
| YOLO26-s untrained | 3.50 | 3.43 | 3.39 | 2.23 |
| YOLO26-s 960 px | 1.97 | 2.06 | 2.54 | 1.78 |
| **RF-DETR-S** | **1.81** | 2.07 | **2.34** | **1.62** |

**Findings:**
- **Training on the automatic labels clearly helps:** compared with the untrained model, AP50 rose from 0.69 to 0.87-0.90, the undercount fell from ~14% to 1-3%, and motorcycle AP50 almost doubled.
- **RF-DETR-S is the best student:** lowest count error, and much better on the rare classes (bus 0.69 vs 0.54, truck 0.71 vs 0.61 compared with the best YOLO).
- **More training did not help YOLO (vc_e05):** 30 epochs at batch 8 gave the same count error as 10 epochs at batch 16 and a slightly lower AP50 (0.874 vs 0.890). Epochs and batch size changed together (batch 8 was forced by memory, see below), so the cause cannot be separated; validation stopped improving after ~20 epochs.
- **Caveat:** the teacher contains RF-DETR-L and YOLO26-x, so students of either family may partly copy their family's habits. The comparison is balanced, but it measures agreement with the teacher.
- RF-DETR saves the epoch it judges best, which differed slightly from the model at the end of training (447 of ~515 boxes identical on 50 frames). We therefore evaluated the **saved checkpoint itself**, the model used for counting (table above); the end-of-training model scored 0.899 AP50 and 1.82 count error.

**Decision: the counting model is RF-DETR-S (saved checkpoint), score threshold 0.40.**

### Technical issues on the Mac and how they were solved
- **RF-DETR training was ~50x too slow with its default settings** (~3.6 minutes per training step, an estimated 34 hours per epoch). Disabling CPU fallback showed no unsupported GPU operation; the log warned of invalid (NaN) values. Turning off mixed precision (`amp_dtype=None`) and using a fixed input size (`multi_scale=False`) brought it to < 4 s per step. Both settings were changed together, so which one mattered is unknown. RF-DETR has trained with its default settings without problems on an NVIDIA RTX 5060 in another project, so the problem is specific to Apple Silicon.
- **Memory:** YOLO26-s at 960 px with batch 16 needed ~28 GB of the Mac's 32 GB shared memory; the system swapped to disk and training ran at half speed. vc_e05 was restarted with batch 8 (11.5 GB, ~10 min per epoch).
- **A crash** (an internal PyTorch error on the Mac GPU) happened when a second GPU job ran beside a training run; after that, only one GPU job ran at a time.
- RF-DETR training needed extra packages that would have changed versions in the shared environment `myenv-macos`, so it runs in a separate environment, `dsde_project/.venv-rfdetr`.

---

## vc_e06: Counting all frames

The student counted all **60,467** usable frames in ~33 minutes (0.033 s per frame). Boxes with score ≥ 0.20 are stored, so the threshold can be revisited; counts use 0.40. Slots with no usable image keep **empty** counts, never 0, so averages skip them.

![Example frames with the student's boxes](images/vehicle_counting/vc_e06_example_frames.png)
*Student boxes in day, rainy day, dusk and night frames, a busy and a quieter example of each (car blue, motorcycle red, bus yellow, truck purple).*

**Sanity checks** (no ground truth, so we checked that the counts behave plausibly):

| hour | 06 | 07 | 08 | 10 | 12 | 15 | 17 | 18 | 19 | 21 |
|---|---|---|---|---|---|---|---|---|---|---|
| weekday, vehicles per frame | 11.0 | 14.8 | 14.9 | 13.1 | 13.7 | 14.6 | **16.7** | 14.1 | 9.4 | 7.1 |
| weekend, vehicles per frame | 5.8 | 7.7 | 9.8 | 12.0 | 13.5 | 10.9 | 12.1 | 9.2 | 6.6 | 6.6 |

- Weekday morning (07-08h) and evening (17h) peaks; much quieter weekend mornings.
- Day 13.3, dusk 10.1, night 7.9 vehicles per frame. Within the night period, counts are not correlated with image brightness (median correlation -0.07 per camera), so the night drop reflects less traffic, not darker images hiding vehicles.
- Camera averages range from 3.1 to 30.8 vehicles per frame; no camera is stuck at zero (none has more than 30% empty frames).
- **Sudden drops** (≥ 10 vehicles falling to ≤ 20% of that within 10 minutes) occur in 1.7% of consecutive frame pairs. Visual check of 32: ~25 real (traffic-light cycles, queues clearing), 3 corrupted images that cleaning step 2 missed, 2 views blocked by a bus beside the camera, 2 unclear (wet night glare).

![Sample of sudden drops](images/vehicle_counting/vc_e06_sudden_drops.png)
*The frame after each sudden drop. Most show genuinely empty roads after a signal change; crops 11 and 20 (camera 556, grey smears) and 21 (green corruption) are corrupted images.*

---

## Limitations

1. **No true accuracy.** All scores measure agreement with the automatic teacher; consistent teacher errors are inherited.
2. **Per-frame counts are noisy** (±1.9 vehicles on 12.7), but the overall bias is small (-2.4%), so **totals over hours, days or cameras are reliable**; single frames are not.
3. **Rare classes are weakest:** bus and truck are confused with cars and vans (AP50 ~0.69-0.71); some white vans are labelled bus.
4. **Night and rain:** motorcycle riders in dark, rainy scenes are sometimes missed by the teacher, so also by the student. Dusk has the highest count error (2.3 vehicles per frame).
5. **~50 corrupted frames** (< 0.1%) not caught by cleaning step 2 are counted as nearly empty (estimated from the sudden-drop check).
6. **Only 4 classes:** Thai-specific vehicles (tuk-tuks, songthaews, pickups) are counted as car, truck or bus.
7. **A count is a snapshot** (vehicles visible at one moment every 10 minutes), a measure of how crowded the road is, not of traffic flow (vehicles per hour). Each camera sees a different stretch of road, so compare each camera with itself rather than raw counts between cameras.
8. Evaluation uses 20 test cameras from one week; results may differ in other seasons or camera views.

---

## Files and how to rerun

| experiment | scripts (`src/vehicle_counting/`) | results (`data/vehicle_counting/`) |
|---|---|---|
| shared | `common.py`, `ensemble.py` (fusion), `teacher.py` (the chosen teacher) | `weights/` (YOLO weights) |
| vc_e01 | `vc_e01_build_benchmark_set.py`, `vc_e01_run_detectors.py`, `vc_e01_compare.py`, `vc_e01_review_sheets.py` | `vc_e01_teacher_benchmark/` |
| vc_e02 | `vc_e02_build_overlay_masks.py`, `vc_e02_teacher_ensemble.py`, `vc_e02_review_tta.py` | `vc_e02_teacher_ensemble/` |
| vc_e03 | `vc_e03_pseudo_labels.py` | `vc_e03_pseudo_labels/` (incl. `yolo_dataset/`) |
| vc_e04 | `vc_e04_train_yolo.py`, `vc_e04_train_rfdetr.py`, `vc_e04_evaluate.py`, `vc_e04_run_trials.sh`, `vc_e04_run_rfdetr_trial.sh` | `vc_e04_student_training/` |
| vc_e05 | `vc_e05_full_training.py` | `vc_e05_full_training/` (combined comparison table in `results/summary.csv`) |
| vc_e06 | `vc_e06_count_all.py`, `vc_e06_sanity_checks.py` | `vc_e06_count_all/` |
| step 8 | `src/step8_join_counts.py` | `data/processed/slot_analysis.{parquet,csv}` |

Counting all frames and building the analysis table (from the `ai-project` folder):
```bash
dsde_project/.venv-rfdetr/bin/python dsde_project/src/vehicle_counting/vc_e06_count_all.py   # ~35 min, resumable
myenv-macos/bin/python dsde_project/src/step8_join_counts.py
```

**Environments:** `myenv-macos` for everything except RF-DETR training and counting, which use `dsde_project/.venv-rfdetr` (`rfdetr[train]` 1.11.2, same PyTorch 2.14.1). Installing `rfdetr` into `myenv-macos` (for teacher inference) changed `pydeprecate` from 0.11 to 0.9; the only other package using it (`supervision`) accepts 0.9.
