# Vehicle Counting: Experiment Log

Running log of experiments. The final write-up will go in `document/pipeline_info/VEHICLE_COUNTING.md`.

## vc_e01_teacher_benchmark (2026-10-23)
**Goal:** choose the teacher model for automatic labelling.
**Set:** 200 frames, 2 per camera (50 day_dry, 50 day_rain, 25 dusk, 75 night).
**Runs:** yolo11x / yolo26x at 352, 640, 1280; yolo26x_1280_tta; rfdetr_l; gdino_base_coco4 / _thai7; mmgdino_tiny_coco4 / _thai7.
**Excluded:** mmgdino_tiny_*. The checkpoint loads with no missing keys in transformers 5.13.1, but its raw boxes are degenerate (width ~0.004), so it matches no model (F1 = 0.00).
**Comparison:** library score thresholds (YOLO 0.25, RF-DETR 0.5, Grounding DINO 0.35); consensus = boxes found by >= 3 of 4 families (1,086 boxes).

| run | boxes | consensus recall | unique share | class agreement | s/img |
|---|---|---|---|---|---|
| yolo26x_1280_tta | 2016 | 0.995 | 0.221 | 0.956 | 0.487 |
| yolo26x_1280 | 1619 | 0.982 | 0.159 | 0.905 | 0.224 |
| rfdetr_l | 1279 | 0.935 | 0.069 | 0.905 | 0.051 |
| yolo26x_640 | 1426 | 0.925 | 0.083 | 0.956 | 0.070 |
| yolo11x_1280 | 1315 | 0.880 | 0.113 | 0.809 | 0.222 |
| gdino_base_coco4 | 1212 | 0.836 | 0.122 | 0.543 | 0.627 |
| yolo11x_352 | 1086 | 0.763 | 0.076 | 0.913 | 0.033 |

**Visual review** (40 unique-box crops per run; see `review/visual_review_summary.csv`): share of single-model boxes that are real vehicles: RF-DETR 31/40, YOLO26-1280-TTA 28/40, YOLO26-1280 27/40, Grounding DINO 24/40, YOLO11-1280 21/40.

**Findings:**
- Upscaling helps: YOLO26 finds ~60% more boxes at 1280 than at native 352, mostly real distant vehicles.
- YOLO26-1280 has the best coverage of distant cars but is weaker on motorcycles, especially at night.
- RF-DETR is the most precise and the best on motorcycles, but misses distant cars in dense scenes.
- Grounding DINO misses dense distant traffic, confuses pedestrians with motorcycles, and is slowest. Thai classes (pickup, tuk-tuk, van) are unreliable.
- YOLO11 produces the most false boxes (timestamp text, trees, signs).
- The timestamp/camera-code overlays cause false boxes (YOLO11, YOLO26-TTA), so they should be masked.

**Proposed next step (pending user decision):** test a teacher ensemble YOLO26-x@1280 + RF-DETR-L (Weighted Box Fusion) with overlay masking (vc_e02).

## vc_e02_teacher_ensemble (2026-10-23)
**Goal:** combine YOLO26-x@1280 and RF-DETR-L into one teacher; remove boxes on the burned-in overlay text.
**Data:** the same 200 vc_e01 frames, re-using vc_e01 detections (no detector re-run).

**Overlay mask: tried 3 versions, rejected.**
- v1 (day+night frames, white >= 230 in >= 80%): missed most text because of JPEG noise; masked white sky.
- v2 (night frames only, >= 200 in >= 60%): found the text but also the horizon headlight glow. Of 33 removed boxes, ~27 were real vehicles (distant cars, cars behind the text).
- v3 (white in both day AND night frames): of 13 removed boxes, ~10 were real vehicles.
- Overlay text causes only ~3-6 false boxes in ~2,200 (~0.2%), so every mask removed more real vehicles than text. **Masking is OFF** in the teacher (code kept, `use_mask=False`).

**Fusion rule (class-agnostic):** keep a box if both models see it (IoU >= 0.5, YOLO >= 0.10, RF-DETR >= 0.20; box = score-weighted average), or if only one sees it with its own usual confidence. Variants differ in the single-model thresholds.

| run | boxes | consensus recall | both | yolo only | rfdetr only | motorcycles | mean/frame |
|---|---|---|---|---|---|---|---|
| rfdetr_l_alone | 1279 | 0.935 | - | - | - | 159 | 6.4 |
| yolo26x_1280_alone | 1619 | 0.982 | - | - | - | 101 | 8.1 |
| ens_v3 (agreement only) | 1868 | 0.990 | 1868 | 0 | 0 | 198 | 9.3 |
| ens_v2 (singles 0.40 / 0.60) | 2007 | 0.997 | 1868 | 64 | 75 | 223 | 10.0 |
| **ens_v1 (singles 0.25 / 0.50)** | **2203** | **0.999** | 1868 | 203 | 132 | 254 | 11.0 |
| ens_v1_tta | 2526 | 0.999 | 2138 | 344 | 44 | 320 | 12.6 |

**Visual review of ens_v1** (40 crops per group; `review/visual_review_summary.csv`): weak pairs ~31/40 real, 0 false; RF-DETR-only ~30/40 real; YOLO-only ~26/40 real. The extra boxes are about as accurate as each model's own boxes.

**Findings:**
- Agreement at low thresholds alone (ens_v3) already beats either model: 1,868 vs 1,619 boxes. When both models see a vehicle, it is kept even if each is unsure.
- ens_v1 combines YOLO26's distant cars with RF-DETR's motorcycles: 254 motorcycles vs 101 (YOLO26) and 159 (RF-DETR).
- The TTA variant adds ~320 more boxes and needs 2x the time; it was not reviewed separately and is not needed.
- Remaining weakness: motorcycle riders in dark, rainy night scenes are still sometimes missed by both models.

**Proposed teacher:** ens_v1 (YOLO26-x@1280 + RF-DETR-L, no overlay mask).

### vc_e02 addendum: review of ens_v1_tta (2026-10-23)
`vc_e02_review_tta.py`: ens_v1_tta has 342 boxes that ens_v1 lacks (no ens_v1 box at IoU >= 0.5).
- Visual check of 40: ~27 real, ~4 false (stacked crates as truck twice, leaves), ~9 unclear. Similar precision to ens_v1.
- **But most extra boxes sit on vehicles ens_v1 already has:** 148 are new (no overlap with any ens_v1 box), 126 lie >= 70% inside an existing ens_v1 box (duplicates or parts of one vehicle), 68 partly overlap one.
- Net real gain is about 148 x ~70% ≈ 100 vehicles (~+5%), at the cost of ~190 likely double counts, and twice the run time (0.49 vs 0.22 s per frame for YOLO).
- **Recommendation (pending user decision): keep ens_v1 as the teacher.** Using TTA would need an extra duplicate-removal rule, more tuning for a small gain.

## vc_e03_pseudo_labels (2026-10-23)
**Goal:** automatic training labels from the teacher (`teacher.py` = vc_e02 ens_v1, verified to reproduce ens_v1 exactly: 210/210 boxes on 20 frames).

**Camera split by site** (cameras at one footbridge/intersection stay together, so test views are unseen): train 70 cameras (58 sites), val 10 (8 sites), test 20 (15 sites). `splits.csv`.

**Frames** (status ok, seeded), per camera mix 30% day, 30% day with moderate/heavy rain, 10% dusk, 30% night:

| split | frames | car | motorcycle | bus | truck | boxes/frame |
|---|---|---|---|---|---|---|
| train | 4,486 (3,990 sampled + 496 bus-boost) | 40,877 | 8,899 | 1,630 | 4,152 | 12.4 |
| val | 500 | 4,266 | 706 | 148 | 484 | 11.2 |
| test | 1,000 | 9,880 | 1,694 | 219 | 939 | 12.7 |

**Bus boost:** the sampled train frames had 917 bus boxes. 2,500 extra daytime train-camera frames were labelled; the 496 with >= 1 bus were added, giving 1,630 (target 1,500).

**Run:** 0.28 s per frame on the Mac GPU; ~8,000 frames labelled in ~40 min.

**Checks:** a visual check of YOLO label files drawn on images shows boxes aligned with vehicles (`label_check.png`). Known label noise inherited from the teacher: some white vans are labelled bus.

**Output:** `yolo_dataset/` (images symlinked, YOLO txt labels, `data.yaml`), `pseudo_labels_final.parquet`, `frames.csv`, `summary.csv`.

## vc_e04_student_training: YOLO short trials (2026-10-23)
**Goal:** choose the student model. Each candidate fine-tuned from COCO weights on the vc_e03 pseudo labels, **10 epochs** (short trial), batch 16, mosaic on for the first 8 epochs, Mac GPU (MPS).
**Evaluation (`vc_e04_evaluate.py`):** on the **20 test cameras never seen in training** (1,000 frames, 12,732 teacher boxes, 12.7 per frame), against the teacher's labels. Each run's score threshold is chosen on the **val** cameras (student total count closest to the teacher's), never on test.

| run | AP50 | F1 | count MAE / frame | count bias | AP50 car | AP50 motorcycle | AP50 bus | AP50 truck | train | s/img |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo26s_pretrained (no fine-tuning) | 0.688 | 0.698 | 3.09 | -13.8% | 0.686 | 0.411 | 0.370 | 0.371 | - | 0.023 |
| yolo11s_640 | 0.857 | 0.808 | 2.18 | -2.0% | 0.854 | 0.700 | 0.474 | 0.530 | 38 min | 0.027 |
| yolo26s_640 | 0.872 | 0.816 | 2.12 | -1.2% | 0.869 | 0.720 | 0.527 | 0.592 | 45 min | 0.026 |
| **yolo26s_960** | **0.890** | **0.830** | **2.00** | -2.7% | **0.889** | **0.739** | **0.537** | **0.607** | 145 min | 0.035 |

Count MAE (total vehicles per frame) by bucket:

| run | day | day_rain | dusk | night |
|---|---|---|---|---|
| yolo26s_pretrained | 3.50 | 3.43 | 3.39 | 2.23 |
| yolo11s_640 | 2.21 | 2.33 | 2.41 | 1.93 |
| yolo26s_640 | 2.19 | 2.10 | 2.43 | 1.95 |
| yolo26s_960 | 1.97 | 2.06 | 2.54 | 1.78 |

**Findings:**
- **Fine-tuning on pseudo labels clearly helps:** AP50 0.69 → 0.87 (YOLO26-s, 640); count bias -13.8% → -1.2%; motorcycles AP50 0.41 → 0.72.
- YOLO26-s beats YOLO11-s at the same size (AP50 0.872 vs 0.857).
- 960 px is the best (AP50 0.890, count MAE 2.00), but needs 3.2x the training time and 1.3x the inference time of 640 px.
- Per-frame count error is ~2 vehicles (~16% of 12.7), but the bias is small (-1% to -3%), so totals over many frames (hourly, daily, per camera) stay close to the teacher's.
- Weakest classes: bus (AP50 ~0.53) and truck (~0.60), mainly car/van/bus/truck confusion, already present in the teacher's labels.
- Validation mAP50 (yolo26s_960) rose from 0.74 to 0.79 over the last epochs and flattened over the final two (0.794, 0.794), as the learning rate decays at the end of a run. A longer schedule will likely improve it somewhat, but this is not certain.
- Pending: RF-DETR-Small speed test (1 epoch) to decide whether to include it.

### vc_e04 addendum: RF-DETR-Small speed test (2026-10-24), dropped
1-epoch test in the separate environment `.venv-rfdetr` (rfdetr[train] 1.11.2, PyTorch Lightning, device mps, batch 8 x grad-accum 2).
- After ~15 hours only ~250 of ~560 steps of epoch 1 had run (`runs/rfdetr_s/metrics.csv`): ~3.6 min per step, so ~34 hours per epoch and ~2 weeks for a 10-epoch trial.
- Likely cause: operations not supported on the Mac GPU falling back to the CPU (`PYTORCH_ENABLE_MPS_FALLBACK=1`).
- **Decision (agreed rule: include only if the speed test passes): RF-DETR-Small dropped as a student.** Process stopped after ~18 h.

**vc_e04 conclusion:** the student is **YOLO26-s at 960 px** (best AP50 and count error); full training in vc_e05.

## vc_e05_full_training (started 2026-10-24)
**Run:** YOLO26-s, 960 px, 30 epochs, same data and settings as vc_e04 (default mosaic schedule).
- **Incident:** after epoch 1 (11:17) the run crashed with an internal PyTorch MPS error (`num_unique >= 1 INTERNAL ASSERT FAILED ... mps/operations/Unique.mm`). At the same minute an RF-DETR diagnostic training started on the same GPU. The 960 px run already uses ~22 GB of the Mac's 32 GB unified memory, so the two jobs together most likely caused it. The same settings ran 10 epochs without problems in vc_e04.
- **Resumed** from `weights/last.pt` (ultralytics `resume=True`, epoch 2/30) at 11:25. Rule from now on: no other GPU job while a training run is active.

### RF-DETR on Mac: diagnosis so far (2026-10-24)
- With `PYTORCH_ENABLE_MPS_FALLBACK=0` (unsupported ops raise an error), RF-DETR-Small trained for 8 minutes **without** any unsupported-operation error, so CPU fallback is probably **not** the cause of the slowness (earlier assumption corrected).
- The log warns: "Non-finite values detected in matcher cost matrix", i.e. NaN values in training, which points to mixed precision (AMP) on MPS. Other suspects: `multi_scale: per-batch` (a new input size every batch forces MPS to recompile kernels).
- The user trained RF-DETR without problems on an NVIDIA RTX 5060, so the problem is Mac/MPS-specific.
- Not yet tested: a run with `amp_dtype=None` and `multi_scale=False`. Postponed until vc_e05 finishes (GPU busy).
- **Memory problem (2026-10-24 ~11:50):** the resumed batch-16 run grew to ~28 GB GPU memory on the 32 GB Mac; free memory fell to 8%, swap 6.8/7.2 GB used, and training slowed from 2.9 to 5.6 s per batch (~26 min per epoch, ~12 h left). Other apps used < 1 GB, so it was the training itself.
- **Restarted from scratch with batch 8** as `yolo26s_960_e30_b8` (a resumed run cannot change batch size; the batch-16 run `yolo26s_960_e30` was stopped after ~2 epochs and kept). Now: 11.5 GB training memory, 51% free, ~1.1 s per batch of 8, ~10 min per epoch, ~5 h for 30 epochs. Note for comparison with vc_e04: batch 8 instead of 16 (ultralytics scales the loss/weight decay to a nominal batch of 64, so this mainly changes noise per step).
- **Result (finished 2026-10-24 16:49, 5.1 h):** evaluated with the vc_e04 code on the same 20 test cameras.

| run | AP50 | F1 | count MAE / frame | count bias | AP50 car | AP50 motorcycle | AP50 bus | AP50 truck | s/img |
|---|---|---|---|---|---|---|---|---|---|
| vc_e04 yolo26s_960 (10 ep, batch 16) | **0.890** | **0.830** | **2.00** | -2.7% | **0.889** | **0.739** | **0.537** | **0.607** | 0.035 |
| **vc_e05 yolo26s_960_e30_b8 (30 ep, batch 8)** | 0.874 | 0.827 | 2.01 | **+0.6%** | 0.872 | 0.720 | 0.511 | 0.590 | 0.033 |

Count MAE by bucket (day / day_rain / dusk / night): vc_e04 960 = 1.97 / 2.06 / 2.54 / 1.78; vc_e05 = 2.02 / 2.06 / 2.53 / 1.79.

Validation mAP50 over training: 0.674 (ep 1), 0.714 (ep 10), 0.778 (ep 20), best 0.783 (ep 26, saved as best.pt), 0.776 (ep 30). The vc_e04 10-epoch run reached 0.794.

**Findings:**
- **30 epochs did not beat the 10-epoch trial** on detection agreement (AP50 0.874 vs 0.890), but count error is the same (2.01 vs 2.00) and count bias is closer to zero (+0.6% vs -2.7%).
- Cannot attribute the difference: epochs and batch size changed together (batch 8 forced by memory; small batches can destabilise batch normalisation), training loss kept falling while validation loss flattened (mild overfitting to the 70 training cameras), and run-to-run variance of single runs is unknown.
- For counting, both models are equivalent; the extra training time did not pay off.

### RF-DETR on Mac: fix found (2026-10-24 ~17:10)
- Probe (`rfdetr_probe.py`, full vc_e03 dataset, 10-minute limit) with **`amp_dtype=None` (no mixed precision) and `multi_scale=False` (fixed input size)**, same batch 8 x grad-accum 2: >= 150 steps in < 10 minutes (< 4 s per step), vs ~3.6 min per step before: **~50x faster**. No "non-finite values" warning this time.
- Both settings changed together, so which one was responsible is not known.
- Estimate: ~561 steps per epoch, so ~35 min per epoch, ~6 h for a 10-epoch trial (vs 2.4 h for YOLO26-s at 960).

### vc_e04 addendum: RF-DETR-Small 10-epoch trial (2026-10-24 20:06-23:02)
Same data, 10 epochs, batch 8 x grad-accum 2, resolution 512 (model default), Mac settings `amp_dtype=None`, `multi_scale=False`, separate env `.venv-rfdetr`. Training 175 min. Class ids checked: {0 car, 1 motorcycle, 2 bus, 3 truck}. Evaluated with the same code on the same 20 test cameras (threshold chosen on val).

| run | AP50 | F1 | count MAE / frame | count bias | AP50 car | AP50 motorcycle | AP50 bus | AP50 truck | s/img |
|---|---|---|---|---|---|---|---|---|---|
| **rfdetr_s** | **0.899** | 0.827 | **1.82** | -1.6% | **0.898** | **0.791** | **0.677** | **0.701** | 0.032 |
| yolo26s_960 (vc_e04) | 0.890 | 0.830 | 2.00 | -2.7% | 0.889 | 0.739 | 0.537 | 0.607 | 0.035 |
| yolo26s_960_e30_b8 (vc_e05) | 0.874 | 0.827 | 2.01 | +0.6% | 0.872 | 0.720 | 0.511 | 0.590 | 0.033 |

Count MAE by bucket (day / day_rain / dusk / night): rfdetr_s 1.82 / 1.95 / 2.15 / 1.59 (lowest in every bucket); yolo26s_960 1.97 / 2.06 / 2.54 / 1.78.

**Findings:**
- RF-DETR-S is the best student on almost every measure: count error 1.82 vs 2.00 (-9%), and much better on the rare classes (bus AP50 0.68 vs 0.54, truck 0.70 vs 0.61, motorcycle 0.79 vs 0.74), at a lower input size (512 vs 960 px) and similar speed.
- Caveat: the teacher includes RF-DETR-L, so an RF-DETR student may agree with the teacher partly by sharing its architecture's habits, not only by being more accurate. The same applies to YOLO26-s (the teacher includes YOLO26-x), so the comparison is balanced, but all scores measure agreement with the teacher, not true accuracy.
- The earlier "too slow on Mac" result was caused by the default training settings (mixed precision, multi-scale), not by the model.

## vc_e06_count_all (started 2026-10-24)
**Model check before counting:** the saved checkpoint `runs/rfdetr_s/checkpoint_best_total.pth` is not identical to the model the vc_e04 trial evaluated (the in-memory model at the end of training): on 50 val/test frames 510 vs 519 boxes, 447 identical (IoU >= 0.9). So the checkpoint was evaluated on its own, as `rfdetr_s_ckpt`, with the same code and test cameras:

| run | threshold (val) | AP50 | count MAE / frame | count bias | AP50 motorcycle | AP50 bus | AP50 truck | MAE day / day_rain / dusk / night |
|---|---|---|---|---|---|---|---|---|
| rfdetr_s (in-memory) | 0.40 | 0.899 | 1.82 | -1.6% | 0.791 | 0.677 | 0.701 | 1.82 / 1.95 / 2.15 / 1.59 |
| **rfdetr_s_ckpt (used for counting)** | 0.40 | 0.898 | 1.89 | -2.4% | 0.794 | 0.687 | 0.706 | 1.81 / 2.07 / 2.34 / 1.62 |
| yolo26s_960 | 0.35 | 0.890 | 2.00 | -2.7% | 0.739 | 0.537 | 0.607 | 1.97 / 2.06 / 2.54 / 1.78 |

The checkpoint remains the best student. **Counting model: `rfdetr_s_ckpt`, threshold 0.40.**

**Counting run:** 60,467 usable frames in ~33 min (0.033 s/frame). Boxes with score >= 0.20 saved (`detections.parquet`), counts at 0.40 (`counts.parquet`). Joined onto all slots in pipeline step 8 (`src/step8_join_counts.py` -> `data/processed/slot_analysis.parquet`, 63,000 slots x 50 columns; unusable slots have empty counts, never 0).

**Totals:** 751,953 vehicles, 12.4 per frame: car 553,424 (73.6%), motorcycle 123,999 (16.5%), truck 57,300 (7.6%), bus 17,230 (2.3%). 1,349 frames (2.2%) with 0 vehicles.

**Sanity checks** (`vc_e06_sanity_checks.py`, outputs in `checks/`):
- Mean vehicles per frame by hour, weekday vs weekend: 06h 11.0 vs 5.8; 07h 14.8 vs 7.7; 08h 14.9 vs 9.8; 12h 13.7 vs 13.5; 17h **16.7** vs 12.1; 19h 9.4 vs 6.6; 21h 7.1 vs 6.6. Clear weekday morning (07-08h) and evening (17h) peaks; quiet weekend mornings.
- By light period: day 13.3, dusk 10.1, night 7.9. Within the night period, count vs image brightness per camera has median correlation -0.07, so the night drop is not explained by darker images hiding vehicles.
- Per camera mean 3.1-30.8 vehicles per frame (median 12.0); no camera has > 30% zero frames.
- Sudden drops (>= 10 vehicles to <= 20% of that 10 min later): 561 of 33,572 eligible pairs (1.7%). Visual check of 32: ~25 real traffic changes (signal cycles, queues clearing), 3 image glitches missed by cleaning step 2 (camera 556 grey smears, one green-corrupted frame), 2 view blocked by a bus next to the camera, 2 unclear (wet night glare). Extrapolated ~50 corrupted frames (< 0.1% of frames) counted as near-empty: a known limitation, too few to affect hourly/daily totals.
- Example frames with boxes for the report/video: `checks/example_frames.png`.

## vc_e07_count_validation (2026-10-28)
**Goal:** evidence on count quality that does not rest on the teacher alone (all earlier scores = agreement with the teacher). CPU only, saved outputs, no model re-run, no hand labels.

**1. Independent detector** (Grounding DINO base, 4 COCO classes, score >= 0.35; not part of the teacher) on the 200 vc_e01 frames, IoU >= 0.5:

| run | boxes | share of GDINO boxes found | share confirmed by GDINO | count corr | count MAE vs GDINO |
|---|---|---|---|---|---|
| student (RF-DETR-S, 0.40) | 2120 | 0.912 | 0.524 | 0.832 | 4.71 |
| teacher (ens_v1) | 2203 | 0.897 | 0.496 | 0.811 | 5.06 |
| RF-DETR-L alone | 1280 | 0.772 | 0.734 | 0.872 | 1.71 |
| YOLO26-x 1280 alone | 1702 | 0.758 | 0.542 | 0.844 | 3.18 |

Test cameras only (40 frames): student 0.890 / teacher 0.890 of GDINO boxes found. The student agrees with an independent model as well as the teacher does. GDINO misses dense distant traffic, so "confirmed" shares are low for every model that finds it.

**2. Visual audit:** 24 frames from the 20 test cameras (6 day_dry, 6 day_rain, 6 dusk, 6 night, random seed 531). Sheets (`sheets/audit_*.png`) show the raw frame next to the student's boxes. Each frame was judged by Claude for false boxes and missed vehicles (`results/visual_audit.csv`, with notes):

| bucket | boxes | false | missed | precision | recall | bias |
|---|---|---|---|---|---|---|
| day_dry | 89 | 1 | 12 | 0.989 | 0.880 | -11.0% |
| day_rain | 88 | 1 | 18 | 0.989 | 0.829 | -16.2% |
| dusk | 43 | 1 | 15 | 0.977 | 0.737 | -24.6% |
| night | 77 | 1 | 27 | 0.987 | 0.738 | -25.2% |
| all | 297 | 4 | 72 | 0.987 | 0.803 | -18.6% |

- Misses are mostly parked vehicles (motorcycle rows, parked cars), distant vehicles at the end of queues, and night-time riders in glare/rain.
- False boxes: an advertising kiosk as a bus, one car boxed twice, a truck box over two cars, one box spanning two cars.
- Implication: the dusk/night undercount is about twice the daytime one, so evening-to-night drops are overstated. With these rates, 19:00 is ~35% (not 45%) below the weekday evening peak. The rates are rough (6 frames per bucket).

**3. Threshold sensitivity** (recount at 0.30 / 0.40 / 0.50 from `detections.parquet`, dashboard definitions):
- vehicles per frame: 15.29 / 12.44 / 10.68
- peaks are the same at all three thresholds: weekday evening 17:00, morning 07:30, weekend 12:30
- 19:00 below peak: 41.3% / 44.9% / 46.8%
- 06:30 below morning peak: 23.1% / 22.8% / 22.5%
- weekend peak below weekday peak: 22.5% / 20.8% / 19.6%
- motorcycle share: 17.2% / 16.5% / 15.8%
- top-3 evening-rush cameras: same set (196, 170, 141); top-10 overlap with 0.40 is 9/10 and 10/10
- weekday curve correlation with 0.40: 0.9989 / 1 / 0.9996

**Findings:** the counts are a consistent undercount ("vehicles the model can see", ~1 in 5 missed) with almost no false alarms. Patterns and headline findings do not depend on the count threshold. The day-vs-night comparison is the one the undercount biases; this is noted in VEHICLE_COUNTING.md, ANALYSIS.md and INSIGHTS.md.

## vc_e08_wet_road_pilot (2026-12-01)
**Goal:** zero-shot wet/dry road from the frame (SigLIP 2 so400m-patch16-384, 4 wet + 4 dry prompts, score = wet - dry mean logit, wet if > 0), no labels.
**Set:** 200 frames, 4 groups of 50 set by the weather model (dry day, dry night, rain day >= 2.5 mm, light-rain day), one frame per camera per group.
**Result:** called wet 14% / 46% / 30% / 30%; AUC rain day vs dry day 0.60. Sample check by Claude (multimodal LLM, not ground truth): most "rain day" frames look dry, so the weather labels are often wrong at the camera; the top scores look wet, the low scores dry; night top scores show shiny roads (glare or missed rain, cannot tell). Not used; details in `document/pipeline_info/IMAGE_FEATURES.md`.

## vc_e09_occupancy (2026-12-01)
**Goal:** share of the road area covered by vehicles, from vc_e06 boxes (score >= 0.40), no labels.
**Method:** 64 x 36 grid; footprint = lower half of each box; road area = cells covered in >= 5% of daytime frames.
**Result:** road area for all 100 cameras (median 43% of the frame); stable across the week (IoU median 0.84); follows the count within a camera (Spearman median 0.79), no saturation; across cameras evening occupancy vs count Spearman 0.64. Sample check by Claude of 12 overlays: follows the carriageway in all 12, small spill in 3. Later check of all 100 (results/claude_sample_check.csv): good 52, leaves out visible road 31, spills 17 -> vc_e12. Used in analysis K with the vc_e12 road area.

## vc_e10_wet_road_relative (2026-12-01)
**Goal:** fix vc_e08's false wet calls. Variants: road only (grey outside the vc_e09 road area) and score relative to the camera's own baseline (25th percentile of 10 day / 6 night random frames).
**Added weak label:** 104 daytime frames within 1 km of a Traffy flooding report (-2 h to +30 min).
**Result:** relative score fixes night glare (dry night called wet 46% -> 2%); road only does not help. Cut 1.0 -> 2.5 after a sample check by Claude (multimodal LLM, not ground truth): 8 of 36 frames at 1.0-2.3 look wet, 36 of 40 at >= 2.5. AUCs vs weak labels stay 0.55-0.64 because most "rain"/"flood report" frames have dry roads.

## vc_e11_wet_road_hourly (2026-12-01)
**Goal:** wet/dry for one frame per camera per hour (10,090 frames), vc_e10 setting.
**Result:** 13% wet; weather-model "no rain" hours 2.5% wet; wet days Sat 29-Mon 31 (25-31%) vs 0.5-4% Tue-Fri; storms city-wide in the afternoons. Used in analysis D: wet road -7.3% vehicles (CI -9.5 to -4.8), but the count model misses ~5 points more vehicles in rain (vc_e07), so not a clean traffic effect.

## vc_e12_road_segmentation (2026-12-01)
**Goal:** check the vc_e09 road area with an independent one. Mask2Former Swin-L (Mapillary Vistas), zero-shot, 3 quiet daytime frames per camera on 3 days (emptiest 5% skipped: the first run picked broken frames at 3 cameras), road + lane markings + crosswalk + vehicles, majority of 3 on the 64 x 36 grid.
**Result:** IoU with vc_e09 median 0.77; the model finds 15% more road (median), mostly lanes with few detected vehicles. Agrees with the Claude sample check of vc_e09 (AUC 0.89 for "leaves out road", 0.68 for "spill"). Occupancy changes little (within camera 0.985, evening ranking 0.95). Errors in a sample check of 15 overlays: 3 (camera housing, flyover deck, a night frame). Used as the road area of analysis K.

## vc_e13_occupancy_levels (2026-12-02)
**Goal:** one city-wide set of traffic levels from smoothed occupancy (30 min), replacing the per-camera percentile levels on the dashboard.
**Compared:** A mean -0.5/+0.5/+1.5 SD (10/21/31%), B city 33/80/95th percentiles (9/23/38%), C from a sample check of frames by Claude (15/25/35%; ~40% = queues in nearly every lane, >= 50% often a large vehicle at the camera).
**Best was B** (very-busy cut agrees with C and the frames; old shares of time 33/47/15/5%), **but not used:** it changes what "busy" means vs the per-camera levels (no cut set reproduces them, best agreement 54%); per-camera occupancy levels match the count-based ones within one level 98% of the time, so the dashboard keeps the count-based levels. 40 cameras never reach very busy (wide roads); 7 are very busy > 30% of the time, a sample check by Claude found real queues at 6, camera 123 zoomed in (runs high).
