# Diagnosis Report: Why Stage 1 Scores 37.4% Test mIoU_4

> **Development report, kept for transparency; not a source for paper claims.** Model names follow the paper: LiteEL-Seg
> (`mnv3_os16_aspp`), LiteEL-Seg-S32 (`final_e6`), DeepLabV3+ ResNet-50 (`final_r50`). "LiteEL-Seg" with another encoder
> or decoder means an earlier prototype. Results here use at most 3 seeds and are superseded by the 5-seed results in `CLAIMS.md`:
> LiteEL-Seg 52.97 ± 1.29, LiteEL-Seg-S32 51.75 ± 1.43, DeepLabV3+ ResNet-50 53.88 ± 1.06 mIoU_4. LiteEL-Seg vs
> DeepLabV3+ ResNet-50: not significantly different (Holm p = 0.51), not proven equivalent at ±2 points (TOST p = 0.093).

- **Date:** 2026-10-25
- **Environment:** conda env `c2f-seg`, RTX 5060 Ti. All runs and evaluations use `train.deterministic=false`.
- **Scope:** `Dataset/` was not modified.
- **Question:** stage 1 (`outputs/logs/stage1_base/`) reaches **37.42%** test mIoU_4. Published UCF-EL numbers are 57.3% (DeepLabv3 ResNet-50) and 70.84% (DeepLabv3+ ResNet-50, PV-S3). Before changing the model, find out why.

---

## 0. Summary

**Main finding: the gap is mostly in the pipeline and the labels, not in our model.**

1. **Scale mismatch between training and evaluation. This is the biggest single cause.**
   - Training resizes every cell so its short side is 299 px. Evaluation runs at native resolution.
   - 39 test cells (and 68 val cells) are about 1016×1070 px, so they are evaluated at 3.4× the training scale. These 39 cells hold about 20% of all test pixels.
   - In those cells the model paints busbars as interconnect and dark regions as crack. They produce:
     - **43% of all crack false positives**
     - **87% of all interconnect false positives**
   - They also contain **71% of the interconnect test ground truth**.
   - Fix: run inference at the training scale (short side 299), then upsample the probabilities back so metrics stay at native resolution.
     - stage 1 best.pt: **37.42 → 41.73**
     - DeepLabV3+ ResNet-50: **30.73 → 46.41**
2. **Model selection was distorted.**
   - The val set is even more scale-shifted than test, and val mIoU_4 swings with the 6 corrosion images (corrosion std 6.6 points vs 0.3–1.6 for the other classes).
   - So best.pt was the *epoch-45 corrosion spike*. The last checkpoint (epoch 75) scores **43.57** on test at the training scale (+1.8).
   - For the calibration run with native validation, early stopping picked **epoch 8**. That run then stopped at epoch 28.
3. **The calibration model is not much better than ours.**
   - DeepLabV3+ ResNet-50 (26.7M params) in our pipeline reaches **46.41** test mIoU_4 (with validation at the training scale). Stage 1 (1.46M params) reaches 41.73 with its best.pt, or 43.57 with its last epoch.
   - Our pipeline does not reproduce 70.84 even with the paper's own model. **The bottleneck is the pipeline, labels and protocol, not the LiteEL-Seg architecture.** The architecture gap is only about 3–5 points.
4. **The labels set a ceiling. Both models fit the *training* images no better than test.**
   - On 1,500 training images, both models score about **69 crack IoU and 50 contact IoU**.
   - Prediction figures (§5) show why:
     - contact is drawn as fixed-width rectangles, and only some interruptions are annotated
     - crack polygons are coarse
     - interconnect is labelled on only some busbar segments
     - faint corrosion bands are often left unlabelled
5. **Background-threshold decoding is not the problem.**
   - It changes test mIoU_4 by at most about ±1 point.
   - The val-chosen threshold differs between models: 0.3 for stage 1, 0.6 for DeepLabV3+.
   - The original 0.54 is never better than argmax by more than 0.2.
6. **The metric definition is not the reason for the gap.**
   - Ours is the standard dataset-level IoU.
   - Per-image averages are *lower* (20–25%) or about the same (39–44%).

---

## 1. Stage 1 test results (as reported: native resolution, argmax, best.pt = epoch 45, EMA)

From `outputs/logs/stage1_base/test_results.json`. All 2,289 test images.

| Class | IoU | Precision | Recall |
|---|---|---|---|
| background | 94.19 | 97.67 | 96.35 |
| crack | **57.13** | 68.25 | 77.80 |
| contact | **39.30** | 62.57 | 51.37 |
| interconnect | **6.31** | **6.64** | 56.12 |
| corrosion | **46.93** | 53.10 | 80.17 |
| **mIoU_4** | **37.42** | | |

mIoU_5 is 48.77 and pixel accuracy is 94.29.

**Confusion matrix, normalised by row** (% of each ground-truth class; rows = GT, columns = prediction):

| GT \ pred | bg | crack | contact | interconnect | corrosion |
|---|---|---|---|---|---|
| bg | **96.35** | 2.11 | 0.57 | 0.94 | 0.04 |
| crack | 19.76 | **77.80** | 2.43 | 0.00 | 0.01 |
| contact | 44.31 | 4.17 | **51.37** | 0.15 | 0.00 |
| interconnect | 43.65 | 0.09 | 0.15 | **56.12** | 0.00 |
| corrosion | 15.84 | 3.19 | 0.27 | 0.53 | **80.17** |

**Answer: almost all errors are between background and defect. Confusion between defect classes is small** (at most 4.2% of a row: contact→crack).

| Class | Dominant error | Detail |
|---|---|---|
| Crack | Background predicted as crack (low precision) | 4.75 M FP vs 2.91 M FN. 44% of the crack FP is in cells with no crack GT. |
| Contact | Contact predicted as background (low recall) | 44% of contact pixels are predicted as background. Precision is also only 63%. |
| Interconnect | Background predicted as interconnect: a precision collapse (6.6%) | 2.01 M background pixels predicted as interconnect against 0.14 M TP. 93.5% of these FP are in cells with no interconnect GT, mostly along busbars. |
| Corrosion | Mostly false positives | Mostly next to true corrosion in module M0005. 80% recall. |

**Where the false positives are.** The test set contains 39 cells of about 1016×1070 px (the M00xx modules, `C0xx010`/`C0xx100`). Training cells are around 295 px.

| Test cells by short side | n | crack IoU | contact IoU | interconnect FP |
|---|---|---|---|---|
| ≤ 320 px | 2,176 | 57–75 | 45–59 | 0.27 M |
| 320–450 px | 74 | 24.7 | 3.6 | 0 |
| **> 700 px** | **39** | **0.1** (2.02 M FP) | 21.4 | **1.75 M** |

Excluding the cells with a short side over 450 px raises stage 1 from 37.42 to 42.47 (same predictions, just not counted).

## 2. Background-threshold decoding

**What was added.** `src/engine/evaluator.py: decode()` implements the UCF-EL rule: a pixel is background only if softmax P(bg) ≥ t; otherwise it gets the argmax over classes 1–4.
- It is wired into `evaluate()` and `final_test()` (config key `eval.bg_threshold`; the default `null` means argmax).
- It is also available as `scripts/evaluate.py --bg-threshold`.
- The sweep is run by `scripts/diagnose.py`.

**Protocol.** The threshold is chosen on **val**; test is reported at that threshold.

### 2a. As in stage 1 (native-resolution inference), best.pt (epoch 45)

| Decoding | val mIoU_4 | test mIoU_4 | test crack | test contact | test interconnect | test corrosion |
|---|---|---|---|---|---|---|
| argmax | 32.61 | **37.42** | 57.13 | 39.30 | 6.31 | 46.93 |
| t = 0.30 | **33.71** ← best val | **38.25** | 57.04 | 38.29 | 6.67 | 50.99 |
| t = 0.40 | 33.27 | 37.89 | 57.18 | 38.89 | 6.48 | 49.03 |
| t = 0.50 | 32.39 | 37.32 | 57.05 | 39.24 | 6.28 | 46.71 |
| t = 0.54 (UCF-EL default) | 31.98 | 37.03 | 56.92 | 39.33 | 6.20 | 45.66 |
| t = 0.60 | 31.10 | 36.53 | 56.66 | 39.43 | 6.06 | 43.95 |
| t = 0.70 | 29.40 | 35.43 | 56.03 | 39.45 | 5.81 | 40.42 |
| t = 0.80 | 27.21 | 33.84 | 54.91 | 39.27 | 5.56 | 35.62 |

### 2b. Inference at the training scale (short side 299, probabilities upsampled to native), best.pt (epoch 45)

| Decoding | val mIoU_4 | test mIoU_4 | test crack | test contact | test interconnect | test corrosion |
|---|---|---|---|---|---|---|
| argmax | 32.69 | **41.73** | 58.25 | 45.61 | 13.69 | 49.39 |
| t = 0.30 | **34.86** ← best val | **42.32** | 59.12 | 45.30 | 11.67 | 53.22 |
| t = 0.40 | 33.66 | 42.14 | 58.77 | 45.61 | 12.69 | 51.48 |
| t = 0.50 | 32.45 | 41.70 | 58.19 | 45.52 | 13.69 | 49.41 |
| t = 0.54 | 31.99 | 41.44 | 57.89 | 45.40 | 14.02 | 48.46 |
| t = 0.60 | 31.27 | 40.91 | 57.35 | 45.12 | 14.34 | 46.85 |
| t = 0.70 | 29.84 | 39.69 | 56.16 | 44.41 | 14.49 | 43.71 |
| t = 0.80 | 27.93 | 37.62 | 54.28 | 43.21 | 13.89 | 39.10 |

**Conclusions.**
- Thresholds below 0.5 (more background) help a little, because the class-weighted CE + Dice loss biases the model toward defects.
- UCF-EL's 0.54 (less background) is slightly worse than argmax.
- The gain is ≤ 0.9 points. Decoding does not explain the gap.

## 3. Metric check

**What our metric does.** `src/metrics/segmentation_metrics.py`:
- builds **one confusion matrix over all test pixels** (ignore = 128 removed)
- computes IoU = TP / (TP + FP + FN) per class on that summed matrix
- takes mIoU_4 as the nanmean over classes 1–4

The original `training/utils.py` computes IoU the same way (dataset-level, dropping targets ≥ num_classes, so 128 is ignored). PV-S3's 70.84 equals the mean of its four per-class IoUs (88.4, 52.9, 59.7, 82.4 → 70.85), so it is an mIoU_4-style number.

**Alternative definitions** (computed by `scripts/diagnose.py` from per-image confusion matrices):
- **per-image (union):** for each image and class with GT ∪ pred > 0, compute IoU; average over images; then average over classes. An image with only false positives scores 0.
- **per-image (GT):** the same, but only over images whose GT contains the class.
- **image-mean:** each image's own mIoU_4, averaged over images.

| Model / setting (test, argmax) | dataset-level (ours) | per-image (union) | per-image (GT) | image-mean |
|---|---|---|---|---|
| stage 1 best.pt, native inference | 37.42 | 20.55 | 38.67 | 33.59 |
| stage 1 best.pt, training-scale inference | 41.73 | 19.83 | 41.71 | 31.51 |
| stage 1 epoch 75, training-scale inference | 43.57 | 21.80 | 42.75 | 33.36 |
| DeepLabV3+ ResNet-50 (s299 run), training-scale inference | 46.41 | 25.10 | 43.69 | 36.76 |

Per-class per-image (GT) IoU for stage 1 best.pt, native inference:

| crack | contact | interconnect | corrosion |
|---|---|---|---|
| 51.3 | 33.8 | 33.9 | 35.8 |

**How sensitive the number is to the definition:**
- Per-image (union) **halves** the score, because a false-positive blob on a defect-free cell counts as IoU 0.
- Per-image (GT) is about the same as dataset-level overall. It moves weight between classes: it helps interconnect, hurts crack and corrosion.
- None of the plausible definitions comes close to 57–70. The definition does not explain the gap.

## 4. Calibration: DeepLabV3+ with an ImageNet ResNet-50 encoder in our pipeline

**Setup.**
- Model: `segmentation_models_pytorch` 0.5.0 `DeepLabV3Plus("resnet50", encoder_weights="imagenet")`, 26.68 M params, wrapped in `src/models/factory.py`.
- Recipe identical to stage 1: same split, ENS-weighted CE + Dice, same augmentation (resize to 299 → 288 crop, flips, rot90, jitter), AdamW 1e-3, 5 warm-up epochs + cosine, EMA, bf16, native-resolution validation.
- Only these differ: max 60 epochs (cosine over 60), patience 20, non-deterministic.
- Config: `configs/train/calib_deeplabv3plus_r50.yaml`.

| Run | Validation | Stopped | best.pt | Test mIoU_4, native inference (argmax / val-best t) | Test mIoU_4, training-scale inference (argmax / val-best t) |
|---|---|---|---|---|---|
| `calib_deeplabv3plus_r50` (as specified) | native | early stop at epoch 28 | epoch 8 | **30.33** / 31.85 (t = 0.3) | 37.12 / 37.03 (t = 0.54) |
| same run, last checkpoint (epoch 28) | – | – | – | – | 43.38 / 44.91 (t = 0.3) |
| `calib_deeplabv3plus_r50_s299` (validation at training scale, `eval.infer_short=299`) | training scale | 60 epochs (no early stop) | epoch 48 | 30.73 / 32.08 (t = 0.3) | **46.41** / 45.86 (t = 0.6) |

**Why there are two runs.** With native validation, the 68 val cells over 450 px pushed val mIoU_4 *down* as training continued (val crack 57 → 30, background 95.5 → 88). Early stopping therefore kept epoch 8 and halted at epoch 28. That would have measured the scale bug, not the model. I re-ran the identical recipe validating at the training scale. Both runs are kept.

**Per-class test results for the representative run** (`calib_deeplabv3plus_r50_s299`, best.pt epoch 48, training-scale inference, argmax):

| Class | IoU | Precision | Recall | PV-S3 IoU |
|---|---|---|---|---|
| crack | 67.14 | 79.2 | 81.5 | 88.4 |
| contact | 49.78 | 63.3 | 70.0 | 52.9 |
| interconnect | 15.14 | 26.1 | 26.5 | 59.7 |
| corrosion | 53.57 | 54.9 | 95.7 | 82.4 |
| **mIoU_4** | **46.41** | | | **70.84** |

**Reading the results.**
1. **The same weights score 30.73 at native resolution and 46.41 at the training scale.** At native resolution, crack precision falls to 27.5% and crack IoU to 25.6. The larger receptive field of DeepLabV3+ ResNet-50 makes it *more* scale-sensitive than LiteEL-Seg.
2. **DeepLabV3+ ResNet-50 vs ours, under the same protocol:**
   - DeepLabV3+ ResNet-50: 46.41 (best.pt) and 43.38 (last epoch of run 1)
   - stage 1: 41.73 (best.pt) and 43.57 (epoch 75)

   **A 26.7 M-param reference model is about 3–5 points better than our 1.46 M model, not 30.** Our pipeline is the bottleneck.
3. **Contact (49.8 vs 52.9) is close to PV-S3.** The big differences are in:
   - crack (67 vs 88)
   - interconnect (15 vs 60)
   - corrosion (54 vs 82)

   For interconnect and corrosion, our test set has only 44 and 12 images. 71% of the interconnect GT is in the 39 large cells (a few modules).

**Fit on the training set** (1,500 random training images, eval transforms, training-scale inference, argmax):

| Model | crack | contact | interconnect | corrosion | mIoU_4 |
|---|---|---|---|---|---|
| stage 1, epoch 75 | 68.90 | 49.52 | 22.84 | 51.02 | 48.07 |
| DeepLabV3+ ResNet-50, epoch 28 | 68.75 | 49.92 | 7.08 | 39.82 | 41.39 |

Neither model can reproduce the *training* labels much better than test (crack about 69, contact about 50). The limit is label geometry and ambiguity at this resolution, not overfitting and not capacity. PV-S3's protocol cannot be checked against our labels (their crack 88.4 is far above what either model reaches *on its own training images*). PV-S3 may have used different masks, a different split, or test-set selection; the original UCF-EL `train.py` uses the test set as its val set. **Treat 70.84 as not directly comparable. Use our calibration (46.4) as the realistic reference.**

Dynamics figures:
- `outputs/figures/diagnosis/dynamics_calib_deeplabv3plus_r50.png`
- `outputs/figures/diagnosis/dynamics_calib_deeplabv3plus_r50_s299.png`

## 5. Prediction figures

**Location:** `outputs/figures/diagnosis/`.

**Figures:**
- 16 single-image figures: `pred_<class>_<k>_<image>.png`. The list is in `pred_images.csv`.
- 4 per-class grids: `pred_crack.png`, `pred_contact.png`, `pred_interconnect.png`, `pred_corrosion.png`.

**Layout and selection:**
- Columns: image | ground truth | stage 1 (best.pt) | DeepLabV3+ ResNet-50 (s299 run).
- Both models run inference at short side 299 with argmax.
- Images were chosen with a seeded draw: 4 per class, one per module where possible.

| Class | Images |
|---|---|
| Crack | M0763C012100, M0357C004000, M0152C006110, M0164C038000 |
| Contact | M0376C015100, M0397C030000, M0389C030000, M0138C058100 |
| Interconnect | M0285C014100, M0130C046100, M0002C018000, M0004C008000 |
| Corrosion | M0005C060010, M0752C046100, M0005C043010, M0005C038010 |

**What goes wrong:**

- **Crack.** Both models trace the visible crack well, including branching cracks (M0164) and the inactive dark band (M0152). The loss comes mostly from the GT shape:
  - Polygons are coarse and include areas with no visible crack, for example the triangular region at the left edge of M0763.
  - Wide cracks are drawn as bands with straight edges.
  - Thin crack branches are predicted about 2× thicker than the GT.
- **Stage-1 crack hallucinations on dark cell borders.** Examples: M0752, M0389, M0002, M0004, and all the large M00xx cells.
  - Stage 1 paints the dark band along the cell edge (gap to the neighbouring cell) and the bottom edge as crack.
  - DeepLabV3+ does this much less. Its larger context helps, which is what stage 2's context module should target.
  - This is the main source of crack precision loss in cells without cracks.
- **Contact.**
  - The GT consists of narrow rectangles over *some* finger interruptions.
  - Predictions are blobby vertical streaks of variable width that merge neighbouring fingers (M0397, M0389).
  - The models mark interruptions that the annotator skipped and miss others they labelled. The low recall (51–70%) is largely annotation selectivity.
- **Interconnect.**
  - Both models predict interconnect along **entire busbars**, while the GT marks only some busbar segments. The rest is often ignore (128, BrightSpot/Disconnected, grey in the figures).
  - Stage 1 also marks busbars in cells with no interconnect label (M0138).
  - Telling a "highly resistive" ribbon from a normal busbar needs brightness context that a single cell shows weakly.
- **Corrosion.**
  - Both models find the GT blobs.
  - They also find a third, fainter corrosion band that the GT omits (M0005C043010, M0005C038010). This counts as FP, so precision is about 55% while recall is 80–96%.
  - On M0752, stage 1 paints a large crack area on the right edge; DeepLabV3+ predicts nothing.

## 6. Training dynamics (stage 1)

**Figure:** `outputs/figures/diagnosis/dynamics_stage1_base.png`, with three panels:
- train loss (total / CE / Dice)
- val mIoU_4, raw and smoothed over 3 epochs, plus the smoothed mean of crack, contact and interconnect
- per-class val IoU

**What the curves show:**
- Train loss falls steadily to the end (0.43 at epoch 75).
- Val mIoU_4 without corrosion plateaus from about epoch 18 (about 31–32.5).
- Val mIoU_4 *with* corrosion swings by ±10 points. Over the last 30 epochs, val IoU std is:
  - corrosion 6.6
  - crack 1.6
  - interconnect 0.7
  - contact 0.3

**Was early stopping driven by corrosion noise? Yes.**
- The best 3-epoch window (epochs 43–45, smoothed 33.08) coincides with the corrosion spike (38.8 at epoch 44).
- Raw corrosion then fell to 13–18 (epochs 48–55), so the smoothed metric could not beat that window. Training stopped at epoch 75 (patience 30).

| Monitor (val, native inference) | Best raw epoch | Best smoothed epoch | mIoU_4 at that epoch |
|---|---|---|---|
| mIoU_4 (used) | 43 (33.32) | **45** (33.08) | 32.61 |
| mean(crack, contact, interconnect), i.e. without corrosion | 18 (32.59) | **62** (32.44) | 31.70 |
| mean(crack, contact) | 64 (45.72) | **65** (45.45) | 28.95 |

**Checkpoint availability.**
- Without corrosion, the best smoothed epoch would have been **62**. With crack + contact only, it would have been **65**. Neither monitor would have triggered early stopping before epoch 75.
- Only epochs 71–75 and best.pt are still on disk, so epoch 62 cannot be evaluated.
- Epoch 75 (the last) is the closest available. At the training scale it scores:
  - val 36.59 vs 32.69 for best.pt
  - **test 43.57 vs 41.73** for best.pt
  - test crack 64.3 vs 58.3

So the corrosion-driven choice cost about 2 test points. Part of the val/test disagreement also comes from native-resolution validation: 68 val cells over 450 px against 39 in test.

## 7. Our data pipeline vs the original `training/presets.py`, `transforms.py` and `train.py`

| Aspect | Original UCF-EL | Ours (stage 1) | Could explain the gap? |
|---|---|---|---|
| Train resize | `RandomResize(177, 442)`: short side random in 0.6–1.5 × 295, i.e. **multi-scale** | fixed short side **299** (single scale) | **Yes.** The original sees cells at 177–442 px. Ours sees only about 299, so it is fragile on the 1016 px cells under native eval. |
| Train crop | RandomCrop **250**, pad mask with 128 | RandomCrop **288**, pad mask with 128 | Minor |
| Flips / rotation | H-flip, V-flip, `F.rotate(90)` (each p = 0.5). The PIL rotate keeps the canvas, so non-square cells lose their corners and get mask **0** (background) there. | H-flip, V-flip, exact `np.rot90` k∈{1,2,3} (p = 0.5) | No. Ours is cleaner. |
| Blur / jitter | GaussianBlur 7×7, σ = 2, on **every** training image, **not** at eval | brightness/contrast jitter (p = 0.5), no blur | Unlikely. Blur at train only is a train/eval mismatch in their recipe. |
| Normalisation | train/eval presets: ImageNet mean/std. Inference demo `ELDefectSegmentation.py`: mean 0.5 / std 0.2 (inconsistent with their own training) | ImageNet mean/std at train and eval | No. We are self-consistent. Their demo's 0.5/0.2 is a mismatch in *their* release, not ours. |
| Channels | PIL `.convert('RGB')` (gray repeated) | gray repeated to 3 channels | Same |
| Eval resolution | `RandomResize(295, 295)`: image **and mask** resized to short side 295; IoU at that resolution | **native** resolution, up to 1076 px, model trained at 299 | **Yes, the main cause** (§1, §4). Fixed with `eval.infer_short=299`. Metrics then stay at native mask resolution, which is slightly stricter than the original. |
| Ignore 128 | `cross_entropy(ignore_index=128)`; crop pad 128; metric drops targets ≥ 5. (`collate_fn` pads with 255 but sizes are fixed, so it has no effect.) | CE/Dice ignore 128; pad 128 everywhere; metric drops 128 | Same |
| Loss | plain CE (optional sklearn-balanced weights) + 0.5 × aux CE | ENS-weighted CE + Dice (no background) | Slight. Our loss biases toward defects (thresholds < 0.5 help by +0.6–0.9). |
| Optimiser / schedule | SGD 0.005, momentum 0.9, wd 1e-4, poly 0.9, 100 epochs, no EMA | AdamW 1e-3, wd 1e-2, warm-up + cosine, EMA | Unknown, probably minor (the calibration run uses our recipe and reaches 46). |
| Model selection | lowest **train loss**; the "val" loader is the **test set** | smoothed val mIoU_4 (own module-grouped val split) | Their published numbers are effectively test-selected. Ours are honest but noisy (§6). |
| Reported mean | `iu.mean()` over **5** classes including background | mIoU_4 (classes 1–4) | Not a cause for PV-S3 (its 70.84 is the 4-class mean), but a factor if comparing to UCF-EL's own logs. |

## 8. Ranked causes and recommended fixes

| # | Cause | Evidence | Effect on test mIoU_4 | Fix |
|---|---|---|---|---|
| 1 | **Train/eval scale mismatch** (single-scale 299 training, native eval on cells up to 1076 px) | 39 large test cells hold 43% of crack FP, 87% of interconnect FP and 71% of interconnect GT; DeepLabV3+ ResNet-50 crack precision drops to 27.5% at native | **+4.3** (stage 1), **+15.7** (DeepLabV3+ ResNet-50) | Run inference at the training scale: `eval.infer_short: 299`, used for val *and* test; metrics stay at native resolution. **Add multi-scale training** (short side random 0.6–1.5 × 299, like the original), then re-check native vs s299 vs multi-scale TTA. |
| 2 | **Checkpoint selection driven by corrosion noise and scale-shifted val** | best.pt = corrosion spike at epoch 45; epoch 75 is better on val (s299) and test; DeepLabV3+ ResNet-50 native-val run kept epoch 8 | **+1.8** (stage 1), **+6.3** (DeepLabV3+ ResNet-50 run 1, epoch 28 vs epoch 8) | Validate with `infer_short`. Monitor a smoothed mean of crack/contact/interconnect, or mIoU_4 with a longer window (5–7) and an extra minimum-IoU guard. Keep the last checkpoint as a fallback. Don't stop on corrosion, which has only 6 val images. |
| 3 | **Label geometry and ambiguity ceiling** (contact rectangles, selective annotation, coarse crack polygons, partial busbar labels, unlabelled faint corrosion) | Both models: training-set crack about 69, contact about 50 IoU; DeepLabV3+ ResNet-50 vs LiteEL differ by only 3–5 points | Caps us at about mid-40s to low-50s under this protocol | Accept 46.4 (DeepLabV3+ ResNet-50 under the same protocol) as the reference rather than 70.84. Also report per-image (GT) IoU and F1. Consider boundary-tolerant metrics (e.g. a 2–3 px tolerance) as secondary results. |
| 4 | **Stage-1 false positives on dark cell borders and busbars** (crack on edge bands, interconnect on normal busbars) | §1 FP breakdown, §5 figures; DeepLabV3+ ResNet-50 does this much less | A few points on crack/interconnect precision | The stage-2 context modules (strip / coord-att / large-kernel) should target this. Add random cell-border crops and black-padding augmentation. For interconnect, consider an image-level presence head (gating) and the stage-3 rare-class sampler / copy-paste. |
| 5 | **Interconnect test set dominated by a few large modules** (M0093, M0106, M0118) | 71% of interconnect test GT in the 39 large cells | Interconnect IoU is very noisy (6–18) | Report interconnect per module and with/without the large cells. Never pick a threshold or epoch on interconnect alone. |
| 6 | Loss calibration (ENS-weighted CE + Dice → defect-biased) | Best val threshold is 0.3 for stage 1 | ≤ +0.9 | Optional. Keep argmax as the headline; the threshold choice doesn't transfer between models (0.3 vs 0.6). |
| – | Metric definition, normalisation, ignore handling | §3, §7 | none | No change needed. |

**Concrete next run.** Re-train stage 1 with all of the following:
- (a) `eval.infer_short: 299` for validation and test
- (b) multi-scale training resize
- (c) a monitor that excludes or down-weights corrosion

Based on the evidence above (stage 1 epoch 75 at s299 = 43.6), I expect at least 44 test mIoU_4, against 46.4 for DeepLabV3+ ResNet-50 under the same protocol. After that, stage 2/3 can be judged against **46.4**, not 70.8.

## 9. Code changes and reproduction

**What changed:**
- **New: `src/models/factory.py`.**
  - `build_model()` dispatches on `model.name`: `liteel_seg` or `smp_deeplabv3plus` / `smp_deeplabv3` / `smp_unet`.
  - It also provides the `SMPSeg` wrapper, which returns `{"seg": ...}` and pads to /32.
  - The trainer and evaluator now use it.
- **`src/engine/evaluator.py`:**
  - new `predict_proba()`, `decode()` and `load_ema_model()`
  - new `evaluate(..., bg_threshold=None, infer_short=None)`
  - `final_test()` reads `eval.bg_threshold` / `eval.infer_short` and records both in `test_results.json`
  - TTA probabilities are now averaged instead of summed. The argmax is unchanged.
- **`src/engine/trainer.py`:** validation passes `eval.bg_threshold` / `eval.infer_short`.
- **`src/data/transforms.py`:** native mode skips the /32 pad when `eval.infer_short` is set. The model pads internally, and a pre-pad would be rescaled into a dark border.
- **`scripts/evaluate.py`:** new `--bg-threshold` flag (output `test_results_thr<t>.json`).
- **New scripts:**
  - `scripts/diagnose.py`: per-image confusion matrices, threshold sweep, per-image metrics. Options: `--tag`, `--max-images`.
  - `scripts/plot_dynamics.py`
  - `scripts/diagnosis_figures.py`
- **New configs:** `configs/model/deeplabv3plus_r50.yaml`, `configs/train/calib_deeplabv3plus_r50.yaml`.
- **Defaults are unchanged.** `eval.infer_short` and `eval.bg_threshold` are unset, so existing configs behave exactly as before. **Unit tests: 64 passed.**

**Commands:**
```powershell
python scripts/diagnose.py --config configs/train/stage1_base.yaml --set train.deterministic=false
python scripts/diagnose.py --config configs/train/stage1_base.yaml --set train.deterministic=false eval.infer_short=299
python scripts/train.py --config configs/train/calib_deeplabv3plus_r50.yaml
python scripts/train.py --config configs/train/calib_deeplabv3plus_r50.yaml --set run_name=calib_deeplabv3plus_r50_s299 eval.infer_short=299
python scripts/plot_dynamics.py --run stage1_base
python scripts/diagnosis_figures.py --a configs/train/stage1_base.yaml --b configs/train/calib_deeplabv3plus_r50.yaml --b-set run_name=calib_deeplabv3plus_r50_s299
```

**Outputs:**
- `outputs/logs/<run>/diagnosis*/diagnosis.json`, plus per-image matrices in `*_cms.npz`
- `outputs/logs/<run>/dynamics.json`
- `outputs/logs/calib_deeplabv3plus_r50{,_s299}/test_results.json`
- `outputs/figures/diagnosis/`
