# How PV-S3 Gets 70.84% / 74.75% on UCF-EL, and Which Protocol We Should Use

> **Development report, kept for transparency; not a source for paper claims.** Model names follow the paper: LiteEL-Seg
> (`mnv3_os16_aspp`), LiteEL-Seg-S32 (`final_e6`), DeepLabV3+ ResNet-50 (`final_r50`). "LiteEL-Seg" with another encoder
> or decoder means an earlier prototype. Results here use at most 3 seeds and are superseded by the 5-seed results in `CLAIMS.md`:
> LiteEL-Seg 52.97 ± 1.29, LiteEL-Seg-S32 51.75 ± 1.43, DeepLabV3+ ResNet-50 53.88 ± 1.06 mIoU_4. LiteEL-Seg vs
> DeepLabV3+ ResNet-50: not significantly different (Holm p = 0.51), not proven equivalent at ±2 points (TOST p = 0.093).

- **Date:** 2026-10-25
- **Environment:** conda env `c2f-seg`, `deterministic=false`. `Dataset/` was not modified.
- **PV-S3 code:** `https://github.com/abj247/PV-S3`, branch `main`, last pushed 2025-09-26.
  - It was downloaded as a source archive into `external/PV-S3/` because `git` is not installed on this machine. The content is the same, but there is no git history.
  - Line references below are to that copy.
- **Paper:** Jha, Rawat, Vyas, *EAAI* 160 (2025) 111790, arXiv 2404.13693. Its Table 3 reports:
  - DeepLabv3+ FSL (100% labels): **70.84**
  - PV-S3 SSL (100% labels): **74.75**

  Both are means over Crack, Contact, Interconnect and Corrosion.

---

## 0. Summary

**PV-S3's numbers are not comparable with ours. The main reason is that PV-S3 treats background as the ignore class, in training and in evaluation.**

1. **Background is excluded from the metric.**
   - With `ignore_index = 0`, every ground-truth background pixel is removed before IoU is computed.
   - So a defect predicted on background is **never a false positive**. Only confusion *between* defect classes, and missed defect pixels, lower the score.
   - The same `ignore_index = 0` is used in the training loss, so their models are never taught what background is.
2. **This metric alone lifts the same predictions by 20–30 points:**

   | Model | Our protocol | PV-S3 protocol |
   |---|---|---|
   | stage 1 best.pt (native) | 37.42 | 64.63 |
   | DeepLabV3+ ResNet-50 calibration | 46.41 | 66.92 |
   | the same DeepLabV3+ ResNet-50 on PV-S3's own val list | 51.87 | 74.63 |

   The last row lands exactly between the paper's 70.84 and 74.75.
3. **Faithful reproduction of their supervised setup.** I re-implemented it: their split, CE with background ignored, 224 crops, SGD/poly, 30 epochs, last epoch reported, full-image evaluation with their metric.
   - A DeepLabV3+ ResNet-50 trained this way scores **87.53** under their protocol, *higher* than the paper.
   - The same model scores **8.21** under ours. It never predicts background (background IoU 0.0), because it was never trained to.
   - **So ~70% is reproducible under their protocol and is easily exceeded.** It measures "which defect class is this, given that the pixel is a defect", not segmentation.
4. **Their split is not the UCF-EL split.**
   - It is a random cell-level split: 13,070 train / 3,257 "validation" cells. 317 of the 322 val modules also appear in train.
   - There is no separate test set; the val list is the reported set, and the reported checkpoint is the last epoch.
   - Their masks are not distributed, and the repository contains no fully supervised training path.
5. **Recommendation:** in our paper, use **our protocol** (dataset-level IoU on the official UCF-EL test split, background counted as a class, mIoU over the 4 defect classes) as the headline. Report the PV-S3-protocol number only as a clearly labelled secondary column. Never compare our-protocol numbers against 70.84 / 74.75.

---

## 1. The PV-S3 protocol in detail

### 1.1 Split and data

| Item | What the code does | Reference |
|---|---|---|
| Split files | `main/Dataloader/el_splits/`: `{1307,2614}_train_{supervised,unsupervised}.txt` and `val.txt`. File name = `f"{n_labeled_examples}_{split}.txt"`. | `Dataloader/pvs3.py:37-47` |
| Train set | 13,070 cells (2,614 + 10,456 = 1,307 + 11,763; the same cell set). 20% labelled = 2,614. | split files |
| Fully supervised (100%) | **No split file and no code path.** `main.py:121` defaults `--labeled_examples 13448`, which matches no file. `config_deeplab_v3+.json:12-13` is `supervised: false, semi: true`. In `_warm_up`, the only teacher-only training loop, `total_loss.backward()` is commented out, so it never trains. The FSL baseline code is therefore not in the repository. | `main.py:121`, `train.py:174-177` |
| "Validation" = reported set | `val.txt`: **3,257 cells**, all under `images/validation/`. It is the only held-out list; there is no test list. | `pvs3.py:39-40`, `config:54-61` |
| How the split relates to UCF-EL | A random cell-level split of 16,327 UCF-EL cells, **including defect-free cells**. My mapping of the val list onto UCF-EL: 2,202 cells with defects, 1,030 defect-free, 25 unannotated. Of these, 1,765 are in UCF-EL `train_images.csv` and **437 in UCF-EL `test_images.csv`**. Another **1,769 UCF-EL test cells are in the PV-S3 train list**. 317 of 322 val modules also appear in train (same-module leakage). | `scripts/make_pvs3_split.py`, `outputs/splits_pvs3/split_summary.json` |
| Masks | Their own: `annotations/{training,validation}/<stem>.png`, without the UCF `Annotated_` prefix. `dataset/EL/UCFSolar/` in the repository is an empty placeholder, so the masks are **not public**. | `pvs3.py:49-58`, `dataset/EL/UCFSolar/*/deleteme.md` |
| Classes | `num_classes = 5`. `inference.py:16` lists them as `['Crack', 'Interconnect', 'Contact', 'Corrosion']`, which is a different order from the UCF masks (1 crack, 2 contact, 3 interconnect, 4 corrosion). The contact/interconnect columns in their tables may therefore be swapped; this can't be verified without their masks. | `pvs3.py:31`, `inference.py:16` |

### 1.2 Pre-processing

| Stage | Pre-processing | Reference |
|---|---|---|
| Train | Long side resized to a random 0.5–2.0 × 299 (bicubic image, nearest mask), random **224** crop (pad: image = ImageNet mean, mask = 0 = ignored), h-flip. Labelled images use the *strong* view: ColorJitter(0.5, 0.5, 0.5, 0.25) with p 0.8, RandomGrayscale 0.2, Gaussian blur p 0.5. ImageNet normalisation. | `base_dataset.py:99-126, 60-90, 132-156, 179-194`, `train.py:213` |
| **Test** | **No resize, no crop.** The val loader has no `base_size` or `crop_size`, so `_val_augmentation` only normalises. The image is bilinearly resized to the next multiple of 8 (`align_corners=True`), predicted with the **mean of the two EMA teachers**, and the logits are resized back to H×W. The metric is computed on the **full native mask**. They do not evaluate 224 centre crops or resized masks. | `config:54-61`, `base_dataset.py:158-177`, `train.py:338-357` |

### 1.3 Ignore handling (the decisive part)

- **Background = ignore.**
  - `ignore_index = 0`: `config:7`, `pvs3.py:68`, `main.py:89`, `train.py:30`
  - Training loss: `F.cross_entropy(..., ignore_index=0)` (`EntireModel.py:51, 63`; `losses.py:31`), so background is never supervised.
  - Metric: `eval_metrics` sets `target[target == 0] = -1` (`metrics.py:75-76`), then `predict * (target > 0)` zeroes every prediction on GT background (`metrics.py:58-62`).
- **128 pixels.** The code never mentions them.
  - Their CE would fail on a target ≥ 5, so their masks cannot contain 128. Whatever UCF-EL marks as 128 must have been remapped, presumably to 0.
  - Taken literally on UCF-EL masks, `histc(min=1, max=5)` drops label 129 from `area_lab`, but predictions on those pixels stay in `area_pred` (`metrics.py:62-66`).
  - I implemented both: **default = 128 ignored**, and `pvs3_count128` = the literal behaviour.

### 1.4 How IoU and mIoU are computed

- **Accumulation.** Per-image histograms of intersection, prediction and label areas are **summed over the whole set** (dataset-level, not per-image or per-batch).
- **Per-class scores:** `IoU = inter / (eps + union)`, `prec = inter / (eps + pred)`, `recall = inter / (eps + lab)`.
- **Empty classes:** there is no NaN skipping, so an empty class scores 0.
- **Logged mean.** `Mean_IoU = IoU.mean()` over **5 entries**, where the background entry is always 0. The logged value is therefore 0.8 × the 4-class mean.
- **Paper mean.** The paper's Table 3 "Average" is the plain mean of the 4 defect rows (88.38, 52.92, 59.70, 82.39 → 70.85), i.e. background is excluded.
- References: `train.py:365-386`, `metrics.py:57-79`.

### 1.5 Which checkpoint is reported

- `epochs: 30`, `val_per_epochs: 30`, `save_period: 10` (`config:63-69`).
- Validation runs **once, after the last epoch** (`base_trainer.py:219-224`). There is no model selection, so the reported number is the **last epoch**, evaluated on the val list, which is also the reported set.
- The paper (Training Details) states "30 epochs", batch 16, base size 299, crop 224. It does not specify the checkpoint, the test-time resolution or the background handling.

### 1.6 Other issues seen in the code

- `_warm_up` never back-propagates (`train.py:175`).
- `_get_seg_metrics` swaps the precision and recall denominators and has an F1 operator-precedence bug (`train.py:566-568`). It is used only for training-time logging.
- The validation loss uses `F.cross_entropy` with ignore 0 on 5 classes (`train.py:362`).

## 2. Our implementation of their protocol

- **`src/metrics/segmentation_metrics.py: pvs3_metrics()`**
  - Computes the PV-S3 metric from our dataset-level confusion matrix: GT rows 1–4 only, `area_pred` summed over those rows, eps instead of NaN.
  - `ConfusionMatrix` now also counts predictions on ignore pixels (`ignore_pred`) for the literal-128 variant.
  - Every evaluation now returns `res["pvs3"]` and `res["pvs3_count128"]`.
- **`tests/test_pvs3_metric.py`**
  - Contains a verbatim port of PV-S3's `eval_metrics` / `batch_intersection_union`.
  - Checks that our implementation matches it exactly on random predictions, with and without 128 pixels.
  - Also checks that a "crack everywhere" prediction scores crack IoU 1.0 under PV-S3 and 4/64 under ours.
  - All 67 tests pass.
- **`eval.protocol: ours | pvs3`**
  - Selects the headline in `final_test` (`test_results.json` gains `protocol`, `headline_mIoU_4`, `pvs3_protocol`, `pvs3_protocol_count128`) and the monitored metric in the trainer.
  - `scripts/eval_protocols.py` evaluates any checkpoint under both protocols on three sets.
- **Eval sets:**
  - `ucf_test`: the official UCF-EL test split, 2,289 cells
  - `pvs3_val`: PV-S3's val list, the 2,202 cells that have a mask. The defect-free cells contribute zero pixels under their protocol, so leaving them out changes nothing.
  - `pvs3_val_ucftest`: the 437 of those that are UCF-EL test cells, unseen by our models
- **Inference modes:** `native` (their test-time handling) and `s299` (our training-scale inference). All rows are dataset-level and use EMA weights. Full results: `outputs/logs/protocol_comparison.json`.

## 3. Reproducing their fully supervised setup

There is no FSL code in the repository, so I re-implemented their setup in our pipeline. Config: `configs/train/pvs3_repro_deeplabv3plus_r50.yaml`. Split CSVs come from `scripts/make_pvs3_split.py`.

**What matches their setup:**
- Split: PV-S3 train list (8,931 cells with a mask; defect-free cells have no supervised pixels under their loss)
- Loss: CE with **background as ignore** (`loss.ignore_background`), no class weights
- Augmentation: random 0.5–2.0 × 299 resize, 224 crop, h-flip, strong contrast jitter
- Optimisation: SGD lr 1e-2, momentum 0.9, wd 1e-4, per-iteration poly 0.9, 30 epochs, batch 16
- Model: DeepLabV3+ ResNet-50 at **output stride 8**, as in their dilated backbone
- Evaluation: full image, PV-S3 metric, **last epoch**

**What differs:**
- smp ImageNet ResNet-50 instead of their Google-Drive backbone weights
- an EMA of one model instead of two EMA teachers
- no hue jitter or blur
- UCF-EL masks instead of their unpublished masks

### Results

`pvs3_repro_deeplabv3plus_r50`, last.pt = epoch 30:

| Eval set / inference | **PV-S3 protocol** mIoU_4 | crack | contact | interconnect | corrosion | Our protocol mIoU_4 | Our background IoU |
|---|---|---|---|---|---|---|---|
| **PV-S3 val, native (their exact protocol)** | **87.53** | 94.5 | 82.4 | 76.4 | 96.8 | **8.21** | 0.0 |
| PV-S3 val, s299 | 89.06 | 94.6 | 82.5 | 82.1 | 97.1 | 8.53 | 0.0 |
| PV-S3 val ∩ UCF test (437), native | 80.65 | 94.6 | 84.4 | 51.6 | 91.9 | 6.80 | 0.0 |
| UCF-EL test, native (but 1,769 of these cells were in its train list) | 88.32 | 93.3 | 82.4 | 81.3 | 96.4 | 6.49 | 0.0 |
| PV-S3 val, native, literal-128 variant | 42.54 | | | | | | |

- **Per-class precision / recall, PV-S3 val, native** (crack / contact / interconnect / corrosion): P 96.6 / 92.0 / 88.9 / 99.0, R 97.8 / 88.7 / 84.5 / 97.8.
- **Training curve:** PV-S3-metric val was 72.68 at epoch 5 and 85.62 at epoch 11, then plateaued at about 87.5. In our metric it stayed below 10 throughout (`outputs/logs/pvs3_repro_deeplabv3plus_r50/metrics.csv`).

**Is 70.84 / 74.75 reproducible?**
- **Under their protocol, yes, and it is exceeded:** 87.5 vs 70.8 (FSL) and 74.8 (SSL).
- **The exact values cannot be reproduced** because:
  - their masks, FSL training code and backbone weights are not available
  - their contact/interconnect class labelling is ambiguous
- The gap above the paper may come from their masks: for example, 128-type regions mapped to a class rather than ignored (the literal-128 variant drops to 42.5), or different polygon rasterisation.
- **The protocol, not the model, sets the level.** A network that labels every pixel as "some defect" and only has to pick the right defect type scores in the 70–90 range.

## 4. Our checkpoints under both protocols (side by side)

Dataset-level mIoU_4 (classes 1–4), EMA weights. Per-class IoU order: crack / contact / interconnect / corrosion.

| Model (checkpoint) | Eval set | Inference | **Ours** mIoU_4 | Ours per-class IoU | **PV-S3** mIoU_4 | PV-S3 per-class IoU |
|---|---|---|---|---|---|---|
| stage1_base best.pt (ep 45) | UCF test | native | 37.42 | 57.1 / 39.3 / 6.3 / 46.9 | **64.63** | 76.6 / 48.3 / 54.3 / 79.3 |
| | UCF test | s299 | 41.73 | 58.2 / 45.6 / 13.7 / 49.4 | 64.48 | 78.9 / 61.5 / 35.5 / 82.0 |
| | PV-S3 val* | s299 | 45.29 | 63.4 / 46.3 / 17.9 / 53.6 | 68.23 | 81.7 / 61.9 / 60.4 / 68.8 |
| | PV-S3 val ∩ UCF test | s299 | 42.75 | 65.5 / 45.8 / 6.0 / 53.7 | 75.32 | 81.5 / 61.6 / 62.8 / 95.3 |
| stage1_base epoch 75 | UCF test | native | 38.41 | 59.3 / 40.9 / 7.4 / 46.1 | 64.93 | 78.2 / 50.1 / 46.5 / 84.9 |
| | UCF test | s299 | 43.57 | 64.3 / 47.0 / 8.9 / 54.1 | 63.03 | 79.3 / 63.5 / 20.9 / 88.4 |
| | PV-S3 val* | s299 | 48.66 | 70.3 / 48.4 / 16.4 / 59.6 | **72.00** | 83.7 / 64.6 / 62.0 / 77.7 |
| | PV-S3 val ∩ UCF test | s299 | 44.01 | 69.5 / 47.2 / 6.2 / 53.1 | 74.01 | 81.2 / 63.1 / 55.6 / 96.2 |
| calib_deeplabv3plus_r50_s299 best.pt (ep 48) | UCF test | native | 30.73 | 25.6 / 34.6 / 8.5 / 54.2 | 58.76 | 71.2 / 45.9 / 23.9 / 94.1 |
| | UCF test | s299 | **46.41** | 67.1 / 49.8 / 15.1 / 53.6 | **66.92** | 80.3 / 66.1 / 26.4 / 94.9 |
| | PV-S3 val* | s299 | 51.87 | 72.1 / 51.3 / 19.9 / 64.2 | **74.63** | 84.1 / 67.4 / 53.0 / 94.0 |
| | PV-S3 val ∩ UCF test | s299 | 48.77 | 72.7 / 50.1 / 21.5 / 50.7 | 82.79 | 83.5 / 66.1 / 85.9 / 95.6 |
| stage1_base_v2 best.pt (ep 22, Task A) | UCF test | s299 | 43.71 | 63.1 / 44.5 / 10.0 / 57.2 | 61.01 | 75.4 / 59.8 / 21.8 / 87.0 |
| | PV-S3 val ∩ UCF test | s299 | 45.48 | 67.3 / 45.2 / 6.6 / 62.9 | 68.58 | 78.1 / 60.1 / 45.0 / 91.1 |
| stage1_base_v2 last.pt (ep 52, Task A) | UCF test | s299 | 46.39 | 63.2 / 46.3 / 16.5 / 59.5 | 68.79 | 78.6 / 61.2 / 57.8 / 77.5 |
| | PV-S3 val ∩ UCF test | s299 | 45.36 | 68.4 / 46.4 / 4.4 / 62.2 | 70.08 | 81.2 / 61.0 / 56.0 / 82.1 |
| PV-S3-setup DeepLabV3+ ResNet-50 (last, ep 30) | PV-S3 val | native | 8.21 | 12.8 / 4.4 / 2.2 / 13.5 | **87.53** | 94.5 / 82.4 / 76.4 / 96.8 |

\* For models trained on UCF-EL train, PV-S3 val is contaminated: 1,765 of its 2,202 cells are in UCF-EL train/val. The 437-cell "PV-S3 val ∩ UCF test" rows are the clean comparison on their images.

**How to read the table:**
- **Recall is identical in both protocols** (the same GT areas). Only precision changes.
  - Under PV-S3 it rises to 88–99% for every model, because background false positives are free.
  - For example, calib DeepLabV3+ ResNet-50 crack precision on UCF test (s299) is 79.2% ours vs 98.1% PV-S3.
- **The PV-S3 metric rewards over-prediction.**
  - Our models (trained to predict background) score 61–75 under it.
  - A model that never predicts background scores 87.5 under it and 8 under ours.
  - The number therefore cannot tell a usable segmenter from a useless one.
- **Interconnect and corrosion under PV-S3 are very noisy.**
  - There are only 46 / 15 val images, and the scores vary by more than 30 points between inference modes or checkpoints (stage 1 epoch 75 interconnect: 62.0 on PV-S3 val vs 20.9 on UCF test).

## 5. Recommendation for the paper

1. **Primary protocol: ours.**
   - Official UCF-EL split (`training/train_images.csv` / `test_images.csv`); our validation split comes from train by module, and test is never used for selection.
   - Dataset-level confusion matrix at native mask resolution, with ignore = 128.
   - Background counted as a class in the confusion matrix.
   - Headline = mIoU over the 4 defect classes, plus per-class IoU / precision / recall / F1, plus mIoU_5.
   - Inference at the training scale (`eval.infer_short`), stated explicitly.
   - This penalises false alarms on healthy cell area, which is what matters for inspection. It is also the definition the original UCF-EL code uses (dataset-level confusion matrix, 128 ignored, background included: `training/utils.py:73-95`).
2. **Our reference numbers.** On the official test split, under this protocol, the honest reference for the PV-S3-class model (DeepLabV3+ ResNet-50) is **46.4 mIoU_4** (`calib_deeplabv3plus_r50_s299`). Our models should be compared with that, not with 70.84 / 74.75.
3. **Secondary column, for comparison with PV-S3 only.**
   - Report "mIoU_4 (PV-S3 protocol: background pixels ignored)" computed with `eval.protocol: pvs3` on the same official test split.
   - Add a footnote listing the differences: background ignored, a random cell-level split with module overlap, unpublished masks, the last epoch on the reported set.
   - Example: calib DeepLabV3+ ResNet-50 gives 66.9 and stage1_base_v2 last gives 68.8 on UCF test.
4. **Do not train with `ignore_index = 0`** to chase their protocol. It produces a model that is useless as a segmenter (8% mIoU, background IoU 0) while scoring 87.5 on their metric.
5. **Phrasing for related work:** "PV-S3 reports 70.84 / 74.75 mIoU using a metric that excludes background pixels and a random cell-level split; under that protocol a DeepLabV3+ ResNet-50 re-implementation reaches 87.5, while the same metric applied to our model gives X. Under the standard protocol (background counted), DeepLabV3+ ResNet-50 reaches 46.4 on the official split."

## 6. Appendix: Task A, stage1_base_v2 (diagnosis fixes)

**Config:** `configs/train/stage1_base_v2.yaml`
- `eval.infer_short = 299` for validation and test
- multi-scale training: random short side 0.6–1.5 × 299, then the 288 crop (`augment.scale_range`; `RandomResizeShortSide` in `src/data/transforms.py`)
- monitor: 5-epoch smoothed mean IoU of crack, contact and interconnect (`eval.monitor_classes`; mIoU_4 still logged)
- patience 30, max 200
- `last.pt` saved every epoch (`train.save_last`)
- launched in a separate PowerShell window

**Incident.**
- At 09:50 Windows ran out of virtual memory (System log: Resource-Exhaustion 2004 / "Out of Virtual Memory" popup), and the v2 process died after epoch 13.
- Cause: three jobs ran at once. On Windows each spawned DataLoader worker commits about 2 GB (it loads torch/CUDA), so 8 train + 8 val workers per job exceeded the 53 GB commit limit.
- Fix: I resumed v2 from `epoch_0013.pt` in a new window with `--resume`, which restores the exact state, and from then on ran at most one other light job beside it.
- Side effect: the resumed run logged a new CSV column under the old header. I repaired the file (backup in `metrics.csv.bak`), and `_write_csv` now rewrites the header when columns change.

**Result.**
- Early stop at epoch 52. best.pt = epoch 22 (smoothed monitor 40.25).
- **Test mIoU_4 = 43.71** (s299 inference, native-resolution metric). The original stage 1 scored 37.42.
- The last epoch (52) scores **46.39** on test, matching the DeepLabV3+ ResNet-50 calibration (46.41) with 1.46 M vs 26.7 M parameters.

**Remaining selection issue.**
- With corrosion removed from the monitor, **interconnect (35 val images) now drives early stopping**.
- Val interconnect peaked at 20.3% at epoch 22 and then sat at 12–17%, while crack (62 → 63) and contact (38 → 40) kept improving.
- Next step: monitor crack + contact only, or use val loss, and treat interconnect/corrosion as report-only classes; or keep last.pt.
- Curves: `outputs/figures/diagnosis/dynamics_stage1_base_v2.png`.

## 7. Files added or changed

**New files:**
- `external/PV-S3/`: source copy, read-only reference
- `scripts/make_pvs3_split.py` → `outputs/splits_pvs3/{train,val,test}.csv`, `split_summary.json`
- `scripts/eval_protocols.py` → `outputs/logs/protocol_comparison.json`
- `tests/test_pvs3_metric.py`
- configs: `configs/train/stage1_base_v2.yaml`, `configs/train/pvs3_repro_deeplabv3plus_r50.yaml`, `configs/model/deeplabv3plus_r50_os8.yaml`

**Changed files:**
- `src/metrics/segmentation_metrics.py`: `pvs3_metrics`, `ignore_pred`
- `src/engine/evaluator.py`: `eval.protocol`, `headline`, PV-S3 fields in JSON
- `src/engine/trainer.py`: `eval.monitor_classes`, `eval.protocol` monitor, `train.save_last`, `train.optimizer: sgd`, `train.schedule: poly`, `loss.ignore_background`, CSV header repair
- `src/engine/scheduler.py`: `warmup_poly`
- `src/data/transforms.py`: `augment.scale_range`
- `scripts/plot_dynamics.py`: reads both old and new CSV formats

**Defaults are unchanged.** Older configs behave exactly as before.
