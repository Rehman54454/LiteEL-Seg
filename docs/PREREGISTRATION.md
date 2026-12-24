# Pre-registration: LiteEL-Seg paper suite (EAAI)

- **Written:** 2026-11-01, before any training in this suite.
- **Status:** frozen. Any change goes in the **Amendments** section at the end, with the date and the reason. The text above that section is never edited.

## 0. Scope and invariants

**Environment.** Conda env `c2f-seg`, `deterministic=false`, RTX 5060 Ti 16 GB. `Dataset/` is never modified.

**Existing artefacts.** No existing run, config, checkpoint, log or report is modified, moved or retrained. Specifically:
- Everything new goes into new configs (`configs/train/ps_*.yaml`, `configs/model/ps_*.yaml`), new run names (prefix `ps_`) and `outputs/paper_suite/`.
- Phase-1 and Phase-3 runs reuse an existing config unchanged and differ only in `seed` and `run_name`.

**Code changes.** Shared code changes are optional config keys with unchanged defaults. The full test suite is rerun after every code change.

**Execution.**
- One GPU job at a time, in one separate terminal window.
- Every training run uses `--resume --no-test`.
- `outputs/paper_suite/PROGRESS.md` is updated after every run.

**Test split.**
- The official TEST split is never used for any decision. It is evaluated once per phase, after all training in that phase is complete.
- Selection decisions use the official VAL split only (`outputs/splits/val.csv`, 975 cells).

## 1. Fair recipe ("final recipe")

The final recipe is `configs/train/final_e6.yaml`, the same as `final_r50.yaml` and `mnv3_os16_aspp.yaml` with only the model swapped:
- full official train split (8,587 cells)
- short side 448, multi-scale 0.6–1.5, 416 crop, flips / rot90 / jitter
- inverse-sqrt class weights capped at 3× (crack, contact) and 10× (interconnect, corrosion) background
- CE + Dice + background OHEM 0.5 (top 20 %)
- AdamW lr 1e-3, wd 1e-2, 5-epoch warm-up + cosine, bf16, batch 16, 100 epochs, EMA 0.999
- `last.pt` (EMA weights), inference at short side 448

**Baselines** use this train config byte-for-byte except `run_name` and `model_config`.
- The only permitted per-model exception is batch size, if a model does not fit in 16 GB at batch 16. In that case it uses gradient accumulation to an effective batch of 16, and this is recorded as an amendment.
- No per-baseline hyper-parameter tuning.

## 2. Our protocol (headline metric)

- Official UCF-EL test split (2,289 cells).
- Dataset-level confusion matrix at native mask resolution, ignore = 128, background counted as a class.
- **Primary endpoint: mIoU_4**, the mean IoU of crack, contact, interconnect and corrosion, on the test split, `last.pt`.
- **Secondary:** mIoU_5, and per-class IoU / precision / recall / F1.
- The PV-S3 protocol (background pixels removed from loss and metric) is reported only in the PV-S3 tables (T2, T3, and the PV-S3 columns of T7).

## 3. Runs

Seeds for the main comparison are **42, 43, 44, 45, 46**. Existing seeds 42–44 are reused, never retrained.

### Phase 1: extra seeds, final recipe (6 new runs)

| Model | Existing (reused) | New runs | Config (unchanged) |
|---|---|---|---|
| G2 `mnv3_os16_aspp` | s42, s43, s44 | `mnv3_os16_aspp_s45`, `_s46` | `configs/train/mnv3_os16_aspp.yaml` |
| final_e6 | s42, s43, s44 | `final_e6_s45`, `_s46` | `configs/train/final_e6.yaml` |
| final_r50 | s42, s43, s44 | `final_r50_s45`, `_s46` | `configs/train/final_r50.yaml` |

These six runs keep the original run-name pattern so they line up with seeds 42–44. Like every new run in this suite, they write to `outputs/paper_suite/checkpoints/<run>` and `outputs/paper_suite/logs/<run>`, set with `--set paths.checkpoints_dir=… paths.logs_dir=…`. Nothing under `outputs/checkpoints` or `outputs/logs` is touched.

### Phase 2: lightweight baselines, final recipe (25 runs, plus 25 for B5 if installable)

| ID | Model | Implementation | Pre-training | Runs |
|---|---|---|---|---|
| B1 | LR-ASPP MobileNetV3-Large | `torchvision.models.segmentation.lraspp_mobilenet_v3_large(weights=None, weights_backbone=IMAGENET1K_V1, num_classes=5)` | ImageNet backbone | `ps_b1_lraspp{,_s43..._s46}` |
| B2 | SegFormer-B0 | smp `Segformer(encoder_name="mit_b0")` | ImageNet (smp weights) | `ps_b2_segformer_b0{…}` |
| B3 | U-Net ResNet-18 | smp `Unet(encoder_name="resnet18")` | ImageNet | `ps_b3_unet_r18{…}` |
| B4 | DeepLabV3+ MobileNetV2 | smp `DeepLabV3Plus(encoder_name="mobilenet_v2")` | ImageNet | `ps_b4_dlv3p_mnv2{…}` |
| B5 | PV-MambaSeg | official code (github.com/Taraseu/PV-MambaSeg), wrapped to our trainer | as in the official code | `ps_b5_pvmambaseg{…}` |

- Params, GFLOPs@448 and bs32 fp16 throughput are measured and recorded for every baseline before its training.
- **B5 is conditional.** It runs only if `mamba_ssm` / Triton can be installed natively on Windows, or under WSL2. If neither works, B5 is skipped and the exact reason is documented. That counts as a documented outcome, not an amendment.

### Phase 3: PV-S3-protocol table

All runs use the recipe of `configs/train/e7_pvs3_protocol.yaml`: PV-S3 split, background ignored, 224 crops at 0.5–2.0 × 299, SGD 1e-2 poly, 30 epochs, last epoch. Models are scored with the PV-S3 metric on the PV-S3 evaluation list (2,202 cells).

| Model | Existing | New runs |
|---|---|---|
| final_e6 network (e7) | s42 (`e7_pvs3_protocol`) | `e7_pvs3_protocol_s43` … `_s46` (4) |
| G2 | s42–s44 (`g2_pvs3_protocol*`) | `g2_pvs3_protocol_s45`, `_s46` (2) |
| best two Phase-2 baselines | – | `ps_<id>_pvs3{,_s43…_s46}` (10) |

- **Selecting the two baselines.** The "best two" are the two baselines with the highest **mean VAL mIoU_4** over their 5 seeds. That is the `last.pt` EMA validation value at epoch 100, as logged by the trainer. Ties are broken by fewer GFLOPs.
- **Faithfulness check.** The official PV-S3 code (`external/PV-S3`) is run in a separate conda env (`pvs3`, never `c2f-seg`), fully supervised, on UCF-EL masks converted to its format. Its score under its own metric is reported as is, with every adaptation listed. Where background is excluded from the loss and from the metric is quoted with file and line.

### Phase 4: second dataset (CSB)

- **Data.** CSB from github.com/TheMakiran/BenchmarkELimages goes into `external_data/CSB/`.
- **Classes.** crack, gridline, inactive (the three used by PV-S3), plus background. All other labels are mapped to background, and unlabeled pixels (if any) to ignore = 128.
- **Split.**
  - The benchmark's own train / val / test split is used if it has one.
  - Otherwise: a fixed split with seed 0, grouped by module when module IDs are available, 70 / 15 / 15 by image count.
  - The split is written to `outputs/paper_suite/csb_splits/` and frozen before any CSB training.
- **Models.** G2, final_e6, final_r50 and the same two baselines selected in Phase 3. Seeds 42–46, giving 25 runs named `ps_csb_<model>{,_s43…_s46}`.
- **Recipe.** The final recipe with only `num_classes` (4) and the class-weight cap vector changed: background 1, crack 3, gridline 3, inactive 10. Resolution and crops are scaled to keep the same short-side 448 if the images allow; otherwise the deviation is recorded as an amendment.
- **Reported.** Our protocol (mIoU over the 3 defect classes, background counted) and the PV-S3 metric on the same predictions.
- **Optional:** PSCDE, only if it can be downloaded publicly. It is not part of the confirmatory analysis.

## 4. Statistical analysis (fixed)

Unless noted, statistics are on the primary endpoint (test mIoU_4, our protocol). The unit of replication is the training seed (n = 5).

1. **Descriptive:** mean, sample std (ddof = 1), and 95 % CI = mean ± t(0.975, n−1) · std / √n.
2. **Bootstrap CI over test images** (1,000 resamples, numpy seed 0):
   - Per-image confusion matrices are summed over a resample of the 2,289 test cells drawn with replacement.
   - The same resample is applied to every seed, and the seed-mean mIoU_4 is recorded.
   - Percentile 2.5 / 97.5 gives the CI. The same is done per class.
3. **Equivalence (TOST)** for G2 vs final_r50 and final_e6 vs final_r50:
   - Pre-registered margin **Δ = ±2.0 mIoU_4 points**.
   - Welch-type TOST (unequal variances, Welch–Satterthwaite df) at α = 0.05, i.e. the 90 % CI of the difference inside (−2, +2).
   - Also reported: the smallest symmetric margin at which equivalence would be declared, = max(|90 % CI bounds|).
   - A paired-by-seed TOST is reported as supplementary.
4. **Difference tests vs final_r50** for every other model in T4:
   - Welch's t-test (two-sided) and the paired-by-seed t-test (same seed number).
   - Holm–Bonferroni correction across all comparisons within each table, applied separately to the Welch family and the paired family.
5. **Per-class** IoU (and P / R for interconnect and corrosion) with seed t-CIs and bootstrap CIs.
6. **No outlier removal and no seed selection.** Every trained seed is reported.
7. **PV-S3 table (T2):** mean ± std over 5 seeds. Published numbers are cited as single values and are not tested statistically, because their seeds and variance are unknown.

## 5. Efficiency (Phase 6)

Measured for G2, final_e6, final_r50 and every baseline:

| Metric | How it is measured |
|---|---|
| Params | – |
| GFLOPs@448 | 2 × MACs from `thop` at 1×3×448×448 (thop does not count some functional ops; stated in the table) |
| Model file size | MB of fp32 `state_dict` |
| Peak inference memory | `torch.cuda.max_memory_allocated`, batch 1 and batch 32 |
| GPU latency | batch 1, fp32 and fp16 autocast, 448², 50 warm-up + 200 timed iterations, median |
| GPU throughput | bs32 fp16 |
| CPU latency | batch 1, ONNX Runtime (CPUExecutionProvider, all threads, Ryzen 7 7700), opset 17, median of 100 |

The ONNX export is verified by the max absolute difference of the logits against PyTorch fp32 on 5 test images.

## 6. Outputs

- **Tables** T1–T8 (Markdown and LaTeX booktabs): `outputs/paper_suite/tables/`.
- **Figures** 1–8 (PNG 300 dpi and PDF): `outputs/paper_suite/figures/`.
  - The qualitative grid uses a seeded draw (seed 0), 2 cells per class from the test split.
  - It uses the seed-42 models; no cell is chosen by looking at predictions.
- **Release folder:** `release/`, made by copying only.
- **Final report:** `outputs/paper_suite/PAPER_FINAL_REPORT.md`.

## Amendments

All of these were made on 2026-11-01, before any run they affect was trained.

### A1. CSB version and split

The benchmark repository holds three labelled versions:
- `dataset_20211104`, the 24-class original;
- `dataset_20220723`;
- `dataset_20221008`.

**Decision.** Use `dataset_20221008`, the latest version and the one described in Pratt et al. 2023. Its official `train` / `val` / `test` folders are used as given:
- 2,212 train images, which are 553 originals plus the dataset's own flip / mirror / rotate copies;
- 70 val images;
- 72 test images;
- all 512 × 512.

**Module grouping.** The official split is by cell, not by module:
- 36 of the 72 test cells come from modules that also appear in train;
- no test cell appears in train.

This is reported as a limitation. Under section 3 the official split takes precedence, so no module-grouped re-split is made.

**Label mapping**, as pre-registered: crack = 14, gridline = 15, inactive = 11, everything else = background. Results are in `outputs/paper_suite/csb_splits/split_summary.json`.

### A2. Headline metric on CSB

On CSB the headline metric is the mean IoU over the 3 defect classes ("mIoU_3"). The code key `mIoU_4` means "mean over classes 1..K−1" and holds this value.

### A3. Class-weight cache for CSB

CSB runs write their class-weight cache to `outputs/paper_suite/class_weights.json`, via the new optional key `loss.class_weights.cache_path`. This keeps the shared `outputs/class_weights.json` untouched.

### A4. B5 PV-MambaSeg skipped

The official repository does not contain the proposed model. The documented outcome is in `outputs/paper_suite/skipped/ps_b5_pvmambaseg.txt`.

### A5. Official PV-S3 code run

The released code has no working fully supervised path:
- mode `sup` crashes at `train.py:218` and `train.py:253`;
- `EntireModel.forward` always needs unlabelled data.

The closest unmodified run is therefore their trainer with all training labels (8,931 cells with UCF masks) and `--unsup_weight 0`. That gives supervised cross-entropy with ignore_index 0, plus their two EMA teachers.

Further settings:
- lr 0.01 (their config value), 30 epochs, batch 16, their single fixed seed (42, `main.py:52-54`);
- their backbone weights, from the Google Drive link in their README;
- masks: 128 → 0.

The run is documented in `outputs/paper_suite/pvs3_official/`.

### A6. ONNX check

The ONNX export uses a fixed 1×3×448×448 input (opset 17). The PyTorch / ONNX max-abs-diff check uses 5 test images resized to short side 448 and centre-cropped to 448 × 448. The first 5 rows of the test split are used; there is no selection.

### A7. Official PV-S3 run: pinned memory off (added 2026-11-04, before any result of that run existed)

**Problem.** The official run (A5) crashed twice, deterministically, at iteration 360 of 559 in epoch 1, with `RuntimeError: CUDA error: out of memory` raised in the DataLoader's pin-memory thread. GPU memory stayed flat at about 4.5 GB of 16 GB during the run.

**Cause.**
- Their trainer iterates `zip(cycle(self.supervised_loader), self.unsupervised_loader)` (`train.py:202`).
- `itertools.cycle` keeps every batch it yields from the first pass.
- `BaseDataLoader` sets `pin_memory: True` (`Base/base_dataloader.py:22`).
- So all first-pass batches stay in page-locked host memory, and the Windows pinned-memory limit is reached at batch 360.

**Change.** One line in the workspace copy: `Base/base_dataloader.py:22` `'pin_memory': True` → `False`, marked with a comment.

**Effect on results.** None. Pinning only changes how fast host-to-GPU copies run, not the values copied, the sampling or the training. No other file of their code is changed.

### A8. Naming note (added 2026-12-25, after the study; naming only)

The paper uses other model names than this document. The frozen text above is unchanged; read it with this mapping:

| Name in this document | Name in the paper |
|---|---|
| G2 (`mnv3_os16_aspp`) | LiteEL-Seg |
| final_e6 | LiteEL-Seg-S32 |
| final_r50 | DeepLabV3+ ResNet-50 |
| B1 | LR-ASPP MobileNetV3-L |
| B2 | SegFormer-B0 |
| B3 | U-Net ResNet-18 |
| B4 | DeepLabV3+ MobileNetV2 |

No model, run, margin, test or result is affected.
