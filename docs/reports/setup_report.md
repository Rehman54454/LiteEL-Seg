# Setup Report: Data Pipeline, Metrics and Smoke Test

- **Date:** 2026-10-24
- **Environment:** conda env `c2f-seg` (Python 3.10.21, torch 2.8.0+cu128, NVIDIA GeForce RTX 5060 Ti)
- **Seed:** 42 everywhere
- **Dataset:** read-only. `Dataset/` still has 74,910 files and none were modified.

---

## 1. Folder tree

```
Solar-Defect-Segment/
├── configs/default.yaml
├── src/
│   ├── __init__.py
│   ├── data/      __init__.py, dataset.py, split.py, transforms.py
│   ├── metrics/   __init__.py, segmentation_metrics.py, efficiency.py
│   ├── models/    __init__.py (empty), tiny_baseline.py (smoke test only)
│   └── utils/     __init__.py, seed.py, logger.py
├── scripts/       make_val_split.py, visualize_samples.py, smoke_test.py
├── tests/         test_metrics.py, test_transforms.py
├── outputs/
│   ├── splits/       train.csv, val.csv, test.csv, split_summary.json
│   ├── figures/      sample_00_crack.png … sample_11_corrosion.png (12 figures)
│   ├── logs/         *.log, smoke_results.json
│   └── checkpoints/  smoke_tiny_unet.pt
├── README.md
├── dataset_report.md
└── setup_report.md
```

`tests/` was added on top of the requested structure to hold the unit tests.

---

## 2. Splits

- **test:** the official `test_images.csv`, unchanged.
- **val:** whole physical modules taken from the official train set (10.2% of its images).
  - Modules are grouped by `M####`, or by the prefix before `_C###`.
  - `_output_…` re-crops are grouped with their source module.
  - Selection is greedy and seeded: modules with corrosion are added first, then interconnect, then random modules until about 10% is reached.
- **Checks:** train and val share 0 modules and 0 images.

Each cell shows the percentage of all pixels, with the number of images containing that value in brackets.

| Split | Images | Modules | Background | Crack | Contact | Interconnect | Corrosion | Ignore (128) |
|---|---|---|---|---|---|---|---|---|
| train | 8,587 | 328 | 88.274% (8587) | 5.469% (3366) | 2.072% (7250) | 0.086% (168) | 0.055% (49) | 4.044% (422) |
| val | 975 | 30 | 83.968% (975) | 3.946% (422) | 1.039% (802) | 0.110% (35) | 0.010% (6) | 10.928% (96) |
| test | 2,289 | 299 | 91.939% (2289) | 5.613% (918) | 2.136% (1984) | 0.110% (44) | 0.047% (12) | 0.155% (55) |

**Class-aware sampler** (`sampler.enabled`, off by default; `rare_weight=5`):
- 217 of 8,587 train images (2.53%) contain class 3 or 4.
- With the sampler on, these make up 10.99% of draws.

---

## 3. Unit tests

Command: `python -m pytest tests -q`. Result: **18 passed in 2.01 s**.

`test_metrics.py` (9 tests) uses a 3×3 hand-made example where the ignored centre pixel is *predicted* as class 4. Expected values were worked out by hand:

- **Per-class IoU** = [2/3, 1/3, 1, 1, 1/2]
- **Precision** = [2/3, 1/2, 1, 1, 1]
- **Recall** = [1, 1/2, 1, 1, 1/2]
- **F1** = [4/5, 1/2, 1, 1, 2/3]
- **Pixel accuracy** = 6/8
- **mIoU_4** = (1/3 + 1 + 1 + 1/2)/4 = 0.7083
- **mIoU_5** = 3.5/5 = 0.70

Other cases covered:
- If every target pixel is 128, the confusion matrix stays empty.
- The result is the same whether ignored pixels are dropped first or left in.
- A class absent from both ground truth and prediction gives NaN and is left out of the means.
- A class present in ground truth but never predicted gets IoU 0.
- Accumulating over batches gives the same result as one update over everything, so scores are dataset-level, not averages of per-image scores.
- A target value of 255 raises an error.
- Results on the GPU match results on the CPU.

`test_transforms.py` (9 tests):
- Resizing keeps mask values within {0, 1, 2, 3, 4, 128}.
- `RandomCrop`, `CenterPadCrop` and `PadToMultiple` pad masks with 128, never 255.
- Flips and 90° rotations move image and mask together.
- The train, pad_crop and native pipelines produce the expected shapes and dtypes, and the 3 channels come from the same grayscale image.
- Converting an R=G=B image to grayscale is exact.
- Module and cell IDs parse correctly, including `_output_` and `_altered` filenames.

---

## 4. Smoke test (TinyUNet, 1 epoch, 500 train images)

This run only shows that the pipeline works end to end; the scores are not meaningful. The output below is copied from `outputs/logs/smoke_test_*.log`.

```
torch 2.8.0+cu128 | CUDA 12.8 | NVIDIA GeForce RTX 5060 Ti
train subset 500 imgs (31 batches) | val 975 imgs
sample tensors: image (3, 288, 288) torch.float32 [-1.71, 2.13] | mask (288, 288) torch.int64 values [0, 1]
epoch 1 | loss first 1.8675 last 1.2466 mean 1.4799 | 14.4s

VAL (pad_crop 288)                         VAL (native resolution)
class          IoU     F1   Prec  Recall   class          IoU     F1   Prec  Recall
background   83.81  91.19  92.72  89.71    background   82.07  90.15  94.24  86.40
crack         4.05   7.78   6.07  10.84    crack         3.53   6.82   4.53  13.78
contact       0.17   0.34   2.74   0.18    contact       0.13   0.27   1.79   0.15
interconnect  0.02   0.03   0.16   0.02    interconnect  0.49   0.98   4.28   0.55
corrosion     0.01   0.01   0.02   0.01    corrosion     0.01   0.03   0.05   0.02
mIoU_4  1.06   mIoU_5 17.61   pixel acc 83.72   |   mIoU_4  1.04   mIoU_5 17.25   pixel acc 82.06

params 0.1187 M | GFLOPs (2xMAC, torch) 4.6714 | GMACs (thop) 2.3702 | FPS (bs1, fp32, 1x3x288x288) 303.1
SMOKE TEST PASSED (checkpoint outputs\checkpoints\smoke_tiny_unet.pt)
```

What this run demonstrates:
- **GPU training:** cross-entropy with `ignore_index=128` and fp16 mixed precision (AMP + GradScaler) ran on the GPU.
- **Training:** the loss went down.
- **Evaluation:** both evaluation modes ran.
- **Efficiency:** parameter count, FLOPs and FPS were all measured.
- **Reproducibility:** a second run gave identical losses and metrics.

---

## 5. Packages installed into `c2f-seg`

| Package | Version | Why |
|---|---|---|
| pytest | 9.1.1 | unit tests |
| thop | 0.1.1.post2209072238 | MAC count (the "GFLOPs" convention most papers use) |

pip also pulled in these dependencies: tomli, pygments, pluggy, iniconfig, exceptiongroup.

**Not installed, because nothing needs them yet:**
- **albumentations:** transforms are plain OpenCV and NumPy, which gives full control over NEAREST resizing and 128 padding.
- **fvcore:** torch's built-in `FlopCounterMode` is used instead.
- **timm:** can be added when the real model is built.

Already present in the env: PyYAML 6.0.3, tqdm 4.70.1, matplotlib 3.8.4.

---

## 6. Things that look suspicious or need a decision

1. **The official test split leaks modules and near-duplicate cells (most important).**
   - 295 of 299 test modules also appear in train or val, so the official split is by cell, not by module.
   - 65 test images are `_output_` re-crops of the same physical cells that appear in train or val.
   - Test was left untouched as instructed, and comparisons with PV-S3 and PV-MambaSeg on this split remain fair.
   - However, test scores will be optimistic about generalisation to new modules. Consider an extra experiment with a module-grouped test split, and mention this in the paper.
2. **The val set is not distributed like test for ignore pixels.**
   - Val is 10.9% ignore, test 0.155%.
   - 98.9% of val's ignore pixels come from the 600×600 `M90xx` PNG modules (60 such images in val).
   - The test set has no `M90xx` images at all, and train has 187.
   - These pixels are ignored by the metrics, but this domain only appears in train/val.
   - You could optionally exclude `M90xx` from val, or report val metrics with and without it.
3. **Corrosion in val is tiny:** 6 images, 0.010% of pixels. Val corrosion IoU will be very noisy. Pick checkpoints by val mIoU_4, but don't trust val corrosion IoU on its own.
4. **pad_crop vs native evaluation.**
   - `pad_crop` (resize the shorter side to 299, then crop to 288) cuts off image borders and changes the resolution.
   - For headline paper numbers, `native` (full image, padded with ignore) is the more faithful choice.
   - Both modes are implemented, and `data.eval_mode` controls which one is used.
5. **FLOP convention.**
   - torch counts 4.67 GFLOPs and thop counts 2.37 GMACs for the same model; the difference is the ×2 convention.
   - Check which convention PV-S3 and PV-MambaSeg used before comparing.
6. **Determinism warning.**
   - CUDA's `nll_loss2d` (cross-entropy) and bilinear-upsample backward have no deterministic implementation, so torch prints a warning (`warn_only=True`).
   - Two runs still matched exactly, but bit-exact results are not guaranteed with larger models or other cuDNN versions.
7. **FPS for tiny models is mostly kernel-launch overhead** (about 300 FPS here). For the real model, also report FPS at a fixed AMP setting and say which precision was used.
8. **Correction to `dataset_report.md`:** it said 75,026 files were scanned. The correct total is 74,910, as the per-folder counts in that same scan showed. The data did not change; the earlier figure was an arithmetic slip, now fixed.

---

## How to rerun

```powershell
conda activate c2f-seg
python scripts/make_val_split.py
python scripts/visualize_samples.py
python -m pytest tests -q
python scripts/smoke_test.py
```
