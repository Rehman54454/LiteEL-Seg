# Paper Results: LiteEL-Seg-S32 vs DeepLabV3+ ResNet-50 on UCF-EL

> **Development report, kept for transparency; not a source for paper claims.** Model names follow the paper: LiteEL-Seg
> (`mnv3_os16_aspp`), LiteEL-Seg-S32 (`final_e6`), DeepLabV3+ ResNet-50 (`final_r50`). "LiteEL-Seg" with another encoder
> or decoder means an earlier prototype. Results here use at most 3 seeds and are superseded by the 5-seed results in `CLAIMS.md`:
> LiteEL-Seg 52.97 ± 1.29, LiteEL-Seg-S32 51.75 ± 1.43, DeepLabV3+ ResNet-50 53.88 ± 1.06 mIoU_4. LiteEL-Seg vs
> DeepLabV3+ ResNet-50: not significantly different (Holm p = 0.51), not proven equivalent at ±2 points (TOST p = 0.093).

- **Dates:** 2026-10-26/27
- **Environment:** conda env `c2f-seg`, RTX 5060 Ti 16 GB, `deterministic=false`. `Dataset/` was not modified.
- **How the runs were executed:**
  - all runs sequentially in one separate window (`scripts/run_paper.ps1`, always `--resume`)
  - two power cuts interrupted LiteEL-Seg-S32 seed 42 (after epochs 12 and 37); it resumed from its atomic checkpoints with the same LR, EMA, optimiser and RNG state
  - `deterministic=false`, so resumed runs are not bit-identical to an uninterrupted run, but the procedure is unchanged
  - nothing else ran in parallel
- **The test split was never used for any decision.** All runs use a fixed 100 epochs (30 for e7) and report `last.pt`.

**Evaluation protocol (ours, headline):**
- official UCF-EL test split (`training/test_images.csv`, 2,289 cells)
- dataset-level confusion matrix at native mask resolution, ignore = 128
- background counted as a class
- **mIoU_4** = mean IoU of crack, contact, interconnect and corrosion; mIoU_5 includes background
- the PV-S3 protocol (background pixels ignored; see `protocol_report.md`) appears only in Table B

**Common final recipe** (identical for LiteEL-Seg-S32 and DeepLabV3+ ResNet-50):

| Item | Setting |
|---|---|
| Training data | full official training split (8,587 cells) |
| Augmentation | multi-scale short side 0.6–1.5 × 448, 416 crop, flips/rot90/jitter |
| Inference | short side 448 |
| Class weights | inverse-sqrt frequency capped at 3× (crack, contact) / 10× (interconnect, corrosion) background → [0.185, 0.556, 0.556, 1.852, 1.852] |
| Loss | CE + Dice + background OHEM (0.5 × CE of the hardest 20% of background pixels) |
| Optimisation | AdamW lr 1e-3, wd 1e-2, 5-epoch warm-up + cosine, EMA 0.999, bf16, batch 16, 100 epochs, `last.pt` |
| Not used | copy-paste, class-aware sampler, auxiliary losses |
| Seeds | 42, 43, 44 |

**DeepLabV3+ ResNet-50 memory:** peak training memory at batch 16 with a 416 crop is **4.3 GB**, so the batch size was kept at 16 and the LR is unchanged (no √(bs/16) scaling was needed).

---

## Table A: Main result (our protocol, official UCF-EL test, last.pt)

| Model | runs | Params (M) | GFLOPs @448 | img/s bs32 fp16 | **mIoU_4** | crack | contact | interconnect | corrosion | mIoU_5 |
|---|---|---|---|---|---|---|---|---|---|---|
| **LiteEL-Seg-S32 (MobileNetV3-L)** | mean ± std, n = 3 | **3.17** | **2.28** | **1,003** | **52.08 ± 1.74** | 69.1 ± 0.1 | 51.9 ± 0.0 | 23.6 ± 5.9 | 63.7 ± 2.7 | 61.01 ± 1.40 |
| DeepLabV3+ ResNet-50 (same recipe) | mean ± std, n = 3 | 26.68 | 56.55 | 221 | **54.46 ± 0.84** | 68.7 ± 0.6 | 52.7 ± 0.2 | 30.8 ± 2.3 | 65.7 ± 2.1 | 62.91 ± 0.65 |
| *size point:* LiteEL-Seg (MobileNetV4-S): E2 | 1 run | 1.46 | 2.07 | 1,773 | 41.66 | 67.3 | 50.5 | 7.1 | 41.8 | 52.61 |
| *size point:* LiteEL-Seg (MobileNetV4-M): E3 | 1 run | 7.41 | 7.24 | 896 | 48.56 | 68.6 | 51.4 | 7.0 | 67.2 | 58.17 |

### Precision and recall per class (our protocol)

| Model | P crack | P contact | P interconnect | P corrosion | R crack | R contact | R interconnect | R corrosion |
|---|---|---|---|---|---|---|---|---|
| **LiteEL-Seg-S32 (n = 3)** | 84.1 ± 0.4 | 70.0 ± 1.1 | 52.1 ± 17.3 | 69.5 ± 1.4 | 79.5 ± 0.5 | 66.7 ± 1.0 | 30.4 ± 3.6 | 88.6 ± 5.4 |
| DeepLabV3+ ResNet-50 (n = 3) | 82.7 ± 1.3 | 72.1 ± 0.2 | 58.9 ± 3.1 | 69.4 ± 2.8 | 80.2 ± 0.4 | 66.2 ± 0.5 | 39.4 ± 4.2 | 92.5 ± 0.9 |
| E2 (1 run) | 81.3 | 69.8 | 14.8 | 87.5 | 79.6 | 64.6 | 11.9 | 44.4 |
| E3 (1 run) | 82.6 | 70.6 | 14.4 | 74.1 | 80.2 | 65.4 | 12.0 | 87.8 |

**Per-seed mIoU_4:**

| Model | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| LiteEL-Seg-S32 | 51.72 | 50.54 | 53.97 |
| DeepLabV3+ ResNet-50 | 54.32 | 55.35 | 53.70 |

**Notes on the columns:**
- **GFLOPs** = 2 × thop MACs at 1×3×448×448, the inference resolution of all four models. DeepLabV3+ ResNet-50 at 288 would be 23.4.
- **img/s** is bs32 fp16 autocast at 448×448 on the RTX 5060 Ti, averaged over the seeds' end-of-run measurements (about ±5%).
- **Std** is the sample std over n = 3.

### Reading Table A

- **With an identical recipe, DeepLabV3+ ResNet-50 is ahead by 2.4 mIoU_4** (54.46 vs 52.08).
  - Welch's t is about 2.1 (about 3 degrees of freedom, p ≈ 0.13), so the gap is **not significant at n = 3**. The 95% intervals overlap.
  - The difference sits almost entirely in **interconnect** (30.8 vs 23.6; DeepLabV3+ ResNet-50 recall 39 vs 30) and a little in corrosion (65.7 vs 63.7).
- **On the two stable, frequent classes the means are close** (equivalence was not tested).

  | Class | LiteEL-Seg-S32 | DeepLabV3+ ResNet-50 |
  |---|---|---|
  | crack | 69.1 ± 0.1 | 68.7 ± 0.6 |
  | contact | 51.9 | 52.7 |
  | crack+contact | **60.47 ± 0.07** | 60.70 |

  LiteEL-Seg-S32 has the higher crack precision (84.1 vs 82.7).
- **Cost.** LiteEL-Seg-S32 reaches this with **8.4× fewer parameters, 24.8× fewer GFLOPs at the same resolution, and 4.5× the batch throughput**.
- **The final recipe also lifts DeepLabV3+ ResNet-50.** The old single-run DeepLabV3+ ResNet-50 reference (stage-1 recipe at 299, early-stopped) was 46.41. The same recipe applied to DeepLabV3+ ResNet-50 gives 54.46, so the recipe is a general improvement, not something tuned only for our model. **The fair claim is "not significantly different at n = 3, at about 1/25 of the compute"; not "better than DeepLabV3+ ResNet-50" and not "equivalent to DeepLabV3+ ResNet-50"** (with 5 seeds: Holm p = 0.091, TOST at ±2 points p = 0.564).
- **Size points.** The 1.46 M MNv4-S (E2) matches the others on crack+contact (58.9) but is unreliable on corrosion. The 7.41 M MNv4-M (E3) is not better than the 3.17 M MNv3-L. MobileNetV3-L is the best accuracy/cost point we found.

## Table B: PV-S3 protocol (side experiment, not comparable with Table A)

The PV-S3 protocol removes all ground-truth background pixels before computing IoU, so a defect predicted on background is never a false positive. PV-S3 also trains with background as the ignore class, on its own random cell-level split (13,070 train / 3,257 "val", which doubles as the reported set), and reports the last epoch.

| Model | trained | evaluated on | PV-S3 mIoU_4 | PV-S3 crack / contact / inter / corr | Our-protocol mIoU_4 (same predictions) |
|---|---|---|---|---|---|
| PV-S3 paper: DeepLabV3+ FSL (published) | PV-S3 way | PV-S3 val (their masks) | 70.84 | 88.4 / 52.9 / 59.7 / 82.4 | n/a |
| PV-S3 paper: PV-S3 SSL, 100% labels (published) | PV-S3 way | PV-S3 val (their masks) | 74.75 | 91.8 / 58.3 / 53.9 / 95.3 | n/a |
| pvs3_repro: DeepLabV3+ ResNet-50 (our re-implementation, OS 8) | PV-S3 way | PV-S3 val (2,202 cells with UCF masks), native | 87.53 | 94.5 / 82.4 / 76.4 / 96.8 | 8.21 |
| **e7: LiteEL-Seg-S32 network, trained the PV-S3 way** | PV-S3 way | PV-S3 val (2,202), native | **80.59** | 93.4 / 79.0 / 64.8 / 85.2 | **6.45** |
| LiteEL-Seg-S32 (our recipe) | ours, official train | official UCF-EL test, s448, n = 3 | 65.09 ± 1.47 | – | 52.08 ± 1.74 |
| DeepLabV3+ ResNet-50 (our recipe) | ours, official train | official UCF-EL test, s448, n = 3 | 68.43 ± 1.30 | – | 54.46 ± 0.84 |
| LiteEL-Seg-S32, seed 42 | ours, official train | PV-S3 val ∩ UCF test (437 cells unseen by our models), s448 | 73.36 | 80.7 / 65.0 / 54.9 / 92.8 | 54.29 |
| DeepLabV3+ ResNet-50, seed 42 | ours, official train | PV-S3 val ∩ UCF test (437), s448 | 74.70 | 81.8 / 63.1 / 65.3 / 88.6 | 55.62 |

**e7 configuration:** `configs/train/e7_pvs3_protocol.yaml`, seed 42, last epoch 30. It uses:
- `loss.ignore_background=true`
- the PV-S3 split from `outputs/splits_pvs3`
- 224 crops, scale 0.5–2.0 × 299, h-flip
- SGD lr 1e-2, poly, 30 epochs
- native-resolution evaluation

**Reading Table B:**
- **Trained the PV-S3 way, our 3.17 M model scores 80.59 under their metric**, above both published numbers (70.84 FSL, 74.75 SSL). Our re-implemented DeepLabV3+ ResNet-50 reaches 87.53.
- Under the protocol that counts background, those same two models score **6.45 and 8.21**. A model that never learns background still looks excellent under the PV-S3 metric.
- Our recipe-trained models, which do predict background, score 65–75 under the PV-S3 metric:
  - 65.1 / 68.4 on the official test
  - 73.4 / 74.7 on the 437-cell PV-S3-val subset that is disjoint from our training data
- **PV-S3 numbers therefore cannot be compared with Table A.** If they are cited at all, cite them next to the PV-S3-protocol row of our model, with this caveat.

## Table C: Ablation path (our protocol, official test, last.pt)

| Step | Main change | Params (M) | crack+contact | Δ crack+contact | mIoU_4 | Δ mIoU_4 |
|---|---|---|---|---|---|---|
| stage1_base_v2 | MNv4-S, multi-scale at 299, inference at the training scale, effective-number weights (rare classes up to 21× background); single run | 1.46 | 54.77 | – | 46.39 | – |
| E1 | + inverse-sqrt weights capped at 3× background + background OHEM; fixed 100 epochs | 1.46 | 55.54 | +0.77 | 47.37 | +0.98 |
| E2 | + resolution 448 (train 0.6–1.5 × 448, 416 crop; inference at 448) | 1.46 | 58.90 | **+3.37** | 41.66 | −5.71 (corrosion recall 87 → 44) |
| (E5, side step) | E2 + rare-class cap 10× (interconnect, corrosion); trained without a 504-cell hold-out | 1.46 | 59.23 | vs E2: +0.33 | 37.60 | vs E2: −4.05 (corrosion collapses further) |
| **E6 = LiteEL-Seg-S32** | + encoder **MobileNetV3-Large** + rare-class cap 10×; full train split, 3 seeds | 3.17 | **60.47 ± 0.07** | **+1.56** | **52.08 ± 1.74** | **+10.42** |

**Which change matters for which classes:**
- **Resolution (E2)** gives the largest gain on the stable classes: +3.4 crack+contact, with crack precision 75.7 → 81.3.
- **The MobileNetV3-L encoder with the 10× rare-class cap (E6)** is what makes the 448 model reliable on corrosion: 63.7 ± 2.7 over 3 seeds, compared with 41.8 for E2 and 20.5 for E5.
- E5 shows that the cap alone does **not** do this on the small MNv4-S encoder.
- The step from stage1_base_v2 to LiteEL-Seg-S32 is **+5.7 crack+contact and +5.7 mIoU_4**, with 2.2× the parameters.

## Qualitative figures

**Location:** `outputs/figures/paper/`.

**Figures:**
- 8 single-image figures, 2 per class (`pred_<class>_<k>_<image>.png`), with columns image | ground truth | LiteEL-Seg-S32 | DeepLabV3+ ResNet-50
- 4 two-row grids (`pred_<class>.png`)
- the image list: `pred_images.csv`

**Selection:** seed-42 `last.pt` models, inference at short side 448, argmax. Cells were drawn with a seeded per-class draw from the test split. They were not picked by looking at results.

| Class | Cells |
|---|---|
| Crack | M0763C012100, M0357C004000 |
| Contact | M0376C015100, M0397C030000 |
| Interconnect | M0285C014100, M0130C046100 |
| Corrosion | M0005C060010, M0752C046100 |

**What the figures show:**
- **Both models produce nearly identical masks.** Crack shapes, including the branching crack in M0763 and the diagonal crack band in M0357, are traced by both; both are cleaner than the coarse ground-truth polygons.
- **Contact:** both mark fewer, thinner finger interruptions than the annotated rectangles. DeepLabV3+ ResNet-50 recovers slightly more of the faint streaks (contact precision 72 vs 70).
- **Interconnect:** both mark whole busbars where the ground truth labels only segments (M0130), which explains the low interconnect IoU for both.
- **Corrosion:** the large M0005-type blobs are found by both.
- **The small-spot corrosion cell M0752** (one tiny spot plus several crack fragments) is **missed by both models**. This matches the earlier finding that small-spot corrosion from unseen modules is not detected (`final_small_report.md`).

## Conclusions for the paper

1. **Main claim** (official split, protocol counting background, identical recipe, 3 seeds):

   | Model | Params | GFLOPs @448 | mIoU_4 |
   |---|---|---|---|
   | LiteEL-Seg-S32 (MobileNetV3-L) | 3.17 M | 2.28 | **52.1 ± 1.7** |
   | DeepLabV3+ ResNet-50 | 26.7 M | 56.6 | **54.5 ± 0.8** |

   - The means on crack and contact are close (60.5 vs 60.7 mean IoU).
   - The 2.4-point mIoU_4 gap comes from interconnect and is not significant at n = 3 (p ≈ 0.13).
   - **LiteEL-Seg-S32 costs about 1/25 of the compute and has 4.5× the throughput.**
2. **Our recipe matters more than the architecture.** The final recipe raises DeepLabV3+ ResNet-50 from 46.4 to 54.5 and our model from 46.4 (stage 1) to 52.1. Report Table C as the ablation and Table A as the main comparison.
3. **Report PV-S3 numbers only in a separate table (Table B) with the protocol explained.** Under their protocol, a background-ignoring training scores 80.6 (ours) or 87.5 (DeepLabV3+ ResNet-50), well above the published 70.84 / 74.75, while being useless as a segmenter (6–8 mIoU_4 under our protocol).
4. **Limitations to state:**
   - Interconnect is the weakest and noisiest class (IoU 24 ± 6 for ours, 31 ± 2 for DeepLabV3+ ResNet-50; recall 30–40%). Partial annotation of busbar segments is one cause.
   - Small-spot corrosion from unseen modules is not detected.
   - Results come from 3 seeds on a single test split.

## Files

**New files:**
- configs:
  - `configs/train/final_e6.yaml`
  - `configs/train/final_r50.yaml`
  - `configs/train/e7_pvs3_protocol.yaml`
- runner: `scripts/run_paper.ps1`
- tables: `scripts/paper_tables.py` (builds Tables A–C)

**Changed files:**
- `scripts/diagnosis_figures.py`: `--ckpt-name`, `--labels`, `--out-dir`; legend on single figures
- `scripts/eval_protocols.py`: any inference scale (`s448`)

**Outputs:**
- `outputs/logs/{final_e6,final_e6_s43,final_e6_s44,final_r50,final_r50_s43,final_r50_s44,e7_pvs3_protocol}/test_results_last.json`
- `outputs/logs/protocol_comparison.json` (entries `final_e6_s42`, `final_r50_s42`)
- `outputs/figures/paper/`
