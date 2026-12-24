# Final Small-Model Report: E5 / E6 and 3-Seed Result

> **Development report, kept for transparency; not a source for paper claims.** Model names follow the paper: LiteEL-Seg
> (`mnv3_os16_aspp`), LiteEL-Seg-S32 (`final_e6`), DeepLabV3+ ResNet-50 (`final_r50`). "LiteEL-Seg" with another encoder
> or decoder means an earlier prototype. Results here use at most 3 seeds and are superseded by the 5-seed results in `CLAIMS.md`:
> LiteEL-Seg 52.97 ± 1.29, LiteEL-Seg-S32 51.75 ± 1.43, DeepLabV3+ ResNet-50 53.88 ± 1.06 mIoU_4. LiteEL-Seg vs
> DeepLabV3+ ResNet-50: not significantly different (Holm p = 0.51), not proven equivalent at ±2 points (TOST p = 0.093).

- **Date:** 2026-10-26
- **Environment:** conda env `c2f-seg`, `deterministic=false`. `Dataset/` was not modified.
- **Runs** (one at a time, in one separate window, `scripts/run_final_small.ps1`, always `--resume`; no crashes):
  - E5 → E6
  - validation-based selection (`scripts/select_e56.py`)
  - seeds 43 and 44 of the winner

  Total about 5.6 h.

**Shared recipe:**
- plain LiteEL decoder
- multi-scale training (short side 0.6–1.5 × 448, 416 crop), inference at short side 448, metrics at native mask resolution
- background OHEM (0.5 × CE of the hardest 20% of background pixels)
- **per-class weight caps:** inverse-sqrt frequency, crack and contact ≤ 3× background, interconnect and corrosion ≤ 10× background → weights **[0.185, 0.556, 0.556, 1.852, 1.852]**
- fixed 100 epochs, cosine, **last.pt**
- no copy-paste, no sampler, no auxiliary losses

**Reported:** the official UCF-EL **test** split (2,289 cells), with our protocol as the headline and the PV-S3 protocol as secondary.

**Training data for E5/E6/seeds:**
- To allow a corrosion check on held-out data, a **module-grouped 504-cell hold-out** was removed from the training split: modules M0746, M0749, M0751 (10 corrosion cells) plus random corrosion-free modules (`scripts/make_holdout_split.py`, `outputs/splits_holdout/`).
- E5, E6 and the seeds therefore train on **8,083** cells (39 with corrosion). E2/E3 used all 8,587 cells (49 with corrosion). This gives E5/E6 slightly *less* data, not more.

## 1. Results (official test split, last.pt)

| Model | ckpt | Params (M) | GFLOPs | img/s bs32 fp16 | **Ours mIoU_4** | crack | contact | interconnect | corrosion | **crack+contact** | interconnect recall | corrosion recall | PV-S3 mIoU_4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E2: MNv4-S @448, 3× cap (all defects) | seed 42 | 1.46 | 2.07 @448 | 1,773 | 41.66 | 67.3 | 50.5 | 7.1 | 41.8 | 58.90 | 11.9 | 44.4 | 49.07 |
| E3: MNv4-M @448, 3× cap | seed 42 | **7.41** | 7.24 @448 | 896 | 48.56 | 68.6 | 51.4 | 7.0 | 67.2 | 60.02 | 12.0 | 87.8 | 60.32 |
| E5: MNv4-S @448, rare cap 10× | seed 42 | 1.46 | 2.07 @448 | 1,753 | 37.60 | 67.8 | 50.7 | 11.4 | 20.5 | 59.23 | 13.5 | 21.2 | 43.64 |
| E6: MNv3-L @448, rare cap 10× | seed 42 | 3.17 | 2.28 @448 | 1,075 | **52.76** | 68.7 | 51.4 | 26.5 | 64.3 | 60.08 | 32.7 | 92.2 | 66.12 |
| E6 | seed 43 | 3.17 | 2.28 @448 | 1,074 | 49.49 | 68.6 | 51.2 | 11.7 | 66.3 | 59.94 | 20.9 | 91.8 | 63.12 |
| E6 | seed 44 | 3.17 | 2.28 @448 | 1,075 | 49.68 | 68.7 | 51.6 | 13.9 | 64.5 | 60.16 | 26.4 | 91.5 | 64.45 |
| **E6, 3 seeds (mean ± std)** | 42/43/44 | **3.17** | **2.28 @448** | **1,075** | **50.64 ± 1.84** | **68.69 ± 0.05** | **51.44 ± 0.20** | 17.39 ± 8.00 | **65.06 ± 1.12** | **60.06 ± 0.11** | 26.66 ± 5.92 | **91.83 ± 0.32** | 64.56 ± 1.51 |
| *Reference: DeepLabV3+ ResNet-50* | best, 1 run | 26.68 | 23.37 @288 | 619 | 46.41 | 67.1 | 49.8 | 15.1 | 53.6 | 58.46 | 26.5 | 95.7 | 66.92 |

**How to read the columns:**
- Per-class columns are our-protocol IoU. "crack+contact" is the mean of the two stable classes.
- Std is the sample std over n = 3.
- GFLOPs and throughput are at each model's inference resolution. DeepLabV3+ ResNet-50 is quoted at 288, so at 448 it would be about 2.4× higher.
- Throughput is measured at the end of each run; repeated measurements vary by about 5%.
- E6 test precision (crack / contact / interconnect / corrosion), seed 42: 84.2 / 70.8 / 58.5 / 68.1. Seeds 43/44 have crack precision 84.6 / 83.9, compared with 79.2 for DeepLabV3+ ResNet-50.

**Corrosion check on the held-out modules (recall, last.pt):**

| Model | hold-out corrosion recall | hold-out interconnect recall |
|---|---|---|
| E5 | 0.0 | 10.7 |
| E6 seed 42 | 0.0 | 0.1 |
| E6 seed 43 | 0.0 | 14.4 |
| E6 seed 44 | 0.0 | 19.1 |

**The check came back 0 for every model, so it could not discriminate:**
- The 10 held-out corrosion cells are all small spots (190–1,220 px, under 1.5% of a cell) from the M074x–M075x module family.
- Holding them out left only 8 cells of that type in training. The other 31 training corrosion cells are the large M0005 blobs that dominate the test set.
- The selection script therefore flagged both E5 and E6 as "collapsed" and fell back to validation only (logged in `outputs/logs/final_small_selection.json`).
- On the official test split, E6's corrosion is healthy in all three seeds (IoU 65.1 ± 1.1, recall 91.8 ± 0.3). E5's is not (IoU 20.5, recall 21.2).
- **What the check does show:** none of our models detects small-spot corrosion from unseen modules. That is a limitation to state in the paper (it comes from the data: about 18 such cells in all of UCF-EL train).

## 2. Selection (validation only)

| Run | val crack+contact (mean of the last 5 epochs) | hold-out corrosion recall | Decision |
|---|---|---|---|
| E5 | 53.96 | 0.0 | |
| E6 | **56.42** | 0.0 | **winner** (both failed the hold-out check, so the choice used val only) |

Seeds 43 and 44 were then trained for E6. The test split was not used for any decision.

## 3. Findings

1. **E6 (MobileNetV3-Large encoder) is the best model so far, and it is stable where it matters.**
   - **Crack + contact:** 60.06 ± 0.11 over 3 seeds. That is +1.6 over DeepLabV3+ ResNet-50 (58.46), equal to E3 (60.02) with 2.3× fewer parameters and 3.2× fewer GFLOPs.
   - **Corrosion:** 65.1 ± 1.1, the first 448 model whose corrosion does not depend on luck.
   - **mIoU_4:** 50.64 ± 1.84. **The worst seed (49.49) is still 3.1 points above DeepLabV3+ ResNet-50.**
2. **The 10× rare-class cap works with MNv3-L but not with MNv4-S.**
   - The same recipe on the small encoder (E5) kept the stable classes (59.23) and improved interconnect (7.1 → 11.4).
   - But E5's corrosion fell further (41.8 in E2 → 20.5).
   - At 448, the 1.46 M MNv4-S model seems to lack capacity or receptive field for the large corrosion blobs. MNv3-L's deeper, wider stride-16/32 stages keep them in all 3 seeds.
3. **Interconnect remains the weak, noisy class.**
   - E6 interconnect IoU is 17.4 ± 8.0 (26.5 / 11.7 / 13.9 across seeds).
   - Test interconnect is concentrated in 44 cells (71% of its pixels in 39 large cells from a few modules), so a 1-seed number can move by ±8. This class drives the ±1.8 std of mIoU_4.
4. **PV-S3 protocol.** E6 scores 64.6 ± 1.5, slightly below DeepLabV3+ ResNet-50's 66.9. The PV-S3 metric ignores background false positives and rewards recall. DeepLabV3+ ResNet-50 has higher interconnect/corrosion recall, while E6 is more precise (crack precision 84 vs 79). Under the protocol that counts background, E6 scores higher than this single DeepLabV3+ ResNet-50 run, which used the older recipe; with the same recipe DeepLabV3+ ResNet-50 has the higher mean (`paper_results.md`).

## 4. Recommendation for the paper

**Final model: E6, the 3-seed configuration**

| Item | Setting |
|---|---|
| Architecture | LiteEL-Seg plain decoder on **MobileNetV3-Large-1.0** (ImageNet) |
| Size and cost | **3.17 M params**, 2.28 GFLOPs at 448×448, about 1,075 img/s (bs32 fp16, RTX 5060 Ti) |
| Data | multi-scale training 0.6–1.5 × 448 with a 416 crop; inference at short side 448 |
| Loss | inverse-sqrt class weights capped at 3× (crack, contact) / 10× (interconnect, corrosion) background; background OHEM (top 20%, weight 0.5); CE + Dice |
| Training | fixed 100 epochs, cosine, EMA, **last.pt**; no early stopping, copy-paste, sampler or auxiliary losses |
| Config | `configs/train/e6_mnv3_448_rarefix.yaml` |

**Headline:** **mIoU_4 = 50.6 ± 1.8** (3 seeds) on the official UCF-EL test split, our protocol (background counted), compared with **46.4** for DeepLabV3+ ResNet-50 under the same protocol.

| Metric | E6 (3 seeds) | DeepLabV3+ ResNet-50 |
|---|---|---|
| crack | 68.7 ± 0.1 | 67.1 |
| contact | 51.4 ± 0.2 | 49.8 |
| corrosion | 65.1 ± 1.1 | 53.6 |
| interconnect | 17.4 ± 8.0 | 15.1 |
| PV-S3 protocol (secondary) | 64.6 ± 1.5 | 66.9 |

E6 uses **8.4× fewer parameters**, **about 10× fewer GFLOPs** (2.28 at 448 vs 23.4 at 288) and has **1.7× the throughput**, within the 6 M budget.

**Before submission:**
1. **Re-train the DeepLabV3+ ResNet-50 reference with the same final recipe,** 3 seeds: 448, capped weights, OHEM, fixed 100 epochs, last.pt. The current reference is a single run of the older stage-1 recipe (299, effective-number weights, early-stopped). A recipe-matched baseline is needed for a fair "same protocol, same recipe" comparison.
2. **Retrain E6 on the full training split** (8,587 cells, without the 504-cell hold-out) for the paper numbers. The hold-out was only for the sanity check. Expect a slight gain, especially for corrosion: 10 more cells of the under-represented small-spot type.
3. **Report interconnect with its seed spread,** and say in the limitations that small-spot corrosion from unseen modules is not detected (hold-out recall 0 for all models).

## 5. Files

**New files:**
- data and selection:
  - `scripts/make_holdout_split.py` → `outputs/splits_holdout/` (train 8,083, holdout 504, val/test unchanged)
  - `scripts/select_e56.py` → `outputs/logs/final_small_selection.json`
- runner and table:
  - `scripts/run_final_small.ps1`
  - `scripts/final_small_table.py` (builds the table above)
- configs:
  - `configs/train/e5_small448_rarefix.yaml`, `configs/train/e6_mnv3_448_rarefix.yaml`
  - `configs/model/stage1_mnv3l.yaml`

**Changed files:**
- `src/losses/class_weights.py`: per-class `max_ratio_to_bg` list; cache key includes the CSV path
- `src/engine/evaluator.py`: `split_eval`
- `src/engine/trainer.py`: `eval.extra_splits` evaluates last.pt on extra splits → `<split>_results_last.json`
- `tests/test_experiments_utils.py`: per-class cap test. **73 tests pass.**

**Outputs:** `outputs/logs/{e5_small448_rarefix,e6_mnv3_448_rarefix,e6_mnv3_448_rarefix_s43,e6_mnv3_448_rarefix_s44}/` (`test_results_last.json`, `holdout_results_last.json`, metrics.csv, logs).
