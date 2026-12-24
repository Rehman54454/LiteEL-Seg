# Bigger efficient models: EfficientNet-B1 / B2 encoders and a wider decoder

> **Development report, kept for transparency; not a source for paper claims.** Model names follow the paper: LiteEL-Seg
> (`mnv3_os16_aspp`), LiteEL-Seg-S32 (`final_e6`), DeepLabV3+ ResNet-50 (`final_r50`). "LiteEL-Seg" with another encoder
> or decoder means an earlier prototype. Results here use at most 3 seeds and are superseded by the 5-seed results in `CLAIMS.md`:
> LiteEL-Seg 52.97 ± 1.29, LiteEL-Seg-S32 51.75 ± 1.43, DeepLabV3+ ResNet-50 53.88 ± 1.06 mIoU_4. LiteEL-Seg vs
> DeepLabV3+ ResNet-50: not significantly different (Holm p = 0.51), not proven equivalent at ±2 points (TOST p = 0.093).

- **Date:** 2026-10-28
- **Setup:**
  - conda env `c2f-seg`, RTX 5060 Ti, `deterministic=false`; `Dataset/` was not modified
  - all jobs ran one at a time in one separate window (`scripts/run_bigger.ps1`, training `--resume --no-test`)
- **Nothing belonging to LiteEL-Seg-S32 or DeepLabV3+ ResNet-50 was changed or re-run.** Their test numbers are read from their existing `test_results_last.json` files.
- **Recipe:** identical to LiteEL-Seg-S32. Full official training split, short side 448 with multi-scale 0.6–1.5 and a 416 crop, inverse-sqrt class weights capped at 3× / 10× background, background OHEM, AdamW, 100 epochs, EMA, `last.pt`. Only `model_config` differs.
- **Decisions were made on validation only:** mean IoU of crack, contact and interconnect over the last 5 epochs, against LiteEL-Seg-S32 seed 42 (45.76). Test was evaluated once, after the selection was written.
- **Budget:** at least about 15× less compute than DeepLabV3+ ResNet-50 (56.55 GFLOPs @448), so ≤ 3.8 GFLOPs @448.

## Answer

**Neither model beats LiteEL-Seg-S32 on validation, so neither got seeds 43/44, and no model beats DeepLabV3+ ResNet-50.**
- **F1 `eff_b1` (seed 42): 52.24 test mIoU_4.**
  - Within LiteEL-Seg-S32's seed range (50.5–54.0) and 4.3 points below that of DeepLabV3+ ResNet-50 (53.7–55.4).
  - It costs 4.92 GFLOPs, only **11.5×** less than DeepLabV3+ ResNet-50, so it **misses the 15× budget**.
- **F3 `mnv3_wide` (seed 42): 50.43.** It is within the budget at **15.6×**, but worse than LiteEL-Seg-S32.
- **F2 `eff_b2` was skipped:** 5.60 GFLOPs @448 > 3.8 (10.1×).
- **LiteEL-Seg-S32 (2.28 GFLOPs, 24.8×) remains the best accuracy/compute trade-off of the models tried so far.**

## Cost before training (inference model, 2 × thop MACs at 1 × 3 × 448 × 448)

| run | encoder (ImageNet-1k weights) | decoder channels | Params (M) | GFLOPs @448 | DeepLabV3+ ResNet-50 / model | budget ≤ 3.8 |
|---|---|---|---|---|---|---|
| LiteEL-Seg-S32 (reference) | mobilenetv3_large_100 (ra4_e3600_r224) | 48/64/96/128 | 3.17 | 2.28 | 24.8× | yes |
| **F1 eff_b1** | efficientnet_b1 (ra4_e3600_r240) | 48/64/96/128 | 6.22 | 4.92 | **11.5×** | **no** (trained because it was requested unconditionally) |
| F2 eff_b2 | efficientnet_b2 (ra_in1k) | 48/64/96/128 | 7.32 | 5.60 | 10.1× | **no: skipped** |
| **F3 mnv3_wide** | mobilenetv3_large_100 | **96/128/192/256** | 3.48 | 3.63 | **15.6×** | yes |

- The EfficientNet encoders' features at stride 4/8/16/32 have 24/40/112/320 channels (B1) and 24/48/120/352 (B2).
- Most of B1's cost is the encoder itself (6.10 M params). The decoder is unchanged.

## Validation (last 5 epochs)

| run | val score (crack/contact/interconnect) | vs LiteEL-Seg-S32 s42 (45.76) | val mIoU_4 | seeds 43/44? |
|---|---|---|---|---|
| LiteEL-Seg-S32 s42 | 45.76 | – | 43.88 | – |
| eff_b1 | 45.16 | **−0.59** | 34.67 | no |
| mnv3_wide | 44.39 | **−1.37** | 44.06 | no |

- **eff_b1** is close on crack/contact. Its low val mIoU_4 comes from corrosion collapsing on the small validation set (last-epoch val corrosion IoU 3.8 vs 42.7 for mnv3_wide).
- **mnv3_wide** loses on interconnect (last-epoch val IoU 18.3 vs 22.5 for LiteEL-Seg-S32).
- eff_b1 has the best val score of the two, so it gets the separate flip-TTA evaluation.

## Test (official UCF-EL test split, our protocol, `last.pt`, evaluated once)

| Model | n | Params (M) | GFLOPs @448 | DeepLabV3+ ResNet-50 / model | img/s bs32 fp16 | **mIoU_4** | crack | contact | interconnect | corrosion | P interconnect | R interconnect | vs DeepLabV3+ ResNet-50 | vs LiteEL-Seg-S32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepLabV3+ ResNet-50 | 3 | 26.68 | 56.55 | 1.0× | 221 | **54.46 ± 0.84** | 68.7 ± 0.6 | 52.7 ± 0.2 | 30.8 ± 2.3 | 65.7 ± 2.1 | 58.9 ± 3.1 | 39.4 ± 4.2 | – | Welch p = 0.127 |
| LiteEL-Seg-S32 (MobileNetV3-L) | 3 | 3.17 | 2.28 | 24.8× | 1,003 | **52.08 ± 1.74** | 69.1 ± 0.1 | 51.9 ± 0.0 | 23.6 ± 5.9 | 63.7 ± 2.7 | 52.1 ± 17.3 | 30.4 ± 3.6 | Welch t = −2.13, df 2.87, p = 0.127 | – |
| F1 eff_b1 (s42) | 1 | 6.22 | 4.92 | 11.5× | 569 | **52.24** | **69.4** | **53.3** | 19.9 | **66.4** | 35.0 | 31.6 | 1-sample p = 0.045 | 1-sample p = 0.884 |
| F3 mnv3_wide (s42) | 1 | 3.48 | 3.63 | 15.6× | 791 | **50.43** | 68.3 | 52.3 | 17.4 | 63.8 | 53.2 | 20.5 | 1-sample p = 0.014 | 1-sample p = 0.244 |
| *Separate:* eff_b1 + flip TTA (h+v) | 1 | 6.22 | 14.75 | 3.8× | 182 | **52.93** | 69.9 | 53.7 | 21.3 | 66.8 | 38.5 | 32.3 | 1-sample p = 0.087 | 1-sample p = 0.488 |
| *Reference (push55):* LiteEL-Seg-S32 + flip TTA | 3 | 3.17 | 6.84 | 8.3× | 328 | 52.76 ± 1.04 | 69.5 ± 0.1 | 52.4 ± 0.0 | 24.2 ± 4.2 | 64.9 ± 2.4 | 54.5 ± 15.3 | 30.7 ± 1.5 | Welch p = 0.096 | – |

- **Statistical tests:**
  - Welch's t-test (`scipy.stats.ttest_ind(equal_var=False)`) is used for 3-seed rows.
  - The new runs have only seed 42, because none qualified for more seeds on validation. Welch's test needs n ≥ 2, so for them the p-value is a one-sample t-test of the reference model's three seeds against the single value.
  - That ignores the new model's own seed variance, so these p-values are optimistic, and the "vs DeepLabV3+ ResNet-50" ones favour DeepLabV3+ ResNet-50.
- **Matched seed-42 comparison (same seed and data order):** LiteEL-Seg-S32 51.72, eff_b1 52.24 (**+0.52**), mnv3_wide 50.43 (−1.29). With flip TTA: LiteEL-Seg-S32 52.69, eff_b1 52.93 (+0.24).
- **Throughput:**
  - The img/s values come from `final_test` at 448 (bs 32, fp16 autocast). The LiteEL-Seg-S32 / DeepLabV3+ ResNet-50 values are from their original runs; in push55 the same LiteEL-Seg-S32 model measured 1,078 img/s.
  - TTA throughput uses the slowdown measured for eff_b1: 3.13× (569 → 182 img/s; `outputs/logs/bigger/tta_cost.json`). TTA GFLOPs are 3 × the single-pass value.
- **Interrupted timing:** during eff_b1 epochs 52–84, an unrelated `llama-server` process on the machine slowed training about 6×. This affected wall-clock time only: training resumed at normal speed, and no checkpoint or result is affected.

## Findings

1. **A stronger ImageNet encoder (EfficientNet-B1) helps the stable classes but not interconnect.**
   - At seed 42 it is the best small model so far on crack (69.4), contact (53.3) and corrosion (66.4); contact and corrosion are even above DeepLabV3+ ResNet-50.
   - Its interconnect precision collapses to 35% (LiteEL-Seg-S32 mean 52%, DeepLabV3+ ResNet-50 59%), so interconnect IoU falls to 19.9 and mIoU_4 ends up level with LiteEL-Seg-S32.
   - It also needs 2.2× the FLOPs and runs at about half the speed, so it is outside the compute budget.
2. **Doubling the decoder width does not help.** mnv3_wide adds +0.31 M params and +59% FLOPs, yet loses on every class except corrosion (≈) and contact (+0.4). Interconnect recall drops to 20.5. The bottleneck is not decoder capacity.
3. **Validation behaved sensibly here.**
   - It ranked eff_b1 above mnv3_wide, which test confirmed.
   - Neither cleared the +0.5 margin. On test, eff_b1 is +0.5 over LiteEL-Seg-S32 at the same seed, which is well inside LiteEL-Seg-S32's seed spread (±1.7).
   - eff_b1's validation corrosion collapse (3.8 IoU, from very few validation corrosion cells) did not appear on test (66.4). This is again the rare-class validation noise noted in the earlier reports.
4. **Within ≤ 3.8 GFLOPs, nothing tried in this project beats LiteEL-Seg-S32.** The remaining gap to DeepLabV3+ ResNet-50 is still interconnect: LiteEL-Seg-S32 23.6, eff_b1 19.9 and mnv3_wide 17.4, against DeepLabV3+ ResNet-50's 30.8. Interconnect precision appears to depend on the receptive field and context that DeepLabV3+ ResNet-50's ASPP provides, not on width.

## Recommendation

- **Keep LiteEL-Seg-S32** as the paper model: 3.17 M params, 2.28 GFLOPs @448 (24.8× less than DeepLabV3+ ResNet-50), 52.08 ± 1.74 test mIoU_4, p = 0.13 vs DeepLabV3+ ResNet-50.
- **Report F1 and F3 as scaling ablations:**
  - "a 2.2× larger encoder (EfficientNet-B1, 11.5× below DeepLabV3+ ResNet-50) or a 2× wider decoder (15.6× below DeepLabV3+ ResNet-50) does not improve mIoU_4; interconnect precision is the limiting factor"
  - F2 was skipped by the compute rule.
- If you still want an eff_b1 3-seed estimate for the paper, seeds 43/44 would take about 2 × 2.7 h. It would not change the budget verdict, since it is 11.5× regardless.

## Files

- **New configs:**
  - `configs/model/stage1_effb1.yaml`, `configs/model/stage1_effb2.yaml`, `configs/model/stage1_mnv3l_wide.yaml`
  - `configs/train/eff_b1.yaml`, `configs/train/mnv3_wide.yaml`, `configs/train/eff_b2.yaml` (not run: over budget)
- **New scripts:**
  - `scripts/select_bigger.py` (validation decisions)
  - `scripts/bigger_test.py` (the single test pass and the TTA cost)
  - `scripts/bigger_tables.py` (tables and t-tests)
  - `scripts/run_bigger.ps1` (runner)
- **Changed code:** `src/models/encoders.py` gains two pinned ImageNet tags, `efficientnet_b1` and `efficientnet_b2`. Existing names are unchanged, so no default behaviour changes. **83 tests pass** (the model tests now also cover the two new encoders).
- **Outputs:**
  - `outputs/logs/{eff_b1,mnv3_wide}/` (training logs)
  - `outputs/logs/bigger/selection.json`, `outputs/logs/bigger/test/*.json`, `outputs/logs/bigger/tta_cost.json`
