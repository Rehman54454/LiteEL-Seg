# Experiments E1–E4: Class Weights, Resolution, Encoder, Auxiliary Losses

> **Development report, kept for transparency; not a source for paper claims.** Model names follow the paper: LiteEL-Seg
> (`mnv3_os16_aspp`), LiteEL-Seg-S32 (`final_e6`), DeepLabV3+ ResNet-50 (`final_r50`). "LiteEL-Seg" with another encoder
> or decoder means an earlier prototype. Results here use at most 3 seeds and are superseded by the 5-seed results in `CLAIMS.md`:
> LiteEL-Seg 52.97 ± 1.29, LiteEL-Seg-S32 51.75 ± 1.43, DeepLabV3+ ResNet-50 53.88 ± 1.06 mIoU_4. LiteEL-Seg vs
> DeepLabV3+ ResNet-50: not significantly different (Holm p = 0.51), not proven equivalent at ±2 points (TOST p = 0.093).

- **Date:** 2026-10-25
- **Environment:** conda env `c2f-seg`, `deterministic=false`. `Dataset/` was not modified.
- **Runs:**
  - E1 → E2 → E3 → E4, trained one at a time in one separate window (`scripts/run_experiments.ps1`, always `--resume`)
  - no crashes, and no other training job ran at the same time
  - total training time about 6.6 h (E1 55 min, E2 70 min, E3 115 min, E4 150 min)

**Shared setup** (`stage1_base_v2` with its fixes):
- LiteEL-Seg plain decoder
- inference at the training scale, metrics at native mask resolution
- multi-scale training (short side 0.6–1.5 × base)
- **fixed 100 epochs**, cosine over 100, no early stopping

**What is reported:**
- `last.pt`, plus `avg5` (uniform average of the EMA weights of epochs 96–100), on the **official UCF-EL test split** (2,289 cells)
- headline: our protocol (dataset-level IoU, background counted)
- secondary: the PV-S3 protocol (background ignored, see `protocol_report.md`)

**Model choices for E3 and E4 were made on validation only** (`scripts/e_variants.py`). The criterion is the mean of val crack and val contact IoU over the last 5 epochs. The test set was not used for any choice.

| Choice | Candidates (val crack+contact) | Picked |
|---|---|---|
| E3 resolution | E1 (299): 51.07, E2 (448): 54.22 | **448** |
| E4 base | E1 51.07, E2 54.22, E3 55.04 | **E3 (medium encoder, 448)** |

## 0. What each run changes

| Run | Change vs. previous |
|---|---|
| **E1 `e1_lowweight`** | Class weights: inverse-sqrt frequency capped at 3× background, giving **[0.385, 1.154, 1.154, 1.154, 1.154]**. The cap binds for all 4 defect classes, so crack/contact rise to 3× background (they were ≈ 1× with the old effective-number weights) and interconnect/corrosion fall from 13× / 21× to 3×. Plus a **background hard-negative term**: 0.5 × mean CE over the 20% hardest GT-background pixels per batch (`src/losses/ohem.py`), added on top of the class-weighted CE. |
| **E2 `e2_res448`** | E1 + training short side 0.6–1.5 × **448**, **416** crop, inference at short side **448**. Batch 16 was kept (peak training memory ~1.3 GB), so the LR was not rescaled. |
| **E3 `e3_medium`** | E1 + encoder **mobilenetv4_conv_medium** (`e500_r256_in1k`). **7.41 M parameters in total (encoder 7.20 M), which exceeds the 6 M budget.** Resolution 448, chosen on val. |
| **E4 `e4_losses`** | E3 + boundary loss (0.5, edge head) + deep supervision (0.4) + Skeleton Recall (crack, **0.25**). No copy-paste and no class-aware sampler. The heads are training-only, so the inference model is identical to E3's. |

## 1. Main table (official test split, last.pt and avg5)

- Efficiency is measured at each model's inference resolution (299 or 448). For stage1_base_v2 and DeepLabV3+ ResNet-50 it is measured at 288.
- **Throughput (bs32 fp16) is the reliable speed number.** bs1 FPS fluctuates by ±30% between measurements of the *same* weights (E2: 141 vs 213, E4: 145 vs 98).
- The **crack+contact** column (mean of the two stable classes) is the basis for "clearly helped".

| Model | ckpt | infer short | Params (M) | GFLOPs | FPS bs1 fp32 | img/s bs32 fp16 | **Ours mIoU_4** | crack | contact | interconnect | corrosion | **crack+contact** | bg→crack FP (M px) | bg→inter FP (M px) | PV-S3 mIoU_4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage1_base_v2 | last (ep 52) | 299 | 1.46 | 0.85@288 | 201 | 4,291 | **46.39** | 63.2 | 46.3 | 16.5 | 59.5 | **54.77** | 3.25 | 0.65 | 68.79 |
| E1 e1_lowweight | last (ep 100) | 299 | 1.46 | 1.05@299 | 214 | 3,541 | **47.37** | 63.7 | 47.4 | 9.2 | 69.1 | **55.54** | 3.10 | 0.12 | 59.24 |
| E1 e1_lowweight | avg5 (ep 96–100) | 299 | 1.46 | 1.05@299 | 214 | 3,542 | **47.35** | 63.6 | 47.4 | 9.4 | 69.1 | **55.48** | 3.12 | 0.12 | 59.36 |
| E2 e2_res448 | last (ep 100) | 448 | 1.46 | 2.07@448 | 141 | 1,773 | **41.66** | 67.3 | 50.5 | 7.1 | 41.8 | **58.90** | 2.19 | 0.17 | 49.07 |
| E2 e2_res448 | avg5 (ep 96–100) | 448 | 1.46 | 2.07@448 | 213 | 1,771 | **41.51** | 67.4 | 50.5 | 7.0 | 41.1 | **58.94** | 2.17 | 0.17 | 48.89 |
| E3 e3_medium | last (ep 100) | 448 | **7.41** | 7.24@448 | 142 | 896 | **48.56** | 68.6 | 51.4 | 7.0 | 67.2 | **60.02** | **2.00** | 0.18 | 60.32 |
| E3 e3_medium | avg5 (ep 96–100) | 448 | **7.41** | 7.24@448 | 142 | 893 | **48.54** | 68.6 | 51.4 | 7.0 | 67.2 | **60.00** | 2.02 | 0.18 | 60.35 |
| E4 e4_losses | last (ep 100) | 448 | **7.41** | 7.24@448 | 145 | 904 | **33.83** | **69.3** | **51.8** | 12.1 | **2.2** | **60.55** | 2.25 | **0.10** | 40.62 |
| E4 e4_losses | avg5 (ep 96–100) | 448 | **7.41** | 7.24@448 | 98 | 903 | **33.70** | 69.3 | 51.8 | 11.8 | 1.9 | **60.54** | 2.25 | 0.10 | 40.47 |
| *Reference: DeepLabV3+ ResNet-50* | best (ep 48) | 299 | 26.68 | 23.37@288 | 199 | 619 | **46.41** | 67.1 | 49.8 | 15.1 | 53.6 | **58.46** | 2.60 | 0.19 | 66.92 |

### Precision / recall (our protocol)

Classes are crack / contact / interconnect / corrosion.

| Model | ckpt | Precision | Recall | ours mIoU_5 |
|---|---|---|---|---|
| stage1_base_v2 | last | 75.1 / 61.5 / 18.6 / 71.5 | 79.9 / 65.3 / 58.6 / 78.1 | 56.23 |
| E1 | last | 75.7 / 67.8 / 22.5 / 77.1 | 80.0 / 61.2 / 13.5 / 87.0 | 57.10 |
| E1 | avg5 | 75.6 / 67.6 / 22.3 / 77.0 | 80.0 / 61.3 / 13.9 / 87.1 | 57.08 |
| E2 | last | 81.3 / 69.8 / 14.8 / 87.5 | 79.6 / 64.6 / 11.9 / 44.4 | 52.61 |
| E2 | avg5 | 81.5 / 69.8 / 14.7 / 87.7 | 79.6 / 64.7 / 11.8 / 43.7 | 52.49 |
| E3 | last | 82.6 / 70.6 / 14.4 / 74.1 | 80.2 / 65.4 / 12.0 / 87.8 | 58.17 |
| E3 | avg5 | 82.6 / 70.6 / 14.3 / 74.0 | 80.3 / 65.4 / 11.9 / 88.0 | 58.14 |
| E4 | last | 81.3 / 71.3 / 30.4 / 44.6 | 82.4 / 65.5 / 16.7 / **2.2** | 46.40 |
| E4 | avg5 | 81.3 / 71.2 / 29.9 / 44.4 | 82.4 / 65.6 / 16.3 / 2.0 | 46.29 |
| DeepLabV3+ ResNet-50 | best | 79.2 / 63.3 / 26.1 / 54.9 | 81.5 / 70.0 / 26.5 / 95.7 | 56.37 |

### Extra evaluations, last.pt only (inference changes only, no training)

`eval.infer_short` now also accepts a list of scales. The softmax is averaged over the scales, and the cost is the sum over the scales.

| Model | inference | Ours mIoU_4 | crack / contact / inter / corr | crack+contact | corrosion recall | GFLOPs | img/s bs32 |
|---|---|---|---|---|---|---|---|
| E2 | 448 (as trained) | 41.66 | 67.3 / 50.5 / 7.1 / 41.8 | 58.90 | 44.4 | 2.07 | 1,773 |
| E2 | 299 | 44.44 | 64.1 / 45.6 / 11.0 / 57.1 | 54.81 | 69.1 | 1.05 | 3,550 |
| E2 | 299 + 448 averaged | 45.15 | 67.6 / 49.5 / 8.5 / 55.0 | 58.55 | 59.3 | 3.12 | 1,183 |
| E3 | 299 + 448 averaged | 48.52 | 68.7 / 50.0 / 7.4 / 67.9 | 59.39 | 87.4 | 10.93 | 614 |
| E4 | 299 + 448 averaged | 32.57 | 69.4 / 50.5 / 7.3 / 3.1 | 59.91 | 3.2 | 10.93 | 615 |

## 2. What clearly helped (> about 1 point on crack + contact)

| Change | Comparison | Δ crack+contact | Verdict |
|---|---|---|---|
| Lower class weights + background OHEM (E1) | E1 vs stage1_base_v2, last | **+0.77** (54.77 → 55.54) | **Not clearly.** Below the 1-point bar, but some secondary effects are real: contact precision 61.5 → 67.8, bg→interconnect FP −81% (0.65 → 0.12 M px), mIoU_4 +1.0 (mainly corrosion 59.5 → 69.1). The cost is interconnect **recall** 58.6 → 13.5 (IoU 16.5 → 9.2), so the 3× cap is too low for interconnect. |
| **Resolution 448 (E2)** | E2 vs E1, last | **+3.36** (55.54 → 58.90) | **Clearly helped on the stable classes:** crack +3.6, contact +3.1, crack precision 75.7 → 81.3, bg→crack FP −29%. It is the first LiteEL model above DeepLabV3+ ResNet-50 on crack+contact (58.90 vs 58.46). **But corrosion recall halved** (87.0 → 44.4) and mIoU_4 fell to 41.66. |
| **Medium encoder (E3)** | E3 vs E2, last | **+1.12** (58.90 → 60.02) | **Just clears the bar.** Crack +1.3, contact +0.9, lowest bg→crack FP (2.00 M). Corrosion came back on test (67.2), giving the **best mIoU_4 (48.56)**. Cost: 5× params (**7.41 M, over the 6 M budget**), 3.5× GFLOPs (7.24 vs 2.07 at 448), half the throughput (896 vs 1,773 img/s). |
| Boundary + deep supervision + Skeleton Recall 0.25 (E4) | E4 vs E3, last | +0.53 (60.02 → 60.55) | **Not clearly.** Crack +0.7, contact +0.4, interconnect precision 14.4 → 30.4, bg→inter FP −44%. But **corrosion collapsed** (recall 2.2%, IoU 2.2) and mIoU_4 fell to 33.83. Val corrosion fell from 36 (epoch 47) to 2 (epoch 100) in the same run, so this is a training effect, not test noise. Multi-scale inference does not recover it. Skeleton Recall at 0.25 did *not* cause the crack-precision loss seen in stage 3 (crack precision 81.3, about the same as E2/E3). |
| EMA weight averaging over the last 5 epochs | avg5 vs last, every run | ≤ 0.06 | **No effect.** The EMA is already a long-horizon average, and the cosine LR is ≈ 0 at epochs 96–100, so averaging adds nothing. Report last.pt. |
| Multi-scale inference (299 + 448) | vs single scale | −0.4 to −0.6 | **No.** It recovers some corrosion for E2 (41.8 → 55.0), but costs 1.5–2× the compute and slightly lowers crack+contact. |

**Two caveats:**
- **One seed per run.** Corrosion (12 test cells, mostly module M0005; 6 val cells) and interconnect (44 test cells) swing by 10–60 IoU points between runs that differ only in resolution or auxiliary losses. Every mIoU_4 difference in this report is dominated by those two classes. **Crack and contact are the only reliable comparison.**
- **At 448, val corrosion went to ≈ 0 in E2, E3 and E4,** but test corrosion was 42 / 67 / 2. The val corrosion cells and the test corrosion cells behave differently. Whether a 448 model keeps corrosion is currently a matter of luck.

## 3. Recommended final configuration

**Recommended: E3, the medium encoder at 448** (`configs/train/e3_medium.yaml` + `data.resize_short=448 data.crop_size=416 eval.infer_short=448`), with:
- E1's capped inverse-sqrt weights + background OHEM
- multi-scale training 0.6–1.5 × 448 with a 416 crop
- fixed 100 epochs, report last.pt
- no copy-paste, sampler or auxiliary losses

**Why:**
- **Best test mIoU_4 (48.56) and crack+contact (60.0)** under our protocol: +2.2 mIoU_4 and +1.6 crack+contact over DeepLabV3+ ResNet-50 (46.41 / 58.46).
- About 3.6× fewer params, 3.2× fewer GFLOPs and 1.45× the batch throughput of DeepLabV3+ ResNet-50.
- It is the only 448 model that kept corrosion on test.

**Caveats:**
- **It is 7.41 M parameters, above the 6 M target.**
- If the 6 M budget is firm, use **E2** (small encoder at 448: 1.46 M, 2.07 GFLOPs, about 1,770 img/s). Its stable-class score is close to that of DeepLabV3+ ResNet-50 (crack+contact 58.9 vs 58.5), but needs a corrosion fix before its mIoU_4 is presentable.

**Before freezing it, do two things:**
1. **Fix corrosion (and interconnect) recall instead of relying on luck.**
   - Raise the cap for the two rare classes only (for example crack/contact ≤ 3×, interconnect/corrosion ≤ 8–10× background). E1 showed that the 3× cap cut interconnect recall from 59% to 14%.
   - Keep OHEM restricted to background.
   - Add a corrosion check to monitoring, for example a train-subset corrosion recall, since the 6 val corrosion cells are useless for this.
2. **Run 3 seeds** of the final configuration (and E2 if the 6 M budget matters) and report mean ± std. Single-seed corrosion/interconnect numbers move mIoU_4 by ±5–15 points.

**Do not adopt** (for now):
- **E4's auxiliary losses:** +0.5 on crack/contact and better interconnect precision, but a corrosion collapse in the only run.
- **Checkpoint averaging:** no gain.
- **Multi-scale inference:** no gain on the stable classes, at 1.5–2× the cost.

## 4. Implementation notes and files

**New files:**
- `src/losses/ohem.py`: `BackgroundOHEM`; loss key `bg_ohem`, config `bg_ohem_top_frac`
- `scripts/e_variants.py`: validation-only choice of resolution/encoder; decisions logged in `outputs/logs/experiment_selection.json`
- `scripts/run_experiments.ps1`: sequential runner
- `scripts/experiments_table.py`: builds the tables above
- `tests/test_experiments_utils.py`: OHEM, capped weights, averaging. **72 tests pass.**
- configs:
  - `configs/train/{e1_lowweight,e2_res448,e3_medium,e4_losses}.yaml`
  - `configs/model/stage1_medium.yaml`, `configs/model/stage1_base_heads.yaml`

**Changed files:**
- `src/losses/class_weights.py`: `max_ratio_to_bg` cap
- `src/losses/combined.py`: `bg_ohem` term
- `src/engine/checkpoint.py`: `average_ema_checkpoints`
- `src/engine/trainer.py`:
  - `eval.test_best`, `eval.test_avg_last` (writes `avg_last5.pt` and `test_results_avg5.json`)
  - `bg_ohem` logged as `loss_bg_ohem`
- `src/engine/evaluator.py`:
  - efficiency at the inference resolution (`at_infer_resolution`)
  - multi-scale `eval.infer_short: [299, 448]`
  - `averaged_epochs` in the JSON
- `src/models/encoders.py`: `mobilenetv4_conv_medium`

**Outputs:**
- `outputs/logs/{e1_lowweight,e2_res448,e3_medium,e4_losses}/test_results_{last,avg5}.json`
- `test_results_last_ms.json` (E2–E4) and `test_results_last_s299.json` (E2)
- curves: `outputs/figures/diagnosis/dynamics_e{1..4}_*.png`
