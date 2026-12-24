# Improvement Attempts: Distillation (E8) and Bottleneck Context (E9)

> **Development report, kept for transparency; not a source for paper claims.** Model names follow the paper: LiteEL-Seg
> (`mnv3_os16_aspp`), LiteEL-Seg-S32 (`final_e6`), DeepLabV3+ ResNet-50 (`final_r50`). "LiteEL-Seg" with another encoder
> or decoder means an earlier prototype. Results here use at most 3 seeds and are superseded by the 5-seed results in `CLAIMS.md`:
> LiteEL-Seg 52.97 ± 1.29, LiteEL-Seg-S32 51.75 ± 1.43, DeepLabV3+ ResNet-50 53.88 ± 1.06 mIoU_4. LiteEL-Seg vs
> DeepLabV3+ ResNet-50: not significantly different (Holm p = 0.51), not proven equivalent at ±2 points (TOST p = 0.093).

- **Date:** 2026-10-27
- **Environment:** conda env `c2f-seg`, RTX 5060 Ti, `deterministic=false`. `Dataset/` was not modified.
- **Runs:**
  - all sequential in one separate window (`scripts/run_improve.ps1`, always `--resume`)
  - total about 10 h, with no interruptions this time
  - each run used the LiteEL-Seg-S32 recipe: full official training split, short side 448 / 416 crop, inverse-sqrt weights capped at 3× / 10× background, background OHEM, fixed 100 epochs, `last.pt`
- **Reported:** the official UCF-EL test split, our protocol (background counted).
- **Model choice used validation only.** The test split was never used for a decision.

## What was tried

**E8 `e8_kd`: LiteEL-Seg-S32 + knowledge distillation**
- Teacher: the frozen DeepLabV3+ ResNet-50 seed-42 `last.pt` (EMA weights), in eval mode, bf16, no gradients.
- Loss: pixel-wise T² · KL(softmax(teacher / T) ‖ softmax(student / T)) with T = 2 and weight 1.0, averaged over pixels whose label is not 128, added to the existing CE + Dice + OHEM loss (`src/losses/kd.py`, tested in `tests/test_kd.py`).
- **Inference model unchanged:** 3.17 M parameters.
- Training cost: about 1.75× per epoch (99 s vs 57 s), because the teacher runs a forward pass on every batch.

**E9 `e9_context`: LiteEL-Seg-S32 + LightContextBlock**
- One LightContextBlock at the stride-32 bottleneck (7×7 large-kernel / 3×3 small-kernel conv + FFN); no strip conv, no coordinate attention.
- **Cost:** +0.08 M params (3.17 → 3.25 M), +0.03 GFLOPs at 448 (2.28 → 2.31). Throughput is unchanged within measurement noise (1,059 vs 1,064 img/s for E8 / about 1,000–1,075 for E6).

**Selection** (`scripts/select_e89.py`, `outputs/logs/improve_selection.json`):
- Validation score = mean IoU of crack, contact and interconnect over the last 5 epochs. "Clearly" = at least +0.5 points over LiteEL-Seg-S32 seed 42.

| Run (seed 42) | val score | vs LiteEL-Seg-S32 |
|---|---|---|
| LiteEL-Seg-S32 | 45.76 | – |
| **E8** | **46.13** | **+0.37** (winner) |
| E9 | 45.02 | −0.74 |

- E8 won, so it was trained with seeds 43 and 44.
- Neither variant beat LiteEL-Seg-S32 by the 0.5-point margin, let alone both, so **E8+E9 was not run**.

## Results (official test split, our protocol, last.pt)

| Model | n | Params (M) | GFLOPs @448 | img/s bs32 fp16 | **mIoU_4** | crack | contact | interconnect | corrosion | crack+contact | P interconnect | R interconnect |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **LiteEL-Seg-S32** (MobileNetV3-L) | 3 | 3.17 | 2.28 | 1,003 | **52.08 ± 1.74** | 69.1 ± 0.1 | 51.9 ± 0.0 | 23.6 ± 5.9 | 63.7 ± 2.7 | 60.47 ± 0.07 | 52.1 ± 17.3 | 30.4 ± 3.6 |
| **DeepLabV3+ ResNet-50** | 3 | 26.68 | 56.55 | 221 | **54.46 ± 0.84** | 68.7 ± 0.6 | 52.7 ± 0.2 | 30.8 ± 2.3 | 65.7 ± 2.1 | 60.68 ± 0.24 | 58.9 ± 3.1 | 39.4 ± 4.2 |
| E8: + KD from DeepLabV3+ ResNet-50 | 1 (seed 42) | 3.17 | 2.28 | 1,064 | 48.20 | 69.6 | 51.8 | 11.3 | 60.1 | 60.72 | 43.2 | 13.2 |
| E9: + bottleneck context | 1 (seed 42) | **3.25** | **2.31** | 1,059 | 48.44 | 68.4 | 51.7 | 14.5 | 59.2 | 60.02 | 40.6 | 18.4 |
| **E8, 3 seeds (validation winner)** | 3 | 3.17 | 2.28 | 1,000 | **50.81 ± 3.32** | **69.6 ± 0.1** | 52.0 ± 0.2 | 18.7 ± 11.1 | 62.9 ± 2.6 | **60.80 ± 0.07** | 47.9 ± 9.8 | 23.3 ± 14.8 |

**Per-seed comparison** (same seed, same data order):

| seed | LiteEL-Seg-S32 mIoU_4 | E8 mIoU_4 | Δ crack+contact | Δ interconnect IoU |
|---|---|---|---|---|
| 42 | 51.72 | 48.20 | +0.33 | −13.9 (25.2 → 11.3) |
| 43 | 50.54 | 49.69 | +0.31 | −3.8 (17.1 → 13.3) |
| 44 | 53.97 | 54.54 | +0.35 | +2.9 (28.6 → 31.5) |

At seed 42, E9 scored 48.44 against LiteEL-Seg-S32's 51.72: crack+contact −0.37, interconnect −10.7 (25.2 → 14.5), corrosion −1.7.

**Welch's t-tests on mIoU_4 (n = 3 per group):**

| Comparison | Means | t | df | p |
|---|---|---|---|---|
| **Final winner (E8) vs DeepLabV3+ ResNet-50** | 50.81 vs 54.46 | −1.85 | 2.25 | **0.19** |
| E8 vs LiteEL-Seg-S32 | 50.81 vs 52.08 | −0.59 | 3.03 | 0.60 |
| (reference) LiteEL-Seg-S32 vs DeepLabV3+ ResNet-50 | 52.08 vs 54.46 | −2.13 | 2.87 | 0.13 |

## Findings

1. **Distillation gives a small, very consistent gain on the stable classes but makes interconnect even more unstable.**
   - **Crack + contact:** +0.33 ± 0.02 on every seed, mostly from crack (69.6 vs 69.1). E8's 60.80 is level with DeepLabV3+ ResNet-50 (60.68).
   - **Interconnect:** IoU moves by −14 / −4 / +3 across seeds, and recall drops from 30 to 23 on average (13 / 16 / 40).
   - **mIoU_4:** 50.81 ± 3.32, so E8 is **not better than LiteEL-Seg-S32** (52.08 ± 1.74; p = 0.60) and its spread doubles.
   - A plausible reason: the teacher's soft targets on the 44 test / 168 train interconnect cells are themselves weak (DeepLabV3+ ResNet-50 interconnect IoU 31, recall 39). The KL term then pulls the student towards the teacher's background-leaning busbar probabilities. This was not isolated by an extra experiment.
2. **The bottleneck context block does not help** at seed 42: −3.3 mIoU_4, and −0.4 on crack + contact. It is cheap (+0.08 M, +1% GFLOPs, no measurable throughput loss) but brings no measurable benefit. It was not continued, as the selection rule specified.
3. **Validation picked E8 on +0.37 points, and test did not confirm it.** Interconnect is the deciding class on val too, with only 35 val cells. This is the fourth time in this project that interconnect/corrosion noise has decided a val-based choice. Selecting on crack + contact alone would also have picked E8 (consistent +0.3), and that small gain is real on test.
4. **The gap to DeepLabV3+ ResNet-50 remains.** The final winner (E8) is at 50.81 ± 3.32 vs 54.46 ± 0.84 (p = 0.19, not significant at n = 3). LiteEL-Seg-S32 remains the better small model on mIoU_4 (52.08 ± 1.74, p = 0.13 vs DeepLabV3+ ResNet-50).

## Recommendation

- **Keep LiteEL-Seg-S32 as the paper model:** 3.17 M params, 2.28 GFLOPs @448, about 1,000 img/s, 52.1 ± 1.7 mIoU_4.
  - E8 matches it on the stable classes and is slightly better on crack (+0.5). But it is less reliable on interconnect and worse on mean mIoU_4, with twice the seed variance.
  - E9 adds cost without benefit.
- **Report E8 as a negative or neutral result:** "distillation from the DeepLabV3+ ResNet-50 teacher improves crack/contact consistently (+0.3) but destabilises interconnect".
- **For interconnect, the real bottleneck, a more promising next step than KD or context:** distil only on crack/contact pixels, or mask the KD term on busbar/interconnect regions, together with interconnect-specific supervision (a higher rare cap only for interconnect, or a busbar-aware crop sampler). Interconnect accounts for essentially all of the remaining gap to DeepLabV3+ ResNet-50 (23.6 vs 30.8 IoU).

## Files

**New files:**
- `src/losses/kd.py` (pixel-wise KD); `tests/test_kd.py`. **75 tests pass.**
- configs:
  - `configs/train/e8_kd.yaml`, `configs/train/e9_context.yaml`, `configs/train/e89_kd_context.yaml` (not run)
  - `configs/model/stage1_mnv3l_ctx.yaml`
- scripts:
  - `scripts/select_e89.py` (validation selection)
  - `scripts/run_improve.ps1` (runner)
  - `scripts/improve_tables.py` (this table + Welch tests)

**Changed files:** `src/engine/trainer.py` gains an optional `kd:` section (frozen teacher from `teacher_config` / `teacher_ckpt`, `temperature`, `weight`; logged as `loss_kd`). Configs without it are unchanged.

**Outputs:** `outputs/logs/{e8_kd,e8_kd_s43,e8_kd_s44,e9_context}/test_results_last.json` and `outputs/logs/improve_selection.json`.
