# Multi-scale context for LiteEL-Seg: light ASPP and output stride 16

- **Dates:** 2026-10-28 to 2026-10-30
- **Setup:**
  - conda env `c2f-seg`, RTX 5060 Ti, `deterministic=false`; `Dataset/` was not modified
  - all jobs ran one at a time in one separate window (`scripts/run_aspp.ps1`, training `--resume --no-test`)
  - one power interruption (eff_b1_s43 at epoch 18) was resumed exactly from its checkpoint
- **Nothing belonging to final_e6, final_r50, eff_b1 or mnv3_wide was changed or re-run.** Their results are read from their existing files. The extra eff_b1 seeds are the new runs `eff_b1_s43` / `eff_b1_s44`.
- **Recipe:** identical to final_e6 for every run. Full official training split, short side 448 with multi-scale 0.6–1.5 and a 416 crop, inverse-sqrt class weights capped at 3× / 10× background, background OHEM, AdamW, 100 epochs, EMA, `last.pt`.
- **Pre-registered:**
  - G1 and G2 were trained with seeds 42, 43 and 44, with **no validation gating**, and all six results are reported.
  - Test was evaluated once, after all training.
  - Flip TTA was evaluated for *both* G1 and G2, so choosing the "better" one for the TTA row needed no decision on test.

## Hypothesis and answer

**Hypothesis:** the gap to DeepLabV3+-R50 (54.46 ± 0.84) is interconnect precision, which needs multi-scale context (ASPP) and higher-resolution deep features.

**The result supports it partly: the higher-resolution deep features matter, and ASPP on its own does not.**
- **G2 `mnv3_os16_aspp`** (output stride 16 + light ASPP): **53.22 ± 1.75** test mIoU_4.
  - It is the best small model in the project: +1.14 over final_e6, and better than final_e6 on **every** seed (+1.00 / +1.24 / +1.19).
  - Its gap to R50 (−1.24) is **not significant** (Welch's p = 0.35).
  - Cost: 3.85 GFLOPs @448, **14.7× less than R50**, just above the 3.8 / 15× target.
- **G1 `mnv3_aspp`** (ASPP at stride 32): **48.09 ± 0.88**, significantly *worse* than final_e6 (Welch's p = 0.039), because interconnect collapses.
- **No model beats R50 on the mean.** G2's best seed (55.16) is above R50's mean, and with flip TTA G2 reaches 53.96 ± 1.68 (p = 0.68 vs R50).

## Models and cost (measured before training)

**LightASPP** (`src/models/blocks.py`):
- On the deepest encoder feature map (960 channels), in place of the plain 1×1 lateral.
- Branches:
  - a 1×1 branch
  - three depthwise-separable 3×3 atrous branches at rates 6 / 12 / 18 (dw 3×3 dilated → BN → ReLU → pw 1×1 → BN → ReLU)
  - an image-level pooling branch (GAP → 1×1 → BN → ReLU → upsample)
- The five branches are concatenated, then a 1×1 → BN → ReLU projection maps them to the decoder's 128 input channels.
- Everything else is the final_e6 model.

GFLOPs are 2 × thop MACs at 1 × 3 × 448 × 448:

| setting | Params (M) | GFLOPs @448 | R50 / model | |
|---|---|---|---|---|
| final_e6 (OS 32, no ASPP) | 3.17 | 2.28 | 24.8× | reference |
| OS 32 + ASPP 128 | 3.78 | 2.47 | 22.9× | **G1** (128 fits the budget) |
| OS 16, no ASPP | 3.17 | 3.53 | 16.0× | (not trained) |
| OS 16 + ASPP 128 | 3.78 | 4.30 | 13.2× | over budget |
| OS 16 + ASPP 96 | 3.60 | 4.08 | 13.9× | over budget |
| OS 16 + ASPP 64 | 3.43 | **3.85** | **14.7×** | **G2** (smallest setting, still 0.05 GFLOPs over 3.8, as the rule specifies) |

- **G2 encoder:** the last MobileNetV3 stage is dilated (timm `output_stride=16`). Features come at strides 4 / 8 / 16 / 16, and the ASPP runs on a 28 × 28 map at 448 instead of 14 × 14.
- Most of G2's extra cost (+1.25 GFLOPs) is the dilated last stage, not the ASPP.

## Test (official UCF-EL test split, our protocol, `last.pt`, evaluated once)

| Model | n | Params (M) | GFLOPs @448 | R50 / model | img/s bs32 fp16 | **mIoU_4** | crack | contact | interconnect | corrosion | P interconnect | R interconnect | Welch vs final_r50 | Welch vs final_e6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepLabV3+-R50: final_r50 | 3 | 26.68 | 56.55 | 1.0× | 221 | **54.46 ± 0.84** | 68.7 ± 0.6 | 52.7 ± 0.2 | 30.8 ± 2.3 | 65.7 ± 2.1 | 58.9 ± 3.1 | 39.4 ± 4.2 | – | p = 0.127 |
| LiteEL-Seg MNv3-L: final_e6 | 3 | 3.17 | 2.28 | 24.8× | 1,003 | **52.08 ± 1.74** | 69.1 ± 0.1 | 51.9 ± 0.0 | 23.6 ± 5.9 | 63.7 ± 2.7 | 52.1 ± 17.3 | 30.4 ± 3.6 | t = −2.13, df 2.87, p = 0.127 | – |
| **G2 mnv3_os16_aspp** | 3 | 3.43 | 3.85 | **14.7×** | 768 | **53.22 ± 1.75** | 68.6 ± 0.4 | 51.8 ± 0.1 | **27.1 ± 8.1** | **65.4 ± 0.8** | 56.9 ± 8.3 | 35.5 ± 13.9 | t = −1.11, df 2.87, **p = 0.352** | t = +0.80, df 4.00, p = 0.468 |
| G1 mnv3_aspp | 3 | 3.78 | 2.47 | 22.9× | 1,031 | **48.09 ± 0.88** | 68.8 ± 0.3 | 51.7 ± 0.3 | 12.2 ± 2.9 | 59.7 ± 2.4 | 28.0 ± 23.0 | 26.0 ± 9.9 | t = −9.08, df 3.99, p = 0.001 | t = −3.54, df 2.96, p = 0.039 |
| eff_b1 (optional, now 3 seeds) | 3 | 6.22 | 4.92 | 11.5× | 569 | **49.86 ± 2.77** | 68.2 ± 1.2 | 51.7 ± 2.5 | 15.4 ± 5.6 | 64.2 ± 2.1 | 33.4 ± 5.7 | 24.6 ± 11.9 | t = −2.75, df 2.36, p = 0.092 | t = −1.17, df 3.37, p = 0.317 |
| *Separate:* **G2 + flip TTA** (h+v) | 3 | 3.43 | 11.55 | 4.9× | 242 | **53.96 ± 1.68** | 69.1 ± 0.3 | 52.4 ± 0.0 | 28.5 ± 7.0 | 65.8 ± 0.1 | 59.6 ± 7.5 | 36.4 ± 12.1 | t = −0.46, df 2.93, p = 0.677 | t = +1.34, df 3.99, p = 0.250 |
| *Separate:* G1 + flip TTA | 3 | 3.78 | 7.42 | 7.6× | 320 | 48.61 ± 0.65 | 69.3 ± 0.3 | 52.3 ± 0.3 | 11.5 ± 2.8 | 61.4 ± 1.5 | 28.2 ± 23.8 | 23.4 ± 8.5 | t = −9.55, df 3.78, p = 0.001 | t = −3.23, df 2.55, p = 0.061 |

- **Welch's t-test:** `scipy.stats.ttest_ind(equal_var=False)` on the per-seed mIoU_4, n = 3 vs 3.
- **TTA cost:** throughput for the TTA rows is the measured single-pass value divided by the measured slowdown (G2 3.17×, G1 3.23×; `outputs/logs/aspp/tta_cost_*.json`). TTA GFLOPs are 3 × the single-pass value.
- **Throughput sessions:** final_e6 / final_r50 throughput is from their original runs; in push55 the same final_e6 model measured 1,078 img/s.

**Per-seed test mIoU_4 (s42 / s43 / s44):**

| model | s42 | s43 | s44 |
|---|---|---|---|
| final_r50 | 54.32 | 55.35 | 53.70 |
| final_e6 | 51.72 | 50.54 | 53.97 |
| **G2 mnv3_os16_aspp** | **52.72** | **51.78** | **55.16** |
| G2 − final_e6 (same seed) | +1.00 | +1.24 | +1.19 |
| G1 mnv3_aspp | 47.62 | 47.55 | 49.11 |
| eff_b1 | 52.24 | 46.83 | 50.52 |
| G2 + flip TTA | 53.36 | 52.66 | 55.85 |
| G1 + flip TTA | 48.07 | 48.41 | 49.33 |

**Interconnect per seed (IoU / precision / recall):**
- **G2:** 24.4 / 48.9 / 32.8; 20.7 / 65.4 / 23.2; 36.3 / 56.3 / 50.5.
- **G1:** 8.9 / 11.9 / 25.8; 13.5 / 17.7 / 35.9; 14.2 / 54.3 / 16.2.

**Supplementary statistics (not pre-registered; the headline test is Welch's above):**
- A paired t-test by seed of G2 vs final_e6 gives t = 15.6, df 2, **p = 0.004**. Each pair shares the seed, data order and augmentation stream, and the two models differ only in the deep feature path.
- The +1.1 gain is therefore very consistent, but it is small next to the seed-to-seed spread, which is why the unpaired Welch's test cannot detect it at n = 3.
- G2 vs eff_b1, Welch's test: p = 0.16.

## Validation (reference only; nothing was selected on it)

Last-5-epoch val score (mean IoU of crack, contact, interconnect):

| | s42 | s43 | s44 | mean |
|---|---|---|---|---|
| final_e6 | 45.76 | 43.83 | 45.69 | 45.09 |
| G2 | 45.70 | 44.86 | 44.91 | 45.16 |
| G1 | 44.26 | 42.20 | 42.07 | 42.84 |
| eff_b1 | 45.16 | 45.19 | 44.05 | 44.80 |

- Under the earlier gating rule (seed 42 must beat 45.76 by 0.5), **G2 would have been dropped after seed 42** (45.70, −0.06).
- Yet on test it is the only variant that improves on final_e6 on all three seeds.
- The pre-registered 3-seed protocol was the right call: validation (35 interconnect cells) cannot resolve a 1-point mIoU_4 effect.

## Findings

1. **Resolution, not dilation alone, is what helps interconnect.**
   - G1 puts the same kind of ASPP on the 14 × 14 stride-32 map. At rates 6/12/18 on a 14 × 14 map (13 × 13 for the 416 training crops), almost every dilated tap falls in the zero padding.
   - The three atrous branches therefore degenerate into near-1×1 paths plus a global context branch.
   - Interconnect precision collapsed (28 ± 23%, one seed at 12%) and IoU halved (23.6 → 12.2).
   - G2 runs the deepest stage and the ASPP at stride 16 (28 × 28). There the rates cover meaningful context, and interconnect improves to 27.1 IoU (P 56.9, R 35.5), closing about half the gap to R50 (30.8).
   - Corrosion also improves (63.7 → 65.4, now level with R50); crack and contact are unchanged.
2. **G2 is not significantly different from R50, at 14.7× less compute and 3.5× its throughput.**
   - 53.22 ± 1.75 vs 54.46 ± 0.84, p = 0.35.
   - It is the strongest "R50-level" claim available in this project: final_e6 was at p = 0.13.
   - It still does not beat R50 on the mean, and interconnect remains its most variable class (20.7–36.3 across seeds).
3. **Flip TTA adds +0.7 to G2 (53.96 ± 1.68, p = 0.68 vs R50)**, at 3.2× the inference cost (242 img/s, 11.55 GFLOPs, still 4.9× below R50).
4. **eff_b1 over 3 seeds: 49.86 ± 2.77.**
   - The single-seed 52.24 was its best seed; seed 43 fell to 46.83.
   - The bigger encoder is worse than final_e6 on average and the least stable on interconnect (15.4 ± 5.6, P 33%). This confirms the bigger_model_report conclusion with proper error bars.
5. **One ablation is missing:** OS 16 *without* ASPP (3.53 GFLOPs, 16.0×) was not trained. G2's gain cannot yet be split between the dilated stage and the ASPP. Given G1, the stride-16 features are the likely main factor.

## Recommendation

- **Use G2 (`mnv3_os16_aspp`) as the paper model**, in place of final_e6:
  - 3.43 M params, 3.85 GFLOPs @448 (**14.7× less than R50**; state that this is marginally above the 15× target), 768 img/s
  - **53.22 ± 1.75** test mIoU_4, not significantly different from DeepLabV3+-R50 (p = 0.35)
  - consistently +1.1 over final_e6 on every seed
- **Keep final_e6 as the efficiency point:** 2.28 GFLOPs (24.8×), 52.08 ± 1.74.
- **Report G1 as the ablation** showing that ASPP at stride 32 harms interconnect, and eff_b1 (3 seeds) as the encoder-scaling negative result.
- **Optional next run,** in the same pre-registered 3-seed style: `mnv3_os16` without ASPP (16.0×, inside the budget). If it matches G2, it is the simpler and cheaper model to publish.

## Files

- **New code:**
  - `LightASPP` in `src/models/blocks.py`
  - Optional model keys: `use_aspp`, `aspp_channels`, `aspp_rates` (`src/models/decoder.py`, `src/models/liteel_seg.py`) and `output_stride` (`src/models/encoders.py`, `TimmEncoder`).
  - Defaults are `use_aspp: false` and `output_stride: 32`. With those, the model and its state-dict keys are unchanged, and the final_e6 checkpoint loads as before.
  - Tests: `tests/test_aspp.py`. **87 tests pass.**
- **New configs:**
  - `configs/model/stage1_mnv3l_aspp.yaml`, `configs/model/stage1_mnv3l_os16_aspp.yaml`
  - `configs/train/mnv3_aspp.yaml`, `configs/train/mnv3_os16_aspp.yaml`
- **New scripts:**
  - `scripts/run_aspp.ps1` (runner)
  - `scripts/aspp_test.py` (the single test pass and the TTA cost)
  - `scripts/aspp_tables.py` (tables and t-tests)
- **Outputs:**
  - `outputs/logs/{mnv3_aspp,mnv3_os16_aspp}{,_s43,_s44}/` and `outputs/logs/eff_b1_s4{3,4}/` (training logs)
  - `outputs/logs/aspp/test/*.json` and `outputs/logs/aspp/tta_cost_*.json` (test results)
