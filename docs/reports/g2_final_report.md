# LiteEL-Seg final checks: the PV-S3 protocol, and the output-stride-16-only ablation

> **Development report, kept for transparency; not a source for paper claims.** Model names follow the paper: LiteEL-Seg
> (`mnv3_os16_aspp`), LiteEL-Seg-S32 (`final_e6`), DeepLabV3+ ResNet-50 (`final_r50`). "LiteEL-Seg" with another encoder
> or decoder means an earlier prototype. Results here use at most 3 seeds and are superseded by the 5-seed results in `CLAIMS.md`:
> LiteEL-Seg 52.97 ± 1.29, LiteEL-Seg-S32 51.75 ± 1.43, DeepLabV3+ ResNet-50 53.88 ± 1.06 mIoU_4. LiteEL-Seg vs
> DeepLabV3+ ResNet-50: not significantly different (Holm p = 0.51), not proven equivalent at ±2 points (TOST p = 0.093).

- **Dates:** 2026-10-30 to 2026-10-31
- **Setup:**
  - conda env `c2f-seg`, RTX 5060 Ti, `deterministic=false`; `Dataset/` was not modified
  - all six runs went one at a time in one separate window (`scripts/run_g2final.ps1`, training `--resume --no-test`), followed by one evaluation pass (`scripts/g2final_test.py`)
  - one power interruption (mnv3_os16_s44 at epoch 65) was resumed exactly from its checkpoint
- **New run names only:** `g2_pvs3_protocol{,_s43,_s44}` and `mnv3_os16{,_s43,_s44}`. Nothing else was modified.
- **Model:** LiteEL-Seg = `mnv3_os16_aspp`: the LiteEL-Seg-S32 MobileNetV3-Large network at output stride 16 with LightASPP-64. 3.43 M params, 3.85 GFLOPs @448 (14.7× below DeepLabV3+ ResNet-50).

## Answer

1. **Trained the PV-S3 way, LiteEL-Seg scores 76.36 ± 4.64 under the PV-S3 protocol** (seeds: 78.66 / 79.40 / 71.01).
   - That is above PV-S3's published 70.84 (FSL) and 74.75 (SSL), and level with our e7 (LiteEL-Seg-S32 network, 80.59, one run; p = 0.26). The published numbers come from a different setup, so this is not a claim to outperform PV-S3.
   - It is below our pvs3_repro DeepLabV3+ ResNet-50 (87.53).
   - Under our protocol the same models score **6.99 ± 0.59**. As with e7 and the DeepLabV3+ ResNet-50 re-implementation, a background-ignoring training yields a model that labels almost everything as defect.
2. **LiteEL-Seg without ASPP (`mnv3_os16`) scores 51.10 ± 0.39 on the official test split**, below both LiteEL-Seg (53.22 ± 1.75; Welch's p = 0.17) and LiteEL-Seg-S32 (52.08 ± 1.74; p = 0.44).
   - It is significantly below DeepLabV3+ ResNet-50 (54.46 ± 0.84; **p = 0.010**).
   - **Neither output stride 16 alone nor ASPP at stride 32 alone helps.** Only the combination in LiteEL-Seg does.
   - This corrects the guess in `aspp_report.md` that output stride 16 alone was the likely main factor.

## Part 1: LiteEL-Seg trained exactly the PV-S3 way

- **Recipe:** `configs/train/g2_pvs3_protocol.yaml` is a copy of `configs/train/e7_pvs3_protocol.yaml` with only `model_config` changed.
  - PV-S3 split (`outputs/splits_pvs3`)
  - `loss.ignore_background: true`: CE only, background never supervised, no class weights or Dice
  - short side random 0.5–2.0 × 299, 224 crops, h-flip and colour jitter
  - SGD with LR 1e-2, momentum 0.9 and weight decay 1e-4, poly 0.9 schedule, batch 16, 30 epochs, last epoch
- **Evaluation:** as in e7, on the PV-S3 evaluation list (= their val list, 2,202 cells with UCF masks), full native resolution, EMA weights of `last.pt`.

**PV-S3 protocol** (background excluded from loss and metric):

| Model | n | **PV-S3 mIoU_4** | crack | contact | interconnect | corrosion | our-protocol mIoU_4 (same 2,202 cells) |
|---|---|---|---|---|---|---|---|
| PV-S3 paper: DeepLabV3+ FSL (published) | 1 | 70.84 | 88.4 | 52.9 | 59.7 | 82.4 | n/a |
| PV-S3 paper: PV-S3 SSL, 100% labels (published) | 1 | 74.75 | 91.8 | 58.3 | 53.9 | 95.3 | n/a |
| pvs3_repro: DeepLabV3+ ResNet-50, our re-implementation | 1 | **87.53** | 94.5 | 82.4 | 76.4 | 96.8 | 8.21 |
| e7_pvs3_protocol: LiteEL-Seg-S32 network (3.17 M) | 1 | **80.59** | 93.4 | 79.0 | 64.8 | 85.2 | 6.45 |
| **g2_pvs3_protocol: LiteEL-Seg network (3.43 M)** | 3 | **76.36 ± 4.64** | 93.0 ± 0.6 | 77.4 ± 1.8 | 48.7 ± 12.7 | 86.3 ± 4.0 | **6.99 ± 0.59** |

**LiteEL-Seg seeds 42 / 43 / 44:**
- PV-S3 protocol: 78.66 / 79.40 / 71.01. Seed 44 is low because of interconnect.
- Our protocol: 7.18 / 6.33 / 7.47. Per class: crack 11.2, contact 5.0, interconnect 1.7, corrosion 10.0, and background IoU 0.

**Comments:**
- **LiteEL-Seg is above PV-S3's published FSL number (70.84) on all three seeds, and above their SSL number (74.75) on two of three** (seed 44: 71.01), with a 3.43 M model. The 3-seed mean is 76.36.
- The protocol caveat from `protocol_report.md` applies unchanged:
  - PV-S3's metric gives background false positives for free, so a model that never predicts background scores high.
  - Under our protocol these models are useless as segmenters (about 7 mIoU_4).
  - The PV-S3-protocol numbers belong only in the separately labelled PV-S3 table of the paper.
- **LiteEL-Seg's ASPP and dilated stage do not help under this recipe:**
  - It is 4.2 points below e7 on average (one-sample test against e7's single run: p = 0.26), and its interconnect IoU varies widely (48.7 ± 12.7).
  - Likely cause: the PV-S3 recipe trains on 224 crops, so the stride-16 map is 14 × 14 and the ASPP rates 6/12/18 again fall largely into padding, the same failure as G1 at stride 32. This was not tested separately.
  - The LiteEL-Seg-S32 network is therefore the better entry for the PV-S3 table (80.59, about 1/25 of DeepLabV3+ ResNet-50's compute).

## Part 2: `mnv3_os16` (LiteEL-Seg without ASPP), our final recipe, official test split

- **Config:** `configs/train/mnv3_os16.yaml` uses the LiteEL-Seg-S32 recipe, unchanged, on `configs/model/stage1_mnv3l_os16.yaml`. That model is LiteEL-Seg-S32's network with the encoder at output stride 16 (last stage dilated) and the plain 1×1 lateral, no ASPP.
- **Evaluation:** seeds 42/43/44 were all trained and reported, and the test split was evaluated once.

| Model | n | Params (M) | GFLOPs @448 | DeepLabV3+ ResNet-50 / model | img/s bs32 fp16 | **mIoU_4** | crack | contact | interconnect | corrosion | P interconnect | R interconnect | Welch vs DeepLabV3+ ResNet-50 | Welch vs LiteEL-Seg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepLabV3+ ResNet-50 | 3 | 26.68 | 56.55 | 1.0× | 221 | **54.46 ± 0.84** | 68.7 ± 0.6 | 52.7 ± 0.2 | 30.8 ± 2.3 | 65.7 ± 2.1 | 58.9 ± 3.1 | 39.4 ± 4.2 | – | p = 0.352 |
| LiteEL-Seg-S32 (OS 32, no ASPP) | 3 | 3.17 | 2.28 | 24.8× | 1,003 | **52.08 ± 1.74** | 69.1 ± 0.1 | 51.9 ± 0.0 | 23.6 ± 5.9 | 63.7 ± 2.7 | 52.1 ± 17.3 | 30.4 ± 3.6 | t = −2.13, df 2.87, p = 0.127 | t = −0.80, df 4.00, p = 0.468 |
| **LiteEL-Seg (OS 16 + ASPP)** | 3 | 3.43 | 3.85 | 14.7× | 768 | **53.22 ± 1.75** | 68.6 ± 0.4 | 51.8 ± 0.1 | 27.1 ± 8.1 | 65.4 ± 0.8 | 56.9 ± 8.3 | 35.5 ± 13.9 | t = −1.11, df 2.87, **p = 0.352** | – |
| **mnv3_os16 (OS 16 only)** | 3 | 3.17 | 3.53 | 16.0× | 876 | **51.10 ± 0.39** | 68.9 ± 0.3 | 51.9 ± 0.3 | 19.4 ± 3.6 | 64.2 ± 2.1 | 41.1 ± 9.7 | 27.0 ± 2.9 | t = −6.28, df 2.84, **p = 0.010** | t = −2.05, df 2.20, p = 0.165 |
| *(from aspp_report)* G1 mnv3_aspp (OS 32 + ASPP) | 3 | 3.78 | 2.47 | 22.9× | 1,031 | 48.09 ± 0.88 | 68.8 ± 0.3 | 51.7 ± 0.3 | 12.2 ± 2.9 | 59.7 ± 2.4 | 28.0 ± 23.0 | 26.0 ± 9.9 | p = 0.001 | – |

**Per-seed test mIoU_4 (s42 / s43 / s44) and interconnect IoU / P / R:**

| model | s42 | s43 | s44 |
|---|---|---|---|
| DeepLabV3+ ResNet-50 | 54.32 (29.1 / 62.1 / 35.3) | 55.35 (33.4 / 58.5 / 43.8) | 53.70 (29.8 / 56.0 / 39.0) |
| LiteEL-Seg-S32 | 51.72 (25.2 / 60.1 / 30.3) | 50.54 (17.1 / 32.2 / 26.8) | 53.97 (28.6 / 64.0 / 34.1) |
| LiteEL-Seg | 52.72 (24.4 / 48.9 / 32.8) | 51.78 (20.7 / 65.4 / 23.2) | 55.16 (36.3 / 56.3 / 50.5) |
| mnv3_os16 | 51.15 (17.6 / 34.4 / 26.6) | 50.69 (17.1 / 36.6 / 24.3) | 51.47 (23.6 / 52.3 / 30.1) |

**Supplementary comparisons:**
- mnv3_os16 vs LiteEL-Seg-S32: Welch's p = 0.44; paired by seed p = 0.34 (−0.57 / +0.15 / −2.50).
- mnv3_os16 vs LiteEL-Seg, paired by seed: p = 0.12.

**The 2 × 2 ablation** (test mIoU_4, 3 seeds each):

| | no ASPP | + LightASPP |
|---|---|---|
| **output stride 32** | 52.08 ± 1.74 (LiteEL-Seg-S32, 2.28 GFLOPs) | 48.09 ± 0.88 (G1, 2.47) |
| **output stride 16** | 51.10 ± 0.39 (mnv3_os16, 3.53) | **53.22 ± 1.75** (LiteEL-Seg, 3.85) |

**What the ablation shows:**
- **Each change alone hurts.** The dilated last stage alone loses interconnect precision (41% vs 52%). ASPP on the 14 × 14 stride-32 map collapses interconnect.
- **Together they give the highest mean of the four variants.** The ASPP needs the 28 × 28 stride-16 map for its 6/12/18 rates to cover real context. The stride-16 map needs the ASPP's context to turn the extra resolution into interconnect precision (57%, close to DeepLabV3+ ResNet-50's 59%).
- **mnv3_os16 is the most stable variant across seeds (± 0.39) but uniformly mediocre:** interconnect 19.4 and recall 27.0, both below LiteEL-Seg-S32.
- **The interaction is clear, but each cell has n = 3.** The LiteEL-Seg − mnv3_os16 gap (+2.1) is not significant by itself (p = 0.17).

## Conclusions for the paper

- **Headline model, unchanged from `aspp_report.md`: LiteEL-Seg (`mnv3_os16_aspp`).**
  - 3.43 M params, 3.85 GFLOPs @448 (14.7× below DeepLabV3+ ResNet-50), 768 img/s
  - **53.22 ± 1.75** test mIoU_4, not significantly different from DeepLabV3+ ResNet-50 (p = 0.35)
  - +1.1 over LiteEL-Seg-S32 on every seed
- **Ablation:** report the 2 × 2 table above. Neither output stride 16 nor ASPP helps alone; the combination does. This is also the evidence that the gain is not just extra FLOPs, since mnv3_os16 costs 3.53 GFLOPs and is worse.
- **PV-S3 table:**
  - LiteEL-Seg trained the PV-S3 way scores 76.36 ± 4.64 under their protocol, above the published 70.84 / 74.75, but only about 7 under ours.
  - The LiteEL-Seg-S32 network trained the same way scored 80.59, and our DeepLabV3+ ResNet-50 re-implementation 87.53.
  - The table must carry the protocol caveat: background is excluded, so these numbers are not comparable to our main results.

## Files

- **New configs:**
  - `configs/train/g2_pvs3_protocol.yaml` (copy of `e7_pvs3_protocol.yaml`, model swapped)
  - `configs/model/stage1_mnv3l_os16.yaml`
  - `configs/train/mnv3_os16.yaml`
- **New scripts:**
  - `scripts/run_g2final.ps1` (runner)
  - `scripts/g2final_test.py` (the single evaluation pass)
  - `scripts/g2final_tables.py` (these tables and the t-tests)
- **Code:** no changes. The existing optional `output_stride` / `use_aspp` keys were used. **87 tests pass.**
- **Outputs:**
  - `outputs/logs/g2_pvs3_protocol{,_s43,_s44}/` and `outputs/logs/mnv3_os16{,_s43,_s44}/` (training logs)
  - `outputs/logs/g2final/test/*.json` (every JSON holds both protocols)
