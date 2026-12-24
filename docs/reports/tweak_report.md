# LiteEL-Seg tweaks: wider ASPP and stride-8 skip attention (H1–H3)

> **Development report, kept for transparency; not a source for paper claims.** Model names follow the paper: LiteEL-Seg
> (`mnv3_os16_aspp`), LiteEL-Seg-S32 (`final_e6`), DeepLabV3+ ResNet-50 (`final_r50`). "LiteEL-Seg" with another encoder
> or decoder means an earlier prototype. Results here use at most 3 seeds and are superseded by the 5-seed results in `CLAIMS.md`:
> LiteEL-Seg 52.97 ± 1.29, LiteEL-Seg-S32 51.75 ± 1.43, DeepLabV3+ ResNet-50 53.88 ± 1.06 mIoU_4. LiteEL-Seg vs
> DeepLabV3+ ResNet-50: not significantly different (Holm p = 0.51), not proven equivalent at ±2 points (TOST p = 0.093).

**Short answer: none of the three tweaks improves on LiteEL-Seg.** All three have a lower 3-seed mean on the official TEST split:

| Variant | TEST mIoU_4 | Change from LiteEL-Seg (53.22) |
|---|---|---|
| H1, ASPP 128 | 51.32 | −1.90 |
| H2, stride-8 coordinate attention | 51.40 | −1.82 |
| H3, both | 51.74 | −1.48 |

No difference from LiteEL-Seg is significant (Welch p = 0.23–0.39). Every variant stays below DeepLabV3+ ResNet-50 (54.46). The gap is significant only for H2 (p = 0.032, uncorrected). **LiteEL-Seg (`mnv3_os16_aspp`) remains the recommended lightweight model.**

## Protocol (pre-registered)

**Base recipe.** All three variants use LiteEL-Seg's exact recipe: `mnv3_os16_aspp.yaml` with only `model_config` swapped. That means:
- full train split, short side 448, multi-scale 0.6–1.5, 416 crop;
- inverse-sqrt class weights capped at [1,3,3,10,10], background OHEM 0.5;
- AdamW lr 1e-3, 100 epochs, EMA 0.999, `last.pt`, inference short side 448.

**Variants:**
- **H1 `g2_aspp128`:** LiteEL-Seg with ASPP mid-channels 128 instead of 64.
- **H2 `g2_skipatt`:** LiteEL-Seg (ASPP 64) plus coordinate attention on the stride-8 skip only (`coord_att_strides: [8]`).
- **H3 `g2_aspp128_skipatt`:** H1 and H2 combined.

**Seeds and selection.** Each variant was trained with seeds 42, 43 and 44, nine runs in total. There was no validation gating, and every run is reported.

**Training and test runs.**
- Runs were sequential, one at a time, with `--resume --no-test`.
- After all training, `scripts/tweak_test.py` evaluated the TEST split exactly once.
- Flip TTA was evaluated for every variant. "Best variant" is therefore read off the table, not chosen.
- The TEST split was not used for any decision.

**Metric and statistics.**
- Dataset-level confusion matrix, background counted, mIoU_4 over crack, contact, interconnect and corrosion.
- Welch's t-test (unequal variances) vs DeepLabV3+ ResNet-50 and vs LiteEL-Seg.
- Paired-by-seed t-test vs LiteEL-Seg as a supplementary check.

**Code changes.** Only optional keys were added (`coord_att_strides`, plus the existing `aspp_channels`), and the defaults are unchanged. No existing run was modified. **88/88 tests pass.**

## Cost (exact, 1×3×448×448)

GFLOPs follow the usual convention: 2 × MACs counted with thop.

| Model | Params | GFLOPs @448 | DeepLabV3+ ResNet-50 / model | img/s bs32 fp16 |
|---|---|---|---|---|
| DeepLabV3+ ResNet-50 | 26.679 M | 56.55 | 1.0× | 221 |
| LiteEL-Seg | 3.427 M | 3.849 | 14.7× | 768 |
| H1 g2_aspp128 | 3.775 M | 4.300 | 13.2× | 755 |
| H2 g2_skipatt | 3.428 M | 3.849 | 14.7× | 763 |
| H3 g2_aspp128_skipatt | 3.777 M | 4.300 | 13.1× | 751 |

- The stride-8 coordinate attention adds about 1 k parameters and a negligible number of FLOPs.
- ASPP 128 adds +0.35 M parameters and +0.45 GFLOPs, a +12 % compute increase. That matches the expected ~4.3 GFLOPs, about 13× below DeepLabV3+ ResNet-50.

## Main table: official TEST, 3-seed mean ± std

Per-class values are IoU (%). P/R are interconnect precision and recall (%).

| Model | Params (M) | GFLOPs @448 | DeepLabV3+ ResNet-50 / model | img/s | **mIoU_4** | crack | contact | interconnect | corrosion | P inter | R inter | Welch vs DeepLabV3+ ResNet-50 | Welch vs LiteEL-Seg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepLabV3+ ResNet-50 | 26.679 | 56.55 | 1.0× | 221 | **54.46 ± 0.84** | 68.7 ± 0.6 | 52.7 ± 0.2 | 30.8 ± 2.3 | 65.7 ± 2.1 | 58.9 ± 3.1 | 39.4 ± 4.2 | – | p = 0.352 |
| LiteEL-Seg (reference) | 3.427 | 3.85 | 14.7× | 768 | **53.22 ± 1.75** | 68.6 ± 0.4 | 51.8 ± 0.1 | 27.1 ± 8.1 | 65.4 ± 0.8 | 56.9 ± 8.3 | 35.5 ± 13.9 | t = −1.11, df = 2.87, p = 0.352 | – |
| H1 g2_aspp128 | 3.775 | 4.30 | 13.2× | 755 | **51.32 ± 1.98** | 68.4 ± 0.2 | 51.7 ± 0.2 | 22.2 ± 7.9 | 62.9 ± 3.5 | 49.3 ± 7.9 | 29.2 ± 12.3 | t = −2.53, df = 2.69, p = 0.095 | t = −1.25, df = 3.94, p = 0.281 |
| H2 g2_skipatt | 3.428 | 3.85 | 14.7× | 763 | **51.40 ± 1.27** | 69.1 ± 0.1 | 51.9 ± 0.2 | 23.2 ± 5.2 | 61.4 ± 8.8 | 46.9 ± 14.9 | 32.0 ± 3.2 | t = −3.48, df = 3.46, p = 0.032 | t = −1.46, df = 3.66, p = 0.225 |
| H3 g2_aspp128_skipatt | 3.777 | 4.30 | 13.1× | 751 | **51.74 ± 1.99** | 68.6 ± 0.3 | 51.5 ± 0.5 | 22.7 ± 6.4 | 64.1 ± 2.1 | 46.6 ± 4.6 | 30.9 ± 10.1 | t = −2.18, df = 2.68, p = 0.128 | t = −0.97, df = 3.93, p = 0.388 |

### Per-seed values

The mIoU_4 column lists seeds 42, 43 and 44 in that order. The interconnect column gives IoU / P / R for each seed, in the same order.

| Model | mIoU_4 (s42, s43, s44) | interconnect IoU / P / R per seed |
|---|---|---|
| DeepLabV3+ ResNet-50 | 54.32, 55.35, 53.70 | 29.1/62.1/35.3 · 33.4/58.5/43.8 · 29.8/56.0/39.0 |
| LiteEL-Seg | 52.72, 51.78, 55.16 | 24.4/48.9/32.8 · 20.7/65.4/23.2 · 36.3/56.3/50.5 |
| H1 g2_aspp128 | 53.42, 51.03, 49.50 | 28.3/48.2/40.6 · 25.2/57.7/30.9 · 13.2/41.9/16.2 |
| H2 g2_skipatt | 50.09, 52.63, 51.48 | 28.4/58.4/35.6 · 23.1/52.2/29.4 · 18.1/30.1/31.2 |
| H3 g2_aspp128_skipatt | 53.36, 52.34, 49.51 | 27.8/48.1/39.8 · 24.8/50.3/33.0 · 15.5/41.4/19.9 |

### Supplementary: paired by seed vs LiteEL-Seg

| Model | Δ per seed (s42, s43, s44) | Paired t | p |
|---|---|---|---|
| H1 | +0.70, −0.75, −5.66 | −0.99 | 0.427 |
| H2 | −2.63, +0.85, −3.68 | −1.33 | 0.316 |
| H3 | +0.64, +0.56, −5.65 | −0.71 | 0.550 |

## Flip TTA (reported separately)

Flip TTA averages h-flip and v-flip predictions with the plain pass, so it costs 3 forward passes. The measured slowdown is 3.17× for all three variants. Each TTA row is compared against LiteEL-Seg + TTA.

| Model | GFLOPs | DeepLabV3+ ResNet-50 / model | img/s bs32 fp16 | **mIoU_4** | per seed | interconnect | P / R inter | Welch vs DeepLabV3+ ResNet-50 | Welch vs LiteEL-Seg + TTA |
|---|---|---|---|---|---|---|---|---|---|
| LiteEL-Seg + TTA (reference) | 11.55 | 4.9× | 242 | **53.96 ± 1.68** | 53.36, 52.66, 55.85 | 28.5 ± 7.0 | 59.6 / 36.4 | p = 0.677 | – |
| H1 + TTA | 12.90 | 4.4× | 238 | **51.93 ± 1.98** | 54.01, 51.69, 50.08 | 22.7 ± 7.9 | 51.7 / 29.3 | p = 0.144 | p = 0.249 |
| H2 + TTA | 11.55 | 4.9× | 241 | **52.12 ± 1.46** | 50.61, 53.53, 52.20 | 23.1 ± 3.1 | 48.1 / 31.5 | p = 0.090 | p = 0.227 |
| **H3 + TTA (best variant)** | 12.90 | 4.4× | 237 | **52.49 ± 1.79** | 53.53, 53.53, 50.43 | 23.8 ± 6.0 | 49.7 / 31.6 | t = −1.72, df = 2.83, p = 0.189 | t = −1.03, df = 3.98, p = 0.360 |

**Best variant.** H3 is the best variant both plain (51.74) and with TTA (52.49). TTA gives it +0.75. That is in line with LiteEL-Seg's +0.74, but H3 + TTA is still 1.47 points below LiteEL-Seg + TTA.

**Paired by seed.** Against LiteEL-Seg + TTA, paired by seed, the results are:

| Variant + TTA | Paired t | p |
|---|---|---|
| H1 | −1.05 | 0.403 |
| H2 | −1.33 | 0.314 |
| H3 | −0.73 | 0.539 |

## Interpretation

1. **Crack and contact are unchanged by every tweak.** Crack IoU is 68.4–69.1 and contact 51.5–51.9 across LiteEL-Seg, H1, H2 and H3. Every mIoU_4 difference comes from interconnect, plus some corrosion for H2.

2. **Interconnect gets worse, mainly through precision.**
   - Mean interconnect IoU falls from 27.1 (LiteEL-Seg) to 22.2–23.2.
   - Precision falls from 56.9 to 46.6–49.3.
   - Recall also drops, from 35.5 to 29.2–32.0, but with large between-seed variance.

   Interconnect has very few test pixels and is driven by a handful of cells, so these movements are within the seed noise already seen for LiteEL-Seg. That noise is ±8 IoU and ±14 recall.

3. **Seed 44 dominates the result.**
   - H1 and H3 match or slightly beat LiteEL-Seg on seeds 42 and 43 (+0.56 to +0.70, except H1's −0.75 on seed 43).
   - On seed 44 they collapse on interconnect (IoU 13–16, Δ ≈ −5.7). That is the seed on which LiteEL-Seg itself had its best run (55.16).
   - With n = 3 and this variance, the experiment cannot tell "slightly worse" apart from "no difference". It does rule out a meaningful gain: no variant's mean beats LiteEL-Seg, and the best paired mean difference (H3) is −1.48.

4. **Extra capacity in the context head does not help.**
   - ASPP 128 adds 12 % compute (3.85 → 4.30 GFLOPs) and returns −1.9 (H1) or −1.5 (H3) points.
   - The stride-8 coordinate attention is free in FLOPs and still averages −1.8.
   - Together with the earlier 2×2 ablation (only OS16 + ASPP 64 helped), LiteEL-Seg appears to sit at a sweet spot for this data size. Further decoder or ASPP capacity mainly adds interconnect variance.

5. **Comparison with DeepLabV3+ ResNet-50.** H1 and H3 are not significantly different from DeepLabV3+ ResNet-50 at α = 0.05 (equivalence was not tested); H2 is (p = 0.032 uncorrected). That result would not survive a Bonferroni correction over the 6 plain-model tests here (threshold 0.0083), but it is the clearest sign that these variants lose ground that LiteEL-Seg holds (LiteEL-Seg vs DeepLabV3+ ResNet-50 p = 0.352).

## Conclusion

Keep LiteEL-Seg (`mnv3_os16_aspp`, 3.43 M params, 3.85 GFLOPs, 14.7× below DeepLabV3+ ResNet-50) as the final lightweight model:
- **Plain:** 53.22 ± 1.75 mIoU_4.
- **With flip TTA:** 53.96 ± 1.68.

H1–H3 are reported in full as pre-registered negative results.

## Artifacts

**Configs:**
- `configs/model/stage1_mnv3l_os16_aspp128.yaml`
- `configs/model/stage1_mnv3l_os16_aspp_skipatt.yaml`
- `configs/model/stage1_mnv3l_os16_aspp128_skipatt.yaml`
- `configs/train/g2_aspp128.yaml`, `g2_skipatt.yaml`, `g2_aspp128_skipatt.yaml`

**Runs:** `outputs/checkpoints/{g2_aspp128, g2_skipatt, g2_aspp128_skipatt}{, _s43, _s44}/last.pt`

**Test results:**
- `outputs/logs/tweak/test/{,tta_}<run>.json`
- `outputs/logs/tweak/tta_cost_<run>.json`

**Scripts:**
- `scripts/run_tweak.ps1`: runner
- `scripts/tweak_test.py`: single TEST pass
- `scripts/tweak_tables.py`: tables and statistics
