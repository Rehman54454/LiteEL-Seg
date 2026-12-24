# Push to 55: soups, interconnect bias, flip TTA, and three short retrains

> **Development report, kept for transparency; not a source for paper claims.** Model names follow the paper: LiteEL-Seg
> (`mnv3_os16_aspp`), LiteEL-Seg-S32 (`final_e6`), DeepLabV3+ ResNet-50 (`final_r50`). "LiteEL-Seg" with another encoder
> or decoder means an earlier prototype. Results here use at most 3 seeds and are superseded by the 5-seed results in `CLAIMS.md`:
> LiteEL-Seg 52.97 ± 1.29, LiteEL-Seg-S32 51.75 ± 1.43, DeepLabV3+ ResNet-50 53.88 ± 1.06 mIoU_4. LiteEL-Seg vs
> DeepLabV3+ ResNet-50: not significantly different (Holm p = 0.51), not proven equivalent at ±2 points (TOST p = 0.093).

- **Date:** 2026-10-28
- **Setup:**
  - conda env `c2f-seg`, RTX 5060 Ti, `deterministic=false`; `Dataset/` was not modified
  - all jobs ran one at a time in one separate window (`scripts/run_push55.ps1`, training always `--resume --no-test`)
  - about 5.5 h in total, with no interruptions
- **Baseline:** LiteEL-Seg-S32 (MobileNetV3-L, 3 seeds) at 52.08 ± 1.74 test mIoU_4; reference DeepLabV3+ ResNet-50 at 54.46 ± 0.84.
- **Decisions were made on validation only.**
  - Score: mean val IoU of crack, contact and interconnect; val mIoU_4 is logged too.
  - The training runs skipped the test split. Every test number below comes from one evaluation (`scripts/push55_test.py`), run after all decisions were written (`outputs/logs/push55/selection.json`).
  - Re-evaluating LiteEL-Seg-S32 through the same code path reproduced 52.08 ± 1.74 exactly.

## Answer

**None of the six ideas moves the single-pass model, and the final combination is LiteEL-Seg-S32 unchanged** (52.08 ± 1.74; Welch's t-test vs DeepLabV3+ ResNet-50: p = 0.13).
- **Flip TTA is the only trick that helps.** It helped on val, and test confirms it: **52.76 ± 1.04** (p = 0.096 vs DeepLabV3+ ResNet-50), at 3.3× the inference cost.
- **Neither Step B retrain nor any Step A trick beat LiteEL-Seg-S32 on val**, so no B variant got seeds 43/44 and no trick was added.
- **The 55 target was not reached.**

## Step A (no training), validation

Val score per LiteEL-Seg-S32 seed (`last.pt`, EMA weights), for each interconnect logit bias b, plus h+v flip TTA:

| model | b=0 | 0.25 | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 | flip TTA (b=0) | val mIoU_4 (b=0 / TTA) |
|---|---|---|---|---|---|---|---|---|---|
| LiteEL-Seg-S32 s42 | **45.74** | 45.67 | 45.53 | 45.35 | 45.19 | 45.00 | 44.82 | 45.59 | 43.99 / 44.27 |
| LiteEL-Seg-S32 s43 | **43.78** | 43.57 | 43.39 | 43.23 | 43.09 | 42.85 | 42.61 | 44.16 | 35.27 / 35.82 |
| LiteEL-Seg-S32 s44 | **45.52** | 45.17 | 44.84 | 44.53 | 44.23 | 43.61 | 43.01 | 46.07 | 52.08 / 50.98 |
| mean of 3 seeds | **45.02** | 44.80 | 44.59 | 44.37 | 44.17 | 43.82 | 43.48 | **45.27** | |
| soup, uniform (3 seeds) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | – | 0.00 |
| soup, uniform + BN re-estimated (2,000 train imgs) | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 | – | 0.38 |
| soup, greedy | 45.74 | | | | | | | – | 43.99 (= s42 alone) |

**A1, model soup: fails completely.**
- The uniform average of the three seeds predicts essentially nothing but background (val score 0.0). Re-estimating BatchNorm statistics on 2,000 training images at the inference scale does not rescue it (0.5).
- Greedy soup: started from the best seed (s42); adding s44 gave 1.8 and adding s43 gave 0.03, so both were rejected and the greedy soup is just s42.
- Reason: the seeds share only the ImageNet encoder initialisation. The decoders start from different random weights, and 100 epochs at LR 1e-3 move the encoders far apart too. The three solutions are not in one linearly connected basin, so weight averaging is meaningless here.
- Soups need fine-tuned siblings of one parent. That would be a future option, for example several short fine-tunes from s42 `last.pt`.

**A2, interconnect logit bias: never helps.**
- The val score falls monotonically with b on every seed, so the chosen value is b = 0 (no bias).
- Interconnect IoU falls with b too (s42: 22.5 → 19.7), so pushing more pixels to interconnect adds more false positives than true positives.
- The grid was the requested non-negative one. The monotone trend suggests the useful direction, if any, is a *negative* bias, which was not tried.

**A3, flip TTA (h-flip and v-flip, probabilities averaged with the plain pass): helps on val**, +0.26 on the mean score (45.02 → 45.27).
- It improved 2 of 3 seeds (s43 +0.38, s44 +0.55; s42 −0.15).
- **Cost:** 3 forward passes, so 3.3× slower: 327 vs 1,076 img/s (bs 32, fp16, 448 × 448). GFLOPs rise from 2.28 to 6.84.
- As requested, TTA is reported separately and is not part of the headline.

## Step B (short retrains, seed 42), validation

Val score is the mean over the last 5 epochs, as in `select_e89.py`.

| run | what changed vs LiteEL-Seg-S32 | epochs | val score | val mIoU_4 | vs LiteEL-Seg-S32 s42 |
|---|---|---|---|---|---|
| LiteEL-Seg-S32 (s42) | – | 100 | **45.76** | 43.88 | – |
| B1 `lovasz_ft` | fine-tune from LiteEL-Seg-S32 s42 `last.pt` (EMA): + Lovász-softmax (classes 1–4, 128 ignored, weight 1.0), AdamW LR 1e-4 cosine, fresh optimizer and EMA | 30 | 45.72 | 43.08 | −0.03 (best B) |
| B2 `long200` | from scratch, 200 epochs (cosine over 200) | 200 | 42.17 | 41.65 | −3.59 |
| B3 `inter_cap20` | from scratch, interconnect weight cap 20× background (was 10×) | 100 | 42.56 | 40.38 | −3.20 |

- The best B variant, `lovasz_ft`, is 0.03 *below* LiteEL-Seg-S32 seed 42, well short of the +0.5 needed for seeds 43/44, so no extra seeds were trained.
- The best model family therefore stays LiteEL-Seg-S32. Since no Step A trick except TTA helped on val (soup: no; bias: b = 0), the final single-pass combination is LiteEL-Seg-S32 itself.

## Test (official UCF-EL test split, our protocol, `last.pt`, evaluated once)

| Model | n | Params (M) | GFLOPs @448 | img/s bs32 fp16 | **mIoU_4** | crack | contact | interconnect | corrosion | P interconnect | R interconnect | vs DeepLabV3+ ResNet-50 (mIoU_4) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepLabV3+ ResNet-50 (reference) | 3 | 26.68 | 56.55 | 221 | **54.46 ± 0.84** | 68.7 ± 0.6 | 52.7 ± 0.2 | 30.8 ± 2.3 | 65.7 ± 2.1 | 58.9 ± 3.1 | 39.4 ± 4.2 | – |
| **LiteEL-Seg-S32 (reference = FINAL combination)** | 3 | 3.17 | 2.28 | 1,078 | **52.08 ± 1.74** | 69.1 ± 0.1 | 51.9 ± 0.0 | 23.6 ± 5.9 | 63.7 ± 2.7 | 52.1 ± 17.3 | 30.4 ± 3.6 | Welch t = −2.13, df 2.87, **p = 0.127** |
| A1: soup, uniform | 1 | 3.17 | 2.28 | 1,078 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | – (no predictions) | 0.0 | 1-sample p < 0.001 |
| A1: soup, uniform + BN | 1 | 3.17 | 2.28 | 1,078 | 0.33 | 1.3 | 0.0 | 0.0 | 0.0 | – | 0.0 | 1-sample p < 0.001 |
| A1: soup, greedy (= s42 alone) | 1 | 3.17 | 2.28 | 1,078 | 51.72 | 68.9 | 51.8 | 25.2 | 60.9 | 60.1 | 30.3 | 1-sample p = 0.030 |
| A2: interconnect bias | – | | | | b = 0 chosen on val, so identical to LiteEL-Seg-S32 | | | | | | | |
| B1: lovasz_ft (s42) | 1 | 3.17 | 2.28 | 1,078 | 48.91 | 68.8 | 52.1 | 20.1 | 54.6 | 57.0 | 23.7 | 1-sample p = 0.007 |
| B2: long200 (s42) | 1 | 3.17 | 2.28 | 1,078 | 51.11 | 68.4 | 51.9 | 15.6 | 68.4 | 23.1 | 32.5 | 1-sample p = 0.020 |
| B3: inter_cap20 (s42) | 1 | 3.17 | 2.28 | 1,078 | 49.30 | 68.6 | 51.4 | 13.5 | 63.7 | 24.9 | 22.8 | 1-sample p = 0.009 |
| *Separate, not headline:* A3, LiteEL-Seg-S32 + flip TTA | 3 | 3.17 | 6.84 | 328 | **52.76 ± 1.04** | 69.5 ± 0.1 | 52.4 ± 0.0 | 24.2 ± 4.2 | 64.9 ± 2.4 | 54.5 ± 15.3 | 30.7 ± 1.5 | Welch t = −2.20, df 3.82, **p = 0.096** |

- **Statistical tests:**
  - Rows with 3 seeds use Welch's t-test (`scipy.stats.ttest_ind(equal_var=False)`) against the three DeepLabV3+ ResNet-50 seeds (54.32 / 55.35 / 53.70).
  - Single-model rows (seed 42 or a soup) use a one-sample t-test of the DeepLabV3+ ResNet-50 seeds against that value, because Welch's test needs n ≥ 2 per group. Those p-values ignore the small model's own seed variance and are therefore optimistic in DeepLabV3+ ResNet-50's favour.
- **Throughput:** the img/s figure for the plain model is the one `final_test` measured in this session. It was 1,003 in earlier reports; the difference is measurement noise. The TTA row is that figure divided by the measured 3.29× slowdown, with GFLOPs × 3.

**Per-seed test mIoU_4:**

| | s42 | s43 | s44 |
|---|---|---|---|
| LiteEL-Seg-S32 | 51.72 | 50.54 | 53.97 |
| + flip TTA | 52.69 (+0.97) | 51.76 (+1.22) | 53.84 (−0.13) |

## Findings

1. **Seed averaging in weight space does not work for this model.** Independently trained seeds have to be ensembled in output space, which costs 3 forward passes like TTA, or souped from a shared fine-tuning parent.
2. **Interconnect is limited by false positives, not by a missing class prior.**
   - Both levers that push towards interconnect made it worse: the positive logit bias on val, and the 20× class-weight cap on test (P 24.9 / R 22.8 vs LiteEL-Seg-S32 s42's 60.1 / 30.3).
   - The doubled cap mainly produced spurious busbar predictions without finding more real defects.
3. **Longer training over-fits interconnect.** At 200 epochs, interconnect precision drops to 23% on test, while crack and contact stay flat and corrosion improves (68.4). The 100-epoch schedule was already at or past the useful point for the rare classes.
4. **The Lovász fine-tune is neutral on val and worse on test** (48.91 vs 51.72 for its parent).
   - It is −6.3 on corrosion and −5.1 on interconnect.
   - It changes the rare-class decision boundaries without improving IoU, the same instability seen with KD (E8).
   - Validation rejected it correctly (−0.03), so nothing was spent on extra seeds.
5. **Flip TTA is the one reliable gain.** It helps crack (+0.4), contact (+0.5) and corrosion (+1.2) on average, with +0.69 mIoU_4 overall. It also roughly halves the seed spread (±1.74 → ±1.04). Even so, DeepLabV3+ ResNet-50 stays ahead: p = 0.096 is not significant at n = 3.
6. **Validation-to-test consistency:** every val decision here (no bias, no soup, no B variant, TTA helps) was confirmed by test in direction. This is the first set of experiments in the project where interconnect noise did not mislead the val choice.

## Recommendation for the paper

- **Headline model, unchanged:** LiteEL-Seg-S32, 3.17 M params, 2.28 GFLOPs @448, about 1,000 img/s, **52.08 ± 1.74** test mIoU_4.
  - It is not significantly different from DeepLabV3+ ResNet-50 (54.46 ± 0.84, p = 0.13).
  - It needs 8.4× fewer parameters and 25× fewer GFLOPs, and runs 4.9× faster.
- **Optional accuracy mode:** flip TTA gives 52.76 ± 1.04 at about 330 img/s, which is still 1.5× DeepLabV3+ ResNet-50's throughput at 12% of its FLOPs.
- **Report as negative results:** weight soups of independent seeds, interconnect logit bias, Lovász fine-tuning, 200-epoch training and a 20× interconnect cap.
- **Remaining routes to the gap, all aimed at interconnect precision:**
  - a negative interconnect bias chosen on val
  - a fine-tune-sibling soup (several short fine-tunes from one parent)
  - an output-space ensemble of the three seeds, if 3× cost is acceptable

## Files

**New:**
- **Code:**
  - `src/losses/lovasz.py` (Lovász-softmax)
  - `src/engine/soup.py` (`average_state_dicts`, `recalibrate_bn`, `save_soup`)
  - `tests/test_push55.py`. **81 tests pass.**
- **Configs:** `configs/train/lovasz_ft.yaml`, `configs/train/long200.yaml`, `configs/train/inter_cap20.yaml`.
- **Scripts:**
  - `scripts/push55_val.py` (Step A on val)
  - `scripts/select_push55.py` (validation decisions)
  - `scripts/push55_test.py` (the single test pass)
  - `scripts/push55_tables.py` (these tables and the t-tests)
  - `scripts/run_push55.ps1` (runner)

**Changed:**
- `src/engine/evaluator.py`: optional `eval.logit_bias`, a per-class constant added to the logits before the softmax.
- `src/losses/combined.py`: optional `loss.weights.lovasz` and `loss.lovasz_classes`.
- `src/engine/trainer.py`: optional `train.init_from` (start from another run's EMA weights); `loss_lovasz` is logged.
- Configs without these keys behave exactly as before.

**Outputs:**
- `outputs/logs/push55/val_final_e6.json` and `outputs/logs/push55/selection.json`: the validation decisions.
- `outputs/logs/push55/test/*.json` and `outputs/logs/push55/test_groups.json`: the test results.
- `outputs/checkpoints/push55/final_e6_soup_*.pt`: the soup checkpoints.
- `outputs/logs/{lovasz_ft,long200,inter_cap20}/`: the training logs.
