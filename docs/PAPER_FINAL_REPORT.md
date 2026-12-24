# Paper suite: final report

Generated 2026-11-05 after all phases (0–9) finished. Every number below comes from files in `outputs/paper_suite/`. The tables are inserted from `outputs/paper_suite/tables/` with the model labels changed to the paper names; no number was changed. The full pre-registration, including amendments A1–A7, is reproduced in the appendix.

## 1. What was run

- **Phase 1:** seeds 45 and 46 for LiteEL-Seg, LiteEL-Seg-S32 and DeepLabV3+ ResNet-50, so all three now have 5 seeds (42–46).
- **Phase 2:** four baselines, 5 seeds each, under the same final recipe:
  - LR-ASPP MobileNetV3-L;
  - SegFormer-B0;
  - U-Net ResNet-18;
  - DeepLabV3+ MobileNetV2.
- **PV-MambaSeg was skipped.** The released code cannot build the model; the reasons are in `skipped/ps_b5_pvmambaseg.txt`.
- **Phase 2 selection:** on VALIDATION, the rule picked LR-ASPP MobileNetV3-L and DeepLabV3+ MobileNetV2 (`selection.json`). The validation mIoU_4 means were:

  | LR-ASPP MobileNetV3-L | DeepLabV3+ MobileNetV2 | SegFormer-B0 | U-Net ResNet-18 |
  |---|---|---|---|
  | 41.71 | 38.53 | 37.88 | 31.90 |

- **Phase 3:**
  - LiteEL-Seg-S32 network trained the PV-S3 way (e7), seeds 42–46;
  - LiteEL-Seg trained the PV-S3 way, seeds 42–46;
  - LR-ASPP MobileNetV3-L and DeepLabV3+ MobileNetV2 trained the PV-S3 way, 5 seeds each;
  - one run of the official PV-S3 code (amendments A5 and A7).
- **Phase 4:** CSB `dataset_20221008` with LiteEL-Seg, LiteEL-Seg-S32, DeepLabV3+ ResNet-50, LR-ASPP MobileNetV3-L and DeepLabV3+ MobileNetV2, 5 seeds each.
- **Phases 5–9:** statistics, efficiency, figures, tables, and the `release/` package.
- **Integrity rules held:**
  - The official test split was evaluated once per phase, after training, and never used for a decision.
  - No existing run, checkpoint, log or report was modified.

### Deviations and incidents (all documented)

- **A7, official PV-S3 run.** The run crashed deterministically at iteration 360 of epoch 1 with a pinned-memory OOM.
  - Cause: their trainer wraps the supervised loader in `itertools.cycle`, which keeps every batch, and the loader uses `pin_memory=True`.
  - Fix: one line changed, `pin_memory` set to False (`Base/base_dataloader.py:22`). This does not affect results.
  - The amendment was recorded before any result of that run existed.
- **Interruptions.** Four reboots or closed sessions stopped training. Every run resumed from its last epoch checkpoint (`--resume`), so no run was restarted from scratch. The exception is the official PV-S3 run: its code cannot resume, so it was restarted, as A5 anticipated.
- **Figures 1–3 (code fix only).** The PV-S3-way configs evaluate at their own resolution, so their predictions are resized with nearest neighbour to the native mask size for drawing. Figure layout was also adjusted. No metric is affected.
- **Erratum carried over from Phase 0.** eff_b1 is 51.23 ± 0.90, not 49.86 ± 2.77. Seed s43 is re-evaluated at epoch 100; see `errata/`.

## 2. Results in plain words

### UCF-EL official test, our protocol (Tables 4 and 5; Figure 5)

**DeepLabV3+ ResNet-50 has the highest mean, 53.88 ± 1.06.** LiteEL-Seg is 0.92 points below it (52.97 ± 1.29), with 14.7× fewer GFLOPs and 5.4× faster CPU inference (9.3 vs 50.4 ms).

**LiteEL-Seg vs DeepLabV3+ ResNet-50:**
- The difference is not statistically significant: Welch p = 0.256 (Holm 0.511), paired p = 0.332.
- Equivalence at the pre-registered ±2.0 margin is **not** shown: TOST p = 0.093, 90 % CI of Δ [−2.31, +0.48].
- With 5 seeds, equivalence would have been declared only at a margin of ±2.31.
- The honest reading: "not significantly different (Holm p = 0.51), not proven equivalent at ±2 points (TOST p = 0.093); with 90 % confidence the gap is at most about 2.3 points".

**LiteEL-Seg-S32 vs DeepLabV3+ ResNet-50:**
- LiteEL-Seg-S32 is 2.13 points below DeepLabV3+ ResNet-50 (51.75 ± 1.43).
- Welch p = 0.030 is uncorrected; after Holm correction p = 0.091, so not significant.
- Not proven equivalent at ±2: TOST p = 0.564, smallest margin ±3.63.
- It is the cheapest model: 2.28 GFLOPs, 6.5 ms on CPU.

**LR-ASPP MobileNetV3-L, an off-the-shelf torchvision model, has a mean similar to LiteEL-Seg.**
- Accuracy: 53.20 ± 0.78 vs 52.97 ± 1.29.
- Cost: slightly lower, 3.19 vs 3.85 GFLOPs, 7.7 vs 9.3 ms on CPU.
- This is the most important finding for how the paper is framed: **LiteEL-Seg's accuracy–cost trade-off is not better than a standard lightweight baseline trained with the same recipe.** What the work contributes is the training recipe and the protocol analysis, not the architecture.

**The other baselines are clearly worse than DeepLabV3+ ResNet-50 (Holm-corrected Welch):**

| Baseline | Δ vs DeepLabV3+ ResNet-50 | Holm p |
|---|---|---|
| SegFormer-B0 | −4.83 | < 0.001 |
| U-Net R18 | −4.24 | < 0.001 |
| DeepLabV3+ MobileNetV2 | −2.78 | 0.047 |

**Per class.** Every model is close on crack (68.5–69.0) and contact (50.4–52.6), though corrosion varies more (59.9–65.5). The models differ mainly on **interconnect**, from 13.4 (U-Net) to 29.5 (DeepLabV3+ ResNet-50), with LiteEL-Seg at 27.6. Interconnect is also the least stable class across seeds. The confusion matrices (Figure 4) show that 60–64 % of interconnect pixels are predicted as background by both LiteEL-Seg and DeepLabV3+ ResNet-50.

**Test images vs seeds.** Image-bootstrap 95 % CIs (1,000 resamples) are much wider than the seed CIs; LiteEL-Seg is [49.3, 55.3] and DeepLabV3+ ResNet-50 is [49.2, 58.2]. Which test images are drawn matters more than which seed is used, so a difference of about 1 point between models should not be over-interpreted.

### Protocol (Tables 2 and 3; Figure 1)

**Faithfulness check.** The official PV-S3 code, run with all labels and the unsupervised weight set to 0, scores **80.88** on the PV-S3 list. Their published SSL result with 100 % labels is 74.75. Our re-implementation of their recipe on the same DeepLabV3+ ResNet-50 gets 87.53 (1 seed, from the earlier protocol work). Our PV-S3-way runs (LiteEL-Seg-S32 network 78.31, LiteEL-Seg 73.44) therefore sit in the same range as the official code. The PV-S3 recipe is reproduced faithfully, and the published numbers are not inflated by our setup.

**Why PV-S3-way scores are high.** Under the PV-S3 metric, models trained with background ignored reach 73–87. Scored on the same predictions with background counted, they reach only **6–9** mIoU_4 (Table 3), because they label almost every pixel as a defect (Figure 1). The PV-S3 metric excludes background from both loss and score, which hides this.

**The ranking flips between protocols.** On their metric, LR-ASPP (86.8) and DeepLabV3+ MobileNetV2 (84.3) trained the PV-S3 way beat every final-recipe model. On ours, the same models are near-useless. So scores from the two protocols must never be compared directly.

**Our final-recipe models under the PV-S3 metric** score 65–68 on the official test split. That is lower than the PV-S3-way models, even though they are far better segmenters. The PV-S3 metric rewards marking every pixel as a defect.

**Background exclusion in the official code** (confirmed by file and line):
- `config:7`, `pvs3.py:68`, `main.py:89`, `train.py:30` (ignore_index 0);
- `EntireModel.py:51,63` (CE ignore 0);
- `metrics.py:58-62,75-76`.

Their logged `Mean_IoU` (64.71) averages five bins, one of which is the always-zero background bin. The 4-class mean, 80.88, is computed from their `Class_IoU`.

### Second dataset: CSB (Table 7)

| Model | mIoU_3 |
|---|---|
| LiteEL-Seg-S32 | 47.41 ± 0.75 |
| DeepLabV3+ MobileNetV2 | 46.92 ± 1.16 |
| DeepLabV3+ ResNet-50 | 46.63 ± 0.90 |
| LiteEL-Seg | 46.17 ± 2.86 |
| LR-ASPP MobileNetV3-L | **40.65 ± 0.37** |

- **LiteEL-Seg, LiteEL-Seg-S32 and DeepLabV3+ MobileNetV2 are not significantly different from DeepLabV3+ ResNet-50** (Holm p ≥ 0.54).
- **LR-ASPP is significantly worse** (Holm p < 0.001), mainly on crack and gridline. Its UCF-EL result does not carry over to CSB, while LiteEL-Seg and LiteEL-Seg-S32 show no such drop.
- **Exploratory TOST** (not pre-registered for CSB): LiteEL-Seg-S32 passes the ±2 test against DeepLabV3+ ResNet-50 (p = 0.024, smallest margin ±1.75). LiteEL-Seg does not (p = 0.153, ±3.19), because one bad seed (s45) gives it high variance.
- **Caveats:**
  - CSB test has only 72 cells;
  - 36 of them come from modules that also appear in train, since the benchmark splits by cell;
  - only 9 test cells contain inactive area.

### Efficiency (Table 4; `efficiency/efficiency.json`)

- **FLOPs** are measured with thop (2 × MACs) at 1×3×448×448 and cross-checked with `torch.utils.flop_counter`; the two agree within 7 % for every model except SegFormer-B0 (11 %). thop likely undercounts attention.
- **ONNX export** (opset 17) matches PyTorch: max-abs-diff on the logits of the 5 check images is 3 × 10⁻⁵ to 1.4 × 10⁻⁴ across models (per model in `efficiency.json`). For LiteEL-Seg the argmax is identical on every pixel.
- **CPU latency** (Ryzen 7 7700, ONNX Runtime, batch 1) separates the models clearly. It is 6.5–11.9 ms for the light models and 50.4 ms for DeepLabV3+ ResNet-50.
- **GPU latency at batch 1** (RTX 5060 Ti) is 4–13 ms for every model, with no ordering by model size. At this size it measures per-layer launch overhead, not compute, so it should not be used to rank models. Batch-32 throughput is the meaningful GPU number: LiteEL-Seg 759, LiteEL-Seg-S32 1062 and DeepLabV3+ ResNet-50 253 img/s.

### Ablation (Table 6; Figure 8)

The 2×2 design (output stride × LightASPP) shows an interaction: LightASPP helps only at output stride 16 (LiteEL-Seg, 53.22) and hurts at stride 32 (G1, 48.09). Rows use the development seeds (42–44). The planned path to LiteEL-Seg and the negative results are listed as they were.

## 3. Claims we can safely make

1. A 3.4 M-parameter model (LiteEL-Seg) reaches 52.97 ± 1.29 test mIoU_4 on the official UCF-EL split, counting background, with 5 seeds. It uses 14.7× fewer GFLOPs and is 5.4× faster on CPU than DeepLabV3+ ResNet-50 (53.88 ± 1.06). The two are not significantly different (Holm p = 0.51), not proven equivalent at ±2 points (TOST p = 0.093).
2. With 90 % confidence, LiteEL-Seg is at most 2.31 points below DeepLabV3+ ResNet-50 (TOST 90 % CI [−2.31, +0.48]).
3. With a common, carefully tuned recipe, several light models (LiteEL-Seg, LR-ASPP, LiteEL-Seg-S32) come within about 2 points of DeepLabV3+ ResNet-50 on UCF-EL. Some others do not: SegFormer-B0, U-Net-R18 and DeepLabV3+-MNv2 are significantly worse.
4. The PV-S3 protocol, with background excluded from loss and metric, can hide near-total false positives. Models trained this way score 73–87 on their metric but 6–9 when background counts, on the same predictions. The official PV-S3 code reproduces this behaviour (80.88 on their metric).
5. On a second dataset (CSB), LiteEL-Seg and LiteEL-Seg-S32 are not significantly different from DeepLabV3+ ResNet-50 (Holm p ≥ 0.54); this does not prove equivalence. The LR-ASPP baseline drops by 6 points there.
6. Interconnect is the hardest and least stable class for every model; most of its pixels are predicted as background.
7. Every test-set number was produced once, after training, with selection rules fixed in advance (`PREREGISTRATION.md`, amendments dated).

## 4. Claims we must avoid

1. **"LiteEL-Seg is equivalent to DeepLabV3+ ResNet-50."** The pre-registered TOST at ±2 failed (p = 0.093). Say "not significantly different (Holm p = 0.51), not proven equivalent at ±2 points (TOST p = 0.093)".
2. **"LiteEL-Seg is a better architecture than existing lightweight models."** Off-the-shelf LR-ASPP has a similar mean on UCF-EL with fewer FLOPs. The architecture is not the contribution on UCF-EL. The fair statement is that LiteEL-Seg did not show the drop that LR-ASPP shows on CSB, on the two datasets tested.
3. **"We outperform PV-S3 / the state of the art."** The protocols are incompatible, and their headline numbers cannot be compared with ours in either direction.
4. **"LiteEL-Seg is faster on GPU."** At batch 1 the GPU latencies are overhead-dominated and do not separate the models. Claim CPU latency and batch-32 throughput only.
5. **"LiteEL-Seg-S32 is equivalent to DeepLabV3+ ResNet-50"** on UCF-EL: its TOST failed (p = 0.564). The CSB equivalence is exploratory only.
6. **Any claim about PV-MambaSeg.** It was not reproduced. Its published 53.02 (mIoU_4 derived from their 61.81, which includes background) uses their own 8:1:1 split and cannot be compared with ours.
7. **Results on unseen modules or factories.** The UCF-EL test shares modules with train, and so do half of the CSB test cells. Neither dataset tests transfer to new production lines.
8. **Precision below about 1 point.** The image-bootstrap CIs are 5–9 points wide, so test-image sampling dominates.
9. **Claims that rest on the eff_b1 number from the old reports** (49.86 ± 2.77). The corrected value is 51.23 ± 0.90.

## 5. Figures (PNG 300 dpi + PDF)

| Figure | Path | Content |
|---|---|---|
| 1 | `outputs/paper_suite/figures/fig1_protocol_illustration.{png,pdf}` | Same cell: PV-S3-way model vs LiteEL-Seg. Magenta = defect predicted on background. Both metrics are shown. Seeded draw. |
| 2 | `outputs/paper_suite/figures/fig2_qualitative.{png,pdf}` | 2 cells per class (seeded draw), with LiteEL-Seg, DeepLabV3+ ResNet-50 and LR-ASPP. |
| 3 | `outputs/paper_suite/figures/fig3_failure_cases.{png,pdf}` | Failure cases selected by a fixed rule on LiteEL-Seg s42: interconnect and small-spot corrosion. |
| 4 | `outputs/paper_suite/figures/fig4_confusion_matrices.{png,pdf}` | Row-normalised confusion matrices, LiteEL-Seg vs DeepLabV3+ ResNet-50, over 5 seeds. |
| 5 | `outputs/paper_suite/figures/fig5_accuracy_vs_gflops.{png,pdf}` | Test mIoU_4 (95 % t-CI) vs GFLOPs, log x-axis. |
| 6 | `outputs/paper_suite/figures/fig6_training_curves.{png,pdf}` | Validation mIoU_4 and training loss: mean and range over 5 seeds. |
| 7 | `outputs/paper_suite/figures/fig7_architecture.{png,pdf}` | LiteEL-Seg architecture. |
| 8 | `outputs/paper_suite/figures/fig8_ablation.{png,pdf}` | 2×2 ablation and the ablation path. |

## 6. Other outputs

| Output | Path |
|---|---|
| Statistics, per group (`main`, `pvs3`, `csb`), including per-class values with CIs, bootstrap CIs and all tests | `outputs/paper_suite/stats/{main,pvs3,csb}.json` |
| Per-run test results, with per-image confusion matrices in the `.npz` files | `outputs/paper_suite/test/` |
| Efficiency measurements and ONNX models | `outputs/paper_suite/efficiency/` |
| Official PV-S3 run (log and exact command) | `outputs/paper_suite/pvs3_official/` |
| Reproducibility package: src, configs, scripts, tests, one reproduce script per table, environment.yml, README, MIT LICENSE, CITATION.cff, MODEL_CARD.md | `release/` |
| List of checkpoints for release assets, with sha256 (nothing uploaded) | `release/RELEASE_ASSETS.md` |
| Run log and progress | `outputs/paper_suite/PROGRESS.md`, `progress_log.txt` |

## 7. Tables

LaTeX booktabs versions sit next to each file in `outputs/paper_suite/tables/` (`.tex`).

<!-- T1_dataset_statistics.md -->
#### Dataset statistics: images and pixel share (%) of each defect class per split

| Dataset | Split | Images | Pixel share of defect classes (%) | Images containing the class |
|---|---|---|---|---|
| UCF-EL official (ours) | train | 8587 | crack 5.469; contact 2.072; interconnect 0.086; corrosion 0.055 | crack 3366; contact 7250; interconnect 168; corrosion 49 |
| UCF-EL official (ours) | val | 975 | crack 3.946; contact 1.039; interconnect 0.110; corrosion 0.010 | crack 422; contact 802; interconnect 35; corrosion 6 |
| UCF-EL official (ours) | test | 2289 | crack 5.613; contact 2.136; interconnect 0.110; corrosion 0.047 | crack 918; contact 1984; interconnect 44; corrosion 12 |
| UCF-EL, PV-S3 lists ∩ UCF masks | train | 8931 | – | crack 3554; contact 7708; interconnect 201; corrosion 51 |
| UCF-EL, PV-S3 lists ∩ UCF masks | val | 2202 | – | crack 886; contact 1893; interconnect 46; corrosion 15 |
| CSB dataset_20221008 | train | 2212 | crack 0.209; gridline 0.561; inactive 0.182 | crack 960; gridline 1328; inactive 224 |
| CSB dataset_20221008 | val | 70 | crack 0.315; gridline 0.574; inactive 0.250 | crack 29; gridline 44; inactive 8 |
| CSB dataset_20221008 | test | 72 | crack 0.383; gridline 0.638; inactive 0.371 | crack 38; gridline 44; inactive 9 |

UCF-EL val is a module-disjoint 10 % hold-out of the official training split; the official test split is used only for the single evaluation per phase. CSB train includes the dataset's own flip / mirror / rotate copies (553 originals).

<!-- T2_pvs3_protocol.md -->
#### PV-S3 protocol (background excluded from loss and metric): published numbers and models trained the PV-S3 way

| Model | n | PV-S3 mIoU_4 | crack / contact / interconnect / corrosion IoU | Evaluated on |
|---|---|---|---|---|
| PV-S3 paper: DeepLabV3+ FSL (published) | 1 | 70.84 | 88.4 / 52.9 / 59.7 / 82.4 | PV-S3 val (their masks) |
| PV-S3 paper: PV-S3 SSL, 100 % labels (published) | 1 | 74.75 | 91.8 / 58.3 / 53.9 / 95.3 | PV-S3 val (their masks) |
| Official PV-S3 code, all labels, unsup. weight 0 (this work) | 1 | 80.88 | 94.4 / 81.6 / 52.8 / 94.7 | PV-S3 val ∩ UCF masks (2,202) |
| DeepLabV3+ ResNet-50, our re-implementation of their recipe | 1 | 87.53 | 94.5 / 82.4 / 76.4 / 96.8 | PV-S3 val ∩ UCF masks (2,202) |
| LiteEL-Seg-S32 network, PV-S3 way | 5 | 78.31 ± 2.57 | 93.4 / 78.8 / 57.8 / 83.3 | PV-S3 val ∩ UCF masks (2,202) |
| LiteEL-Seg network, PV-S3 way | 5 | 73.44 ± 6.70 | 92.6 / 75.4 / 51.5 / 74.2 | PV-S3 val ∩ UCF masks (2,202) |
| LR-ASPP MobileNetV3-L, PV-S3 way | 5 | 86.78 ± 0.28 | 95.0 / 83.6 / 72.9 / 95.7 | PV-S3 val ∩ UCF masks (2,202) |
| DeepLabV3+ MobileNetV2, PV-S3 way | 5 | 84.29 ± 1.02 | 94.6 / 82.4 / 65.9 / 94.3 | PV-S3 val ∩ UCF masks (2,202) |

Mean ± sample std over seeds. Under this protocol a defect predicted on background is never a false positive; these numbers are not comparable with Table 4.

<!-- T3_both_protocols.md -->
#### The same predictions scored under both protocols

| Model | Training | Evaluated on | PV-S3 metric mIoU_4 | Our metric mIoU_4 (background counted) |
|---|---|---|---|---|
| LiteEL-Seg-S32 network, PV-S3 way | PV-S3 way | PV-S3 list (2,202) | 78.31 ± 2.57 | 6.39 ± 0.31 |
| LiteEL-Seg network, PV-S3 way | PV-S3 way | PV-S3 list (2,202) | 73.44 ± 6.70 | 6.33 ± 1.05 |
| LR-ASPP MobileNetV3-L, PV-S3 way | PV-S3 way | PV-S3 list (2,202) | 86.78 ± 0.28 | 8.21 ± 0.32 |
| DeepLabV3+ MobileNetV2, PV-S3 way | PV-S3 way | PV-S3 list (2,202) | 84.29 ± 1.02 | 8.70 ± 0.21 |
| LiteEL-Seg (ours) | final recipe (ours) | official test (2,289) | 66.23 ± 2.29 | 52.97 ± 1.29 |
| LiteEL-Seg-S32 (ours) | final recipe (ours) | official test (2,289) | 65.13 ± 1.53 | 51.75 ± 1.43 |
| DeepLabV3+ ResNet-50 | final recipe (ours) | official test (2,289) | 68.39 ± 1.33 | 53.88 ± 1.06 |

Models trained with background ignored score high under the PV-S3 metric but label almost every pixel as a defect, which only the protocol that counts background reveals.

<!-- T4_main_comparison.md -->
#### Main comparison on the official UCF-EL test split (our protocol, final recipe for every model, 5 seeds)

| Model | Params (M) | GFLOPs @448 | DeepLabV3+ ResNet-50 / model | CPU ms (ORT, bs 1) | GPU ms (fp16, bs 1) | img/s (bs 32, fp16) | mIoU_4 ± std [95 % CI] | crack | contact | interconnect | corrosion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LiteEL-Seg (ours)** | 3.43 | 3.85 | 14.7× | 9.3 | 8.33 | 759 | 52.97 ± 1.29 [51.4, 54.6] | 68.5 | 51.8 | 27.6 | 64.0 |
| LiteEL-Seg-S32 (ours) | 3.17 | 2.28 | 24.8× | 6.5 | 7.46 | 1062 | 51.75 ± 1.43 [50.0, 53.5] | 69.0 | 51.8 | 21.9 | 64.3 |
| DeepLabV3+ ResNet-50 | 26.68 | 56.55 | 1.0× | 50.4 | 6.54 | 253 | 53.88 ± 1.06 [52.6, 55.2] | 68.7 | 52.6 | 29.5 | 64.7 |
| LR-ASPP MobileNetV3-L | 3.22 | 3.19 | 17.7× | 7.7 | 5.92 | 1061 | 53.20 ± 0.78 [52.2, 54.2] | 68.5 | 50.4 | 28.5 | 65.5 |
| SegFormer-B0 | 3.72 | 10.37 | 5.5× | 34.4 | 8.71 | 364 | 49.05 ± 0.85 [48.0, 50.1] | 68.7 | 50.8 | 16.8 | 59.9 |
| U-Net ResNet-18 | 14.33 | 33.47 | 1.7× | 32.3 | 4.08 | 373 | 49.64 ± 0.72 [48.7, 50.5] | 68.6 | 52.2 | 13.4 | 64.4 |
| DeepLabV3+ MobileNetV2 | 4.38 | 9.49 | 6.0× | 11.9 | 5.93 | 519 | 51.10 ± 1.52 [49.2, 53.0] | 68.8 | 51.9 | 21.3 | 62.5 |

GFLOPs = 2 × MACs counted with thop at 1×3×448×448. CPU: AMD Ryzen 7 7700, ONNX Runtime, all cores; GPU: RTX 5060 Ti. Per-class columns are IoU (%), seed means; seed std, t-CIs and image-bootstrap CIs are in stats/main.json.

<!-- T5_statistical_tests.md -->
#### Statistical tests against DeepLabV3+ ResNet-50 (test mIoU_4, 5 seeds per model)

| Model | Δ mean | Welch | Welch p (Holm) | Paired by seed | Paired p (Holm) | TOST ±2.0: 90 % CI of Δ, p, smallest equivalence margin |
|---|---|---|---|---|---|---|
| LiteEL-Seg (ours) | -0.92 | t=-1.23, df=7.7, p=0.256 | 0.511 | t=-1.10, p=0.332 | 0.332 | [-2.31, 0.48], p=0.093, ±2.31 |
| LiteEL-Seg-S32 (ours) | -2.13 | t=-2.68, df=7.4, p=0.030 | 0.091 | t=-2.59, p=0.061 | 0.183 | [-3.63, -0.63], p=0.564, ±3.63 |
| LR-ASPP MobileNetV3-L | -0.69 | t=-1.17, df=7.4, p=0.279 | 0.511 | t=-2.14, p=0.099 | 0.198 | – |
| SegFormer-B0 | -4.83 | t=-7.96, df=7.7, p=<0.001 | <0.001 | t=-7.56, p=0.002 | 0.010 | – |
| U-Net ResNet-18 | -4.24 | t=-7.40, df=7.1, p=<0.001 | <0.001 | t=-7.53, p=0.002 | 0.010 | – |
| DeepLabV3+ MobileNetV2 | -2.78 | t=-3.35, df=7.1, p=0.012 | 0.047 | t=-3.27, p=0.031 | 0.124 | – |

Holm–Bonferroni correction within each family (Welch, paired) across all models in the table. TOST is pre-registered for LiteEL-Seg and LiteEL-Seg-S32 only (margin ±2.0 mIoU_4 points, Welch–Satterthwaite df).

<!-- T6_ablation.md -->
#### Ablation on the official UCF-EL test split (our protocol, mIoU_4)

| Group | Variant | n seeds | mIoU_4 |
|---|---|---|---|
| Path | stage1_base_v2 (MNv4-S, 299 px) | 1 | 46.39 |
| Path | E1: inverse-sqrt weights capped 3× + background OHEM | 1 | 47.37 |
| Path | E2: resolution 448 | 1 | 41.66 |
| Path | E6 = LiteEL-Seg-S32: MobileNetV3-L + rare-class cap 10× | 3 | 52.08 ± 1.74 |
| Path | LiteEL-Seg: + output stride 16 + LightASPP-64 | 3 | 53.22 ± 1.75 |
| 2×2 | OS 32, plain lateral (LiteEL-Seg-S32) | 3 | 52.08 ± 1.74 |
| 2×2 | OS 32 + LightASPP (G1) | 3 | 48.09 ± 0.88 |
| 2×2 | OS 16, plain lateral (mnv3_os16) | 3 | 51.10 ± 0.39 |
| 2×2 | OS 16 + LightASPP (LiteEL-Seg) | 3 | 53.22 ± 1.75 |
| Negative | E5: cap 10× on MNv4-S | 1 | 37.60 |
| Negative | E3: MobileNetV4-M encoder | 1 | 48.56 |
| Negative | E4: extra losses | 1 | 33.83 |
| Negative | E8: knowledge distillation from DeepLabV3+ ResNet-50 | 3 | 50.81 ± 3.32 |
| Negative | E9: context block | 1 | 48.44 |
| Negative | EfficientNet-B1 encoder (s43 re-evaluated at epoch 100) | 3 | 51.23 ± 0.90 |
| Negative | MobileNetV3-L, wide decoder | 1 | 50.43 |
| Negative | LiteEL-Seg + ASPP 128 (H1) | 3 | 51.32 ± 1.98 |
| Negative | LiteEL-Seg + stride-8 coordinate attention (H2) | 3 | 51.40 ± 1.27 |
| Negative | LiteEL-Seg + both (H3) | 3 | 51.74 ± 1.99 |
| Negative | LiteEL-Seg-S32 + Lovász fine-tune | 1 | 48.91 |
| Negative | LiteEL-Seg-S32, 200 epochs | 1 | 51.11 |
| Negative | LiteEL-Seg-S32, interconnect cap 20× | 1 | 49.30 |
| Negative | LiteEL-Seg-S32 greedy weight soup | 1 | 51.72 |
| Negative | LiteEL-Seg-S32 uniform weight soup | 1 | 0.00 |

Ablation rows use the seeds available from the development phase (42-44); the main comparison (Table 4) uses 5 seeds.

<!-- T7_csb.md -->
#### Second dataset: CSB dataset_20221008 (official split, 72 test images), final recipe, 5 seeds

| Model | n | mIoU_3 ± std [95 % CI] (ours) | crack | gridline | inactive | PV-S3 metric mIoU_3 | Welch vs DeepLabV3+ ResNet-50 |
|---|---|---|---|---|---|---|---|
| LiteEL-Seg (ours) | 5 | 46.17 ± 2.86 [42.6, 49.7] | 38.3 | 36.2 | 64.0 | 61.32 ± 3.27 | p=0.746 (Holm 1.000) |
| LiteEL-Seg-S32 (ours) | 5 | 47.41 ± 0.75 [46.5, 48.3] | 38.8 | 36.5 | 66.9 | 63.15 ± 1.15 | p=0.180 (Holm 0.541) |
| DeepLabV3+ ResNet-50 | 5 | 46.63 ± 0.90 [45.5, 47.7] | 39.3 | 36.2 | 64.4 | 61.26 ± 0.63 | – |
| LR-ASPP MobileNetV3-L | 5 | 40.65 ± 0.37 [40.2, 41.1] | 28.0 | 24.3 | 69.6 | 52.37 ± 0.73 | p=<0.001 (Holm <0.001) |
| DeepLabV3+ MobileNetV2 | 5 | 46.92 ± 1.16 [45.5, 48.4] | 38.8 | 35.3 | 66.6 | 61.52 ± 1.27 | p=0.677 (Holm 1.000) |

Our protocol counts background; mIoU_3 is the mean IoU of the three defect classes. 36 of the 72 test cells come from modules that also appear in train (the benchmark splits by cell).

<!-- T8_all_experiments.md -->
#### Every experiment run in the project (supplementary)

| Phase | Run | Seed | Config | Checkpoint | Protocol | mIoU (ours) | PV-S3 metric |
|---|---|---|---|---|---|---|---|
| development | A1_soup_greedy | 42 | – | final_e6_soup_greedy.pt @ep100 | ours | 51.72 | 63.73 |
| development | A1_soup_uniform | 42 | – | final_e6_soup_uniform.pt @ep100 | ours | 0.00 | 0.00 |
| development | A1_soup_uniform_bn | 42 | – | final_e6_soup_uniform_bn.pt @ep100 | ours | 0.33 | 0.34 |
| development | FINAL_s42 | 42 | – | last.pt @ep100 | ours | 51.72 | 63.73 |
| development | FINAL_s43 | 43 | – | last.pt @ep100 | ours | 50.54 | 64.90 |
| development | FINAL_s44 | 44 | – | last.pt @ep100 | ours | 53.97 | 66.65 |
| development | calib_deeplabv3plus_r50 | 42 | configs/train/calib_deeplabv3plus_r50.yaml | best.pt @ep8 | ours (pre-key) | 30.33 |  |
| development | calib_deeplabv3plus_r50_s299 | 42 | – | best.pt @ep48 | ours (pre-key) | 46.41 |  |
| development | dry_stage3 | 42 | – | best.pt @ep2 | ours (pre-key) | 1.47 |  |
| development | e1_lowweight | 42 | configs/train/e1_lowweight.yaml | avg_last5.pt @ep100 | ours | 47.35 | 59.36 |
| development | e1_lowweight | 42 | configs/train/e1_lowweight.yaml | last.pt @ep100 | ours | 47.37 | 59.24 |
| development | e2_res448 | 42 | configs/train/e2_res448.yaml | avg_last5.pt @ep100 | ours | 41.51 | 48.89 |
| development | e2_res448 | 42 | configs/train/e2_res448.yaml | last.pt @ep100 | ours | 41.66 | 49.07 |
| development | e2_res448 | 42 | configs/train/e2_res448.yaml | last.pt @ep100 | ours | 45.15 | 52.14 |
| development | e2_res448 | 42 | configs/train/e2_res448.yaml | last.pt @ep100 | ours | 44.44 | 54.77 |
| development | e3_medium | 42 | configs/train/e3_medium.yaml | avg_last5.pt @ep100 | ours | 48.54 | 60.35 |
| development | e3_medium | 42 | configs/train/e3_medium.yaml | last.pt @ep100 | ours | 48.56 | 60.32 |
| development | e3_medium | 42 | configs/train/e3_medium.yaml | last.pt @ep100 | ours | 48.52 | 58.80 |
| development | e4_losses | 42 | configs/train/e4_losses.yaml | avg_last5.pt @ep100 | ours | 33.70 | 40.47 |
| development | e4_losses | 42 | configs/train/e4_losses.yaml | last.pt @ep100 | ours | 33.83 | 40.62 |
| development | e4_losses | 42 | configs/train/e4_losses.yaml | last.pt @ep100 | ours | 32.57 | 38.30 |
| development | e5_small448_rarefix | 42 | configs/train/e5_small448_rarefix.yaml | last.pt @ep100 | ours | 37.60 | 43.64 |
| development | e6_mnv3_448_rarefix | 42 | configs/train/e6_mnv3_448_rarefix.yaml | last.pt @ep100 | ours | 52.76 | 66.12 |
| development | e6_mnv3_448_rarefix_s43 | 43 | configs/train/e6_mnv3_448_rarefix.yaml | last.pt @ep100 | ours | 49.49 | 63.12 |
| development | e6_mnv3_448_rarefix_s44 | 44 | configs/train/e6_mnv3_448_rarefix.yaml | last.pt @ep100 | ours | 49.68 | 64.45 |
| development | e7_pvs3_protocol | 42 | configs/train/e7_pvs3_protocol.yaml | last.pt @ep30 | pvs3 | 6.45 | 80.59 |
| development | e8_kd | 42 | configs/train/e8_kd.yaml | last.pt @ep100 | ours | 48.20 | 62.51 |
| development | e8_kd_s43 | 43 | configs/train/e8_kd.yaml | last.pt @ep100 | ours | 49.69 | 63.02 |
| development | e8_kd_s44 | 44 | configs/train/e8_kd.yaml | last.pt @ep100 | ours | 54.54 | 67.31 |
| development | e9_context | 42 | configs/train/e9_context.yaml | last.pt @ep100 | ours | 48.44 | 63.16 |
| development | eff_b1 | 42 | configs/train/eff_b1.yaml | last.pt @ep100 | ours | 52.24 | 66.59 |
| development | eff_b1 | 42 | configs/train/eff_b1.yaml | last.pt @ep100 | ours | 52.93 | 66.85 |
| development | eff_b1_s43 | 43 | configs/train/eff_b1.yaml | last.pt @ep18 | ours | 46.83 | 59.76 |
| development | eff_b1_s44 | 44 | configs/train/eff_b1.yaml | last.pt @ep100 | ours | 50.52 | 66.85 |
| development | final_e6 | 42 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 51.72 | 63.73 |
| development | final_e6 | 42 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 52.69 | 64.46 |
| development | final_e6 | 42 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 51.72 | 63.73 |
| development | final_e6_s43 | 43 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 50.54 | 64.90 |
| development | final_e6_s43 | 43 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 51.76 | 65.59 |
| development | final_e6_s43 | 43 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 50.54 | 64.90 |
| development | final_e6_s44 | 44 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 53.97 | 66.65 |
| development | final_e6_s44 | 44 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 53.84 | 66.08 |
| development | final_e6_s44 | 44 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 53.97 | 66.65 |
| development | final_r50 | 42 | configs/train/final_r50.yaml | last.pt @ep100 | ours | 54.32 | 67.14 |
| development | final_r50_s43 | 43 | configs/train/final_r50.yaml | last.pt @ep100 | ours | 55.35 | 69.75 |
| development | final_r50_s44 | 44 | configs/train/final_r50.yaml | last.pt @ep100 | ours | 53.70 | 68.41 |
| development | g2_aspp128 | 42 | configs/train/g2_aspp128.yaml | last.pt @ep100 | ours | 53.42 | 67.80 |
| development | g2_aspp128 | 42 | configs/train/g2_aspp128.yaml | last.pt @ep100 | ours | 54.01 | 67.97 |
| development | g2_aspp128_s43 | 43 | configs/train/g2_aspp128.yaml | last.pt @ep100 | ours | 51.03 | 61.51 |
| development | g2_aspp128_s43 | 43 | configs/train/g2_aspp128.yaml | last.pt @ep100 | ours | 51.69 | 61.79 |
| development | g2_aspp128_s44 | 44 | configs/train/g2_aspp128.yaml | last.pt @ep100 | ours | 49.50 | 62.39 |
| development | g2_aspp128_s44 | 44 | configs/train/g2_aspp128.yaml | last.pt @ep100 | ours | 50.08 | 62.76 |
| development | g2_aspp128_skipatt | 42 | configs/train/g2_aspp128_skipatt.yaml | last.pt @ep100 | ours | 53.36 | 68.35 |
| development | g2_aspp128_skipatt | 42 | configs/train/g2_aspp128_skipatt.yaml | last.pt @ep100 | ours | 53.53 | 67.99 |
| development | g2_aspp128_skipatt_s43 | 43 | configs/train/g2_aspp128_skipatt.yaml | last.pt @ep100 | ours | 52.34 | 66.29 |
| development | g2_aspp128_skipatt_s43 | 43 | configs/train/g2_aspp128_skipatt.yaml | last.pt @ep100 | ours | 53.53 | 67.18 |
| development | g2_aspp128_skipatt_s44 | 44 | configs/train/g2_aspp128_skipatt.yaml | last.pt @ep100 | ours | 49.51 | 63.70 |
| development | g2_aspp128_skipatt_s44 | 44 | configs/train/g2_aspp128_skipatt.yaml | last.pt @ep100 | ours | 50.43 | 64.23 |
| development | g2_pvs3_protocol | 42 | configs/train/g2_pvs3_protocol.yaml | last.pt @ep30 | pvs3 | 7.18 | 78.66 |
| development | g2_pvs3_protocol_s43 | 43 | configs/train/g2_pvs3_protocol.yaml | last.pt @ep30 | pvs3 | 6.33 | 79.40 |
| development | g2_pvs3_protocol_s44 | 44 | configs/train/g2_pvs3_protocol.yaml | last.pt @ep30 | pvs3 | 7.47 | 71.01 |
| development | g2_skipatt | 42 | configs/train/g2_skipatt.yaml | last.pt @ep100 | ours | 50.09 | 63.12 |
| development | g2_skipatt | 42 | configs/train/g2_skipatt.yaml | last.pt @ep100 | ours | 50.61 | 62.93 |
| development | g2_skipatt_s43 | 43 | configs/train/g2_skipatt.yaml | last.pt @ep100 | ours | 52.63 | 65.62 |
| development | g2_skipatt_s43 | 43 | configs/train/g2_skipatt.yaml | last.pt @ep100 | ours | 53.53 | 66.46 |
| development | g2_skipatt_s44 | 44 | configs/train/g2_skipatt.yaml | last.pt @ep100 | ours | 51.48 | 65.64 |
| development | g2_skipatt_s44 | 44 | configs/train/g2_skipatt.yaml | last.pt @ep100 | ours | 52.20 | 66.08 |
| development | inter_cap20 | 42 | configs/train/inter_cap20.yaml | last.pt @ep100 | ours | 49.30 | 63.40 |
| development | long200 | 42 | configs/train/long200.yaml | last.pt @ep200 | ours | 51.11 | 64.96 |
| development | lovasz_ft | 42 | configs/train/lovasz_ft.yaml | last.pt @ep30 | ours | 48.91 | 59.83 |
| development | mnv3_aspp | 42 | configs/train/mnv3_aspp.yaml | last.pt @ep100 | ours | 47.62 | 65.12 |
| development | mnv3_aspp | 42 | configs/train/mnv3_aspp.yaml | last.pt @ep100 | ours | 48.07 | 64.93 |
| development | mnv3_aspp_s43 | 43 | configs/train/mnv3_aspp.yaml | last.pt @ep100 | ours | 47.55 | 64.63 |
| development | mnv3_aspp_s43 | 43 | configs/train/mnv3_aspp.yaml | last.pt @ep100 | ours | 48.41 | 64.41 |
| development | mnv3_aspp_s44 | 44 | configs/train/mnv3_aspp.yaml | last.pt @ep100 | ours | 49.11 | 62.90 |
| development | mnv3_aspp_s44 | 44 | configs/train/mnv3_aspp.yaml | last.pt @ep100 | ours | 49.33 | 62.72 |
| development | mnv3_os16 | 42 | configs/train/mnv3_os16.yaml | last.pt @ep100 | ours | 51.15 | 65.19 |
| development | mnv3_os16_aspp | 42 | configs/train/mnv3_os16_aspp.yaml | last.pt @ep100 | ours | 52.72 | 66.62 |
| development | mnv3_os16_aspp | 42 | configs/train/mnv3_os16_aspp.yaml | last.pt @ep100 | ours | 53.36 | 66.92 |
| development | mnv3_os16_aspp_s43 | 43 | configs/train/mnv3_os16_aspp.yaml | last.pt @ep100 | ours | 51.78 | 63.93 |
| development | mnv3_os16_aspp_s43 | 43 | configs/train/mnv3_os16_aspp.yaml | last.pt @ep100 | ours | 52.66 | 65.05 |
| development | mnv3_os16_aspp_s44 | 44 | configs/train/mnv3_os16_aspp.yaml | last.pt @ep100 | ours | 55.16 | 69.86 |
| development | mnv3_os16_aspp_s44 | 44 | configs/train/mnv3_os16_aspp.yaml | last.pt @ep100 | ours | 55.85 | 70.23 |
| development | mnv3_os16_s43 | 43 | configs/train/mnv3_os16.yaml | last.pt @ep100 | ours | 50.69 | 64.54 |
| development | mnv3_os16_s44 | 44 | configs/train/mnv3_os16.yaml | last.pt @ep100 | ours | 51.47 | 65.87 |
| development | mnv3_wide | 42 | configs/train/mnv3_wide.yaml | last.pt @ep100 | ours | 50.43 | 63.60 |
| development | stage1_base | 42 | configs/train/stage1_base.yaml | best.pt @ep45 | ours (pre-key) | 37.42 |  |
| development | stage1_base_v2 | 42 | configs/train/stage1_base_v2.yaml | best.pt @ep22 | ours | 43.71 | 61.01 |
| development | stage1_base_v2 | 42 | configs/train/stage1_base_v2.yaml | last.pt @ep52 | ours | 46.39 | 68.79 |
| development | stage2_structure_v2 | 42 | configs/train/stage2_structure_v2.yaml | best.pt @ep70 | ours | 43.65 | 72.06 |
| development | stage2_structure_v2 | 42 | configs/train/stage2_structure_v2.yaml | last.pt @ep100 | ours | 44.49 | 68.17 |
| development | stage3_full_v2 | 42 | configs/train/stage3_full_v2.yaml | best.pt @ep111 | ours | 42.30 | 67.81 |
| development | stage3_full_v2 | 42 | configs/train/stage3_full_v2.yaml | last.pt @ep141 | ours | 42.12 | 66.80 |
| paper suite | e7_pvs3_protocol |  |  | last.pt @ep30 | pvs3 | 6.45 | 80.59 |
| paper suite | e7_pvs3_protocol_s43 |  |  | last.pt @ep30 | pvs3 | 6.59 | 79.43 |
| paper suite | e7_pvs3_protocol_s44 |  |  | last.pt @ep30 | pvs3 | 6.16 | 74.04 |
| paper suite | e7_pvs3_protocol_s45 |  |  | last.pt @ep30 | pvs3 | 6.00 | 77.92 |
| paper suite | e7_pvs3_protocol_s46 |  |  | last.pt @ep30 | pvs3 | 6.76 | 79.57 |
| paper suite | final_e6 |  |  | last.pt @ep100 | ours | 51.72 | 63.73 |
| paper suite | final_e6_s43 |  |  | last.pt @ep100 | ours | 50.54 | 64.90 |
| paper suite | final_e6_s44 |  |  | last.pt @ep100 | ours | 53.98 | 66.65 |
| paper suite | final_e6_s45 |  |  | last.pt @ep100 | ours | 52.07 | 66.79 |
| paper suite | final_e6_s46 |  |  | last.pt @ep100 | ours | 50.45 | 63.61 |
| paper suite | final_r50 |  |  | last.pt @ep100 | ours | 54.32 | 67.14 |
| paper suite | final_r50_s43 |  |  | last.pt @ep100 | ours | 55.35 | 69.74 |
| paper suite | final_r50_s44 |  |  | last.pt @ep100 | ours | 53.70 | 68.41 |
| paper suite | final_r50_s45 |  |  | last.pt @ep100 | ours | 53.58 | 69.67 |
| paper suite | final_r50_s46 |  |  | last.pt @ep100 | ours | 52.47 | 66.97 |
| paper suite | g2_pvs3_protocol |  |  | last.pt @ep30 | pvs3 | 7.18 | 78.66 |
| paper suite | g2_pvs3_protocol_s43 |  |  | last.pt @ep30 | pvs3 | 6.33 | 79.41 |
| paper suite | g2_pvs3_protocol_s44 |  |  | last.pt @ep30 | pvs3 | 7.47 | 71.01 |
| paper suite | g2_pvs3_protocol_s45 |  |  | last.pt @ep30 | pvs3 | 4.89 | 63.03 |
| paper suite | g2_pvs3_protocol_s46 |  |  | last.pt @ep30 | pvs3 | 5.77 | 75.09 |
| paper suite | mnv3_os16_aspp |  |  | last.pt @ep100 | ours | 52.72 | 66.62 |
| paper suite | mnv3_os16_aspp_s43 |  |  | last.pt @ep100 | ours | 51.78 | 63.93 |
| paper suite | mnv3_os16_aspp_s44 |  |  | last.pt @ep100 | ours | 55.16 | 69.86 |
| paper suite | mnv3_os16_aspp_s45 |  |  | last.pt @ep100 | ours | 52.82 | 66.05 |
| paper suite | mnv3_os16_aspp_s46 |  |  | last.pt @ep100 | ours | 52.35 | 64.72 |
| paper suite | ps_b1_lraspp |  |  | last.pt @ep100 | ours | 52.67 | 65.75 |
| paper suite | ps_b1_lraspp_pvs3 |  |  | last.pt @ep30 | pvs3 | 7.99 | 86.74 |
| paper suite | ps_b1_lraspp_pvs3_s43 |  |  | last.pt @ep30 | pvs3 | 8.54 | 86.80 |
| paper suite | ps_b1_lraspp_pvs3_s44 |  |  | last.pt @ep30 | pvs3 | 8.06 | 86.37 |
| paper suite | ps_b1_lraspp_pvs3_s45 |  |  | last.pt @ep30 | pvs3 | 8.56 | 87.14 |
| paper suite | ps_b1_lraspp_pvs3_s46 |  |  | last.pt @ep30 | pvs3 | 7.87 | 86.87 |
| paper suite | ps_b1_lraspp_s43 |  |  | last.pt @ep100 | ours | 54.14 | 68.74 |
| paper suite | ps_b1_lraspp_s44 |  |  | last.pt @ep100 | ours | 53.77 | 68.16 |
| paper suite | ps_b1_lraspp_s45 |  |  | last.pt @ep100 | ours | 53.18 | 68.01 |
| paper suite | ps_b1_lraspp_s46 |  |  | last.pt @ep100 | ours | 52.24 | 67.50 |
| paper suite | ps_b2_segformer_b0 |  |  | last.pt @ep100 | ours | 48.90 | 63.11 |
| paper suite | ps_b2_segformer_b0_s43 |  |  | last.pt @ep100 | ours | 49.23 | 65.37 |
| paper suite | ps_b2_segformer_b0_s44 |  |  | last.pt @ep100 | ours | 49.78 | 65.32 |
| paper suite | ps_b2_segformer_b0_s45 |  |  | last.pt @ep100 | ours | 47.66 | 62.72 |
| paper suite | ps_b2_segformer_b0_s46 |  |  | last.pt @ep100 | ours | 49.68 | 65.73 |
| paper suite | ps_b3_unet_r18 |  |  | last.pt @ep100 | ours | 50.26 | 64.28 |
| paper suite | ps_b3_unet_r18_s43 |  |  | last.pt @ep100 | ours | 49.90 | 63.21 |
| paper suite | ps_b3_unet_r18_s44 |  |  | last.pt @ep100 | ours | 49.04 | 63.34 |
| paper suite | ps_b3_unet_r18_s45 |  |  | last.pt @ep100 | ours | 48.72 | 62.81 |
| paper suite | ps_b3_unet_r18_s46 |  |  | last.pt @ep100 | ours | 50.30 | 63.29 |
| paper suite | ps_b4_dlv3p_mnv2 |  |  | last.pt @ep100 | ours | 52.35 | 66.76 |
| paper suite | ps_b4_dlv3p_mnv2_pvs3 |  |  | last.pt @ep30 | pvs3 | 8.63 | 82.85 |
| paper suite | ps_b4_dlv3p_mnv2_pvs3_s43 |  |  | last.pt @ep30 | pvs3 | 8.72 | 84.06 |
| paper suite | ps_b4_dlv3p_mnv2_pvs3_s44 |  |  | last.pt @ep30 | pvs3 | 8.41 | 84.01 |
| paper suite | ps_b4_dlv3p_mnv2_pvs3_s45 |  |  | last.pt @ep30 | pvs3 | 8.98 | 85.48 |
| paper suite | ps_b4_dlv3p_mnv2_pvs3_s46 |  |  | last.pt @ep30 | pvs3 | 8.75 | 85.03 |
| paper suite | ps_b4_dlv3p_mnv2_s43 |  |  | last.pt @ep100 | ours | 50.70 | 64.21 |
| paper suite | ps_b4_dlv3p_mnv2_s44 |  |  | last.pt @ep100 | ours | 48.70 | 62.38 |
| paper suite | ps_b4_dlv3p_mnv2_s45 |  |  | last.pt @ep100 | ours | 52.41 | 67.42 |
| paper suite | ps_b4_dlv3p_mnv2_s46 |  |  | last.pt @ep100 | ours | 51.36 | 67.38 |
| paper suite | ps_csb_b1 |  |  | last.pt @ep100 | ours | 41.09 | 53.40 |
| paper suite | ps_csb_b1_s43 |  |  | last.pt @ep100 | ours | 40.51 | 52.02 |
| paper suite | ps_csb_b1_s44 |  |  | last.pt @ep100 | ours | 40.72 | 52.32 |
| paper suite | ps_csb_b1_s45 |  |  | last.pt @ep100 | ours | 40.09 | 51.45 |
| paper suite | ps_csb_b1_s46 |  |  | last.pt @ep100 | ours | 40.81 | 52.68 |
| paper suite | ps_csb_b4 |  |  | last.pt @ep100 | ours | 46.06 | 61.05 |
| paper suite | ps_csb_b4_s43 |  |  | last.pt @ep100 | ours | 48.71 | 63.57 |
| paper suite | ps_csb_b4_s44 |  |  | last.pt @ep100 | ours | 45.73 | 60.11 |
| paper suite | ps_csb_b4_s45 |  |  | last.pt @ep100 | ours | 47.03 | 61.40 |
| paper suite | ps_csb_b4_s46 |  |  | last.pt @ep100 | ours | 47.06 | 61.47 |
| paper suite | ps_csb_e6 |  |  | last.pt @ep100 | ours | 47.38 | 62.97 |
| paper suite | ps_csb_e6_s43 |  |  | last.pt @ep100 | ours | 48.56 | 64.47 |
| paper suite | ps_csb_e6_s44 |  |  | last.pt @ep100 | ours | 46.76 | 62.58 |
| paper suite | ps_csb_e6_s45 |  |  | last.pt @ep100 | ours | 46.71 | 61.64 |
| paper suite | ps_csb_e6_s46 |  |  | last.pt @ep100 | ours | 47.62 | 64.09 |
| paper suite | ps_csb_g2 |  |  | last.pt @ep100 | ours | 47.83 | 63.10 |
| paper suite | ps_csb_g2_s43 |  |  | last.pt @ep100 | ours | 46.18 | 62.24 |
| paper suite | ps_csb_g2_s44 |  |  | last.pt @ep100 | ours | 47.05 | 62.41 |
| paper suite | ps_csb_g2_s45 |  |  | last.pt @ep100 | ours | 41.30 | 55.54 |
| paper suite | ps_csb_g2_s46 |  |  | last.pt @ep100 | ours | 48.51 | 63.34 |
| paper suite | ps_csb_r50 |  |  | last.pt @ep100 | ours | 46.65 | 61.17 |
| paper suite | ps_csb_r50_s43 |  |  | last.pt @ep100 | ours | 45.18 | 60.31 |
| paper suite | ps_csb_r50_s44 |  |  | last.pt @ep100 | ours | 46.95 | 61.76 |
| paper suite | ps_csb_r50_s45 |  |  | last.pt @ep100 | ours | 46.75 | 61.14 |
| paper suite | ps_csb_r50_s46 |  |  | last.pt @ep100 | ours | 47.64 | 61.89 |

Development runs are indexed read-only from outputs/logs (EXISTING_RESULTS.md); paper-suite runs from outputs/paper_suite/test.

## Appendix: pre-registration (verbatim copy of `outputs/paper_suite/PREREGISTRATION.md`)

The text below is frozen, so it keeps the internal names. In the paper: G2 = LiteEL-Seg, final_e6 = LiteEL-Seg-S32, final_r50 =
DeepLabV3+ ResNet-50, B1 = LR-ASPP MobileNetV3-L, B2 = SegFormer-B0, B3 = U-Net ResNet-18, B4 = DeepLabV3+ MobileNetV2.

## Pre-registration: LiteEL-Seg paper suite (EAAI)

- **Written:** 2026-11-01, before any training in this suite.
- **Status:** frozen. Any change goes in the **Amendments** section at the end, with the date and the reason. The text above that section is never edited.

### 0. Scope and invariants

**Environment.** Conda env `c2f-seg`, `deterministic=false`, RTX 5060 Ti 16 GB. `Dataset/` is never modified.

**Existing artefacts.** No existing run, config, checkpoint, log or report is modified, moved or retrained. Specifically:
- Everything new goes into new configs (`configs/train/ps_*.yaml`, `configs/model/ps_*.yaml`), new run names (prefix `ps_`) and `outputs/paper_suite/`.
- Phase-1 and Phase-3 runs reuse an existing config unchanged and differ only in `seed` and `run_name`.

**Code changes.** Shared code changes are optional config keys with unchanged defaults. The full test suite is rerun after every code change.

**Execution.**
- One GPU job at a time, in one separate terminal window.
- Every training run uses `--resume --no-test`.
- `outputs/paper_suite/PROGRESS.md` is updated after every run.

**Test split.**
- The official TEST split is never used for any decision. It is evaluated once per phase, after all training in that phase is complete.
- Selection decisions use the official VAL split only (`outputs/splits/val.csv`, 975 cells).

### 1. Fair recipe ("final recipe")

The final recipe is `configs/train/final_e6.yaml`, the same as `final_r50.yaml` and `mnv3_os16_aspp.yaml` with only the model swapped:
- full official train split (8,587 cells)
- short side 448, multi-scale 0.6–1.5, 416 crop, flips / rot90 / jitter
- inverse-sqrt class weights capped at 3× (crack, contact) and 10× (interconnect, corrosion) background
- CE + Dice + background OHEM 0.5 (top 20 %)
- AdamW lr 1e-3, wd 1e-2, 5-epoch warm-up + cosine, bf16, batch 16, 100 epochs, EMA 0.999
- `last.pt` (EMA weights), inference at short side 448

**Baselines** use this train config byte-for-byte except `run_name` and `model_config`.
- The only permitted per-model exception is batch size, if a model does not fit in 16 GB at batch 16. In that case it uses gradient accumulation to an effective batch of 16, and this is recorded as an amendment.
- No per-baseline hyper-parameter tuning.

### 2. Our protocol (headline metric)

- Official UCF-EL test split (2,289 cells).
- Dataset-level confusion matrix at native mask resolution, ignore = 128, background counted as a class.
- **Primary endpoint: mIoU_4**, the mean IoU of crack, contact, interconnect and corrosion, on the test split, `last.pt`.
- **Secondary:** mIoU_5, and per-class IoU / precision / recall / F1.
- The PV-S3 protocol (background pixels removed from loss and metric) is reported only in the PV-S3 tables (T2, T3, and the PV-S3 columns of T7).

### 3. Runs

Seeds for the main comparison are **42, 43, 44, 45, 46**. Existing seeds 42–44 are reused, never retrained.

#### Phase 1: extra seeds, final recipe (6 new runs)

| Model | Existing (reused) | New runs | Config (unchanged) |
|---|---|---|---|
| G2 `mnv3_os16_aspp` | s42, s43, s44 | `mnv3_os16_aspp_s45`, `_s46` | `configs/train/mnv3_os16_aspp.yaml` |
| final_e6 | s42, s43, s44 | `final_e6_s45`, `_s46` | `configs/train/final_e6.yaml` |
| final_r50 | s42, s43, s44 | `final_r50_s45`, `_s46` | `configs/train/final_r50.yaml` |

These six runs keep the original run-name pattern so they line up with seeds 42–44. Like every new run in this suite, they write to `outputs/paper_suite/checkpoints/<run>` and `outputs/paper_suite/logs/<run>`, set with `--set paths.checkpoints_dir=… paths.logs_dir=…`. Nothing under `outputs/checkpoints` or `outputs/logs` is touched.

#### Phase 2: lightweight baselines, final recipe (25 runs, plus 25 for B5 if installable)

| ID | Model | Implementation | Pre-training | Runs |
|---|---|---|---|---|
| B1 | LR-ASPP MobileNetV3-Large | `torchvision.models.segmentation.lraspp_mobilenet_v3_large(weights=None, weights_backbone=IMAGENET1K_V1, num_classes=5)` | ImageNet backbone | `ps_b1_lraspp{,_s43..._s46}` |
| B2 | SegFormer-B0 | smp `Segformer(encoder_name="mit_b0")` | ImageNet (smp weights) | `ps_b2_segformer_b0{…}` |
| B3 | U-Net ResNet-18 | smp `Unet(encoder_name="resnet18")` | ImageNet | `ps_b3_unet_r18{…}` |
| B4 | DeepLabV3+ MobileNetV2 | smp `DeepLabV3Plus(encoder_name="mobilenet_v2")` | ImageNet | `ps_b4_dlv3p_mnv2{…}` |
| B5 | PV-MambaSeg | official code (github.com/Taraseu/PV-MambaSeg), wrapped to our trainer | as in the official code | `ps_b5_pvmambaseg{…}` |

- Params, GFLOPs@448 and bs32 fp16 throughput are measured and recorded for every baseline before its training.
- **B5 is conditional.** It runs only if `mamba_ssm` / Triton can be installed natively on Windows, or under WSL2. If neither works, B5 is skipped and the exact reason is documented. That counts as a documented outcome, not an amendment.

#### Phase 3: PV-S3-protocol table

All runs use the recipe of `configs/train/e7_pvs3_protocol.yaml`: PV-S3 split, background ignored, 224 crops at 0.5–2.0 × 299, SGD 1e-2 poly, 30 epochs, last epoch. Models are scored with the PV-S3 metric on the PV-S3 evaluation list (2,202 cells).

| Model | Existing | New runs |
|---|---|---|
| final_e6 network (e7) | s42 (`e7_pvs3_protocol`) | `e7_pvs3_protocol_s43` … `_s46` (4) |
| G2 | s42–s44 (`g2_pvs3_protocol*`) | `g2_pvs3_protocol_s45`, `_s46` (2) |
| best two Phase-2 baselines | – | `ps_<id>_pvs3{,_s43…_s46}` (10) |

- **Selecting the two baselines.** The "best two" are the two baselines with the highest **mean VAL mIoU_4** over their 5 seeds. That is the `last.pt` EMA validation value at epoch 100, as logged by the trainer. Ties are broken by fewer GFLOPs.
- **Faithfulness check.** The official PV-S3 code (`external/PV-S3`) is run in a separate conda env (`pvs3`, never `c2f-seg`), fully supervised, on UCF-EL masks converted to its format. Its score under its own metric is reported as is, with every adaptation listed. Where background is excluded from the loss and from the metric is quoted with file and line.

#### Phase 4: second dataset (CSB)

- **Data.** CSB from github.com/TheMakiran/BenchmarkELimages goes into `external_data/CSB/`.
- **Classes.** crack, gridline, inactive (the three used by PV-S3), plus background. All other labels are mapped to background, and unlabeled pixels (if any) to ignore = 128.
- **Split.**
  - The benchmark's own train / val / test split is used if it has one.
  - Otherwise: a fixed split with seed 0, grouped by module when module IDs are available, 70 / 15 / 15 by image count.
  - The split is written to `outputs/paper_suite/csb_splits/` and frozen before any CSB training.
- **Models.** G2, final_e6, final_r50 and the same two baselines selected in Phase 3. Seeds 42–46, giving 25 runs named `ps_csb_<model>{,_s43…_s46}`.
- **Recipe.** The final recipe with only `num_classes` (4) and the class-weight cap vector changed: background 1, crack 3, gridline 3, inactive 10. Resolution and crops are scaled to keep the same short-side 448 if the images allow; otherwise the deviation is recorded as an amendment.
- **Reported.** Our protocol (mIoU over the 3 defect classes, background counted) and the PV-S3 metric on the same predictions.
- **Optional:** PSCDE, only if it can be downloaded publicly. It is not part of the confirmatory analysis.

### 4. Statistical analysis (fixed)

Unless noted, statistics are on the primary endpoint (test mIoU_4, our protocol). The unit of replication is the training seed (n = 5).

1. **Descriptive:** mean, sample std (ddof = 1), and 95 % CI = mean ± t(0.975, n−1) · std / √n.
2. **Bootstrap CI over test images** (1,000 resamples, numpy seed 0):
   - Per-image confusion matrices are summed over a resample of the 2,289 test cells drawn with replacement.
   - The same resample is applied to every seed, and the seed-mean mIoU_4 is recorded.
   - Percentile 2.5 / 97.5 gives the CI. The same is done per class.
3. **Equivalence (TOST)** for G2 vs final_r50 and final_e6 vs final_r50:
   - Pre-registered margin **Δ = ±2.0 mIoU_4 points**.
   - Welch-type TOST (unequal variances, Welch–Satterthwaite df) at α = 0.05, i.e. the 90 % CI of the difference inside (−2, +2).
   - Also reported: the smallest symmetric margin at which equivalence would be declared, = max(|90 % CI bounds|).
   - A paired-by-seed TOST is reported as supplementary.
4. **Difference tests vs final_r50** for every other model in T4:
   - Welch's t-test (two-sided) and the paired-by-seed t-test (same seed number).
   - Holm–Bonferroni correction across all comparisons within each table, applied separately to the Welch family and the paired family.
5. **Per-class** IoU (and P / R for interconnect and corrosion) with seed t-CIs and bootstrap CIs.
6. **No outlier removal and no seed selection.** Every trained seed is reported.
7. **PV-S3 table (T2):** mean ± std over 5 seeds. Published numbers are cited as single values and are not tested statistically, because their seeds and variance are unknown.

### 5. Efficiency (Phase 6)

Measured for G2, final_e6, final_r50 and every baseline:

| Metric | How it is measured |
|---|---|
| Params | – |
| GFLOPs@448 | 2 × MACs from `thop` at 1×3×448×448 (thop does not count some functional ops; stated in the table) |
| Model file size | MB of fp32 `state_dict` |
| Peak inference memory | `torch.cuda.max_memory_allocated`, batch 1 and batch 32 |
| GPU latency | batch 1, fp32 and fp16 autocast, 448², 50 warm-up + 200 timed iterations, median |
| GPU throughput | bs32 fp16 |
| CPU latency | batch 1, ONNX Runtime (CPUExecutionProvider, all threads, Ryzen 7 7700), opset 17, median of 100 |

The ONNX export is verified by the max absolute difference of the logits against PyTorch fp32 on 5 test images.

### 6. Outputs

- **Tables** T1–T8 (Markdown and LaTeX booktabs): `outputs/paper_suite/tables/`.
- **Figures** 1–8 (PNG 300 dpi and PDF): `outputs/paper_suite/figures/`.
  - The qualitative grid uses a seeded draw (seed 0), 2 cells per class from the test split.
  - It uses the seed-42 models; no cell is chosen by looking at predictions.
- **Release folder:** `release/`, made by copying only.
- **Final report:** `outputs/paper_suite/PAPER_FINAL_REPORT.md`.

### Amendments

All of these were made on 2026-11-01, before any run they affect was trained.

#### A1. CSB version and split

The benchmark repository holds three labelled versions:
- `dataset_20211104`, the 24-class original;
- `dataset_20220723`;
- `dataset_20221008`.

**Decision.** Use `dataset_20221008`, the latest version and the one described in Pratt et al. 2023. Its official `train` / `val` / `test` folders are used as given:
- 2,212 train images, which are 553 originals plus the dataset's own flip / mirror / rotate copies;
- 70 val images;
- 72 test images;
- all 512 × 512.

**Module grouping.** The official split is by cell, not by module:
- 36 of the 72 test cells come from modules that also appear in train;
- no test cell appears in train.

This is reported as a limitation. Under section 3 the official split takes precedence, so no module-grouped re-split is made.

**Label mapping**, as pre-registered: crack = 14, gridline = 15, inactive = 11, everything else = background. Results are in `outputs/paper_suite/csb_splits/split_summary.json`.

#### A2. Headline metric on CSB

On CSB the headline metric is the mean IoU over the 3 defect classes ("mIoU_3"). The code key `mIoU_4` means "mean over classes 1..K−1" and holds this value.

#### A3. Class-weight cache for CSB

CSB runs write their class-weight cache to `outputs/paper_suite/class_weights.json`, via the new optional key `loss.class_weights.cache_path`. This keeps the shared `outputs/class_weights.json` untouched.

#### A4. B5 PV-MambaSeg skipped

The official repository does not contain the proposed model. The documented outcome is in `outputs/paper_suite/skipped/ps_b5_pvmambaseg.txt`.

#### A5. Official PV-S3 code run

The released code has no working fully supervised path:
- mode `sup` crashes at `train.py:218` and `train.py:253`;
- `EntireModel.forward` always needs unlabelled data.

The closest unmodified run is therefore their trainer with all training labels (8,931 cells with UCF masks) and `--unsup_weight 0`. That gives supervised cross-entropy with ignore_index 0, plus their two EMA teachers.

Further settings:
- lr 0.01 (their config value), 30 epochs, batch 16, their single fixed seed (42, `main.py:52-54`);
- their backbone weights, from the Google Drive link in their README;
- masks: 128 → 0.

The run is documented in `outputs/paper_suite/pvs3_official/`.

#### A6. ONNX check

The ONNX export uses a fixed 1×3×448×448 input (opset 17). The PyTorch / ONNX max-abs-diff check uses 5 test images resized to short side 448 and centre-cropped to 448 × 448. The first 5 rows of the test split are used; there is no selection.

#### A7. Official PV-S3 run: pinned memory off (added 2026-11-04, before any result of that run existed)

**Problem.** The official run (A5) crashed twice, deterministically, at iteration 360 of 559 in epoch 1, with `RuntimeError: CUDA error: out of memory` raised in the DataLoader's pin-memory thread. GPU memory stayed flat at about 4.5 GB of 16 GB during the run.

**Cause.**
- Their trainer iterates `zip(cycle(self.supervised_loader), self.unsupervised_loader)` (`train.py:202`).
- `itertools.cycle` keeps every batch it yields from the first pass.
- `BaseDataLoader` sets `pin_memory: True` (`Base/base_dataloader.py:22`).
- So all first-pass batches stay in page-locked host memory, and the Windows pinned-memory limit is reached at batch 360.

**Change.** One line in the workspace copy: `Base/base_dataloader.py:22` `'pin_memory': True` → `False`, marked with a comment.

**Effect on results.** None. Pinning only changes how fast host-to-GPU copies run, not the values copied, the sampling or the training. No other file of their code is changed.
