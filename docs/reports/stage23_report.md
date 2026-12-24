# Stage 2 / Stage 3 v2 Ablation Report

> **Development report, kept for transparency; not a source for paper claims.** Model names follow the paper: LiteEL-Seg
> (`mnv3_os16_aspp`), LiteEL-Seg-S32 (`final_e6`), DeepLabV3+ ResNet-50 (`final_r50`). "LiteEL-Seg" with another encoder
> or decoder means an earlier prototype. Results here use at most 3 seeds and are superseded by the 5-seed results in `CLAIMS.md`:
> LiteEL-Seg 52.97 ± 1.29, LiteEL-Seg-S32 51.75 ± 1.43, DeepLabV3+ ResNet-50 53.88 ± 1.06 mIoU_4. LiteEL-Seg vs
> DeepLabV3+ ResNet-50: not significantly different (Holm p = 0.51), not proven equivalent at ±2 points (TOST p = 0.093).

- **Date:** 2026-10-25
- **Environment:** conda env `c2f-seg`, `deterministic=false`. `Dataset/` was not modified.
- **Runs:**
  - `stage2_structure_v2`, then `stage3_full_v2`
  - trained one at a time in one separate window (`scripts/run_stage23_v2.ps1`, always `--resume`)
  - no crashes, and no other training job ran at the same time

**Setup shared by both runs** (the `stage1_base_v2` fixes from `diagnosis_report.md`):
- inference at short side 299 for val and test; metrics at native mask resolution
- multi-scale training (short side 0.6–1.5 × 299, then the 288 crop)
- patience 30, max 200; `last.pt` saved every epoch
- monitor: 5-epoch smoothed mean IoU of **crack + contact**
  - Note: `stage1_base_v2` was monitored on crack + contact + interconnect, so its best.pt is not selected the same way. The last.pt rows are the cleaner comparison.

**Evaluation:**
- best.pt and last.pt of every run on the **official UCF-EL test split** (2,289 cells)
- EMA weights
- **our protocol** as the headline (dataset-level IoU, background counted, ignore = 128)
- the **PV-S3 protocol** (background pixels ignored, see `protocol_report.md`) as a secondary column
- both are written to `test_results.json` / `test_results_last.json`

---

## 1. Ablation table (official test split)

| Model | ckpt | epoch | Params (M) | GFLOPs @288 | FPS bs1 fp32 | img/s bs32 fp16 | **Ours mIoU_4** | crack | contact | interconnect | corrosion | ours mIoU_5 | **PV-S3 mIoU_4** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage1_base_v2 | best.pt | 22 | 1.46 | 0.85 | 192 | 3,520 | 43.71 | 63.1 | 44.5 | 10.0 | 57.2 | 54.12 | 61.01 |
| stage1_base_v2 | last.pt | 52 | 1.46 | 0.85 | 201 | 4,291 | **46.39** | 63.2 | 46.3 | 16.5 | 59.5 | 56.23 | 68.79 |
| stage2_structure_v2 | best.pt | 70 | 1.59 | 0.97 | 151 | 2,882 | 43.65 | 63.4 | 47.0 | 17.1 | 47.2 | 54.04 | **72.06** |
| stage2_structure_v2 | last.pt | 100 | 1.59 | 0.97 | 147 | 2,790 | 44.49 | 62.9 | 48.3 | 13.8 | 53.0 | 54.72 | 68.17 |
| stage3_full_v2 | best.pt | 111 | 1.59 | 0.97 | 152 | 2,882 | 42.30 | 62.5 | 48.5 | 5.0 | 53.1 | 52.83 | 67.81 |
| stage3_full_v2 | last.pt | 141 | 1.59 | 0.97 | 151 | 2,876 | 42.12 | 62.8 | **48.9** | 4.8 | 52.0 | 52.70 | 66.80 |
| *Reference: DeepLabV3+ ResNet-50* | best.pt | 48 | 26.68 | 23.37 | 199 | 619 | **46.41** | **67.1** | **49.8** | 15.1 | 53.6 | 56.37 | 66.92 |

**Notes on the columns:**
- Per-class columns are our-protocol IoU.
- PV-S3-protocol per-class IoU (crack / contact / interconnect / corrosion):
  - stage 1 last: 78.6 / 61.2 / 57.8 / 77.5
  - stage 2 best: 80.0 / 62.9 / 56.8 / 88.6
  - stage 3 last: 87.7 / 64.6 / 26.2 / 88.7
  - DeepLabV3+ ResNet-50: 80.3 / 66.1 / 26.4 / 94.9
- Params are inference parameters. Stage 3's edge head and auxiliary heads are training-only, so stage 3 has the same inference model as stage 2.
- FPS and throughput are measured at the end of each run on 1×3×288×288 (bs1 fp32) and bs32 fp16 autocast. Repeated measurements of the same model vary by about 5–20% (stage 1: 192 vs 201 FPS, 3,520 vs 4,291 img/s), so only the large gaps are meaningful.

**Supporting files:**
- the table is built by `python scripts/ablation_table.py`
- precision/recall come from the same JSON files
- curves: `outputs/figures/diagnosis/dynamics_{stage1_base,stage2_structure,stage3_full}_v2.png`

### Precision / recall (our protocol, official test)

Classes are crack / contact / interconnect / corrosion.

| Model | ckpt | Precision | Recall | bg → crack FP px | bg → interconnect FP px |
|---|---|---|---|---|---|
| stage1_base_v2 | last | 75.1 / 61.5 / 18.6 / 71.5 | 79.9 / 65.3 / 58.6 / 78.1 | 3.25 M | 0.65 M |
| stage2_structure_v2 | last | 72.8 / 63.4 / 18.5 / 54.4 | 82.2 / 66.9 / 35.5 / 95.5 | 3.81 M | 0.40 M |
| stage3_full_v2 | last | **67.4** / 64.0 / **5.5** / 55.1 | **90.1** / 67.4 / 27.5 / 90.3 | **5.35 M** | **1.19 M** |
| DeepLabV3+ ResNet-50 | best | 79.2 / 63.3 / 26.1 / 54.9 | 81.5 / 70.0 / 26.5 / 95.7 | 2.60 M | 0.19 M |

## 2. How reliable the differences are

- **Corrosion and interconnect are dominated by checkpoint noise.**
  - The test set has only 12 corrosion and 44 interconnect images, and 71% of the interconnect pixels are in 39 large cells.
  - Between two checkpoints *of the same run*, interconnect moves by up to 6.5 points (stage 1: 10.0 → 16.5) and corrosion by up to 6 (stage 2: 47.2 → 53.0).
  - mIoU_4 differences of about 2 points between stages are therefore **not** significant on their own.
- **Crack and contact are the stable signal.** Mean of crack + contact:

  | Model | best | last |
  |---|---|---|
  | stage 1 | 53.8 | 54.8 |
  | stage 2 | 55.2 | 55.6 |
  | stage 3 | 55.5 | 55.9 |
  | DeepLabV3+ ResNet-50 | 58.5 | |

- **best.pt vs last.pt.** best.pt never beat last.pt clearly:
  - stage 1: −2.7
  - stage 2: −0.8
  - stage 3: +0.2

  The val split (975 cells, 30 modules) does not select checkpoints reliably.

## 3. What helped and what hurt

**Stage 2: strip convolution + coordinate attention + large-kernel context. Neutral to slightly positive.**
- **Contact:** +2.0 (46.3 → 48.3, last vs last; +2.5 best vs best). Both precision and recall rise slightly, the first consistent gain from the structure modules on the class with the most annotated cells.
- **Crack:** unchanged (63.2 → 62.9). Crack recall rises (79.9 → 82.2), but crack precision falls (75.1 → 72.8).
- **mIoU_4:** drops by 1.9 (46.39 → 44.49). This comes entirely from interconnect (16.5 → 13.8) and corrosion (59.5 → 53.0), which are within checkpoint noise (stage 2 best.pt has interconnect 17.1).
- **Cost:** +9% params, +14% GFLOPs, about −25% FPS at bs1 (≈195 → ≈150) and about −30% bs32 throughput. The depthwise large kernels are latency-heavy on GPU.
- **Verdict:** keep the context path for contact, but the cost/benefit is marginal.

**Stage 3: Skeleton Recall + boundary loss + deep supervision + interconnect/corrosion copy-paste + class-aware sampler. Hurts.**
- **Crack: recall up, precision down, IoU unchanged.**
  - Recall 82.2 → **90.1**; precision 72.8 → **67.4**; background→crack false positives +40% (3.81 M → 5.35 M px); crack IoU flat at 62.8.
  - This is what Skeleton Recall at weight 1.0 is expected to do: it rewards covering the crack centre-line and does not penalise thickening.
  - The PV-S3-protocol crack IoU jumps to 87.7 because that metric ignores the extra background false positives. **This is a measurement artefact, not a better model.**
- **Interconnect: collapses** (13.8 → 4.8).
  - Precision falls to **5.5%** and background→interconnect false positives triple (0.40 M → 1.19 M px). The val curve shows it throughout training (val interconnect 5–10 vs 13–18 for stage 2).
  - Copy-paste puts interconnect labels *on busbars* in cells that have normal busbars, and the sampler shows those images about 4× more often. The model learns "busbar = interconnect", the same confusion `diagnosis_report.md` found.
  - This is my interpretation of the error pattern. The losses and the rare-class data tools were not ablated separately.
- **Corrosion:** unchanged (53.0 → 52.0, last vs last). Copy-paste and oversampling did not help it either. Val corrosion was close to 0 for most of training, so those pasted examples do not transfer to the val modules.
- **Contact:** +0.6 (48.3 → 48.9), within noise.
- **Cost:** no inference cost (same deployed network), but training is about 30% slower per epoch (49 s vs 38 s).

**Overall.**
- The best LiteEL-Seg model is still `stage1_base_v2` last.pt: **46.39** (one run), close to the single DeepLabV3+ ResNet-50 run (46.41), with 18× fewer parameters, 27× fewer GFLOPs and about 7× the bs32 throughput.
- The stage 2 and 3 additions slightly improve crack + contact (+0.8 / +1.1 points on the crack + contact mean). They lose mIoU_4 through interconnect (and, in stage 3, crack precision).
- DeepLabV3+ ResNet-50 is still ahead on the stable classes (crack 67.1, contact 49.8) because it has **better precision**: background→crack false positives are 2.6 M vs 3.3–5.4 M for our models.

## 4. Recommended next improvement

**Ranked by expected value:**

1. **Split stage 3 into a loss part and a data part,** and fix the precision of each.
   - **`stage3a`** = stage 2 + boundary + deep supervision + Skeleton Recall at **weight 0.2–0.3**, with **no copy-paste and no sampler**. This tests whether the losses help once the interconnect damage is removed.
   - **`stage3b`** = `stage3a` + copy-paste for **corrosion only**, no interconnect pastes. Interconnect pasting on busbars is the likely cause of the collapse.
2. **Attack background false positives, the error that separates us from DeepLabV3+ ResNet-50.** All our models lose crack precision to dark cell borders and busbars (`diagnosis_report.md` §5).
   - Add a background hard-negative term, e.g. OHEM on background or a lower effective-number weight for interconnect/corrosion, which are currently 13–21× background.
   - Add border/black-padding augmentation for the dark edge bands.
   - Monitor crack precision alongside IoU.
3. **Model selection.**
   - The val split cannot separate checkpoints: last.pt ≥ best.pt in 2 of 3 runs.
   - Use **last.pt, or the average of the last 5–10 EMA checkpoints**, as the reported model.
   - Train to a fixed budget (for example 100 epochs) instead of early-stopping on a 975-cell val set.
   - Report mean ± std over 2–3 seeds for the final table, because interconnect and corrosion alone move mIoU_4 by ±2 points.
4. **Only then consider capacity.**
   - The remaining gap to DeepLabV3+ ResNet-50 on crack (−3.9) and contact (−1.5) may need a slightly larger encoder (e.g. `mobilenetv4_conv_medium`) rather than more decoder modules.
   - Stage 2's modules cost 25% of the FPS for +2 contact.

## 5. Files added or changed

**New files:**
- configs: `configs/train/stage2_structure_v2.yaml`, `configs/train/stage3_full_v2.yaml`
- runner: `scripts/run_stage23_v2.ps1`
- table builder: `scripts/ablation_table.py`

**Changed files:**
- `src/engine/trainer.py`: `eval.test_last` also tests last.pt → `test_results_last.json`
- `scripts/evaluate.py`: `--tag` (used for `stage1_base_v2/test_results_last.json`)

**Outputs:**
- `outputs/logs/{stage2_structure_v2,stage3_full_v2}/` (metrics.csv, logs, `test_results.json`, `test_results_last.json`)
- `outputs/checkpoints/…/{best,last}.pt`
- dynamics figures in `outputs/figures/diagnosis/`
