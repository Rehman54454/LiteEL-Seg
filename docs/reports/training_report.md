# Training Report: LiteEL-Seg Losses, Augmentation and Training Engine

- **Dates:** 2026-10-24/25
- **Environment:** conda env `c2f-seg`, torch 2.8.0+cu128, RTX 5060 Ti 16 GB, Ryzen 7 7700 (8 cores / 16 threads)
- **Default model:** LiteEL-Seg with `mobilenetv4_conv_small`
- **Scope:** losses, augmentation and the training engine. **The long training run was not started.** No packages were installed in this step; scikit-image 0.19.3 and tensorboard 2.21.0 were already in the env.

---

## 1. How to train, resume and evaluate

```powershell
conda activate c2f-seg
cd .

# train one ablation stage (each has its own run_name / folders)
python scripts/train.py --config configs/train/stage1_base.yaml
python scripts/train.py --config configs/train/stage2_structure.yaml
python scripts/train.py --config configs/train/stage3_full.yaml

# resume after a crash, power cut or Ctrl+C: same command + --resume
python scripts/train.py --config configs/train/stage3_full.yaml --resume

# re-evaluate best.pt on TEST (native resolution, EMA weights); optional flip TTA
python scripts/evaluate.py --config configs/train/stage3_full.yaml [--tta]

# overrides without editing YAML
python scripts/train.py --config configs/train/stage3_full.yaml --set run_name=s3_lr5e-4 train.lr=5e-4

# live curves
tensorboard --logdir outputs/logs
```

| Output | Location |
|---|---|
| Checkpoints | `outputs/checkpoints/<run_name>/epoch_XXXX.pt` (the 5 most recent) + `best.pt` (never deleted) |
| Per-epoch metrics | `outputs/logs/<run_name>/metrics.csv` |
| TensorBoard | `outputs/logs/<run_name>/tb/` |
| Text log | `outputs/logs/<run_name>/train_<run_name>_<timestamp>.log` |
| Final test | `outputs/logs/<run_name>/test_results.json` (written automatically when training ends) |
| Class weights cache | `outputs/class_weights.json` |

**Resume behaviour:**
- `--resume` loads the newest `epoch_XXXX.pt`. If there is none, training starts fresh.
- The run then continues at the next epoch with exactly the same LR, scheduler step, optimizer and AMP state, EMA, early-stopping counter, smoothing history, best metric and RNG states.
- Data order and augmentations are tied to (seed, epoch, sample), so a resumed run sees exactly the same samples (§5).
- If the run had already early-stopped or reached `max_epochs`, `--resume` skips training and only runs the test evaluation.
- Checkpoints are written atomically: `torch.save` to `*.tmp`, then fsync, then `os.replace`. A power cut can at worst lose the epoch that was being written; it never corrupts the latest file.

## 2. What was built

| Area | Files | What it does |
|---|---|---|
| Losses | `src/losses/ce.py` | CE with `ignore_index=128` and optional class weights. Written as a one-hot weighted mean that equals `F.cross_entropy` but is deterministic on CUDA (see §5). |
| | `class_weights.py` | Weights computed from `train.csv` pixel counts: `inverse_freq`, `inverse_sqrt_freq` or `effective_number` (Cui et al. 2019). Normalised to mean 1, capped, and cached. |
| | `dice.py` | Multi-class soft Dice over the whole batch. Ignores 128, excludes background by default, and averages only over classes present in the batch. |
| | `focal.py` | Focal loss (γ=2, optional class weights, ignores 128). Off by default. |
| | `skeleton_recall.py` | Skeleton Recall (Kirchhoff et al., ECCV 2024) for **crack**. The skeleton is computed on the **CPU** in the dataset workers (`skimage.skeletonize`), dilated once with a 3×3 cross into a tube about 3 px wide, and clipped to the crack mask. Loss = 1 − soft recall of P(crack) on the tube, excluding ignore pixels. |
| | `boundary.py` | Edge head target = morphological gradient of the label map (3×3 dilation ≠ erosion). Pixels whose window touches 128 are ignored. Loss = BCE + binary Dice. |
| | `combined.py` | Weighted sum from config. Deep-supervision outputs get CE + Dice × 0.4 each. Every term is logged. |
| Augmentation | `src/data/copy_paste.py` | Copy-paste of interconnect (3) and corrosion (4) from other training images (details below). |
| Sampling | `src/data/dataset.py` | `EpochSeededSampler`: shuffle, or class-aware weighted sampling with replacement (images with class 3/4 get weight 5, raising their share from 2.5% to about 11% of draws). Yields (index, per-sample seed). |
| Engine | `src/engine/trainer.py`, `ema.py`, `checkpoint.py`, `scheduler.py`, `evaluator.py` | AdamW, per-iteration warm-up + cosine LR, bf16 AMP, grad clipping, EMA, validation at native resolution with optional flip TTA, smoothed-metric early stopping, checkpoint rotation, exact resume, CSV/TensorBoard logging, final test report. |
| Scripts | `scripts/train.py`, `scripts/evaluate.py` | Command-line entry points. |
| Configs | `configs/train/stage{1_base,2_structure,3_full}.yaml` | Each sets a `run_name` and points to its `configs/model/*.yaml`. Merge order: `default.yaml` ← train config ← model config ← `--set` overrides. |

**Copy-paste details** (example figure: `outputs/figures/copy_paste_examples.png`):
1. A random training image containing class 3 or 4 is picked. The source bank is always the full train split, even when training on a debug subset.
2. The source is resized to the target cell's size, so the defect keeps its relative position.
3. It is shifted vertically to line up its busbars with the target's, using the best cross-correlation of row-mean intensity profiles (busbars appear as dark rows).
4. It is shifted randomly by up to ±5% along the busbars (x), and mirrored with p = 0.5.
5. Its brightness is scaled to the target's median.
6. Only that class's pixels are written: the image pixels are replaced and the mask is set to 3 or 4.

Stage 3 uses p = 0.5 and up to 2 pastes. Masks stay within {0..4, 128}, which the unit tests check.

**Stage differences** (all stages also use the base augmentation from `default.yaml`: resize to 299, random 288 crop, horizontal/vertical flips, rot90, brightness/contrast jitter):

| | Stage 1 | Stage 2 | Stage 3 |
|---|---|---|---|
| Model | base | + strip, coord-att, LS context | + edge head, deep supervision |
| CE (ENS-weighted) + Dice | 1.0 + 1.0 | 1.0 + 1.0 | 1.0 + 1.0 |
| Skeleton Recall (crack) | – | – | 1.0 |
| Boundary (BCE + Dice) | – | – | 0.5 |
| Deep supervision (per aux) | – | – | 0.4 |
| Copy-paste (classes 3, 4) | – | – | p = 0.5, ≤ 2 pastes |
| Class-aware sampler | – | – | rare weight 5 |

## 3. Chosen hyperparameters and why

| Setting | Value | Reason |
|---|---|---|
| Batch size | **16** | Uses only 0.6–1.0 GB of 16 GB, so memory is not the limit. 16 gives 536 optimizer steps per epoch on 8,587 images, which matters with only 49 corrosion and 168 interconnect training images. It is also a comfortable size for BatchNorm. Larger batches would cut the number of steps without speeding up an already GPU-bound loop. If you change it, scale the LR by about √(bs/16). |
| Optimizer | AdamW, LR **1e-3**, betas (0.9, 0.999), weight decay **1e-2** (none on norm/bias) | A standard setting for lightweight CNN segmenters with a pretrained encoder and a randomly initialised decoder of about 0.3M parameters. Encoder LR multiplier is 1.0; it can be changed with `train.encoder_lr_mult`. |
| LR schedule | 5 warm-up epochs (linear, per iteration) → cosine to **1e-6** over 200 epochs | Warm-up keeps gradients from the random decoder from disturbing the pretrained encoder. Early stopping may end training before the cosine finishes. |
| AMP | **bf16** autocast | Native on Blackwell tensor cores, with fp32's exponent range, so there is no overflow and no loss scaling (GradScaler is off). All losses are computed in fp32. `fp16` (with GradScaler) and `fp32` can be selected. |
| Gradient clipping | global norm 1.0 | Guards against spikes from the Dice and Skeleton Recall terms on batches with few positive pixels. |
| EMA | decay 0.999, warm-up `min(d, (1+n)/(10+n))` | About a 1,000-step (≈2-epoch) averaging horizon. Validation and test always use the EMA weights. |
| Class weights | effective number, β = 1−1e-7 → **[0.134, 0.135, 0.159, 1.795, 2.777]** (bg, crack, contact, interconnect, corrosion) | Boosts only the truly rare classes (about 13× and 21× background) without the instability of inverse frequency, which would be around 1,600× for corrosion. Pixel counts are in `outputs/class_weights.json`. |
| Validation | every epoch, **native resolution**, batch 1, EMA, bf16; TTA off (`eval.tta_flip`) | As requested. Takes 15–17 s per epoch. |
| Monitored metric | mean val mIoU_4 over the **last 3 epochs** | Val has only 6 corrosion images. Raw and smoothed values are both logged; best.pt holds the weights of the last epoch in the best window. |
| Early stopping | patience **30**, min_delta 0, max **200** epochs | As requested. |
| Checkpoints | keep **5** most recent + `best.pt` | As requested. Each file is about 26 MB. |
| Workers | 8, `persistent_workers`, `pin_memory`, `prefetch_factor` 4 | Measured data-wait is about 0.2 s per epoch, so the loader is not a bottleneck. |
| Determinism | **on** (`train.deterministic: true`) | Bit-exact reruns and resumes (§5). Costs 2.2× speed on stage 3; see §6. |

## 4. Checks run

### 4.1 Unit tests
Command: `python -m pytest tests -q`. Result: **64 passed in 6.4 s**. This is the 43 earlier tests plus **21 new**.

`tests/test_losses.py` (14 tests):
- **CE:** equals CE over the valid pixels only; an all-128 target gives 0 and is still differentiable; class weights are applied.
- **Class weights:** inverse-frequency values match hand computation; effective-number weights increase for rarer classes, average 1, and are cached.
- **Dice:**
  - A perfect prediction gives about 0; a wrong one gives more than 0.95.
  - Logits at ignored pixels don't change the loss.
  - Background is excluded by default; the hand-computed case is 0.5.
- **Focal:** with γ = 0 it equals CE; γ = 2 gives a smaller loss; all-ignored gives 0.
- **Skeleton Recall:**
  - The tube is thin, binary and lies inside the crack mask.
  - A crack that is predicted gives about 0; a missed one gives more than 0.95; no crack in the batch gives 0.
  - Ignored pixels are excluded.
- **Boundary:**
  - Square-mask edges are at the right places, the interior has no edges, and the area next to 128 is invalid.
  - Correct edge logits give a low loss and inverted ones a high loss; all-ignored gives 0.
- **Combined:** the total equals the weighted sum, and terms whose outputs are missing are skipped.

`tests/test_training_utils.py` (7 tests):
- **Copy-paste on synthetic data:** 50 trials with p = 1. Mask values stay ⊆ {0..4, 128}, only 3 or 4 are written, and the image is unchanged outside the pasted region.
- **Copy-paste with p = 0:** the input is returned unchanged.
- **Copy-paste and skeleton on real training data:** values stay valid, rare classes appear, and the skeleton tube stays inside the crack mask.
- **Seeded augmentation:** the same (idx, seed) gives identical tensors whatever the global RNG state.
- **Sampler:** the order is reproducible per epoch, and weighted sampling oversamples the rare-class images.
- **Checkpoints:** rotation keeps exactly the last 5 plus `best.pt`, with no `.tmp` files left behind.
- **LR schedule:** the warm-up and cosine values are correct.

### 4.2 Dry run: stage 3, 2 epochs, 320 training images, full val (975, native), then test
Command: `--set run_name=dry_stage3 train.subset=320 train.max_epochs=2 train.warmup_epochs=1`

```
run dry_stage3 | train 320 imgs (20 it/epoch, bs 16) | val 975 imgs (native) | amp bf16 | class weights [0.134, 0.135, 0.159, 1.795, 2.777]
ep 1/2 | lr 5.00e-05 | loss 6.2340 | val mIoU_4 1.20 (sm 1.20, best 1.20@1) mIoU_5 0.96 | ... | es 0/30 | 84s (incl. worker start-up) | mem 0.91GB *best*
ep 2/2 | lr 1.00e-03 | loss 5.3827 | val mIoU_4 1.25 (sm 1.22, best 1.22@2) mIoU_5 7.57 | ... | es 0/30 | 21s | mem 0.91GB *best*
TEST (native, EMA, epoch 2): mIoU_4 1.47 | mIoU_5 8.29 | excl. overlap (2224 imgs): mIoU_4 1.52 mIoU_5 8.34
     | params 1.585M GMACs 0.486 GFLOPs 0.971 | FPS bs1 fp32 153 | bs32 fp16 2046 img/s
```

- **Checkpoints written:** `epoch_0001.pt`, `epoch_0002.pt`, `best.pt`.
- **Test results:** `outputs/logs/dry_stage3/test_results.json` contains:
  - mIoU_4, mIoU_5, and per-class IoU/F1/precision/recall
  - the confusion matrix
  - the secondary test set that excludes the 65 overlapping cells (2,224 images)
  - inference params, GMACs (thop) and GFLOPs (2 × MACs, plus torch's counter)
  - FPS at batch 1 in fp32, and batch-32 throughput in fp16 autocast
- **Scores:** near zero after 40 steps, as expected.

### 4.3 Kill-and-resume test
**Setup:** stage 3, 160 images, 100 val images, 8 epochs.

| Test | What happened | Result |
|---|---|---|
| (a) Clean stop | `--stop-after 3`, then `--resume` | `RESUMED from epoch_0003.pt \| completed epoch 3 -> next epoch 4 \| lr 9.330797e-04 \| best smoothed 0.0030 (epoch 3) \| es_counter 0 \| history [0.0027, 0.0029, 0.0034]` |
| (b) Hard kill | Process tree killed with `taskkill /T /F` 0.3 s after `epoch_0003.pt` appeared (during epoch 4), then `--resume` | Same line: resumed at **epoch 4** with the same LR, counters and history |
| Compared with an uninterrupted 8-epoch run | Every `metrics.csv` row for epochs 1–8 (LR, loss, raw and smoothed mIoU_4, es counter, best epoch) | **bit-identical in both (a) and (b)**; epoch-8 model and EMA weights `torch.equal` → **True / True** |
| Checkpoint folder afterwards | | `best.pt, epoch_0004.pt … epoch_0008.pt`: exactly the 5 most recent plus best |
| CSV after the kill | | Rows 1–3 only. Rows newer than the restored checkpoint are cut on resume, so there are no duplicates. |

An earlier attempt, killed a few seconds later during epoch 5, also resumed correctly at epoch 5.

### 4.4 Determinism fix found by the resume test
The first resume comparison showed small loss differences already in **epoch 1**, before any resume, so independent runs were not reproducible. Running the training step with warnings on identified the only non-deterministic CUDA op: `nll_loss2d` forward, the weighted CE reduction, which uses atomic adds.

I replaced it with an explicit one-hot weighted mean. Unit tests confirm it equals `F.cross_entropy`. After the change, two fresh runs are **bit-identical**, and so are resumed runs (§4.3).

## 5. Reproducibility design
- **Global seeding:** seed 42 everywhere, with `cudnn.deterministic` on, `cudnn.benchmark` off, `use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG` set.
- **Per-sample seeds:** the sampler runs in the main process and yields `(index, sample_seed)` from a generator seeded by (seed, epoch). Each worker re-seeds python/numpy with `sample_seed` before augmenting, which covers crop, flip, rot90, jitter and copy-paste. Augmentation is therefore the same regardless of worker count, persistent workers, or restarts.
- **Restored state:** checkpoints store and restore python, numpy, torch and CUDA RNG states (dropout uses the CUDA RNG).

## 6. GPU memory and time estimates (full train set, 8,587 images, batch 16, 536 iterations per epoch)

**Method:** steady-state epoch 2 of a 3,200-image (200-iteration) run per stage, with full native validation (975 images). Data-wait was about 0.2 s per epoch, so training is GPU-bound.

| Stage | Peak GPU memory (train) | s / iteration | Train per epoch | Val per epoch | **Epoch total** | **200 epochs** |
|---|---|---|---|---|---|---|
| stage1_base | 0.61 GB | 0.096 | ~51 s | ~15 s | **~66 s** | **~3.7 h** |
| stage2_structure | 0.67 GB | 0.112 | ~60 s | ~17 s | **~78 s** | **~4.3 h** |
| stage3_full | 1.00 GB | 0.174 | ~93 s | ~17 s | **~110 s** | **~6.1 h** |
| stage3_full, `train.deterministic=false` | ~1.0 GB | 0.078 | ~42 s | ~11 s | ~53 s | ~2.9 h |

- **All three stages:** about 14 h deterministic, or roughly half that with `deterministic=false`. Add about 1 minute per run for start-up and the final test.
- **Early stopping** (patience 30 on the smoothed metric) will probably end runs well before 200 epochs.
- **Speed vs reproducibility:** deterministic mode costs 2.2× on stage 3, mostly from deterministic depthwise-conv backward kernels. I kept it on because reproducibility and exact resume were explicit requirements. For quick exploratory runs, use `--set train.deterministic=false`; resume still restores every state, just not bit-exactly.

## 7. Notes and caveats
- **Copy-paste realism.** Busbar alignment fixed most misplaced pastes. Some interconnect annotations are wide rectangles, and cells with different busbar spacing can still produce off-ribbon pastes (panel 2 of `copy_paste_examples.png`). If stage 3 hurts interconnect IoU, try p = 0.3 or restrict sources to similar cell types.
- **Validation runs at batch 1 and native resolution** (15–17 s per epoch, about 15% of an epoch). A val subset without corrosion gives NaN for that class, which is excluded from the mean. The full val set has 6 corrosion images.
- **FPS and throughput in `test_results.json`** are measured with deterministic mode off (cuDNN autotune on): 153 FPS at bs1 fp32 and 2,046 img/s at bs32 fp16 for stage 3. They match `model_report.md`. Measuring with deterministic kernels gave a misleading 89 FPS; this has been fixed.
- **Evaluation repeatability.** Separate evaluations of the same checkpoint can differ by about 0.01 mIoU points when cuDNN picks different kernels (bf16). Report numbers from the automatic final evaluation or one fixed `evaluate.py` run.
- **What best.pt contains.** With smoothing, `best.pt` holds the weights from the *last* epoch of the best 3-epoch window, not necessarily the single best raw epoch.
- **Log files kept.** The scratch runs' logs remain in `outputs/logs/` (`dry_stage3`, `resume_*`, `det_*`, `time_*`). Only `dry_stage3` kept its checkpoints; the others were deleted to save about 1.2 GB.
