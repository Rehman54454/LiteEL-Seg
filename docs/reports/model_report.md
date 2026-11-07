# LiteEL-Seg Model Report

- **Date:** 2026-10-24
- **Environment:** conda env `c2f-seg`
  - torch 2.8.0+cu128, CUDA 12.8, cuDNN 9.10.2
  - **GPU:** NVIDIA GeForce RTX 5060 Ti (15.9 GB)
- **Scope:** model architecture and checks only. No real training has been run.

---

## 1. Packages installed in this step

| Package | Version |
|---|---|
| timm | **1.0.30** |
| segmentation_models_pytorch | **0.5.0** (imports cleanly with timm 1.0.30) |

pip also pulled in these dependencies:
- huggingface_hub 2.3.0
- safetensors 0.8.0
- hf-xet 1.7.0
- httpx2 2.14.0, httpcore2 2.14.0
- anyio 4.15.1
- click 8.5.0
- h11 0.16.0
- truststore 0.10.5

Pretrained weights download from the Hugging Face Hub into `~\.cache\huggingface`. huggingface_hub warns that Windows symlinks are unavailable; this only affects cache disk usage.

## 2. Encoders: exact timm names (timm 1.0.30)

All encoders run with `features_only=True` and `out_indices` chosen automatically for strides 4, 8, 16 and 32.

| Short name | timm name used (ImageNet-1k weights) | Channels at s4 / s8 / s16 / s32 | Encoder params |
|---|---|---|---|
| mobilenetv4_conv_small | `mobilenetv4_conv_small.e2400_r224_in1k` | 32 / 64 / 96 / 960 | 1.262 M |
| efficientvit_b0 (MIT, the "B" series) | `efficientvit_b0.r224_in1k` | 16 / 32 / 64 / 128 | 0.683 M |
| repvit_m0_9 | `repvit_m0_9.dist_450e_in1k` | 48 / 96 / 192 / 384 | 4.718 M |
| mobilenetv3_large_100 (extra reference) | `mobilenetv3_large_100.ra4_e3600_r224_in1k` | 24 / 40 / 112 / 960 | 2.972 M |

Other weight tags also exist:
- `mobilenetv4_conv_small.e1200_r224_in1k`
- `mobilenetv4_conv_small.e3600_r256_in1k`
- `repvit_m0_9.dist_300e_in1k`

**LSNet-T was skipped.** It is not in timm. Its core operator (SKA, `model/ska.py`) is a **Triton** kernel. Triton is not installed, and there is no official Triton build for Windows. The repo also pins `torch==2.4.1`, `timm==0.5.4` and `numpy==1.21.0`, all of which conflict with this env, so it could not be installed cleanly. Instead, `LightContextBlock` re-implements the LS-convolution idea in pure PyTorch:
- **Large-kernel perception:** a large depthwise convolution predicts small per-pixel kernels.
- **Small-kernel aggregation:** those 3×3 kernels are applied to each pixel's neighbourhood using `unfold`.

A unit test checks this against a naive per-pixel loop.

## 3. Architecture

```
input B×3×H×W (grayscale repeated to 3 ch; any H, W)
  │  pad bottom/right to a multiple of 32
  ▼
TimmEncoder (features_only)        s4 ─────────┐  s8 ───────┐  s16 ─────┐  s32
  │                                            │            │           │    │
LiteDecoder                         lat 1×1→48 │  lat →64   │  lat →96  │  lat 1×1→128
                                               │            │           │    │
                                               │            │           │  [LightContextBlock]  ← use_context
                                               │            │           │    │  LSConv(7×7 LKP + 3×3 dyn. SKA) + FFN
                                               │            │           ▼    ▼
                                               │            │   up16: [CoordAtt(skip)] ← use_coord_att
                                               │            │         cat(up(p32), skip) → 1×1 → refine
                                               │            ▼           │  refine = StripConvBlock ← use_strip
                                               │   up8: same            │           (dw 1×11 ‖ dw 11×1 ‖ dw 3×3 → 1×1, +res)
                                               ▼        │               │         else DWSepBlock (dw3×3 → 1×1, +res)
                                     up4: same          │               │
                                         │ d4 (s4, 48ch)│ d8 (64ch)     │ d16 (96ch)
                                         ▼              ▼               ▼
 SegHead (dw3×3, 1×1, drop, 1×1→5) ─► "seg"   [AuxHead→5] [AuxHead→5]   ← use_deep_supervision (train only)
 EdgeHead (same → 1 ch)            ─► "edge"                            ← use_boundary_head (train only)
  │  bilinear upsample to padded size, then crop to the original H×W
  ▼
train: {"seg", ["edge"], ["aux": [s16, s8]]}     eval: {"seg"}
```

- **Configs:** `configs/model/stage1_base.yaml`, `stage2_structure.yaml`, `stage3_full.yaml`. Every component is a flag.
- **Build:** `LiteELSeg.from_config(cfg["model"], encoder=...)`. Unknown options raise an error.
- **Defaults:** decoder channels `[48, 64, 96, 128]`, strip kernel 11, LS context with large kernel 7, small kernel 3 and 8 groups.

| Stage | use_strip | use_coord_att | use_context | use_boundary_head | use_deep_supervision |
|---|---|---|---|---|---|
| stage1_base | – | – | – | – | – |
| stage2_structure | ✓ | ✓ | ✓ | – | – |
| stage3_full | ✓ | ✓ | ✓ | ✓ | ✓ |

## 4. Encoder × stage results (`scripts/check_model.py`)

**How each column was measured:**
- **MACs and FLOPs:** measured at 1×3×288×288.
  - **GMACs** come from thop.
  - **GFLOPs = 2 × thop MACs.**
  - torch `FlopCounterMode` was used as a cross-check (counts convolutions and matmuls only). It agrees within 4–7%.
- **FPS:** batch 1 at 288×288, 50 warm-up and 200 timed runs, `torch.cuda.synchronize`, cuDNN benchmark on.
  - "fp32" means full precision.
  - "fp16" means `torch.autocast(float16)`.
- **Memory:** peak `max_memory_allocated` over 2 AMP training steps (forward, backward, AdamW step) at 288×288.
- **Max safe batch:** a linear fit of the 8 and 32 measurements up to 85% of 15.9 GB.
  - The fit was checked against real runs at batch 128: mnv4 stage 3 predicted ~5.5 GB, measured 5.47 GB; repvit stage 3 predicted ~11.0 GB, measured 10.81 GB.

| Encoder | Stage | Params (M) | GMACs (thop) | GFLOPs (2×MAC) | FPS fp32 | FPS fp16 | Peak mem bs 8 / 16 / 32 (GB) | Max safe batch (est.) |
|---|---|---|---|---|---|---|---|---|
| mobilenetv4_conv_small | stage1 | 1.459 | 0.427 | 0.854 | 204 | 183 | 0.27 / 0.50 / 0.98 | ~450 |
| mobilenetv4_conv_small | stage2 | 1.585 | 0.486 | 0.971 | 155 | 142 | 0.30 / 0.57 / 1.14 | ~384 |
| mobilenetv4_conv_small | stage3 | 1.589 (1.585 at inference) | 0.486 | 0.971 | 155 | 140 | 0.37 / 0.71 / 1.40 | ~314 |
| efficientvit_b0 | stage1 | 0.768 | 0.264 | 0.528 | 185 | 160 | 0.36 / 0.69 / 1.34 | ~328 |
| efficientvit_b0 | stage2 | 0.894 | 0.322 | 0.645 | 133 | 125 | 0.39 / 0.75 / 1.47 | ~300 |
| efficientvit_b0 | stage3 | 0.898 (0.894) | 0.322 | 0.645 | 139 | 125 | 0.46 / 0.90 / 1.75 | ~251 |
| repvit_m0_9 | stage1 | 4.854 | 1.524 | 3.047 | 95 | 89 | 0.67 / 1.24 / 2.39 | ~186 |
| repvit_m0_9 | stage2 | 4.980 ⚠ | 1.582 | 3.164 | 85 | 78 | 0.70 / 1.31 / 2.53 | ~176 |
| repvit_m0_9 | stage3 | **4.983 ⚠** (4.980) | 1.582 | 3.164 | 85 | 77 | 0.77 / 1.45 / 2.81 | ~157 |
| mobilenetv3_large_100 | stage1 | 3.169 | 0.472 | 0.944 | 173 | 159 | 0.49 / 0.90 / 1.73 | ~259 |
| mobilenetv3_large_100 | stage2 | 3.295 | 0.530 | 1.061 | 134 | 125 | 0.49 / 0.96 / 1.84 | ~240 |
| mobilenetv3_large_100 | stage3 | 3.299 (3.295) | 0.530 | 1.061 | 133 | 125 | 0.57 / 1.08 / 2.12 | ~208 |

**Configs over 5M parameters: none.** ⚠ repvit_m0_9 at stages 2 and 3 is within 0.4% of the limit. Any widening of the decoder, such as channels (64, 96, 128, 160), pushes it over: I measured 5.136M.

Throughput at batch 32, stage 3 (images/s):

| Encoder | fp32 | fp16 autocast |
|---|---|---|
| mobilenetv4_conv_small | 1,743 | 2,672 |
| efficientvit_b0 | 1,253 | 2,588 |
| repvit_m0_9 | 740 | 1,192 |
| mobilenetv3_large_100 | 1,019 | 1,524 |

**Why batch-1 FPS looks odd:**
- For these small models, batch-1 FPS is limited by kernel-launch overhead on the CPU, not by GPU compute. That is why fp16 is *slower* than fp32 at batch 1: autocast adds cast kernels.
- Stage 2 costs 0.06 GMACs more than stage 1 but loses about 25% batch-1 FPS. Strip convolutions, coordinate attention and LSConv add many small kernels.
- At batch 32, fp16 is 1.5–2× faster than fp32, as expected.

For the paper, report batch-1 fp32 FPS as the latency figure and also give batch-32 throughput, stating the precision each time.

## 5. Other checks

- **GPU:** device, CUDA and torch versions were printed. Every parameter, buffer and output was asserted to be on `cuda`, so there is no silent CPU fallback.
- **Shapes:**
  - Training mode, 2×3×288×288 input: `seg` is 2×5×288×288, `edge` is 2×1×288×288, and each `aux` output is 2×5×288×288.
  - Eval mode returns only `{"seg"}`, at exactly the input size, for 296×295, 600×600, 251×252 and 405×406.
  - This holds for all 12 configs.
- **Real data batch** (stage 3, mnv4, from `outputs/splits/train.csv`):
  - Input x is 16×3×288×288, float32. Target y is 16×288×288 with values {0, 1, 2, 3, 128}.
  - All outputs have the expected shapes. CE loss with ignore_index 128 was 2.08 after one batch. All gradients are finite.
  - A val image in native mode (padded by the data pipeline to 3×416×416) produced a 1×5×416×416 output.

## 6. Unit tests

Command: `python -m pytest tests -q`. Result: **43 passed in 5.2 s**. This is the 18 earlier tests plus **25 new** in `tests/test_model.py`:

- **Blocks:** StripConvBlock, CoordinateAttention, LSConv and LightContextBlock keep the input shape. LSConv matches a naive per-pixel dynamic convolution.
- **Eval output:** the output is only `seg`, at input size, for 288², 296×295, 251×252, 200×333 and 600².
- **Train output:** stage 3 returns `seg`, `edge` and `aux` with the right shapes, and backward runs. Stage 1 in training returns only `seg`.
- **Config switches:**
  - Each of the 5 flags increases the parameter count.
  - The boundary-head and deep-supervision parameter increases exactly match hand-derived formulas.
  - Strip kernel 11 has more parameters than kernel 7.
  - `decoder_channels` can be configured.
  - Unknown options are rejected.
- **Stage configs:** all 3 build, stay under 5M and handle 296×295 input.
- **Encoders:** all 4 return strides [4, 8, 16, 32].

## 7. Recommended default encoder: `mobilenetv4_conv_small`

**Reasons:**
1. **Size and compute.** Stage 3 is 1.59M parameters and 0.49 GMACs (0.97 GFLOPs). That is half the ~3M target and leaves headroom to spend where defects live, for example a wider stride-4 decoder.
2. **Speed.** It is the fastest option: 155 FPS at batch 1 in fp32 and 2,672 img/s at batch 32 in fp16. It also uses the least memory per image.
3. **High-resolution features.** It has more channels at strides 4 and 8 (32/64) than mobilenetv3_large_100 (24/40) or efficientvit_b0 (16/32). Thin cracks and contact fingers are resolved at those strides.
4. **Recency.** MobileNetV4 (2024) is a modern, widely cited backbone, which is easier to defend against reviewers than a 2019 MobileNetV3.

**Alternatives:**
- **mobilenetv3_large_100** (3.30M, 0.53 GMACs) lands exactly on the ~3M target and is a proven segmentation backbone. It is the strongest rival, and the only candidate I would expect to beat mnv4 on accuracy within budget.
- **efficientvit_b0** (0.90M) is a natural "Tiny" variant for a scaling table. Its 16-channel stride-4 feature may limit thin-defect detail.
- **repvit_m0_9** probably has the strongest ImageNet features, but it is at the 5M limit with 3× the MACs and half the speed. I would not use it as the main model. It could be a "Large" point in a scaling table, as long as the decoder isn't widened.

Expected accuracy can't be confirmed without training. **One cheap experiment would settle it:** train stage 1 with mnv4_small and with mnv3_large_100 on the same short schedule and compare val mIoU_4. Switch the default only if mnv3 is clearly better (more than about 1 point).

## 8. Notes and flags

- **repvit_m0_9 is borderline on size:** 4.98M at stages 2 and 3, within 0.4% of the 5M limit.
- **The mnv4 and mnv3 stride-32 features are 960 channels.** timm's `features_only` includes the final 1×1 expansion conv. That costs about 0.1–0.2M encoder parameters, used only by the 1×1 lateral layer.
- **Count inference parameters in the paper.** The boundary and deep-supervision heads exist only during training (+0.004M), so stage-3 inference parameters equal stage 2's.
- **MAC counts are slightly approximate.** thop does not count functional matmul/einsum calls (EfficientViT linear attention, the LSConv aggregation). Those terms are small here: torch's counter, which does include matmuls, agrees within 7%. State the counting tool in the paper.
- **Padding inside the model** is zero padding in normalised space. In native mode the data pipeline already pads the image with pixel value 0 and the mask with 128, so the internal padding has nothing left to do in that mode.
