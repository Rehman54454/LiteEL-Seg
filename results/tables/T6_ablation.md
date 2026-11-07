### Ablation on the official UCF-EL test split (our protocol, mIoU_4)

| Group | Variant | n seeds | mIoU_4 |
|---|---|---|---|
| Path | stage1_base_v2 (MNv4-S, 299 px) | 1 | 46.39 |
| Path | E1: inverse-sqrt weights capped 3× + background OHEM | 1 | 47.37 |
| Path | E2: resolution 448 | 1 | 41.66 |
| Path | E6 = final_e6: MobileNetV3-L + rare-class cap 10× | 3 | 52.08 ± 1.74 |
| Path | G2: + output stride 16 + LightASPP-64 | 3 | 53.22 ± 1.75 |
| 2×2 | OS 32, plain lateral (final_e6) | 3 | 52.08 ± 1.74 |
| 2×2 | OS 32 + LightASPP (G1) | 3 | 48.09 ± 0.88 |
| 2×2 | OS 16, plain lateral (mnv3_os16) | 3 | 51.10 ± 0.39 |
| 2×2 | OS 16 + LightASPP (G2) | 3 | 53.22 ± 1.75 |
| Negative | E5: cap 10× on MNv4-S | 1 | 37.60 |
| Negative | E3: MobileNetV4-M encoder | 1 | 48.56 |
| Negative | E4: extra losses | 1 | 33.83 |
| Negative | E8: knowledge distillation from R50 | 3 | 50.81 ± 3.32 |
| Negative | E9: context block | 1 | 48.44 |
| Negative | EfficientNet-B1 encoder (s43 re-evaluated at epoch 100) | 3 | 51.23 ± 0.90 |
| Negative | MobileNetV3-L, wide decoder | 1 | 50.43 |
| Negative | G2 + ASPP 128 (H1) | 3 | 51.32 ± 1.98 |
| Negative | G2 + stride-8 coordinate attention (H2) | 3 | 51.40 ± 1.27 |
| Negative | G2 + both (H3) | 3 | 51.74 ± 1.99 |
| Negative | final_e6 + Lovász fine-tune | 1 | 48.91 |
| Negative | final_e6, 200 epochs | 1 | 51.11 |
| Negative | final_e6, interconnect cap 20× | 1 | 49.30 |
| Negative | final_e6 greedy weight soup | 1 | 51.72 |
| Negative | final_e6 uniform weight soup | 1 | 0.00 |

Ablation rows use the seeds available from the development phase (42-44); the main comparison (Table 4) uses 5 seeds.
