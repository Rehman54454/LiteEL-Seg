### Statistical tests against DeepLabV3+-R50 (test mIoU_4, 5 seeds per model)

| Model | Δ mean | Welch | Welch p (Holm) | Paired by seed | Paired p (Holm) | TOST ±2.0: 90 % CI of Δ, p, smallest equivalence margin |
|---|---|---|---|---|---|---|
| LiteEL-Seg G2 (ours) | -0.92 | t=-1.23, df=7.7, p=0.256 | 0.511 | t=-1.10, p=0.332 | 0.332 | [-2.31, 0.48], p=0.093, ±2.31 |
| LiteEL-Seg final_e6 (ours) | -2.13 | t=-2.68, df=7.4, p=0.030 | 0.091 | t=-2.59, p=0.061 | 0.183 | [-3.63, -0.63], p=0.564, ±3.63 |
| LR-ASPP MobileNetV3-L | -0.69 | t=-1.17, df=7.4, p=0.279 | 0.511 | t=-2.14, p=0.099 | 0.198 | – |
| SegFormer-B0 | -4.83 | t=-7.96, df=7.7, p=<0.001 | <0.001 | t=-7.56, p=0.002 | 0.010 | – |
| U-Net ResNet-18 | -4.24 | t=-7.40, df=7.1, p=<0.001 | <0.001 | t=-7.53, p=0.002 | 0.010 | – |
| DeepLabV3+ MobileNetV2 | -2.78 | t=-3.35, df=7.1, p=0.012 | 0.047 | t=-3.27, p=0.031 | 0.124 | – |

Holm–Bonferroni correction within each family (Welch, paired) across all models in the table. TOST is pre-registered for G2 and final_e6 only (margin ±2.0 mIoU_4 points, Welch–Satterthwaite df).
