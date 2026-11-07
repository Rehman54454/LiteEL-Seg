### The same predictions scored under both protocols

| Model | Training | Evaluated on | PV-S3 metric mIoU_4 | Our metric mIoU_4 (background counted) |
|---|---|---|---|---|
| final_e6 network, PV-S3 way | PV-S3 way | PV-S3 list (2,202) | 78.31 ± 2.57 | 6.39 ± 0.31 |
| G2 network, PV-S3 way | PV-S3 way | PV-S3 list (2,202) | 73.44 ± 6.70 | 6.33 ± 1.05 |
| LR-ASPP MobileNetV3-L, PV-S3 way | PV-S3 way | PV-S3 list (2,202) | 86.78 ± 0.28 | 8.21 ± 0.32 |
| DeepLabV3+ MobileNetV2, PV-S3 way | PV-S3 way | PV-S3 list (2,202) | 84.29 ± 1.02 | 8.70 ± 0.21 |
| LiteEL-Seg G2 (ours) | final recipe (ours) | official test (2,289) | 66.23 ± 2.29 | 52.97 ± 1.29 |
| LiteEL-Seg final_e6 (ours) | final recipe (ours) | official test (2,289) | 65.13 ± 1.53 | 51.75 ± 1.43 |
| DeepLabV3+ ResNet-50 | final recipe (ours) | official test (2,289) | 68.39 ± 1.33 | 53.88 ± 1.06 |

Models trained with background ignored score high under the PV-S3 metric but label almost every pixel as a defect, which only the protocol that counts background reveals.
