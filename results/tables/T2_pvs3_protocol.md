### PV-S3 protocol (background excluded from loss and metric): published numbers and models trained the PV-S3 way

| Model | n | PV-S3 mIoU_4 | crack / contact / interconnect / corrosion IoU | Evaluated on |
|---|---|---|---|---|
| PV-S3 paper: DeepLabV3+ FSL (published) | 1 | 70.84 | 88.4 / 52.9 / 59.7 / 82.4 | PV-S3 val (their masks) |
| PV-S3 paper: PV-S3 SSL, 100 % labels (published) | 1 | 74.75 | 91.8 / 58.3 / 53.9 / 95.3 | PV-S3 val (their masks) |
| Official PV-S3 code, all labels, unsup. weight 0 (this work) | 1 | 80.88 | 94.4 / 81.6 / 52.8 / 94.7 | PV-S3 val ∩ UCF masks (2,202) |
| DeepLabV3+-R50, our re-implementation of their recipe | 1 | 87.53 | 94.5 / 82.4 / 76.4 / 96.8 | PV-S3 val ∩ UCF masks (2,202) |
| final_e6 network, PV-S3 way | 5 | 78.31 ± 2.57 | 93.4 / 78.8 / 57.8 / 83.3 | PV-S3 val ∩ UCF masks (2,202) |
| G2 network, PV-S3 way | 5 | 73.44 ± 6.70 | 92.6 / 75.4 / 51.5 / 74.2 | PV-S3 val ∩ UCF masks (2,202) |
| LR-ASPP MobileNetV3-L, PV-S3 way | 5 | 86.78 ± 0.28 | 95.0 / 83.6 / 72.9 / 95.7 | PV-S3 val ∩ UCF masks (2,202) |
| DeepLabV3+ MobileNetV2, PV-S3 way | 5 | 84.29 ± 1.02 | 94.6 / 82.4 / 65.9 / 94.3 | PV-S3 val ∩ UCF masks (2,202) |

Mean ± sample std over seeds. Under this protocol a defect predicted on background is never a false positive; these numbers are not comparable with Table 4.
