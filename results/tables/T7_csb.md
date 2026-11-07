### Second dataset: CSB dataset_20221008 (official split, 72 test images), final recipe, 5 seeds

| Model | n | mIoU_3 ± std [95 % CI] (ours) | crack | gridline | inactive | PV-S3 metric mIoU_3 | Welch vs R50 |
|---|---|---|---|---|---|---|---|
| LiteEL-Seg G2 (ours) | 5 | 46.17 ± 2.86 [42.6, 49.7] | 38.3 | 36.2 | 64.0 | 61.32 ± 3.27 | p=0.746 (Holm 1.000) |
| LiteEL-Seg final_e6 (ours) | 5 | 47.41 ± 0.75 [46.5, 48.3] | 38.8 | 36.5 | 66.9 | 63.15 ± 1.15 | p=0.180 (Holm 0.541) |
| DeepLabV3+ ResNet-50 | 5 | 46.63 ± 0.90 [45.5, 47.7] | 39.3 | 36.2 | 64.4 | 61.26 ± 0.63 | – |
| LR-ASPP MobileNetV3-L | 5 | 40.65 ± 0.37 [40.2, 41.1] | 28.0 | 24.3 | 69.6 | 52.37 ± 0.73 | p=<0.001 (Holm <0.001) |
| DeepLabV3+ MobileNetV2 | 5 | 46.92 ± 1.16 [45.5, 48.4] | 38.8 | 35.3 | 66.6 | 61.52 ± 1.27 | p=0.677 (Holm 1.000) |

Our protocol counts background; mIoU_3 is the mean IoU of the three defect classes. 36 of the 72 test cells come from modules that also appear in train (the benchmark splits by cell).
