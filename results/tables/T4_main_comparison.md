### Main comparison on the official UCF-EL test split (our protocol, final recipe for every model, 5 seeds)

| Model | Params (M) | GFLOPs @448 | R50 / model | CPU ms (ORT, bs 1) | GPU ms (fp16, bs 1) | img/s (bs 32, fp16) | mIoU_4 ± std [95 % CI] | crack | contact | interconnect | corrosion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LiteEL-Seg G2 (ours)** | 3.43 | 3.85 | 14.7× | 9.3 | 8.33 | 759 | 52.97 ± 1.29 [51.4, 54.6] | 68.5 | 51.8 | 27.6 | 64.0 |
| LiteEL-Seg final_e6 (ours) | 3.17 | 2.28 | 24.8× | 6.5 | 7.46 | 1062 | 51.75 ± 1.43 [50.0, 53.5] | 69.0 | 51.8 | 21.9 | 64.3 |
| DeepLabV3+ ResNet-50 | 26.68 | 56.55 | 1.0× | 50.4 | 6.54 | 253 | 53.88 ± 1.06 [52.6, 55.2] | 68.7 | 52.6 | 29.5 | 64.7 |
| LR-ASPP MobileNetV3-L | 3.22 | 3.19 | 17.7× | 7.7 | 5.92 | 1061 | 53.20 ± 0.78 [52.2, 54.2] | 68.5 | 50.4 | 28.5 | 65.5 |
| SegFormer-B0 | 3.72 | 10.37 | 5.5× | 34.4 | 8.71 | 364 | 49.05 ± 0.85 [48.0, 50.1] | 68.7 | 50.8 | 16.8 | 59.9 |
| U-Net ResNet-18 | 14.33 | 33.47 | 1.7× | 32.3 | 4.08 | 373 | 49.64 ± 0.72 [48.7, 50.5] | 68.6 | 52.2 | 13.4 | 64.4 |
| DeepLabV3+ MobileNetV2 | 4.38 | 9.49 | 6.0× | 11.9 | 5.93 | 519 | 51.10 ± 1.52 [49.2, 53.0] | 68.8 | 51.9 | 21.3 | 62.5 |

GFLOPs = 2 × MACs counted with thop at 1×3×448×448. CPU: AMD Ryzen 7 7700, ONNX Runtime, all cores; GPU: RTX 5060 Ti. Per-class columns are IoU (%), seed means; seed std, t-CIs and image-bootstrap CIs are in stats/main.json.
