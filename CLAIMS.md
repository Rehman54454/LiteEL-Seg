# Claims → evidence

Every number the paper states, where it is stored, which table shows it, which config(s) produce it and how to reproduce it.
All test numbers: official UCF-EL test split (2,289 cells) or CSB test (72 cells), evaluated once after training; seeds 42-46.
`--from-results` rebuilds a table from the shipped files without data or GPU.

| # | Claim | Exact number | Results file | Table | Config(s) | Reproduce |
|---|---|---|---|---|---|---|
| 1 | G2 test mIoU_4 (official UCF-EL test, background counted, 5 seeds) | 52.97 ± 1.29, 95 % t-CI [51.36, 54.57] | `results/stats/main.json → models.g2.mIoU` | T4 | configs/train/mnv3_os16_aspp.yaml | `python reproduce/T4.py` |
| 2 | DeepLabV3+-R50 reference | 53.88 ± 1.06 | `results/stats/main.json → models.r50.mIoU` | T4 | configs/train/final_r50.yaml | `python reproduce/T4.py` |
| 3 | G2 vs R50 not significantly different | Δ -0.92; Welch p = 0.256 (Holm 0.511); paired p = 0.332 | `results/stats/main.json → tests_vs_reference.g2` | T5 | mnv3_os16_aspp, final_r50 | `python reproduce/T5.py` |
| 4 | G2 equivalence to R50 at ±2.0 NOT shown (pre-registered TOST) | 90 % CI of Δ [-2.31, 0.48], p = 0.093; smallest margin ±2.31 | `results/stats/main.json → tests_vs_reference.g2.tost_welch` | T5 | mnv3_os16_aspp, final_r50 | `python reproduce/T5.py` |
| 5 | final_e6 test mIoU_4; not equivalent to R50 | 51.75 ± 1.43; Welch Holm p = 0.091; TOST p = 0.564, smallest margin ±3.63 | `results/stats/main.json → models.e6, tests_vs_reference.e6` | T4/T5 | configs/train/final_e6.yaml | `python reproduce/T4.py` |
| 6 | G2 cost vs R50 | 3.85 vs 56.55 GFLOPs (14.7× fewer); 3.43 M vs 26.68 M params; CPU 9.3 vs 50.4 ms (ONNX Runtime, bs 1, Ryzen 7 7700) | `results/efficiency.json` | T4 | mnv3_os16_aspp, final_r50 | `python scripts/paper_suite/efficiency.py --models g2 r50` |
| 7 | Off-the-shelf LR-ASPP MobileNetV3-L matches G2 on UCF-EL | 53.20 ± 0.78 at 3.19 GFLOPs | `results/stats/main.json → models.b1; results/efficiency.json` | T4/T5 | configs/train/ps_b1_lraspp.yaml | `python reproduce/T4.py` |
| 8 | SegFormer-B0 significantly worse than R50 | Δ -4.83; Welch Holm p = 0.0003 | `results/stats/main.json → tests_vs_reference.b2` | T5 | configs/train/ps_b2_segformer_b0.yaml | `python reproduce/T5.py` |
| 9 | U-Net ResNet-18 significantly worse than R50 | Δ -4.24; Welch Holm p = 0.0007 | `results/stats/main.json → tests_vs_reference.b3` | T5 | configs/train/ps_b3_unet_r18.yaml | `python reproduce/T5.py` |
| 10 | DeepLabV3+ MobileNetV2 significantly worse than R50 | Δ -2.78; Welch Holm p = 0.0475 | `results/stats/main.json → tests_vs_reference.b4` | T5 | configs/train/ps_b4_dlv3p_mnv2.yaml | `python reproduce/T5.py` |
| 11 | Models trained the PV-S3 way: high PV-S3 metric, near-zero when background counts (model means over 5 seeds) | PV-S3 metric 73.4–86.8; same predictions, our metric 6.3–8.7 | `results/stats/pvs3.json; results/per_run/<pvs3 runs>/test_paper_suite.json` | T2/T3 | e7_pvs3_protocol, g2_pvs3_protocol, ps_b1_lraspp_pvs3, ps_b4_dlv3p_mnv2_pvs3 | `python reproduce/T2.py; python reproduce/T3.py` |
| 12 | Official PV-S3 code (all labels, unsupervised weight 0) on the PV-S3 list | 80.88 (mean of Class_IoU 1-4: 94.40 / 81.64 / 52.83 / 94.65) | `results/pvs3_official/final_evaluation.txt` | T2 | third_party/PV-S3/command.txt | `see third_party/PV-S3/README.md` |
| 13 | CSB: light models on par with R50 | LiteEL-Seg G2 (ours) 46.17 ± 2.86; LiteEL-Seg final_e6 (ours) 47.41 ± 0.75; DeepLabV3+ ResNet-50 46.63 ± 0.90; DeepLabV3+ MobileNetV2 46.92 ± 1.16; Welch Holm p ≥ 0.54 | `results/stats/csb.json` | T7 | configs/train/ps_csb_*.yaml | `python reproduce/T7.py` |
| 14 | CSB: LR-ASPP drops | 40.65 ± 0.37; Welch Holm p = 0.00009 | `results/stats/csb.json → tests_vs_reference.csb_b1` | T7 | configs/train/ps_csb_b1.yaml | `python reproduce/T7.py` |
| 15 | CSB equivalence of final_e6 to R50 (exploratory, not pre-registered) | TOST p = 0.024, smallest margin ±1.75 | `results/stats/csb.json → tests_vs_reference.csb_e6.tost_welch` | T7 (text) | ps_csb_e6, ps_csb_r50 | `python reproduce/T7.py` |
| 16 | Interconnect is the hardest class | IoU: LiteEL-Seg G2 (ours) 27.6, DeepLabV3+ ResNet-50 29.5, U-Net ResNet-18 13.4 | `results/stats/main.json → models.*.per_class.interconnect` | T4 | – | `python reproduce/T4.py` |
| 17 | 2×2 ablation: LightASPP helps only at output stride 16 | G2 (OS16 + LightASPP) 53.22 ± 1.75 vs G1 (OS32 + LightASPP) 48.09 ± 0.88 (3 development seeds) | `results/per_run/mnv3_os16_aspp*/test_aspp.json, results/per_run/mnv3_aspp*/test_aspp.json` | T6 | mnv3_os16_aspp, mnv3_aspp, mnv3_os16, final_e6 | `python reproduce/T6.py --from-results` |
| 18 | ONNX export matches PyTorch | max-abs-diff of logits on 5 test images: g2 3.4e-05, e6 1.3e-04, r50 1.4e-04 | `results/efficiency.json` | – | – | `python scripts/paper_suite/efficiency.py` |

## Claims the paper must not make

See `docs/PAPER_FINAL_REPORT.md`, section 4: no equivalence of G2 to R50, no architecture superiority over LR-ASPP on UCF-EL, no comparison of PV-S3-protocol numbers with ours, no GPU-latency advantage at batch 1, nothing about PV-MambaSeg, no unseen-module generalisation, no sub-1-point precision.
