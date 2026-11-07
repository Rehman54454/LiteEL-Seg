### Every experiment run in the project (supplementary)

| Phase | Run | Seed | Config | Checkpoint | Protocol | mIoU (ours) | PV-S3 metric |
|---|---|---|---|---|---|---|---|
| development | A1_soup_greedy | 42 | – | final_e6_soup_greedy.pt @ep100 | ours | 51.72 | 63.73 |
| development | A1_soup_uniform | 42 | – | final_e6_soup_uniform.pt @ep100 | ours | 0.00 | 0.00 |
| development | A1_soup_uniform_bn | 42 | – | final_e6_soup_uniform_bn.pt @ep100 | ours | 0.33 | 0.34 |
| development | FINAL_s42 | 42 | – | last.pt @ep100 | ours | 51.72 | 63.73 |
| development | FINAL_s43 | 43 | – | last.pt @ep100 | ours | 50.54 | 64.90 |
| development | FINAL_s44 | 44 | – | last.pt @ep100 | ours | 53.97 | 66.65 |
| development | calib_deeplabv3plus_r50 | 42 | configs/train/calib_deeplabv3plus_r50.yaml | best.pt @ep8 | ours (pre-key) | 30.33 |  |
| development | calib_deeplabv3plus_r50_s299 | 42 | – | best.pt @ep48 | ours (pre-key) | 46.41 |  |
| development | dry_stage3 | 42 | – | best.pt @ep2 | ours (pre-key) | 1.47 |  |
| development | e1_lowweight | 42 | configs/train/e1_lowweight.yaml | avg_last5.pt @ep100 | ours | 47.35 | 59.36 |
| development | e1_lowweight | 42 | configs/train/e1_lowweight.yaml | last.pt @ep100 | ours | 47.37 | 59.24 |
| development | e2_res448 | 42 | configs/train/e2_res448.yaml | avg_last5.pt @ep100 | ours | 41.51 | 48.89 |
| development | e2_res448 | 42 | configs/train/e2_res448.yaml | last.pt @ep100 | ours | 41.66 | 49.07 |
| development | e2_res448 | 42 | configs/train/e2_res448.yaml | last.pt @ep100 | ours | 45.15 | 52.14 |
| development | e2_res448 | 42 | configs/train/e2_res448.yaml | last.pt @ep100 | ours | 44.44 | 54.77 |
| development | e3_medium | 42 | configs/train/e3_medium.yaml | avg_last5.pt @ep100 | ours | 48.54 | 60.35 |
| development | e3_medium | 42 | configs/train/e3_medium.yaml | last.pt @ep100 | ours | 48.56 | 60.32 |
| development | e3_medium | 42 | configs/train/e3_medium.yaml | last.pt @ep100 | ours | 48.52 | 58.80 |
| development | e4_losses | 42 | configs/train/e4_losses.yaml | avg_last5.pt @ep100 | ours | 33.70 | 40.47 |
| development | e4_losses | 42 | configs/train/e4_losses.yaml | last.pt @ep100 | ours | 33.83 | 40.62 |
| development | e4_losses | 42 | configs/train/e4_losses.yaml | last.pt @ep100 | ours | 32.57 | 38.30 |
| development | e5_small448_rarefix | 42 | configs/train/e5_small448_rarefix.yaml | last.pt @ep100 | ours | 37.60 | 43.64 |
| development | e6_mnv3_448_rarefix | 42 | configs/train/e6_mnv3_448_rarefix.yaml | last.pt @ep100 | ours | 52.76 | 66.12 |
| development | e6_mnv3_448_rarefix_s43 | 43 | configs/train/e6_mnv3_448_rarefix.yaml | last.pt @ep100 | ours | 49.49 | 63.12 |
| development | e6_mnv3_448_rarefix_s44 | 44 | configs/train/e6_mnv3_448_rarefix.yaml | last.pt @ep100 | ours | 49.68 | 64.45 |
| development | e7_pvs3_protocol | 42 | configs/train/e7_pvs3_protocol.yaml | last.pt @ep30 | pvs3 | 6.45 | 80.59 |
| development | e8_kd | 42 | configs/train/e8_kd.yaml | last.pt @ep100 | ours | 48.20 | 62.51 |
| development | e8_kd_s43 | 43 | configs/train/e8_kd.yaml | last.pt @ep100 | ours | 49.69 | 63.02 |
| development | e8_kd_s44 | 44 | configs/train/e8_kd.yaml | last.pt @ep100 | ours | 54.54 | 67.31 |
| development | e9_context | 42 | configs/train/e9_context.yaml | last.pt @ep100 | ours | 48.44 | 63.16 |
| development | eff_b1 | 42 | configs/train/eff_b1.yaml | last.pt @ep100 | ours | 52.24 | 66.59 |
| development | eff_b1 | 42 | configs/train/eff_b1.yaml | last.pt @ep100 | ours | 52.93 | 66.85 |
| development | eff_b1_s43 | 43 | configs/train/eff_b1.yaml | last.pt @ep18 | ours | 46.83 | 59.76 |
| development | eff_b1_s44 | 44 | configs/train/eff_b1.yaml | last.pt @ep100 | ours | 50.52 | 66.85 |
| development | final_e6 | 42 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 51.72 | 63.73 |
| development | final_e6 | 42 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 52.69 | 64.46 |
| development | final_e6 | 42 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 51.72 | 63.73 |
| development | final_e6_s43 | 43 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 50.54 | 64.90 |
| development | final_e6_s43 | 43 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 51.76 | 65.59 |
| development | final_e6_s43 | 43 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 50.54 | 64.90 |
| development | final_e6_s44 | 44 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 53.97 | 66.65 |
| development | final_e6_s44 | 44 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 53.84 | 66.08 |
| development | final_e6_s44 | 44 | configs/train/final_e6.yaml | last.pt @ep100 | ours | 53.97 | 66.65 |
| development | final_r50 | 42 | configs/train/final_r50.yaml | last.pt @ep100 | ours | 54.32 | 67.14 |
| development | final_r50_s43 | 43 | configs/train/final_r50.yaml | last.pt @ep100 | ours | 55.35 | 69.75 |
| development | final_r50_s44 | 44 | configs/train/final_r50.yaml | last.pt @ep100 | ours | 53.70 | 68.41 |
| development | g2_aspp128 | 42 | configs/train/g2_aspp128.yaml | last.pt @ep100 | ours | 53.42 | 67.80 |
| development | g2_aspp128 | 42 | configs/train/g2_aspp128.yaml | last.pt @ep100 | ours | 54.01 | 67.97 |
| development | g2_aspp128_s43 | 43 | configs/train/g2_aspp128.yaml | last.pt @ep100 | ours | 51.03 | 61.51 |
| development | g2_aspp128_s43 | 43 | configs/train/g2_aspp128.yaml | last.pt @ep100 | ours | 51.69 | 61.79 |
| development | g2_aspp128_s44 | 44 | configs/train/g2_aspp128.yaml | last.pt @ep100 | ours | 49.50 | 62.39 |
| development | g2_aspp128_s44 | 44 | configs/train/g2_aspp128.yaml | last.pt @ep100 | ours | 50.08 | 62.76 |
| development | g2_aspp128_skipatt | 42 | configs/train/g2_aspp128_skipatt.yaml | last.pt @ep100 | ours | 53.36 | 68.35 |
| development | g2_aspp128_skipatt | 42 | configs/train/g2_aspp128_skipatt.yaml | last.pt @ep100 | ours | 53.53 | 67.99 |
| development | g2_aspp128_skipatt_s43 | 43 | configs/train/g2_aspp128_skipatt.yaml | last.pt @ep100 | ours | 52.34 | 66.29 |
| development | g2_aspp128_skipatt_s43 | 43 | configs/train/g2_aspp128_skipatt.yaml | last.pt @ep100 | ours | 53.53 | 67.18 |
| development | g2_aspp128_skipatt_s44 | 44 | configs/train/g2_aspp128_skipatt.yaml | last.pt @ep100 | ours | 49.51 | 63.70 |
| development | g2_aspp128_skipatt_s44 | 44 | configs/train/g2_aspp128_skipatt.yaml | last.pt @ep100 | ours | 50.43 | 64.23 |
| development | g2_pvs3_protocol | 42 | configs/train/g2_pvs3_protocol.yaml | last.pt @ep30 | pvs3 | 7.18 | 78.66 |
| development | g2_pvs3_protocol_s43 | 43 | configs/train/g2_pvs3_protocol.yaml | last.pt @ep30 | pvs3 | 6.33 | 79.40 |
| development | g2_pvs3_protocol_s44 | 44 | configs/train/g2_pvs3_protocol.yaml | last.pt @ep30 | pvs3 | 7.47 | 71.01 |
| development | g2_skipatt | 42 | configs/train/g2_skipatt.yaml | last.pt @ep100 | ours | 50.09 | 63.12 |
| development | g2_skipatt | 42 | configs/train/g2_skipatt.yaml | last.pt @ep100 | ours | 50.61 | 62.93 |
| development | g2_skipatt_s43 | 43 | configs/train/g2_skipatt.yaml | last.pt @ep100 | ours | 52.63 | 65.62 |
| development | g2_skipatt_s43 | 43 | configs/train/g2_skipatt.yaml | last.pt @ep100 | ours | 53.53 | 66.46 |
| development | g2_skipatt_s44 | 44 | configs/train/g2_skipatt.yaml | last.pt @ep100 | ours | 51.48 | 65.64 |
| development | g2_skipatt_s44 | 44 | configs/train/g2_skipatt.yaml | last.pt @ep100 | ours | 52.20 | 66.08 |
| development | inter_cap20 | 42 | configs/train/inter_cap20.yaml | last.pt @ep100 | ours | 49.30 | 63.40 |
| development | long200 | 42 | configs/train/long200.yaml | last.pt @ep200 | ours | 51.11 | 64.96 |
| development | lovasz_ft | 42 | configs/train/lovasz_ft.yaml | last.pt @ep30 | ours | 48.91 | 59.83 |
| development | mnv3_aspp | 42 | configs/train/mnv3_aspp.yaml | last.pt @ep100 | ours | 47.62 | 65.12 |
| development | mnv3_aspp | 42 | configs/train/mnv3_aspp.yaml | last.pt @ep100 | ours | 48.07 | 64.93 |
| development | mnv3_aspp_s43 | 43 | configs/train/mnv3_aspp.yaml | last.pt @ep100 | ours | 47.55 | 64.63 |
| development | mnv3_aspp_s43 | 43 | configs/train/mnv3_aspp.yaml | last.pt @ep100 | ours | 48.41 | 64.41 |
| development | mnv3_aspp_s44 | 44 | configs/train/mnv3_aspp.yaml | last.pt @ep100 | ours | 49.11 | 62.90 |
| development | mnv3_aspp_s44 | 44 | configs/train/mnv3_aspp.yaml | last.pt @ep100 | ours | 49.33 | 62.72 |
| development | mnv3_os16 | 42 | configs/train/mnv3_os16.yaml | last.pt @ep100 | ours | 51.15 | 65.19 |
| development | mnv3_os16_aspp | 42 | configs/train/mnv3_os16_aspp.yaml | last.pt @ep100 | ours | 52.72 | 66.62 |
| development | mnv3_os16_aspp | 42 | configs/train/mnv3_os16_aspp.yaml | last.pt @ep100 | ours | 53.36 | 66.92 |
| development | mnv3_os16_aspp_s43 | 43 | configs/train/mnv3_os16_aspp.yaml | last.pt @ep100 | ours | 51.78 | 63.93 |
| development | mnv3_os16_aspp_s43 | 43 | configs/train/mnv3_os16_aspp.yaml | last.pt @ep100 | ours | 52.66 | 65.05 |
| development | mnv3_os16_aspp_s44 | 44 | configs/train/mnv3_os16_aspp.yaml | last.pt @ep100 | ours | 55.16 | 69.86 |
| development | mnv3_os16_aspp_s44 | 44 | configs/train/mnv3_os16_aspp.yaml | last.pt @ep100 | ours | 55.85 | 70.23 |
| development | mnv3_os16_s43 | 43 | configs/train/mnv3_os16.yaml | last.pt @ep100 | ours | 50.69 | 64.54 |
| development | mnv3_os16_s44 | 44 | configs/train/mnv3_os16.yaml | last.pt @ep100 | ours | 51.47 | 65.87 |
| development | mnv3_wide | 42 | configs/train/mnv3_wide.yaml | last.pt @ep100 | ours | 50.43 | 63.60 |
| development | stage1_base | 42 | configs/train/stage1_base.yaml | best.pt @ep45 | ours (pre-key) | 37.42 |  |
| development | stage1_base_v2 | 42 | configs/train/stage1_base_v2.yaml | best.pt @ep22 | ours | 43.71 | 61.01 |
| development | stage1_base_v2 | 42 | configs/train/stage1_base_v2.yaml | last.pt @ep52 | ours | 46.39 | 68.79 |
| development | stage2_structure_v2 | 42 | configs/train/stage2_structure_v2.yaml | best.pt @ep70 | ours | 43.65 | 72.06 |
| development | stage2_structure_v2 | 42 | configs/train/stage2_structure_v2.yaml | last.pt @ep100 | ours | 44.49 | 68.17 |
| development | stage3_full_v2 | 42 | configs/train/stage3_full_v2.yaml | best.pt @ep111 | ours | 42.30 | 67.81 |
| development | stage3_full_v2 | 42 | configs/train/stage3_full_v2.yaml | last.pt @ep141 | ours | 42.12 | 66.80 |
| paper suite | e7_pvs3_protocol |  |  | last.pt @ep30 | pvs3 | 6.45 | 80.59 |
| paper suite | e7_pvs3_protocol_s43 |  |  | last.pt @ep30 | pvs3 | 6.59 | 79.43 |
| paper suite | e7_pvs3_protocol_s44 |  |  | last.pt @ep30 | pvs3 | 6.16 | 74.04 |
| paper suite | e7_pvs3_protocol_s45 |  |  | last.pt @ep30 | pvs3 | 6.00 | 77.92 |
| paper suite | e7_pvs3_protocol_s46 |  |  | last.pt @ep30 | pvs3 | 6.76 | 79.57 |
| paper suite | final_e6 |  |  | last.pt @ep100 | ours | 51.72 | 63.73 |
| paper suite | final_e6_s43 |  |  | last.pt @ep100 | ours | 50.54 | 64.90 |
| paper suite | final_e6_s44 |  |  | last.pt @ep100 | ours | 53.98 | 66.65 |
| paper suite | final_e6_s45 |  |  | last.pt @ep100 | ours | 52.07 | 66.79 |
| paper suite | final_e6_s46 |  |  | last.pt @ep100 | ours | 50.45 | 63.61 |
| paper suite | final_r50 |  |  | last.pt @ep100 | ours | 54.32 | 67.14 |
| paper suite | final_r50_s43 |  |  | last.pt @ep100 | ours | 55.35 | 69.74 |
| paper suite | final_r50_s44 |  |  | last.pt @ep100 | ours | 53.70 | 68.41 |
| paper suite | final_r50_s45 |  |  | last.pt @ep100 | ours | 53.58 | 69.67 |
| paper suite | final_r50_s46 |  |  | last.pt @ep100 | ours | 52.47 | 66.97 |
| paper suite | g2_pvs3_protocol |  |  | last.pt @ep30 | pvs3 | 7.18 | 78.66 |
| paper suite | g2_pvs3_protocol_s43 |  |  | last.pt @ep30 | pvs3 | 6.33 | 79.41 |
| paper suite | g2_pvs3_protocol_s44 |  |  | last.pt @ep30 | pvs3 | 7.47 | 71.01 |
| paper suite | g2_pvs3_protocol_s45 |  |  | last.pt @ep30 | pvs3 | 4.89 | 63.03 |
| paper suite | g2_pvs3_protocol_s46 |  |  | last.pt @ep30 | pvs3 | 5.77 | 75.09 |
| paper suite | mnv3_os16_aspp |  |  | last.pt @ep100 | ours | 52.72 | 66.62 |
| paper suite | mnv3_os16_aspp_s43 |  |  | last.pt @ep100 | ours | 51.78 | 63.93 |
| paper suite | mnv3_os16_aspp_s44 |  |  | last.pt @ep100 | ours | 55.16 | 69.86 |
| paper suite | mnv3_os16_aspp_s45 |  |  | last.pt @ep100 | ours | 52.82 | 66.05 |
| paper suite | mnv3_os16_aspp_s46 |  |  | last.pt @ep100 | ours | 52.35 | 64.72 |
| paper suite | ps_b1_lraspp |  |  | last.pt @ep100 | ours | 52.67 | 65.75 |
| paper suite | ps_b1_lraspp_pvs3 |  |  | last.pt @ep30 | pvs3 | 7.99 | 86.74 |
| paper suite | ps_b1_lraspp_pvs3_s43 |  |  | last.pt @ep30 | pvs3 | 8.54 | 86.80 |
| paper suite | ps_b1_lraspp_pvs3_s44 |  |  | last.pt @ep30 | pvs3 | 8.06 | 86.37 |
| paper suite | ps_b1_lraspp_pvs3_s45 |  |  | last.pt @ep30 | pvs3 | 8.56 | 87.14 |
| paper suite | ps_b1_lraspp_pvs3_s46 |  |  | last.pt @ep30 | pvs3 | 7.87 | 86.87 |
| paper suite | ps_b1_lraspp_s43 |  |  | last.pt @ep100 | ours | 54.14 | 68.74 |
| paper suite | ps_b1_lraspp_s44 |  |  | last.pt @ep100 | ours | 53.77 | 68.16 |
| paper suite | ps_b1_lraspp_s45 |  |  | last.pt @ep100 | ours | 53.18 | 68.01 |
| paper suite | ps_b1_lraspp_s46 |  |  | last.pt @ep100 | ours | 52.24 | 67.50 |
| paper suite | ps_b2_segformer_b0 |  |  | last.pt @ep100 | ours | 48.90 | 63.11 |
| paper suite | ps_b2_segformer_b0_s43 |  |  | last.pt @ep100 | ours | 49.23 | 65.37 |
| paper suite | ps_b2_segformer_b0_s44 |  |  | last.pt @ep100 | ours | 49.78 | 65.32 |
| paper suite | ps_b2_segformer_b0_s45 |  |  | last.pt @ep100 | ours | 47.66 | 62.72 |
| paper suite | ps_b2_segformer_b0_s46 |  |  | last.pt @ep100 | ours | 49.68 | 65.73 |
| paper suite | ps_b3_unet_r18 |  |  | last.pt @ep100 | ours | 50.26 | 64.28 |
| paper suite | ps_b3_unet_r18_s43 |  |  | last.pt @ep100 | ours | 49.90 | 63.21 |
| paper suite | ps_b3_unet_r18_s44 |  |  | last.pt @ep100 | ours | 49.04 | 63.34 |
| paper suite | ps_b3_unet_r18_s45 |  |  | last.pt @ep100 | ours | 48.72 | 62.81 |
| paper suite | ps_b3_unet_r18_s46 |  |  | last.pt @ep100 | ours | 50.30 | 63.29 |
| paper suite | ps_b4_dlv3p_mnv2 |  |  | last.pt @ep100 | ours | 52.35 | 66.76 |
| paper suite | ps_b4_dlv3p_mnv2_pvs3 |  |  | last.pt @ep30 | pvs3 | 8.63 | 82.85 |
| paper suite | ps_b4_dlv3p_mnv2_pvs3_s43 |  |  | last.pt @ep30 | pvs3 | 8.72 | 84.06 |
| paper suite | ps_b4_dlv3p_mnv2_pvs3_s44 |  |  | last.pt @ep30 | pvs3 | 8.41 | 84.01 |
| paper suite | ps_b4_dlv3p_mnv2_pvs3_s45 |  |  | last.pt @ep30 | pvs3 | 8.98 | 85.48 |
| paper suite | ps_b4_dlv3p_mnv2_pvs3_s46 |  |  | last.pt @ep30 | pvs3 | 8.75 | 85.03 |
| paper suite | ps_b4_dlv3p_mnv2_s43 |  |  | last.pt @ep100 | ours | 50.70 | 64.21 |
| paper suite | ps_b4_dlv3p_mnv2_s44 |  |  | last.pt @ep100 | ours | 48.70 | 62.38 |
| paper suite | ps_b4_dlv3p_mnv2_s45 |  |  | last.pt @ep100 | ours | 52.41 | 67.42 |
| paper suite | ps_b4_dlv3p_mnv2_s46 |  |  | last.pt @ep100 | ours | 51.36 | 67.38 |
| paper suite | ps_csb_b1 |  |  | last.pt @ep100 | ours | 41.09 | 53.40 |
| paper suite | ps_csb_b1_s43 |  |  | last.pt @ep100 | ours | 40.51 | 52.02 |
| paper suite | ps_csb_b1_s44 |  |  | last.pt @ep100 | ours | 40.72 | 52.32 |
| paper suite | ps_csb_b1_s45 |  |  | last.pt @ep100 | ours | 40.09 | 51.45 |
| paper suite | ps_csb_b1_s46 |  |  | last.pt @ep100 | ours | 40.81 | 52.68 |
| paper suite | ps_csb_b4 |  |  | last.pt @ep100 | ours | 46.06 | 61.05 |
| paper suite | ps_csb_b4_s43 |  |  | last.pt @ep100 | ours | 48.71 | 63.57 |
| paper suite | ps_csb_b4_s44 |  |  | last.pt @ep100 | ours | 45.73 | 60.11 |
| paper suite | ps_csb_b4_s45 |  |  | last.pt @ep100 | ours | 47.03 | 61.40 |
| paper suite | ps_csb_b4_s46 |  |  | last.pt @ep100 | ours | 47.06 | 61.47 |
| paper suite | ps_csb_e6 |  |  | last.pt @ep100 | ours | 47.38 | 62.97 |
| paper suite | ps_csb_e6_s43 |  |  | last.pt @ep100 | ours | 48.56 | 64.47 |
| paper suite | ps_csb_e6_s44 |  |  | last.pt @ep100 | ours | 46.76 | 62.58 |
| paper suite | ps_csb_e6_s45 |  |  | last.pt @ep100 | ours | 46.71 | 61.64 |
| paper suite | ps_csb_e6_s46 |  |  | last.pt @ep100 | ours | 47.62 | 64.09 |
| paper suite | ps_csb_g2 |  |  | last.pt @ep100 | ours | 47.83 | 63.10 |
| paper suite | ps_csb_g2_s43 |  |  | last.pt @ep100 | ours | 46.18 | 62.24 |
| paper suite | ps_csb_g2_s44 |  |  | last.pt @ep100 | ours | 47.05 | 62.41 |
| paper suite | ps_csb_g2_s45 |  |  | last.pt @ep100 | ours | 41.30 | 55.54 |
| paper suite | ps_csb_g2_s46 |  |  | last.pt @ep100 | ours | 48.51 | 63.34 |
| paper suite | ps_csb_r50 |  |  | last.pt @ep100 | ours | 46.65 | 61.17 |
| paper suite | ps_csb_r50_s43 |  |  | last.pt @ep100 | ours | 45.18 | 60.31 |
| paper suite | ps_csb_r50_s44 |  |  | last.pt @ep100 | ours | 46.95 | 61.76 |
| paper suite | ps_csb_r50_s45 |  |  | last.pt @ep100 | ours | 46.75 | 61.14 |
| paper suite | ps_csb_r50_s46 |  |  | last.pt @ep100 | ours | 47.64 | 61.89 |

Development runs are indexed read-only from outputs/logs (EXISTING_RESULTS.md); paper-suite runs from outputs/paper_suite/test.
