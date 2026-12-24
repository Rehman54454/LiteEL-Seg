# Config index

Every training config used for any reported number. A train config is merged as
`configs/default.yaml` ← `configs/train/<name>.yaml` ← its `model_config` ← `--set` overrides (`src/utils/config.py`).
Seeds are set with `--set seed=<s> run_name=<name>_s<s>`; the paper suite runs seeds 42-46 (`scripts/paper_suite/registry.py`).

**Status:** `paper` = produces a number in Tables 2-7; `development` = earlier development / diagnosis run, listed only in Table 8
(supplementary) and the reports in `docs/reports/`; `prepared, not run` = generated for a baseline that was not selected.

Run folders refer to `results/per_run/<run>/` (training `metrics.csv`, test result JSON files).

**Names:** row labels use the paper names. LiteEL-Seg = `mnv3_os16_aspp`, LiteEL-Seg-S32 = `final_e6`, DeepLabV3+ ResNet-50 =
`final_r50`. The generated files in `results/tables/` keep the older labels "G2" and "final_e6"; see the mapping table in `README.md`.

| Train config | Model config | Runs (results/per_run) | Status | Paper table / row |
|---|---|---|---|---|
| `configs/train/calib_deeplabv3plus_r50.yaml` | `deeplabv3plus_r50.yaml` | `calib_deeplabv3plus_r50` | development | T8 only (index of every run); development step described in docs/reports |
| `configs/train/e1_lowweight.yaml` | `stage1_base.yaml` | `e1_lowweight` | paper | T6 path 'E1' |
| `configs/train/e2_res448.yaml` | `stage1_base.yaml` | `e2_res448` | paper | T6 path 'E2: resolution 448' |
| `configs/train/e3_medium.yaml` | `stage1_medium.yaml` | `e3_medium` | paper | T6 negative 'E3: MobileNetV4-M encoder' |
| `configs/train/e4_losses.yaml` | `stage1_base_heads.yaml` | `e4_losses` | paper | T6 negative 'E4: extra losses' |
| `configs/train/e5_small448_rarefix.yaml` | `stage1_base.yaml` | `e5_small448_rarefix` | paper | T6 negative 'E5: cap 10× on MNv4-S' (hold-out split) |
| `configs/train/e6_mnv3_448_rarefix.yaml` | `stage1_mnv3l.yaml` | `e6_mnv3_448_rarefix`, `e6_mnv3_448_rarefix_s43`, `e6_mnv3_448_rarefix_s44` | development | T8 only (index of every run); development step described in docs/reports |
| `configs/train/e7_pvs3_protocol.yaml` | `stage1_mnv3l.yaml` | `e7_pvs3_protocol`, `e7_pvs3_protocol_s43`, `e7_pvs3_protocol_s44`, `e7_pvs3_protocol_s45`, `e7_pvs3_protocol_s46` | paper | T2/T3 'LiteEL-Seg-S32 network, PV-S3 way' (e7) |
| `configs/train/e89_kd_context.yaml` | `stage1_mnv3l_ctx.yaml` | – | development | T8 only (index of every run); development step described in docs/reports |
| `configs/train/e8_kd.yaml` | `stage1_mnv3l.yaml` | `e8_kd`, `e8_kd_s43`, `e8_kd_s44` | paper | T6 negative 'E8: knowledge distillation from DeepLabV3+ ResNet-50' |
| `configs/train/e9_context.yaml` | `stage1_mnv3l_ctx.yaml` | `e9_context` | paper | T6 negative 'E9: context block' |
| `configs/train/eff_b1.yaml` | `stage1_effb1.yaml` | `eff_b1`, `eff_b1_s43`, `eff_b1_s44` | paper | T6 negative 'EfficientNet-B1 encoder' (s43 re-evaluated at epoch 100, see docs/errata) |
| `configs/train/eff_b2.yaml` | `stage1_effb2.yaml` | – | development | T8 only (index of every run); development step described in docs/reports |
| `configs/train/final_e6.yaml` | `stage1_mnv3l.yaml` | `final_e6`, `final_e6_s43`, `final_e6_s44`, `final_e6_s45`, `final_e6_s46` | paper | T4/T5 'LiteEL-Seg-S32 (ours)'; T3; T6 path 'E6 = LiteEL-Seg-S32' and 2×2 'OS 32, plain lateral' |
| `configs/train/final_r50.yaml` | `deeplabv3plus_r50.yaml` | `final_r50`, `final_r50_s43`, `final_r50_s44`, `final_r50_s45`, `final_r50_s46` | paper | T4/T5 reference 'DeepLabV3+ ResNet-50'; T3 |
| `configs/train/g2_aspp128.yaml` | `stage1_mnv3l_os16_aspp128.yaml` | `g2_aspp128`, `g2_aspp128_s43`, `g2_aspp128_s44` | paper | T6 negative 'LiteEL-Seg + ASPP 128 (H1)' |
| `configs/train/g2_aspp128_skipatt.yaml` | `stage1_mnv3l_os16_aspp128_skipatt.yaml` | `g2_aspp128_skipatt`, `g2_aspp128_skipatt_s43`, `g2_aspp128_skipatt_s44` | paper | T6 negative 'LiteEL-Seg + both (H3)' |
| `configs/train/g2_pvs3_protocol.yaml` | `stage1_mnv3l_os16_aspp.yaml` | `g2_pvs3_protocol`, `g2_pvs3_protocol_s43`, `g2_pvs3_protocol_s44`, `g2_pvs3_protocol_s45`, `g2_pvs3_protocol_s46` | paper | T2/T3 'LiteEL-Seg network, PV-S3 way' |
| `configs/train/g2_skipatt.yaml` | `stage1_mnv3l_os16_aspp_skipatt.yaml` | `g2_skipatt`, `g2_skipatt_s43`, `g2_skipatt_s44` | paper | T6 negative 'LiteEL-Seg + stride-8 coordinate attention (H2)' |
| `configs/train/inter_cap20.yaml` | `stage1_mnv3l.yaml` | `inter_cap20` | paper | T6 negative 'LiteEL-Seg-S32, interconnect cap 20×' |
| `configs/train/long200.yaml` | `stage1_mnv3l.yaml` | `long200` | paper | T6 negative 'LiteEL-Seg-S32, 200 epochs' |
| `configs/train/lovasz_ft.yaml` | `stage1_mnv3l.yaml` | `lovasz_ft` | paper | T6 negative 'LiteEL-Seg-S32 + Lovász fine-tune' |
| `configs/train/mnv3_aspp.yaml` | `stage1_mnv3l_aspp.yaml` | `mnv3_aspp`, `mnv3_aspp_s43`, `mnv3_aspp_s44` | paper | T6 2×2 'OS 32 + LightASPP (G1)' |
| `configs/train/mnv3_os16.yaml` | `stage1_mnv3l_os16.yaml` | `mnv3_os16`, `mnv3_os16_s43`, `mnv3_os16_s44` | paper | T6 2×2 'OS 16, plain lateral' |
| `configs/train/mnv3_os16_aspp.yaml` | `stage1_mnv3l_os16_aspp.yaml` | `mnv3_os16_aspp`, `mnv3_os16_aspp_s43`, `mnv3_os16_aspp_s44`, `mnv3_os16_aspp_s45`, `mnv3_os16_aspp_s46` | paper | T4/T5 'LiteEL-Seg (ours)' (seeds 42-44; 45-46 in the paper suite); T3; T6 path 'LiteEL-Seg' and 2×2 'OS 16 + LightASPP' |
| `configs/train/mnv3_wide.yaml` | `stage1_mnv3l_wide.yaml` | `mnv3_wide` | paper | T6 negative 'MobileNetV3-L, wide decoder' |
| `configs/train/ps_b1_lraspp.yaml` | `ps_b1_lraspp.yaml` | `ps_b1_lraspp`, `ps_b1_lraspp_s43`, `ps_b1_lraspp_s44`, `ps_b1_lraspp_s45`, `ps_b1_lraspp_s46` | paper | T4/T5 'LR-ASPP MobileNetV3-L' |
| `configs/train/ps_b1_lraspp_pvs3.yaml` | `ps_b1_lraspp.yaml` | `ps_b1_lraspp_pvs3`, `ps_b1_lraspp_pvs3_s43`, `ps_b1_lraspp_pvs3_s44`, `ps_b1_lraspp_pvs3_s45`, `ps_b1_lraspp_pvs3_s46` | paper | T2/T3 'LR-ASPP MobileNetV3-L, PV-S3 way' |
| `configs/train/ps_b2_segformer_b0.yaml` | `ps_b2_segformer_b0.yaml` | `ps_b2_segformer_b0`, `ps_b2_segformer_b0_s43`, `ps_b2_segformer_b0_s44`, `ps_b2_segformer_b0_s45`, `ps_b2_segformer_b0_s46` | paper | T4/T5 'SegFormer-B0' |
| `configs/train/ps_b2_segformer_b0_pvs3.yaml` | `ps_b2_segformer_b0.yaml` | – | prepared, not run | SegFormer-B0 was not among the two baselines selected on validation |
| `configs/train/ps_b3_unet_r18.yaml` | `ps_b3_unet_r18.yaml` | `ps_b3_unet_r18`, `ps_b3_unet_r18_s43`, `ps_b3_unet_r18_s44`, `ps_b3_unet_r18_s45`, `ps_b3_unet_r18_s46` | paper | T4/T5 'U-Net ResNet-18' |
| `configs/train/ps_b3_unet_r18_pvs3.yaml` | `ps_b3_unet_r18.yaml` | – | prepared, not run | U-Net ResNet-18 was not among the two baselines selected on validation |
| `configs/train/ps_b4_dlv3p_mnv2.yaml` | `ps_b4_dlv3p_mnv2.yaml` | `ps_b4_dlv3p_mnv2`, `ps_b4_dlv3p_mnv2_s43`, `ps_b4_dlv3p_mnv2_s44`, `ps_b4_dlv3p_mnv2_s45`, `ps_b4_dlv3p_mnv2_s46` | paper | T4/T5 'DeepLabV3+ MobileNetV2' |
| `configs/train/ps_b4_dlv3p_mnv2_pvs3.yaml` | `ps_b4_dlv3p_mnv2.yaml` | `ps_b4_dlv3p_mnv2_pvs3`, `ps_b4_dlv3p_mnv2_pvs3_s43`, `ps_b4_dlv3p_mnv2_pvs3_s44`, `ps_b4_dlv3p_mnv2_pvs3_s45`, `ps_b4_dlv3p_mnv2_pvs3_s46` | paper | T2/T3 'DeepLabV3+ MobileNetV2, PV-S3 way' |
| `configs/train/ps_csb_b1.yaml` | `ps_csb_b1.yaml` | `ps_csb_b1`, `ps_csb_b1_s43`, `ps_csb_b1_s44`, `ps_csb_b1_s45`, `ps_csb_b1_s46` | paper | T7 'LR-ASPP MobileNetV3-L' |
| `configs/train/ps_csb_b2.yaml` | `ps_csb_b2.yaml` | – | prepared, not run | not selected on validation |
| `configs/train/ps_csb_b3.yaml` | `ps_csb_b3.yaml` | – | prepared, not run | not selected on validation |
| `configs/train/ps_csb_b4.yaml` | `ps_csb_b4.yaml` | `ps_csb_b4`, `ps_csb_b4_s43`, `ps_csb_b4_s44`, `ps_csb_b4_s45`, `ps_csb_b4_s46` | paper | T7 'DeepLabV3+ MobileNetV2' |
| `configs/train/ps_csb_e6.yaml` | `ps_csb_e6.yaml` | `ps_csb_e6`, `ps_csb_e6_s43`, `ps_csb_e6_s44`, `ps_csb_e6_s45`, `ps_csb_e6_s46` | paper | T7 'LiteEL-Seg-S32 (ours)' |
| `configs/train/ps_csb_g2.yaml` | `ps_csb_g2.yaml` | `ps_csb_g2`, `ps_csb_g2_s43`, `ps_csb_g2_s44`, `ps_csb_g2_s45`, `ps_csb_g2_s46` | paper | T7 'LiteEL-Seg (ours)' |
| `configs/train/ps_csb_r50.yaml` | `ps_csb_r50.yaml` | `ps_csb_r50`, `ps_csb_r50_s43`, `ps_csb_r50_s44`, `ps_csb_r50_s45`, `ps_csb_r50_s46` | paper | T7 'DeepLabV3+ ResNet-50' |
| `configs/train/pvs3_repro_deeplabv3plus_r50.yaml` | `deeplabv3plus_r50_os8.yaml` | `pvs3_repro_deeplabv3plus_r50` | paper | T2 'DeepLabV3+ ResNet-50, our re-implementation of their recipe' |
| `configs/train/stage1_base.yaml` | `stage1_base.yaml` | `stage1_base` | development | T8 only (index of every run); development step described in docs/reports |
| `configs/train/stage1_base_v2.yaml` | `stage1_base.yaml` | `stage1_base_v2` | paper | T6 path 'stage1_base_v2 (MNv4-S, 299 px)' |
| `configs/train/stage2_structure.yaml` | `stage2_structure.yaml` | – | development | T8 only (index of every run); development step described in docs/reports |
| `configs/train/stage2_structure_v2.yaml` | `stage2_structure.yaml` | `stage2_structure_v2` | development | T8 only (index of every run); development step described in docs/reports |
| `configs/train/stage3_full.yaml` | `stage3_full.yaml` | – | development | T8 only (index of every run); development step described in docs/reports |
| `configs/train/stage3_full_v2.yaml` | `stage3_full.yaml` | `stage3_full_v2` | development | T8 only (index of every run); development step described in docs/reports |

**Not produced by a config of its own:**
- **PV-MambaSeg:** attempted and skipped; the released code cannot build the model. The reasons are in
  `docs/skipped/ps_b5_pvmambaseg.txt`. There is no config.
- **Weight soups** (T6 "greedy / uniform weight soup"): `src/engine/soup.py`, run by `scripts/run_push55.ps1` on the LiteEL-Seg-S32 seeds.
- **Flip-TTA rows** (`tta_*` runs): `scripts/*_test.py --tta`.
- **The official PV-S3 run** (T2): `third_party/PV-S3/`.

## Model configs

| Model config | Used by train configs |
|---|---|
| `configs/model/deeplabv3plus_r50.yaml` | `calib_deeplabv3plus_r50`, `final_r50` |
| `configs/model/deeplabv3plus_r50_os8.yaml` | `pvs3_repro_deeplabv3plus_r50` |
| `configs/model/ps_b1_lraspp.yaml` | `ps_b1_lraspp`, `ps_b1_lraspp_pvs3` |
| `configs/model/ps_b2_segformer_b0.yaml` | `ps_b2_segformer_b0`, `ps_b2_segformer_b0_pvs3` |
| `configs/model/ps_b3_unet_r18.yaml` | `ps_b3_unet_r18`, `ps_b3_unet_r18_pvs3` |
| `configs/model/ps_b4_dlv3p_mnv2.yaml` | `ps_b4_dlv3p_mnv2`, `ps_b4_dlv3p_mnv2_pvs3` |
| `configs/model/ps_csb_b1.yaml` | `ps_csb_b1` |
| `configs/model/ps_csb_b2.yaml` | `ps_csb_b2` |
| `configs/model/ps_csb_b3.yaml` | `ps_csb_b3` |
| `configs/model/ps_csb_b4.yaml` | `ps_csb_b4` |
| `configs/model/ps_csb_e6.yaml` | `ps_csb_e6` |
| `configs/model/ps_csb_g2.yaml` | `ps_csb_g2` |
| `configs/model/ps_csb_r50.yaml` | `ps_csb_r50` |
| `configs/model/stage1_base.yaml` | `e1_lowweight`, `e2_res448`, `e5_small448_rarefix`, `stage1_base`, `stage1_base_v2` |
| `configs/model/stage1_base_heads.yaml` | `e4_losses` |
| `configs/model/stage1_effb1.yaml` | `eff_b1` |
| `configs/model/stage1_effb2.yaml` | `eff_b2` |
| `configs/model/stage1_medium.yaml` | `e3_medium` |
| `configs/model/stage1_mnv3l.yaml` | `e6_mnv3_448_rarefix`, `e7_pvs3_protocol`, `e8_kd`, `final_e6`, `inter_cap20`, `long200`, `lovasz_ft` |
| `configs/model/stage1_mnv3l_aspp.yaml` | `mnv3_aspp` |
| `configs/model/stage1_mnv3l_ctx.yaml` | `e89_kd_context`, `e9_context` |
| `configs/model/stage1_mnv3l_os16.yaml` | `mnv3_os16` |
| `configs/model/stage1_mnv3l_os16_aspp.yaml` | `g2_pvs3_protocol`, `mnv3_os16_aspp` |
| `configs/model/stage1_mnv3l_os16_aspp128.yaml` | `g2_aspp128` |
| `configs/model/stage1_mnv3l_os16_aspp128_skipatt.yaml` | `g2_aspp128_skipatt` |
| `configs/model/stage1_mnv3l_os16_aspp_skipatt.yaml` | `g2_skipatt` |
| `configs/model/stage1_mnv3l_wide.yaml` | `mnv3_wide` |
| `configs/model/stage2_structure.yaml` | `stage2_structure`, `stage2_structure_v2` |
| `configs/model/stage3_full.yaml` | `stage3_full`, `stage3_full_v2` |
