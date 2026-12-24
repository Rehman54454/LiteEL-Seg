# Checkpoints to attach as GitHub release assets

The checkpoints are NOT part of this code package; they are attached separately as release assets. Nothing has been uploaded yet. Verify downloads with the sha256 column. Attach these files (EMA weights inside `ema.module`; load with `src.engine.evaluator.load_ema_model`).

Asset names use the config names. Paper names:

| Asset prefix | Model in the paper | Training |
|---|---|---|
| `mnv3_os16_aspp` | LiteEL-Seg | UCF-EL, final recipe |
| `final_e6` | LiteEL-Seg-S32 | UCF-EL, final recipe |
| `final_r50` | DeepLabV3+ ResNet-50 | UCF-EL, final recipe |
| `ps_b1_lraspp` | LR-ASPP MobileNetV3-L | UCF-EL, final recipe |
| `ps_b4_dlv3p_mnv2` | DeepLabV3+ MobileNetV2 | UCF-EL, final recipe |
| `g2_pvs3_protocol` | LiteEL-Seg | UCF-EL, PV-S3 protocol (background ignored) |
| `e7_pvs3_protocol` | LiteEL-Seg-S32 | UCF-EL, PV-S3 protocol (background ignored) |
| `ps_csb_g2` | LiteEL-Seg | CSB |
| `ps_csb_e6` | LiteEL-Seg-S32 | CSB |
| `ps_csb_r50` | DeepLabV3+ ResNet-50 | CSB |
| `ps_csb_b1` | LR-ASPP MobileNetV3-L | CSB |
| `ps_csb_b4` | DeepLabV3+ MobileNetV2 | CSB |

| Asset name | Source checkpoint | MB | sha256 |
|---|---|---|---|
| mnv3_os16_aspp_seed42_last.pt | `outputs\checkpoints\mnv3_os16_aspp\last.pt` | 53.1 | `1c3de14a345e29e65cb131917a4d3155ea618e4872149dd1cda0ea2e88cb5cf3` |
| mnv3_os16_aspp_seed43_last.pt | `outputs\checkpoints\mnv3_os16_aspp_s43\last.pt` | 53.1 | `f3dd56e5aa716038cc798ec967ac412fc8417a89616454d239cd63bd31b4b4f4` |
| mnv3_os16_aspp_seed44_last.pt | `outputs\checkpoints\mnv3_os16_aspp_s44\last.pt` | 53.1 | `98a09af172b167c3c5a0d3ff17b10d876f5a640ed8baca1c924fbe97782e3727` |
| mnv3_os16_aspp_seed45_last.pt | `outputs\paper_suite\checkpoints\mnv3_os16_aspp_s45\last.pt` | 53.1 | `55b6b76029c77a9e20bdfd4e842fde38f2fbc8d5b6034d9307320c7cb66d5290` |
| mnv3_os16_aspp_seed46_last.pt | `outputs\paper_suite\checkpoints\mnv3_os16_aspp_s46\last.pt` | 53.1 | `9d2eaf2a9bb1ce1bbf5fef49cefb53c4d2aaa44bc5c01a03b2d1ba93d5e80db6` |
| final_e6_seed42_last.pt | `outputs\checkpoints\final_e6\last.pt` | 49.0 | `e1af2a5c6e02b179c73db01ed3a855714309918cd0e6bb726008b5e92c65ed2c` |
| final_e6_seed43_last.pt | `outputs\checkpoints\final_e6_s43\last.pt` | 49.0 | `adeddec62e418b203210a6dec36e8176368a512474661e2d12eff9332b7710ff` |
| final_e6_seed44_last.pt | `outputs\checkpoints\final_e6_s44\last.pt` | 49.0 | `6dfb238671b6eec14e64c807d182596a7b874e4f5c62f2ece6b1be8c2b278150` |
| final_e6_seed45_last.pt | `outputs\paper_suite\checkpoints\final_e6_s45\last.pt` | 49.0 | `f496de16ea5230caf4837cbbe5018fedae8b3504c83ac3cdd62c045d37c49094` |
| final_e6_seed46_last.pt | `outputs\paper_suite\checkpoints\final_e6_s46\last.pt` | 49.0 | `56e5d75cfcb1a86dc0f68c48d85c1b2cb91ad044cf8d3ea13ff3ea02f6176c5f` |
| final_r50_seed42_last.pt | `outputs\checkpoints\final_r50\last.pt` | 407.9 | `686632d32ebb531997e314ffeffdeac61533f8bcd06ca7873af1b433195e945c` |
| final_r50_seed43_last.pt | `outputs\checkpoints\final_r50_s43\last.pt` | 407.9 | `cc73b141abc549a46d79c6b83b94b76fc37db140c66fb69f56d353e2cc9fe301` |
| final_r50_seed44_last.pt | `outputs\checkpoints\final_r50_s44\last.pt` | 407.9 | `4010f3bc99774bf994a241db0a0d5f7ecea97468b1b0bce40f1f95a4105645b7` |
| final_r50_seed45_last.pt | `outputs\paper_suite\checkpoints\final_r50_s45\last.pt` | 407.9 | `b91ebb5ed5b5b5c312103e65ffeac5558ab00b466f02baab63383c738e297e26` |
| final_r50_seed46_last.pt | `outputs\paper_suite\checkpoints\final_r50_s46\last.pt` | 407.9 | `74566e7925356f19455f8fe0b9c989d496cf400335a5c9d26a7c39d32421d38b` |
| ps_b1_lraspp_seed42_last.pt | `outputs\paper_suite\checkpoints\ps_b1_lraspp\last.pt` | 49.7 | `cb88b5149374178531d572162436f680e9559c4c479b579add2b76f2ac519d1f` |
| ps_b1_lraspp_seed43_last.pt | `outputs\paper_suite\checkpoints\ps_b1_lraspp_s43\last.pt` | 49.7 | `1ccb2028168ea84082bbfd02c891499bbe2fad372f8e874489932376565bd164` |
| ps_b1_lraspp_seed44_last.pt | `outputs\paper_suite\checkpoints\ps_b1_lraspp_s44\last.pt` | 49.7 | `d7942c7cd708ca3375b7d13af71ec314daaff1b9b45af0a8fd422e0c5366efc4` |
| ps_b1_lraspp_seed45_last.pt | `outputs\paper_suite\checkpoints\ps_b1_lraspp_s45\last.pt` | 49.7 | `1a7c2af79c18cc43cf2ed9ef01046ce2651411d2e33c791f4953e058a563ab29` |
| ps_b1_lraspp_seed46_last.pt | `outputs\paper_suite\checkpoints\ps_b1_lraspp_s46\last.pt` | 49.7 | `dea4807769ed22f09acf1e253e8242b71882dd0af2f1826f5c22d4a3e40439d4` |
| ps_b4_dlv3p_mnv2_seed42_last.pt | `outputs\paper_suite\checkpoints\ps_b4_dlv3p_mnv2\last.pt` | 67.5 | `3da5bc1362d472b58ca24660b8ad5a9c1dc0af25fe68c9018dc0a3eb08437df2` |
| ps_b4_dlv3p_mnv2_seed43_last.pt | `outputs\paper_suite\checkpoints\ps_b4_dlv3p_mnv2_s43\last.pt` | 67.5 | `c194c2f53c6612519b7d84190c078e1dec42605e266287d61aa4a65b110801bc` |
| ps_b4_dlv3p_mnv2_seed44_last.pt | `outputs\paper_suite\checkpoints\ps_b4_dlv3p_mnv2_s44\last.pt` | 67.5 | `8b7192c8198b87d04fd2bab98ab526e648595342aad7ade24db257832fbe5069` |
| ps_b4_dlv3p_mnv2_seed45_last.pt | `outputs\paper_suite\checkpoints\ps_b4_dlv3p_mnv2_s45\last.pt` | 67.5 | `183bf8780affdebff27436d06805f895cdde8a604f5c2c5baca7d667312bfb5f` |
| ps_b4_dlv3p_mnv2_seed46_last.pt | `outputs\paper_suite\checkpoints\ps_b4_dlv3p_mnv2_s46\last.pt` | 67.5 | `86195ba936aec9c59f5871f7cfec06cf492a6def052151057dbbf523f04f76d8` |
| g2_pvs3_protocol_seed42_last.pt | `outputs\checkpoints\g2_pvs3_protocol\last.pt` | 39.9 | `8812a1fcd439abbabfa88658e6a899d06073f20f5debd10ed1305d42257f1a09` |
| g2_pvs3_protocol_seed43_last.pt | `outputs\checkpoints\g2_pvs3_protocol_s43\last.pt` | 39.9 | `4dd8935f85116fec685da2787034c4479de7dfa411aa340f510fef8bbe114e1d` |
| g2_pvs3_protocol_seed44_last.pt | `outputs\checkpoints\g2_pvs3_protocol_s44\last.pt` | 39.9 | `4ecbe42f060ecaad45dc14d6b0aebe003d738c9e0c9d671264a07f98af4b3a3a` |
| g2_pvs3_protocol_seed45_last.pt | `outputs\paper_suite\checkpoints\g2_pvs3_protocol_s45\last.pt` | 39.9 | `2222fafde2c59c8c99aaee3c240f368e1cb9e131b2d1ae8553fc128e04d1649d` |
| g2_pvs3_protocol_seed46_last.pt | `outputs\paper_suite\checkpoints\g2_pvs3_protocol_s46\last.pt` | 39.9 | `eda8879401855392388ff1245dd1a68187f48a98b70cdeae310e19f1dbe2aaf8` |
| e7_pvs3_protocol_seed42_last.pt | `outputs\checkpoints\e7_pvs3_protocol\last.pt` | 36.8 | `8e924a1f8f4fb32494e041abb9802195050cc7e42b6fcc07c2aa82b26e7799f2` |
| e7_pvs3_protocol_seed43_last.pt | `outputs\paper_suite\checkpoints\e7_pvs3_protocol_s43\last.pt` | 36.8 | `3619a0be86fa3bc4c96a31ab1b699355b96a76a0bbe5ad2efe6c50d5a8c8200d` |
| e7_pvs3_protocol_seed44_last.pt | `outputs\paper_suite\checkpoints\e7_pvs3_protocol_s44\last.pt` | 36.8 | `6c8bcf05770dac28b6c86df7bfbdf05ff984bedf9a50145bd378dac36c252b8a` |
| e7_pvs3_protocol_seed45_last.pt | `outputs\paper_suite\checkpoints\e7_pvs3_protocol_s45\last.pt` | 36.8 | `8d4d79d3e67ea8837f7d61d8d1ebb8f87d8dc7398266b5afdd556de50f97ff11` |
| e7_pvs3_protocol_seed46_last.pt | `outputs\paper_suite\checkpoints\e7_pvs3_protocol_s46\last.pt` | 36.8 | `09321bab4b709ceeaf49c1243a2c01cbff21ef2b307cc5f1df2081a7c68c3598` |
| ps_csb_g2_seed42_last.pt | `outputs\paper_suite\checkpoints\ps_csb_g2\last.pt` | 53.1 | `de8f445c792133df22617ec56023e85c387f619ad3567ddf47960913aa77b952` |
| ps_csb_g2_seed43_last.pt | `outputs\paper_suite\checkpoints\ps_csb_g2_s43\last.pt` | 53.1 | `4e0470ac37ccfd26e367261853d60e0aeb6ed15b64ba37aae94fd33fdf22216d` |
| ps_csb_g2_seed44_last.pt | `outputs\paper_suite\checkpoints\ps_csb_g2_s44\last.pt` | 53.1 | `7fdbfc63c5093586db76a51df9f110eecf7f181e70aebd61df26f182092f56ff` |
| ps_csb_g2_seed45_last.pt | `outputs\paper_suite\checkpoints\ps_csb_g2_s45\last.pt` | 53.1 | `035adb879fbb147618c640c0a07bc07fb8e164b8f624c85bfd331fa348d215e2` |
| ps_csb_g2_seed46_last.pt | `outputs\paper_suite\checkpoints\ps_csb_g2_s46\last.pt` | 53.1 | `c5e52c379887b8836247def39543256ae4e071434a8cf8371bcaf0f07c437b17` |
| ps_csb_e6_seed42_last.pt | `outputs\paper_suite\checkpoints\ps_csb_e6\last.pt` | 49.0 | `821c4077516a080516cd058391708fba7cc2daca5ceac8ac09de759017391b26` |
| ps_csb_e6_seed43_last.pt | `outputs\paper_suite\checkpoints\ps_csb_e6_s43\last.pt` | 49.0 | `6ff9f40c6e2209b61a3e59bc7cefc3eb5b78e26fd6a44784d069ebc12cc5f2f8` |
| ps_csb_e6_seed44_last.pt | `outputs\paper_suite\checkpoints\ps_csb_e6_s44\last.pt` | 49.0 | `22500e5faaf3a0a1ede2b27cdff3a93e76204a1f44d655d0742b08b41f8ebcfe` |
| ps_csb_e6_seed45_last.pt | `outputs\paper_suite\checkpoints\ps_csb_e6_s45\last.pt` | 49.0 | `9e99f4d51891d254c29d20cb7680cb652a105f26f5585165785e5cd818b1327c` |
| ps_csb_e6_seed46_last.pt | `outputs\paper_suite\checkpoints\ps_csb_e6_s46\last.pt` | 49.0 | `909ffa382d5cf1fb26d90c36a50b78e16b7720b7b9bdcb2d459ebb41f11b95ee` |
| ps_csb_r50_seed42_last.pt | `outputs\paper_suite\checkpoints\ps_csb_r50\last.pt` | 407.9 | `06b0fb59fe4fdfb1ac11647196825089e881814ce384845aa880eaf527b1451d` |
| ps_csb_r50_seed43_last.pt | `outputs\paper_suite\checkpoints\ps_csb_r50_s43\last.pt` | 407.9 | `a7864a7c178de0b80d3b02147334e90c759eaee02ed54d347886f8ff472666aa` |
| ps_csb_r50_seed44_last.pt | `outputs\paper_suite\checkpoints\ps_csb_r50_s44\last.pt` | 407.9 | `72829225b098194b8456a68f1cd28bafbc0a47f0969642d5c3919bb7e2f9b4e9` |
| ps_csb_r50_seed45_last.pt | `outputs\paper_suite\checkpoints\ps_csb_r50_s45\last.pt` | 407.9 | `01573755b49b576f4156c56959196b4cd34812bebc928a13472c7caf954ed54c` |
| ps_csb_r50_seed46_last.pt | `outputs\paper_suite\checkpoints\ps_csb_r50_s46\last.pt` | 407.9 | `f9f7c03452d2bcda3e0a761cb316225b88c7241f12425aa9b0b8ab89ddad577b` |
| ps_csb_b1_seed42_last.pt | `outputs\paper_suite\checkpoints\ps_csb_b1\last.pt` | 49.7 | `f574c92101fd5ca1243096a888abdfb432e972eab9766885dc351b256cc0de61` |
| ps_csb_b1_seed43_last.pt | `outputs\paper_suite\checkpoints\ps_csb_b1_s43\last.pt` | 49.7 | `8fceea7c6e7113861ade21df55abba5cb34df422f51a4f43913f8ad741f01632` |
| ps_csb_b1_seed44_last.pt | `outputs\paper_suite\checkpoints\ps_csb_b1_s44\last.pt` | 49.7 | `01b493e2cad998576c821f7a45bd34e3df3b237e4a4923dcd369d50d71fa5af2` |
| ps_csb_b1_seed45_last.pt | `outputs\paper_suite\checkpoints\ps_csb_b1_s45\last.pt` | 49.7 | `799377f52cb5d926e54ddaba406ba497c9374e636e999f1c02aee6d9b761cd6e` |
| ps_csb_b1_seed46_last.pt | `outputs\paper_suite\checkpoints\ps_csb_b1_s46\last.pt` | 49.7 | `9bb8b104a01e90c47f516dd598101ed0059c9a63605e86ac54436ed0ceb881c9` |
| ps_csb_b4_seed42_last.pt | `outputs\paper_suite\checkpoints\ps_csb_b4\last.pt` | 67.5 | `5747cc8486ebe0c7bcc1aac725fa37a3432948110adbc47a0bdf80901918c495` |
| ps_csb_b4_seed43_last.pt | `outputs\paper_suite\checkpoints\ps_csb_b4_s43\last.pt` | 67.5 | `9168c5e53cc6c69924d2b7e57d91b2063a1a6c33abf7ce062cdb6b67b0736ac2` |
| ps_csb_b4_seed44_last.pt | `outputs\paper_suite\checkpoints\ps_csb_b4_s44\last.pt` | 67.5 | `d1a56829e20fa9ab27ba671c593f66d6d20a0f14f704afe1a225326bb76fd503` |
| ps_csb_b4_seed45_last.pt | `outputs\paper_suite\checkpoints\ps_csb_b4_s45\last.pt` | 67.5 | `d2172c6064104659397f425f9e0e9c50a745fc128409615c04e812ef8be3028b` |
| ps_csb_b4_seed46_last.pt | `outputs\paper_suite\checkpoints\ps_csb_b4_s46\last.pt` | 67.5 | `f34b4be9a1ead6c1b251b8ddad6398678decbf28b422ff6013dbeed687cd191f` |
