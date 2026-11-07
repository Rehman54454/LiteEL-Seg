# LiteEL-Seg: protocol audit, fair benchmark and a lightweight model for EL defect segmentation

Code, configs, split lists and result files for the paper. **No dataset files and no model weights are included.**

**Author:** Muhammad Abdul Rehman Zafar, Department of Computer Engineering, Capital University of Science and Technology (CUST),
Islamabad, Pakistan.

## Summary

Published scores on UCF-EL defect segmentation (e.g. PV-S3) exclude the background class from both the loss and the metric.
We show that this protocol hides near-total false positives: models trained that way score
73–87 mIoU on the PV-S3 metric but only 6–9 when
background is counted, and the official PV-S3 code reproduces the behaviour (80.88 on its own metric). We then benchmark
seven models under one fair, pre-registered protocol (background counted, dataset-level confusion matrix, official test
split evaluated once, 5 seeds, Holm-corrected tests and TOST). Our 3.4 M-parameter LiteEL-Seg G2 reaches
**52.97 ± 1.29 mIoU_4**, statistically indistinguishable from DeepLabV3+-R50 (53.88 ± 1.06; Holm p =
0.51) at 14.7× fewer GFLOPs and
5.4× lower CPU latency; equivalence at ±2 points is
not shown (TOST p = 0.093; G2 is at most 2.31 points
lower). An off-the-shelf LR-ASPP matches G2 on UCF-EL but drops 6 points on a second dataset (CSB), where G2 and final_e6 stay
on par with R50. All claims with their evidence are listed in `CLAIMS.md`.

## Folder structure

```
LiteEL-Seg/
├── configs/                  # all configs; INDEX.md maps config -> runs -> paper table
│   ├── model/                # model definitions
│   ├── train/                # training recipes (paper and development)
│   ├── default.yaml          # base config (data paths via DATA_ROOT)
│   └── INDEX.md              # config -> run names -> table row, paper vs development
├── data_splits/              # split lists only (no images)
│   ├── csb/                  # CSB official split
│   ├── holdout/              # development hold-out split
│   ├── pvs3/                 # PV-S3 lists (ours, upstream, official run)
│   ├── ucf_el/               # UCF-EL train/val/test used for all numbers
│   └── … 1 file(s)
├── docs/                     # all project reports, pre-registration, final report
│   ├── errata/               # erratum file
│   ├── reports/              # development reports (dataset ... tweak)
│   ├── skipped/              # why B5 PV-MambaSeg was skipped
│   └── … 4 file(s)
├── reproduce/                # one script per paper table (full pipeline or --from-results)
├── results/                  # all numbers behind the paper (small text files)
│   ├── dev/                  # development selections and protocol comparison
│   ├── errata/               # eff_b1 s43 re-evaluation
│   ├── paper_suite/          # baseline cost, validation selection, CSB class weights
│   ├── per_run/              # per run: training metrics.csv and test result JSON (157 runs)
│   ├── pvs3_official/        # final evaluation printed by the official PV-S3 code
│   ├── stats/                # main / pvs3 / csb statistics (Welch, paired, TOST, Holm, bootstrap)
│   ├── tables/               # T1-T8 as .md, .tex and .csv
│   ├── efficiency.json       # params, FLOPs, latency, throughput, ONNX check
│   └── experiment_index.csv  # one row per run
├── scripts/                  # train / evaluate / splits / protocol comparison / development runners
│   ├── paper_suite/          # paper suite: registry, test eval, statistics, efficiency, tables, figures, runners
│   └── … 43 file(s)
├── src/                      # library: models, data, losses, metrics (both protocols), training / evaluation engine
│   ├── data/                 # dataset, transforms, copy-paste, split helpers
│   ├── engine/               # trainer, evaluator, EMA, scheduler, checkpoints, weight soups
│   ├── losses/               # CE, Dice, OHEM, focal, Lovász, KD, boundary, class weights
│   ├── metrics/              # confusion matrix, ours + PV-S3 metric, FLOPs
│   ├── models/               # LiteEL-Seg, encoders, decoder, heads, baselines factory
│   ├── utils/                # config loader (env-var paths), logging, seeding
│   └── … 1 file(s)
├── tests/                    # pytest suite
│   └── … 11 file(s)
├── third_party/              # no third-party code; PV-S3 command, patch, references
│   └── PV-S3/                # upstream URL, exact command, pin_memory patch, ignore_index file:line
├── .gitignore                # keeps data, outputs and weights out of git
├── CITATION.cff              # how to cite this code
├── CLAIMS.md                 # every paper claim -> number -> results file -> table -> config -> command
├── environment.yml           # exact conda environment (c2f-seg)
├── LICENSE                   # MIT
├── PACKAGE_REPORT.md         # checks run on this package
├── README.md                 # this file
├── RELEASE_ASSETS.md         # checkpoints (released separately) with sha256
└── requirements.txt          # exact pip packages
```

## Installation

```
git clone https://github.com/Rehman54454/LiteEL-Seg.git
cd LiteEL-Seg
conda env create -f environment.yml      # exact versions of the environment used for the paper (python 3.10, torch 2.7 + cu128)
conda activate liteel-seg
# alternative: pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## Data (not included)

No dataset files are included in this package. Download them yourself:

| Dataset | Source | Place it at (default) | Or set |
|---|---|---|---|
| UCF-EL-Defect | https://github.com/ucf-photovoltaics/UCF-EL-Defect | `data/UCF-EL-Defect/` (must contain `training/data/{train,test}/{images,annotations}`) | `DATA_ROOT` |
| CSB benchmark (`dataset_20221008`) | https://github.com/TheMakiran/BenchmarkELimages | `data/CSB/` (`python scripts/paper_suite/csb_download.py` downloads it there; then `python scripts/paper_suite/csb_prepare.py`) | `CSB_ROOT` |
| PV-S3 code (only for the faithfulness run) | https://github.com/abj247/PV-S3 | `third_party/PV-S3/upstream/` | `PVS3_ROOT` |

Config paths use `${DATA_ROOT:-data/UCF-EL-Defect}` / `${CSB_ROOT:-data/CSB}` (expanded in `src/utils/logger.py`). The split lists
used for every number are in `data_splits/` (file names only). Optional: `PAPER_PY` selects the python used by the PowerShell
runners, `PVS3_PY` / `PVS3_WORKSPACE` the separate PV-S3 environment and workspace.

## Usage (run everything from this folder)

```
# train one model (final recipe), one seed; --resume continues after an interruption
python scripts/train.py --config configs/train/mnv3_os16_aspp.yaml --resume --set seed=43 run_name=mnv3_os16_aspp_s43

# evaluate a checkpoint on the official test split, our protocol and the PV-S3 metric (both are reported)
python scripts/evaluate.py --config configs/train/mnv3_os16_aspp.yaml --ckpt outputs/checkpoints/mnv3_os16_aspp/last.pt --tag _last
python scripts/paper_suite/test_eval.py --models g2 e6 r50          # every seed of registry models -> outputs/paper_suite/test/
python scripts/eval_protocols.py                                    # protocol comparison (UCF test vs PV-S3 list)

# statistics (Welch, paired, TOST, Holm, image bootstrap) and efficiency (FLOPs, params, ONNX, CPU/GPU latency)
python scripts/paper_suite/stats.py --group main                    # also: --group pvs3, --group csb
python scripts/paper_suite/efficiency.py --models g2 e6 r50 b1 b2 b3 b4

# one script per paper table: full pipeline, or rebuild the table from the shipped results only
python reproduce/T1.py   ...   python reproduce/T8.py
python reproduce/T4.py --from-results                               # -> outputs/regenerated_tables/
python scripts/paper_suite/tables.py --from-results --out outputs/regenerated_tables   # all tables

# figures (code only; needs data and checkpoints)
python scripts/paper_suite/figures.py --only 1 2 3 4 5 6 7 8

# tests
python -m pytest -q tests
```

Whole paper suite in one go (Windows PowerShell, resumable): `scripts/paper_suite/run_suite.ps1`.

## Model zoo (official UCF-EL test, our protocol, 5 seeds)

| Model | Train config | Params (M) | GFLOPs @448 | mIoU_4 ± std |
|---|---|---|---|---|
| LiteEL-Seg G2 (ours) | `mnv3_os16_aspp` | 3.43 | 3.85 | 52.97 ± 1.29 |
| LiteEL-Seg final_e6 (ours) | `final_e6` | 3.17 | 2.28 | 51.75 ± 1.43 |
| DeepLabV3+ ResNet-50 | `final_r50` | 26.68 | 56.55 | 53.88 ± 1.06 |
| LR-ASPP MobileNetV3-L | `ps_b1_lraspp` | 3.22 | 3.19 | 53.20 ± 0.78 |
| SegFormer-B0 | `ps_b2_segformer_b0` | 3.72 | 10.37 | 49.05 ± 0.85 |
| U-Net ResNet-18 | `ps_b3_unet_r18` | 14.33 | 33.47 | 49.64 ± 0.72 |
| DeepLabV3+ MobileNetV2 | `ps_b4_dlv3p_mnv2` | 4.38 | 9.49 | 51.10 ± 1.52 |

Checkpoints are released separately (see `RELEASE_ASSETS.md` for names and sha256); they are not part of this package.

## Citation and licences

- Code: MIT (`LICENSE`); cite this work with `CITATION.cff`.
- **UCF-EL-Defect dataset** (follow the licence of https://github.com/ucf-photovoltaics/UCF-EL-Defect). Citation as given
  in its README:
  J. Fioresi, D. J. Colvin, R. Frota, R. Gupta, M. Li, H. P. Seigneur, S. Vyas, S. Oliveira, M. Shah, K. O. Davis,
  "Automated Defect Detection and Localization in Photovoltaic Cells Using Semantic Segmentation of Electroluminescence
  Images", *IEEE Journal of Photovoltaics*, doi:10.1109/JPHOTOV.2021.3131059.
- **CSB benchmark** (https://github.com/TheMakiran/BenchmarkELimages; follow its licence). The CSB data used here is
  **`dataset_20221008`**, which must be cited as:

  ```bibtex
  @article{pratt2023benchmark,
    title={A benchmark dataset for defect detection and classification in electroluminescence images of PV modules using semantic segmentation},
    author={Pratt, Lawrence and Mattheus, Jana and Klein, Richard},
    journal={Systems and Soft Computing},
    volume={5},
    pages={200048},
    year={2023},
    publisher={Elsevier}
  }
  ```

  Related prior work by the same group (not the dataset citation): L. Pratt, D. Govender, R. Klein, "Defect detection and
  quantification in electroluminescence images of solar PV modules using U-net semantic segmentation", *Renewable Energy*
  178, 1211–1222, 2021 (`pratt2021defect`).
- **PV-S3** (its code is not redistributed here; see `third_party/PV-S3/README.md`). Citation as given in
  https://github.com/abj247/PV-S3:
  A. Jha, Y. Rawat, S. Vyas, "Advancing automatic photovoltaic defect detection using semi-supervised semantic segmentation
  of electroluminescence images" (arXiv:2404.13693).

## How to cite this repository

Generated from `CITATION.cff` (GitHub also offers it under "Cite this repository"). The paper citation will be added after
publication.

```bibtex
@software{zafar2026liteelseg,
  author    = {Zafar, Muhammad Abdul Rehman},
  title     = {LiteEL-Seg: lightweight semantic segmentation of electroluminescence images of solar cells},
  version   = {1.0.0},
  year      = {2026},
  month     = {11},
  license   = {MIT},
  url       = {https://github.com/Rehman54454/LiteEL-Seg},
  note      = {Department of Computer Engineering, Capital University of Science and Technology (CUST), Islamabad, Pakistan}
}
% Paper: to be added after publication.
```
