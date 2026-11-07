# LiteEL-Seg

LiteEL-Seg segments electroluminescence (EL) images of solar cells at pixel level. It is a 3.4 M-parameter, 3.85-GFLOP network built for edge deployment. It recognises five classes:
- background
- crack
- contact
- interconnect
- corrosion

This repository reproduces every table of the paper. It contains:
- the code;
- the configs that produced the paper tables;
- one reproduce script per table.

The repository contains **no dataset files and no checkpoints**. The checkpoints are listed in `RELEASE_ASSETS.md` and attached to the GitHub release.

## Install

```bash
conda env create -f environment.yml     # Python 3.10, PyTorch 2.8 + CUDA 12.8 (RTX 50-series needs CUDA >= 12.8)
conda activate liteel-seg
pytest -q tests                          # unit tests (CUDA-only tests are skipped without a GPU)
```

The faithfulness check (Table 2) runs the official PV-S3 code. It needs its own environment, because that code depends on numpy < 1.24:

```bash
conda create -n pvs3 python=3.10
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install numpy==1.23.5 opencv-python==4.8.1.78 scikit-learn==1.3.2 torchmetrics==1.2.1 scipy==1.11.4 pillow tqdm wandb seaborn matplotlib==3.7.5 gdown
```

## Data

The datasets are downloaded from their official repositories and are not redistributed here.

1. **UCF-EL**
   - Download github.com/ucf-photovoltaics/UCF-EL-Defect and unpack it to `Dataset/UCF-EL-Defect-main/`. The code only reads this folder.
   - Make the splits:

     ```bash
     python scripts/make_val_split.py      # official train/test; module-disjoint 10 % validation hold-out of train
     python scripts/make_pvs3_split.py     # PV-S3 lists (needs github.com/abj247/PV-S3 in $PVS3_ROOT)
     ```

2. **CSB benchmark**
   - The files come from github.com/TheMakiran/BenchmarkELimages (`dataset_20221008`, official train/val/test).
   - Download and prepare them:

     ```bash
     python scripts/paper_suite/csb_download.py   # -> $CSB_ROOT/dataset_20221008
     python scripts/paper_suite/csb_prepare.py    # crack / gridline / inactive + background
     ```

## Reproduce the tables

Each table has one script, run from the repository root. Each script lists its exact commands, and training uses `--resume`, so a script can be re-run after an interruption.

```bash
python reproduce/T1.py   # dataset statistics
python reproduce/T4.py   # main comparison (G2, final_e6, DeepLabV3+-R50, 4 lightweight baselines; 5 seeds each)
python reproduce/T5.py   # statistical tests (after T4)
python reproduce/T2.py   # PV-S3 protocol (models trained the PV-S3 way + official PV-S3 code)
python reproduce/T3.py   # both protocols (after T2 and T4)
python reproduce/T6.py   # ablation
python reproduce/T7.py   # second dataset (CSB)
python reproduce/T8.py   # index of every run
```

Tables are written to `outputs/paper_suite/tables/` as Markdown and LaTeX, and figures by `python scripts/paper_suite/figures.py`.

## Expected numbers

GPU non-determinism (`deterministic=false`) moves single seeds by a few tenths. Means over the 5 seeds should match within the reported std.

**Official UCF-EL test split.** Our protocol: background counted, mIoU over the 4 defect classes, 5 seeds.

| Model | mIoU_4 (mean ± std) |
|---|---|
{{MAIN}}

**Trained the PV-S3 way.** PV-S3 metric (background excluded), on the PV-S3 evaluation list.

| Model | PV-S3 mIoU_4 |
|---|---|
{{PVS3}}

**CSB `dataset_20221008`.** Official test split (72 cells), mIoU over the 3 defect classes.

| Model | mIoU_3 |
|---|---|
{{CSB}}

## Licence and citation

- **Code:** MIT (see `LICENSE`).
- **Citation:** see `CITATION.cff`.
- **Datasets:** they keep their own licences; cite the UCF-EL (Fioresi et al., 2022) and CSB (Pratt et al., 2021, 2023) papers.
