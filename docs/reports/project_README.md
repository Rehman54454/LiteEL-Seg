# Solar-Defect-Segment

This project does lightweight semantic segmentation of electroluminescence (EL) solar-cell images. It uses the UCF-EL-Defect dataset with 5 classes: background, crack, contact, interconnect and corrosion. Mask value `128` marks pixels to ignore.

This stage contains the data pipeline, the evaluation code and a smoke test. The real model has not been built yet.

## Environment

Use the existing conda env. Do **not** install `Dataset/.../requirements.txt`, because it pins torch 1.12, which does not support the RTX 50-series.

```powershell
conda activate c2f-seg        # Python 3.10, torch 2.8 + CUDA 12.8
pip install pytest thop       # the only extra packages this project needs
```

Run every command from the project root. `Dataset/` is read-only; no script writes to it.

## Layout

```
configs/default.yaml           all settings: paths, sizes, seed, classes, ignore_index, augmentation, sampler
src/data/split.py              module/cell IDs, per-mask pixel counts, module-grouped val split
src/data/transforms.py         paired OpenCV transforms (masks: NEAREST resize, padded with 128)
src/data/dataset.py            ELSegDataset, build_dataset, build_loader (+ optional class-aware sampler)
src/metrics/segmentation_metrics.py   confusion matrix -> IoU/F1/P/R, mIoU_4, mIoU_5, pixel acc
src/metrics/efficiency.py      params (M), GFLOPs / GMACs, GPU FPS
src/models/tiny_baseline.py    tiny U-Net, used only by the smoke test
src/utils/seed.py, logger.py   seeding (42), logging, config loading
scripts/                       make_val_split.py, visualize_samples.py, smoke_test.py
tests/                         pytest unit tests (metrics + transforms)
outputs/                       splits/, figures/, logs/, checkpoints/
```

## Scripts

| Step | Command | Output |
|---|---|---|
| 1. Splits | `python scripts/make_val_split.py` | `outputs/splits/{train,val,test}.csv`, `split_summary.json` |
| 2. Visual check | `python scripts/visualize_samples.py [--split val] [--per-class 3]` | 12 figures in `outputs/figures/` |
| 3. Unit tests | `python -m pytest tests -q` | pass/fail |
| 4. Smoke test | `python scripts/smoke_test.py` | console output, `outputs/logs/smoke_results.json`, `outputs/checkpoints/smoke_tiny_unet.pt` |
| 5. Model check | `python scripts/check_model.py [--stages "configs/model/stage*.yaml"] [--batch-sizes 8,16,32]` | encoder × stage table, `outputs/logs/model_check.json` |

| 6. Train | `python scripts/train.py --config configs/train/stage3_full.yaml` | `outputs/checkpoints/<run>/`, `outputs/logs/<run>/metrics.csv`, `tb/`, `test_results.json` |
| 7. Resume | add `--resume` (continues from the latest `epoch_XXXX.pt`; starts fresh if there is none) | |
| 8. Evaluate | `python scripts/evaluate.py --config configs/train/stage3_full.yaml [--ckpt ...] [--tta]` | `outputs/logs/<run>/test_results.json` |

Overrides use `--set key=value ...`, for example `--set run_name=lr5e-4 train.lr=5e-4 train.deterministic=false`. See `training_report.md` for the details.

The LiteEL-Seg model lives in `src/models/` (`liteel_seg.py`, `encoders.py`, `blocks.py`, `decoder.py`, `heads.py`). It is configured with `configs/model/stage{1_base,2_structure,3_full}.yaml`. Build it with `LiteELSeg.from_config(load_config(path)["model"], encoder=...)`.

All scripts accept `--config <yaml>`. Logs are written to `outputs/logs/`.

## Splits

- **test:** the official `test_images.csv`, unchanged (2,289 images).
- **val:** about 10% of the official train set, selected as whole physical modules. A module is identified by the `M####` prefix, or by the prefix before `_C###` for the "Bent Cure/Control/…" files, with `_output_…` re-crops grouped under their source module. The split is seeded and guaranteed to contain interconnect and corrosion pixels.
- **train:** the remaining official train images.

The split CSVs include `src_split`, `module`, `cell` and per-image pixel counts (`px_0`…`px_4`, `px_ignore`). The class-aware sampler uses these counts.

## Metrics

All metrics come from a single confusion matrix accumulated over the whole split. Target pixels equal to 128 are ignored.

- **mIoU_4:** mean IoU over classes 1–4, excluding background. This is the **headline** metric, comparable to PV-S3's 74.75%.
- **mIoU_5:** mean IoU over all 5 classes, comparable to PV-MambaSeg's 61.81%.
- Per class: IoU, F1, precision, recall. Also overall pixel accuracy.
- A class missing from both the ground truth and the prediction has an undefined (NaN) score and is left out of the means.

Evaluation modes are set by `data.eval_mode`:
- `pad_crop`: resize the shorter side to 299, then center pad or crop to 288.
- `native`: original resolution, padded to a multiple of 32 with ignore pixels, batch size 1.

## Efficiency

`efficiency.py` reports both FLOP conventions:
- `gflops` from torch `FlopCounterMode` (1 multiply-add = 2 FLOPs).
- `gmacs_thop` from thop, the value most segmentation papers label "GFLOPs".

State which convention you use when comparing with other papers. FPS is measured at batch size 1 and input 1×3×288×288 in fp32, with 50 warm-up and 200 timed runs, synchronised with `torch.cuda.synchronize`.
