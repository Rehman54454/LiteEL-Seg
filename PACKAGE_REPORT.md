# Package report: LiteEL-Seg/

Built 2026-11-07 by copying from the project (`Solar-Defect-Segment/`); nothing outside `LiteEL-Seg/` was moved, renamed, deleted
or edited. Checks were run with the `c2f-seg` environment from inside `LiteEL-Seg/`.

## Checks

| Check | Result |
|---|---|
| Test suite (`python -m pytest -q tests`), `DATA_ROOT` set to the UCF-EL data | **95 passed, 0 failed, 0 skipped (17.9 s; includes the CUDA tests)** |
| Test suite without any dataset | **93 passed, 2 skipped, 0 failed** (the 2 skips need the UCF-EL images and say so) |
| Import every module of `src/` and `scripts/` | **88 / 88 modules import** |
| Build every model config once (forward pass, no training, no weight download) | **77 / 77 built (48 train configs + 29 model configs), output shape checked** |
| `python reproduce/T4.py --from-results` | ran; wrote T4_main_comparison and T5_statistical_tests to outputs/regenerated_tables/ (removed after the check) |
| `python scripts/paper_suite/tables.py --from-results` (all tables) vs the shipped `results/tables/` | **16 / 16 files (T1-T8, .md and .tex) byte-identical** |
| Files outside `LiteEL-Seg/` before vs after (path, size, modification time) | **110,835 files before and after; 0 added, 0 removed, 0 changed** |
| Excluded file types present (images, figures, PDFs, weights, ONNX, .npz/.npy, TensorBoard events, caches, console logs) | **0** |
| Absolute paths in any file (searched: drive letter C followed by a colon and a slash or backslash; the user's home folder name, either slash) | **0** |

## Size and file counts

Total size: **13.81 MB** in **644** files.

| Folder | Files |
|---|---|
| `(root files)` | 9 |
| `configs` | 79 |
| `data_splits` | 26 |
| `docs` | 27 |
| `reproduce` | 8 |
| `results` | 369 |
| `scripts` | 73 |
| `src` | 39 |
| `tests` | 11 |
| `third_party` | 3 |

## What was adapted in the copies (behaviour unchanged)

- **Data locations** come from environment variables with defaults inside `LiteEL-Seg/`:
  - `configs/default.yaml` uses `${DATA_ROOT:-data/UCF-EL-Defect}`;
  - the CSB configs use `${CSB_ROOT:-data/CSB}/prepared`;
  - `src/utils/logger.py:load_config` expands `${VAR:-default}` (strings without it are unchanged);
  - the PV-S3 helper scripts use `PVS3_ROOT` / `PVS3_WORKSPACE`.
- **Split folders:** `outputs/splits*` and `outputs/paper_suite/csb_splits` are now `data_splits/{ucf_el,pvs3,holdout,csb}` in every
  config, script and test.
- **PowerShell runners** take the interpreter from `PAPER_PY` (or `PVS3_PY`). They fall back to the original conda location, then
  to `python`.
- **`scripts/paper_suite/tables.py`** gained `--from-results`, `--only` and `--out`. Without these flags it behaves exactly as
  before.
- **`tests/test_training_utils.py`:** the two data-dependent tests skip when the UCF-EL images are absent (before, they only checked
  for the split CSV).
- **Result JSON files:** absolute checkpoint paths were made relative to the project root. No numbers were changed.
- **Docs:** no report contained an embedded image link (figures are referred to by path in text), so no replacement was needed.
- **Official PV-S3 run:** its console log is not included. Only the final evaluation block printed by their code is, in
  `results/pvs3_official/final_evaluation.txt`.
- **Not included:** `Dataset/`, `external_data/`, the PV-S3 code (`third_party/PV-S3/` has only the URL, command, patch and
  references), figures, weights, `.npz` per-image confusion matrices, TensorBoard files, console logs.

## Metadata update (2026-11-07)

Only files inside `LiteEL-Seg/` were changed.

| File | Change |
|---|---|
| `CITATION.cff` | Author set: Zafar, Muhammad Abdul Rehman, with the CUST affiliation. Every `TODO` removed. `date-released` set to 2026-11-07. `repository-code` and `url` set to `https://github.com/Rehman54454/LiteEL-Seg`. `references` added: Fioresi et al. 2022 (IEEE JPV 12(1):53-61, doi 10.1109/JPHOTOV.2021.3131059; UCF-EL) and Pratt, Mattheus, Klein 2023 (Systems and Soft Computing 5, 200048; CSB `dataset_20221008`). |
| `README.md` | New "Author" line. CSB citation: `dataset_20221008`, with the `pratt2023benchmark` BibTeX. `pratt2021defect` listed as related prior work only, not as the dataset citation. UCF-EL and PV-S3 citations unchanged. New "How to cite this repository" section: `@software` entry from `CITATION.cff`, paper citation "to be added after publication", URL `https://github.com/Rehman54454/LiteEL-Seg`. Installation starts with `git clone https://github.com/Rehman54454/LiteEL-Seg.git`. |
| `LICENSE` | Copyright (c) 2026 Muhammad Abdul Rehman Zafar. |
| `scripts/paper_suite/make_release.py` | The LICENSE and CITATION templates it writes now carry the same author (they still said "The LiteEL-Seg authors" and "TODO"). |

**Placeholder search** over the whole package (`TODO`, `<author>`, `Your Name`, `TBD`, `LiteEL-Seg authors`, GitHub username/URL placeholders):
- No placeholders remain; the repository URL is `https://github.com/Rehman54454/LiteEL-Seg` in `CITATION.cff` and `README.md`.
- `epoch_XXXX.pt` in two reports is a file-name pattern, not a placeholder.
- `MODEL_CARD.md` is not part of this package (it lives in `release/`), so there was nothing to update.

**Checks after the update:**

| Check | Result |
|---|---|
| `cffconvert --validate` (cffconvert 2.0.0, installed into c2f-seg; numpy stays 1.22.4) | "Citation metadata are valid according to schema version 1.2.0" |
| Test suite, `DATA_ROOT` set | 95 passed |
| `tables.py --from-results` vs `results/tables/` | 16 / 16 files identical. The regenerated folder was removed afterwards. |
| `scripts.paper_suite.make_release` | imports |
| Absolute paths in the package | 0 |
| Excluded or cache folders left behind | 0 |
| Files outside `LiteEL-Seg/` | 110,835 before and after, 0 added or changed |

## Documentation update (2026-12-25): names and wording of the paper

Paper: "Background-Aware Evaluation and Efficient Segmentation of Defects in Photovoltaic Electroluminescence Images" (Muhammad Abdul
Rehman Zafar, Noman Mujeeb Khan). Only documentation changed: no code, config values, result files or data splits.

| Item | Change |
|---|---|
| Title and authors | Paper title in the `README.md` heading and `CITATION.cff`; Noman Mujeeb Khan added as second author. |
| Citation | `README.md` has a "Citation" section with a BibTeX placeholder (under review). |
| Model names | Paper names in the text of `README.md`, `CLAIMS.md`, `configs/INDEX.md` and `docs/`: LiteEL-Seg, LiteEL-Seg-S32, DeepLabV3+ ResNet-50, LR-ASPP MobileNetV3-L, SegFormer-B0, U-Net ResNet-18, DeepLabV3+ MobileNetV2. Mapping table in `README.md`; asset table in `RELEASE_ASSETS.md`; config names in the docstrings of `reproduce/T2.py` and `T4.py`-`T7.py`. |
| Names kept | File, config, run and checkpoint names; the run lists in `docs/EXISTING_RESULTS.md` (read by `tables.py`) and Table 8; the generated files in `results/tables/`. |
| Pre-registration | Frozen text unchanged. Naming note A8 added under "Amendments". |
| Wording | LiteEL-Seg vs DeepLabV3+ ResNet-50: "not significantly different (Holm p = 0.51), not proven equivalent at ±2 points (TOST p = 0.093)". "On par", "matches", "tied" and "R50-level" removed as accuracy claims. |
| Development reports | Note at the top of 12 reports in `docs/reports/`: at most 3 seeds, superseded by the 5-seed results. |

| Check | Result |
|---|---|
| `cffconvert --validate` | "Citation metadata are valid according to schema version 1.2.0." |
| Test suite, CPU-only machine without the datasets | 90 passed, 5 skipped (3 need CUDA, 2 need the UCF-EL images), 0 failed; same as before the update |
| `tables.py --from-results` vs `results/tables/` | 16 / 16 files identical (line endings ignored) |
| `reproduce/*.py` | syntax tree identical apart from the docstrings |
