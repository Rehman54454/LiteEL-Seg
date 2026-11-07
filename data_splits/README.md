# Data splits (file lists only, no images)

| Folder | Content | Made by |
|---|---|---|
| `ucf_el/` | `train.csv`, `val.csv`, `test.csv` used for every UCF-EL number: official train split minus a module-disjoint 10 % validation split, and the official test split (2,289 cells); `split_summary.json` | `scripts/make_val_split.py` |
| `holdout/` | development hold-out split (504 cells, module-grouped) used by E5/E6 only | `scripts/make_holdout_split.py` |
| `pvs3/` | PV-S3 train/val lists restricted to cells with a UCF-EL mask (`train.csv`, `val.csv`, `test.csv` = their val list) | `scripts/make_pvs3_split.py` |
| `pvs3/upstream_el_splits/` | the split lists shipped with the PV-S3 repository (`main/Dataloader/el_splits`), unchanged | upstream |
| `pvs3/official_run_lists/` | the lists given to the official PV-S3 code in the faithfulness run (8,931 train cells = 100 % labels, 2,202 val cells) | `scripts/paper_suite/pvs3_official_prepare.py` |
| `csb/` | CSB `dataset_20221008` official train/val/test split as used here, with pixel counts | `scripts/paper_suite/csb_prepare.py` |

Columns `imagename` / `annotatedname` are file names inside the downloaded datasets (see the main README); `px_*` are pixel
counts per class used for class weights and dataset statistics.
