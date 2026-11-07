"""Build data_splits/pvs3/{train,val,test}.csv from the PV-S3 split lists ($PVS3_ROOT).

PV-S3 uses its own random cell-level split of UCF-EL: 13,070 train / 3,257 "validation" cells
(main/Dataloader/el_splits/{2614_train_supervised,2614_train_unsupervised,val}.txt), with its own masks.
Only cells that have a UCF-EL mask (training/data/{train,test}) are kept. The others are defect-free
(or unannotated) cells: under PV-S3's protocol (background = ignore_index) an all-background mask
contributes no pixels to the loss or to the metric, so dropping them changes neither.
test.csv = val.csv (PV-S3 has no separate test set; its "validation" list is what it reports on).

  python scripts/make_pvs3_split.py [--pvs3 $PVS3_ROOT]
"""
import argparse
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.utils.logger import abspath  # noqa: E402


def read_list(path):
    rows = [line.split() for line in open(path) if line.strip()]
    return {r[0].split("/")[-1].rsplit(".", 1)[0] for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pvs3", default=os.environ.get("PVS3_ROOT", "third_party/PV-S3/upstream"))
    ap.add_argument("--out", default="data_splits/pvs3")
    args = ap.parse_args()
    sd = os.path.join(abspath(args.pvs3), "main", "Dataloader", "el_splits")
    train = read_list(os.path.join(sd, "2614_train_supervised.txt")) | read_list(
        os.path.join(sd, "2614_train_unsupervised.txt"))
    val = read_list(os.path.join(sd, "val.txt"))
    ours = pd.concat([pd.read_csv(abspath(f"data_splits/ucf_el/{s}.csv")) for s in ("train", "val", "test")])
    ours["stem"] = ours["imagename"].str.rsplit(".", n=1).str[0]
    out = abspath(args.out)
    os.makedirs(out, exist_ok=True)
    summary = {"pvs3_lists": {"train": len(train), "val": len(val)}}
    for name, stems in (("train", train), ("val", val)):
        df = ours[ours["stem"].isin(stems)].drop(columns="stem").reset_index(drop=True)
        df.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        summary[name] = {"with_mask": len(df), "dropped_no_mask": len(stems) - len(df),
                         "from_ucf_train": int((df["src_split"] == "train").sum()),
                         "from_ucf_test": int((df["src_split"] == "test").sum()),
                         "images_with_class": {c: int((df[f"px_{c}"] > 0).sum()) for c in (1, 2, 3, 4)},
                         "images_with_ignore": int((df["px_ignore"] > 0).sum())}
    pd.read_csv(os.path.join(out, "val.csv")).to_csv(os.path.join(out, "test.csv"), index=False)
    with open(os.path.join(out, "split_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
