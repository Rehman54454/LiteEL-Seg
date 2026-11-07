"""Carve a module-grouped ~500-image hold-out out of data_splits/ucf_el/train.csv (for the corrosion sanity check).

  python scripts/make_holdout_split.py  -> data_splits/holdout/{train,val,test,holdout}.csv

The hold-out contains whole modules (no module is shared with the remaining train set):
  - corrosion modules M0746, M0749, M0751 (10 corrosion cells; the M074x-M077x corrosion family). M0005, which
    holds 31 of the 49 training corrosion cells, stays in train so corrosion training data shrinks only 49 -> 39.
  - plus seeded random corrosion-free modules until the hold-out has >= 500 cells.
val.csv / test.csv are copied unchanged (official test split; module-grouped val).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.utils.logger import abspath  # noqa: E402

CORROSION_MODULES = ["M0746", "M0749", "M0751"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data_splits/holdout")
    args = ap.parse_args()
    src = abspath("data_splits/ucf_el")
    tr = pd.read_csv(os.path.join(src, "train.csv"))
    mods = tr.groupby("module").agg(n=("imagename", "size"), ncorr=("px_4", lambda s: int((s > 0).sum())))
    chosen = list(CORROSION_MODULES)
    rng = np.random.default_rng(args.seed)
    pool = [m for m in rng.permutation(mods.index.to_numpy()) if mods.at[m, "ncorr"] == 0 and m not in chosen]
    total = int(mods.loc[chosen, "n"].sum())
    for m in pool:
        if total >= args.target:
            break
        chosen.append(m)
        total += int(mods.at[m, "n"])
    hold = tr[tr["module"].isin(chosen)].reset_index(drop=True)
    rest = tr[~tr["module"].isin(chosen)].reset_index(drop=True)
    out = abspath(args.out)
    os.makedirs(out, exist_ok=True)
    rest.to_csv(os.path.join(out, "train.csv"), index=False)
    hold.to_csv(os.path.join(out, "holdout.csv"), index=False)
    for s in ("val", "test"):
        pd.read_csv(os.path.join(src, f"{s}.csv")).to_csv(os.path.join(out, f"{s}.csv"), index=False)
    summary = {"holdout_modules": chosen, "holdout_images": len(hold), "train_images": len(rest),
               "holdout_images_with_class": {c: int((hold[f"px_{c}"] > 0).sum()) for c in (1, 2, 3, 4)},
               "train_images_with_class": {c: int((rest[f"px_{c}"] > 0).sum()) for c in (1, 2, 3, 4)}}
    with open(os.path.join(out, "split_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
