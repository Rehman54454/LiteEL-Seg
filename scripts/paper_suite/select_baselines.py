"""Pre-registered selection of the two baselines carried into Phases 3 and 4: highest mean VALIDATION mIoU_4 over
seeds 42-46 (last.pt EMA at the final epoch, as logged in metrics.csv); ties -> fewer GFLOPs. Test is not read.

  python scripts/paper_suite/select_baselines.py  -> outputs/paper_suite/selection.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from scripts.paper_suite.registry import PS, SEEDS, run_name  # noqa: E402


def main():
    cost = json.load(open(os.path.join(PS, "baseline_cost.json")))
    rows = {}
    for k in ("b1", "b2", "b3", "b4", "b5"):
        if os.path.exists(os.path.join(PS, "skipped", f"{run_name(k, 42)}.txt")):
            continue
        vals = []
        for s in SEEDS:
            m = pd.read_csv(os.path.join(PS, "logs", run_name(k, s), "metrics.csv"))
            last = m.iloc[-1]
            assert int(last["epoch"]) == 100, f"{run_name(k, s)} not finished"
            vals.append(100 * float(last["val_mIoU_4"]))
        rows[k] = {"val_mIoU_4_per_seed": vals, "val_mIoU_4_mean": float(np.mean(vals)),
                   "GFLOPs_448": cost[k]["GFLOPs_448_2xMACs_thop"]}
    order = sorted(rows, key=lambda k: (-round(rows[k]["val_mIoU_4_mean"], 6), rows[k]["GFLOPs_448"]))
    out = {"rule": "highest mean VAL mIoU_4 over seeds 42-46 at epoch 100 (EMA last.pt); ties -> fewer GFLOPs",
           "ranking": order, "best_two": order[:2], "per_model": rows}
    with open(os.path.join(PS, "selection.json"), "w") as f:
        json.dump(out, f, indent=2)
    for k in order:
        print(f"{k}: val mIoU_4 {rows[k]['val_mIoU_4_mean']:.2f}  {np.round(rows[k]['val_mIoU_4_per_seed'], 2).tolist()}")
    print("best two:", order[:2])


if __name__ == "__main__":
    main()
