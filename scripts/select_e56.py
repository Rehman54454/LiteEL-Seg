"""Pick E5 or E6 for the extra seeds, without looking at test.

  python scripts/select_e56.py   -> prints the winning run name

1. Val score = mean over the last 5 epochs of (val IoU crack + val IoU contact) / 2 (metrics.csv).
2. Corrosion sanity check on the held-out training modules (holdout_results_last.json): a run whose corrosion
   recall on the hold-out is below COLLAPSE (0.25) is treated as collapsed and loses to a non-collapsed run.
The decision is logged to outputs/logs/final_small_selection.json.
"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.utils.logger import abspath  # noqa: E402

RUNS = ["e5_small448_rarefix", "e6_mnv3_448_rarefix"]
COLLAPSE = 0.25


def info(run):
    d = os.path.join(abspath("outputs/logs"), run)
    df = pd.read_csv(os.path.join(d, "metrics.csv")).tail(5)
    hold = json.load(open(os.path.join(d, "holdout_results_last.json")))
    return {"val_crack_contact": float(((df["val_iou_crack"] + df["val_iou_contact"]) / 2).mean()),
            "holdout_corrosion_recall": hold["recall"]["corrosion"],
            "holdout_interconnect_recall": hold["recall"]["interconnect"],
            "holdout_mIoU_4": hold["mIoU_4"]}


def main():
    s = {r: info(r) for r in RUNS}
    for v in s.values():
        v["corrosion_collapsed"] = v["holdout_corrosion_recall"] < COLLAPSE
    ok = [r for r in RUNS if not s[r]["corrosion_collapsed"]] or RUNS
    win = max(ok, key=lambda r: s[r]["val_crack_contact"])
    out = {"runs": s, "collapse_threshold": COLLAPSE, "winner": win,
           "note": "all runs collapsed -> chosen on val only" if len(ok) == len(RUNS) and all(
               v["corrosion_collapsed"] for v in s.values()) else ""}
    with open(os.path.join(abspath("outputs/logs"), "final_small_selection.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(win)


if __name__ == "__main__":
    main()
