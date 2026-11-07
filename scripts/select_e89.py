"""Validation-only choice between final_e6 (seed 42), e8_kd and e9_context.

  python scripts/select_e89.py winner   -> prints the run with the best val score
  python scripts/select_e89.py combo    -> prints "yes" if BOTH E8 and E9 beat final_e6 by >= CLEAR

Val score = mean over the last 5 epochs of mean(val IoU crack, contact, interconnect) (metrics.csv).
The test split is not read. Decisions are logged to outputs/logs/improve_selection.json.
"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.utils.logger import abspath  # noqa: E402

RUNS = ["final_e6", "e8_kd", "e9_context"]
CLEAR = 0.005  # 0.5 IoU points


def score(run):
    df = pd.read_csv(os.path.join(abspath("outputs/logs"), run, "metrics.csv"))
    assert len(df) >= 100, f"{run} not finished"
    t = df.tail(5)
    return float(((t["val_iou_crack"] + t["val_iou_contact"] + t["val_iou_interconnect"]) / 3).mean())


def main():
    s = {r: score(r) for r in RUNS}
    win = max(s, key=s.get)
    combo = all(s[r] - s["final_e6"] >= CLEAR for r in ("e8_kd", "e9_context"))
    with open(os.path.join(abspath("outputs/logs"), "improve_selection.json"), "w") as f:
        json.dump({"val_scores_crack_contact_interconnect_last5": s, "winner": win, "clear_margin": CLEAR,
                   "both_win_clearly": combo}, f, indent=2)
    print(win if sys.argv[1] == "winner" else ("yes" if combo else "no"))


if __name__ == "__main__":
    main()
