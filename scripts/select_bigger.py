"""Validation-only decisions for the bigger-model runs (the test split is never read).

  python scripts/select_bigger.py seeds <run>   -> "yes" if <run> beats final_e6 seed 42 by >= CLEAR on val
  python scripts/select_bigger.py best          -> run with the best val score (gets flip TTA on test)

Val score = mean over the last 5 epochs of mean(val IoU crack, contact, interconnect) (metrics.csv), as in
select_e89.py / select_push55.py. Decisions -> outputs/logs/bigger/selection.json.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.select_push55 import last5  # noqa: E402
from src.utils.logger import abspath  # noqa: E402

RUNS = ["eff_b1", "mnv3_wide"]
CLEAR = 0.005  # 0.5 IoU points
SEL = os.path.join(abspath("outputs/logs/bigger"), "selection.json")


def main():
    s = {"final_e6": last5("final_e6")}
    s.update({r: last5(r) for r in RUNS if os.path.exists(os.path.join(abspath("outputs/logs"), r, "metrics.csv"))})
    ref = s["final_e6"]["score"]
    sel = {"val_last5": s, "clear_margin": CLEAR,
           "margin_vs_final_e6": {r: s[r]["score"] - ref for r in s if r != "final_e6"},
           "run_seeds": {r: s[r]["score"] - ref >= CLEAR for r in s if r != "final_e6"}}
    sel["best"] = max((r for r in s if r != "final_e6"), key=lambda r: s[r]["score"])
    os.makedirs(os.path.dirname(SEL), exist_ok=True)
    with open(SEL, "w") as f:
        json.dump(sel, f, indent=2)
    if sys.argv[1] == "seeds":
        print("yes" if sel["run_seeds"][sys.argv[2]] else "no")
    else:
        print(sel["best"])


if __name__ == "__main__":
    main()
