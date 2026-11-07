"""Validation-only decisions for push55 (the test split is never read).

  python scripts/select_push55.py winner   -> best Step B variant (lovasz_ft / long200 / inter_cap20)
  python scripts/select_push55.py seeds    -> "yes" if that variant beats final_e6 seed 42 by >= CLEAR
  python scripts/select_push55.py family   -> model family for the final combination (winner if "yes", else final_e6)
  python scripts/select_push55.py final    -> final combination from outputs/logs/push55/val_<family>.json

Step B val score = mean over the last 5 epochs of mean(val IoU crack, contact, interconnect) (metrics.csv),
as in select_e89.py; val mIoU_4 (last 5 epochs) is logged too. Decisions -> outputs/logs/push55/selection.json.
"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.utils.config import load_train_config  # noqa: E402
from src.utils.logger import abspath  # noqa: E402

B_RUNS = ["lovasz_ft", "long200", "inter_cap20"]
CLEAR = 0.005  # 0.5 IoU points
SEL = os.path.join(abspath("outputs/logs/push55"), "selection.json")


def last5(run, cfg_name=None):
    df = pd.read_csv(os.path.join(abspath("outputs/logs"), run, "metrics.csv"))
    n = load_train_config(f"configs/train/{cfg_name or run}.yaml")["train"]["max_epochs"]
    assert len(df) >= n, f"{run} not finished ({len(df)}/{n} epochs)"
    t = df.tail(5)
    return {"score": float(((t["val_iou_crack"] + t["val_iou_contact"] + t["val_iou_interconnect"]) / 3).mean()),
            "mIoU_4": float(t["val_mIoU_4"].mean()), "epochs": int(len(df))}


def step_b():
    s = {r: last5(r) for r in ["final_e6"] + B_RUNS}
    win = max(B_RUNS, key=lambda r: s[r]["score"])
    seeds = s[win]["score"] - s["final_e6"]["score"] >= CLEAR
    return {"val_last5": s, "b_winner": win, "clear_margin": CLEAR, "b_winner_margin": s[win]["score"] - s["final_e6"]["score"],
            "run_seeds": seeds, "family": win if seeds else "final_e6"}


def final(sel):
    fam = sel["family"]
    d = json.load(open(os.path.join(abspath("outputs/logs/push55"), f"val_{fam}.json")))["decisions"]
    if d["soup_helps"]:
        combo = {"kind": "soup", "soup": d["best_soup"], "bias": d["soup_bias"] if d["soup_bias_helps"] else 0.0}
    else:
        combo = {"kind": "seeds", "bias": d["chosen_bias"] if d["bias_helps"] else 0.0}
    combo["family"] = fam
    return combo


def main():
    sel = json.load(open(SEL)) if os.path.exists(SEL) else {}
    cmd = sys.argv[1]
    if cmd in ("winner", "seeds", "family"):
        sel.update(step_b())
        print({"winner": sel["b_winner"], "seeds": "yes" if sel["run_seeds"] else "no", "family": sel["family"]}[cmd])
    elif cmd == "final":
        sel["final_combination"] = final(sel)
        print(json.dumps(sel["final_combination"]))
    else:
        raise SystemExit(f"unknown command {cmd}")
    os.makedirs(os.path.dirname(SEL), exist_ok=True)
    with open(SEL, "w") as f:
        json.dump(sel, f, indent=2)


if __name__ == "__main__":
    main()
