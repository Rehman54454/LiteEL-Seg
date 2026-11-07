"""--set overrides for the E1-E4 experiments, chosen on VALIDATION only (never on test).

  python scripts/e_variants.py e3_medium     -> prints e.g. "data.resize_short=448 data.crop_size=416 eval.infer_short=448"

Val score of a finished run = mean over its last 5 epochs of (val IoU crack + val IoU contact) / 2, read from
outputs/logs/<run>/metrics.csv (val is evaluated at the run's own inference scale).
  e1_lowweight : (none)
  e2_res448    : (none; resolution is in its config)
  e3_medium    : resolution of the higher-scoring of e1 / e2 (encoder is in its config)
  e4_losses    : encoder + resolution of the highest-scoring of e1 / e2 / e3
Every decision is appended to outputs/logs/experiment_selection.json.
"""
import json
import os
import sys
from datetime import datetime

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.utils.logger import abspath  # noqa: E402

RES448 = ["data.resize_short=448", "data.crop_size=416", "eval.infer_short=448"]
MEDIUM = ["model.encoder=mobilenetv4_conv_medium"]


def val_score(run, last_n=5):
    p = os.path.join(abspath("outputs/logs"), run, "metrics.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    if len(df) < 100:  # run not finished: fixed 100-epoch budget
        return None
    t = df.tail(last_n)
    return float(((t["val_iou_crack"] + t["val_iou_contact"]) / 2).mean())


def variant(run, log):
    if run in ("e1_lowweight", "e2_res448"):
        return []
    if run == "e3_medium":
        s1, s2 = val_score("e1_lowweight"), val_score("e2_res448")
        res = RES448 if (s1 is not None and s2 is not None and s2 > s1) else []
        log.update(e1_lowweight=s1, e2_res448=s2, resolution="448" if res else "299")
        return res
    if run == "e4_losses":
        scores = {r: val_score(r) for r in ("e1_lowweight", "e2_res448", "e3_medium")}
        done = {r: s for r, s in scores.items() if s is not None}
        win = max(done, key=done.get) if done else "e1_lowweight"
        base = {"e1_lowweight": [], "e2_res448": RES448, "e3_medium": MEDIUM + variant("e3_medium", {})}[win]
        log.update(scores=scores, winner=win)
        return base
    raise SystemExit(f"unknown run {run!r}")


def main():
    run = sys.argv[1]
    log = {"run": run, "time": datetime.now().isoformat(timespec="seconds")}
    ov = variant(run, log)
    log["overrides"] = ov
    path = os.path.join(abspath("outputs/logs"), "experiment_selection.json")
    hist = json.load(open(path)) if os.path.exists(path) else []
    hist.append(log)
    with open(path, "w") as f:
        json.dump(hist, f, indent=2)
    print(" ".join(ov))


if __name__ == "__main__":
    main()
