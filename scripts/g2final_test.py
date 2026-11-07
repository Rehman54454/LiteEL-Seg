"""Single evaluation pass for g2_final_report.md (after all training):
  - g2_pvs3_protocol{,_s43,_s44}: last.pt on the PV-S3 split's evaluation list (= their val list), native
    resolution, exactly as e7_pvs3_protocol (final_test; both the PV-S3 and our protocol are stored)
  - mnv3_os16{,_s43,_s44}: last.pt on the official UCF-EL test split (final_e6 recipe, our protocol)
Existing result files are kept (re-runnable).

  python scripts/g2final_test.py     -> outputs/logs/g2final/test/<run>.json
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.engine.evaluator import final_test  # noqa: E402
from src.utils.config import load_train_config  # noqa: E402
from src.utils.logger import abspath  # noqa: E402

P = abspath("outputs/logs/g2final")
CK = abspath("outputs/checkpoints")
RUNS = ["g2_pvs3_protocol", "mnv3_os16"]
SEEDS = ["", "_s43", "_s44"]


def main():
    os.makedirs(os.path.join(P, "test"), exist_ok=True)
    for r in RUNS:
        for s in SEEDS:
            ck, out = os.path.join(CK, f"{r}{s}", "last.pt"), os.path.join(P, "test", f"{r}{s}.json")
            if os.path.exists(out) or not os.path.exists(ck):
                continue
            cfg = load_train_config(f"configs/train/{r}.yaml", ["train.deterministic=false", "train.num_workers=2"])
            print(f"=== {r}{s}: {os.path.relpath(ck, ROOT)} on {cfg['paths']['splits_dir']}/test.csv", flush=True)
            final_test(cfg, ck, out)
            torch.cuda.empty_cache()
    print("evaluation finished")


if __name__ == "__main__":
    main()
