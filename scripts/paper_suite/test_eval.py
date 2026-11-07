"""The once-per-phase TEST evaluation: every seed of the given models, last.pt EMA, our protocol and the PV-S3 metric
(both are in each JSON), plus per-image confusion matrices for the bootstrap. Existing outputs are kept, so a re-run
after a crash only fills the gaps. Missing checkpoints are an error (a phase is only tested when its training is done).

  python scripts/paper_suite/test_eval.py --models g2 e6 r50
  -> outputs/paper_suite/test/<run>.json and <run>.npz
"""
import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from scripts.paper_suite.registry import MODELS, PS, SEEDS, checkpoint, overrides, run_name  # noqa: E402
from src.engine.evaluator import final_test  # noqa: E402
from src.utils.config import load_train_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, choices=list(MODELS))
    a = ap.parse_args()
    out_dir = os.path.join(PS, "test")
    os.makedirs(out_dir, exist_ok=True)
    missing = [checkpoint(k, s) for k in a.models for s in SEEDS if not os.path.exists(checkpoint(k, s))]
    if missing:
        sys.exit("training not complete, missing:\n  " + "\n  ".join(missing))
    for k in a.models:
        for s in SEEDS:
            out = os.path.join(out_dir, f"{run_name(k, s)}.json")
            if os.path.exists(out):
                continue
            cfg = load_train_config(MODELS[k][1], ["train.deterministic=false", "train.num_workers=2"] + overrides(k, s))
            print(f"=== {k} seed {s}: {os.path.relpath(checkpoint(k, s), ROOT)}", flush=True)
            r = final_test(cfg, checkpoint(k, s), out, per_image_path=out[:-5] + ".npz")
            torch.cuda.empty_cache()
            if r["checkpoint_epoch"] != cfg["train"]["max_epochs"]:  # never test an interrupted run (cf. eff_b1_s43)
                os.remove(out)
                sys.exit(f"{run_name(k, s)}: last.pt is epoch {r['checkpoint_epoch']} of {cfg['train']['max_epochs']}")
    print("test evaluation finished")


if __name__ == "__main__":
    main()
