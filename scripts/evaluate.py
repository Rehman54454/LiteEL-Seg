"""Evaluate a checkpoint (EMA weights) on the test split at native resolution.

  python scripts/evaluate.py --config configs/train/stage3_full.yaml [--ckpt path] [--tta]
"""
import argparse
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.engine.evaluator import final_test  # noqa: E402
from src.utils.config import load_train_config  # noqa: E402
from src.utils.logger import abspath  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None, help="default: outputs/checkpoints/<run_name>/best.pt")
    ap.add_argument("--tta", action="store_true", help="flip test-time augmentation")
    ap.add_argument("--bg-threshold", type=float, default=None,
                    help="background only if P(bg) >= t, else argmax over defects (UCF-EL decoding)")
    ap.add_argument("--tag", default="", help="output name suffix, e.g. _last -> test_results_last.json")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_train_config(args.config, args.set)
    ckpt = args.ckpt or os.path.join(abspath(cfg["paths"]["checkpoints_dir"]), cfg["run_name"], "best.pt")
    out_dir = os.path.join(abspath(cfg["paths"]["logs_dir"]), cfg["run_name"])
    os.makedirs(out_dir, exist_ok=True)
    name = "test_results" + ("_tta" if args.tta else "")
    name += f"_thr{args.bg_threshold:g}" if args.bg_threshold is not None else ""
    name += args.tag
    final_test(cfg, ckpt, os.path.join(out_dir, name + ".json"), print, tta_flip=args.tta or None,
               bg_threshold=args.bg_threshold)


if __name__ == "__main__":
    main()
