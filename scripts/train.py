"""Train LiteEL-Seg.

  python scripts/train.py --config configs/train/stage3_full.yaml
  python scripts/train.py --config configs/train/stage3_full.yaml --resume
  python scripts/train.py --config configs/train/stage3_full.yaml --set train.subset=300 train.max_epochs=2 run_name=dry
"""
import argparse
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.engine.trainer import Trainer  # noqa: E402
from src.utils.config import load_train_config  # noqa: E402

# torch warns once per op that has no deterministic CUDA kernel (nll_loss2d, upsample backward)
warnings.filterwarnings("ignore", message=".*does not have a deterministic implementation.*")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true", help="continue from the latest checkpoint of this run")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.lr=5e-4 run_name=foo")
    ap.add_argument("--stop-after", type=int, default=None, help="exit after N epochs in this invocation")
    ap.add_argument("--no-test", action="store_true", help="skip the final test-set evaluation")
    args = ap.parse_args()
    cfg = load_train_config(args.config, args.set)
    Trainer(cfg, resume=args.resume, stop_after=args.stop_after, run_test=not args.no_test).fit()


if __name__ == "__main__":
    main()
