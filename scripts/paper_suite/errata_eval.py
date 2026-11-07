"""Re-evaluate, on the official test split, finished checkpoints whose existing result file was written from an
interrupted run (found by index_existing.py). Writes only to outputs/paper_suite/errata/; old files are untouched.
Used for the record (EXISTING_RESULTS.md / T8), never for a decision.

  python scripts/paper_suite/errata_eval.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.engine.evaluator import final_test  # noqa: E402
from src.utils.config import load_train_config  # noqa: E402
from src.utils.logger import abspath  # noqa: E402

ERRATA = [("eff_b1_s43", "configs/train/eff_b1.yaml", ["seed=43", "run_name=eff_b1_s43"])]


def main():
    out_dir = abspath("outputs/paper_suite/errata")
    os.makedirs(out_dir, exist_ok=True)
    for run, cfg_path, sets in ERRATA:
        out = os.path.join(out_dir, f"{run}_last.json")
        if os.path.exists(out):
            continue
        cfg = load_train_config(cfg_path, ["train.deterministic=false", "train.num_workers=2"] + sets)
        final_test(cfg, abspath(f"outputs/checkpoints/{run}/last.pt"), out)


if __name__ == "__main__":
    main()
