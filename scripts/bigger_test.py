"""The single TEST evaluation of the bigger-model runs, after selection.json is written.
Every trained seed of eff_b1 / mnv3_wide (last.pt), plus flip TTA for the val-best run.
final_e6 / final_r50 results are read from their existing files, not re-run.

  python scripts/bigger_test.py      -> outputs/logs/bigger/test/<name>.json (existing files are kept)
"""
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.push55_val import FlipTTA  # noqa: E402
from scripts.select_bigger import RUNS, SEL  # noqa: E402
from src.engine.evaluator import final_test, load_ema_model  # noqa: E402
from src.metrics.efficiency import measure_fps  # noqa: E402
from src.utils.config import load_train_config  # noqa: E402
from src.utils.logger import abspath  # noqa: E402

P = abspath("outputs/logs/bigger")
CK = abspath("outputs/checkpoints")


def main():
    best = json.load(open(SEL))["best"]
    jobs = []
    for r in RUNS:
        for s in ("", "_s43", "_s44"):
            ck = os.path.join(CK, f"{r}{s}", "last.pt")
            if os.path.exists(ck):
                jobs.append((f"{r}{s}", r, ck, []))
                if r == best:
                    jobs.append((f"tta_{r}{s}", r, ck, ["eval.tta_flip=true"]))
    os.makedirs(os.path.join(P, "test"), exist_ok=True)
    for name, r, ck, over in jobs:
        out = os.path.join(P, "test", f"{name}.json")
        if os.path.exists(out):
            continue
        cfg = load_train_config(f"configs/train/{r}.yaml", ["train.deterministic=false", "train.num_workers=2"] + over)
        print(f"=== {name}: {os.path.relpath(ck, ROOT)} {over}", flush=True)
        final_test(cfg, ck, out)
        torch.cuda.empty_cache()
    tc = os.path.join(P, "tta_cost.json")
    if not os.path.exists(tc):  # flip TTA cost of the val-best model (bs 32, fp16 autocast, 448 x 448)
        cfg = load_train_config(f"configs/train/{best}.yaml", ["train.deterministic=false"])
        model, _ = load_ema_model(cfg, os.path.join(CK, best, "last.pt"))
        torch.backends.cudnn.benchmark = True
        shape = (32, 3, 448, 448)
        plain, tta = measure_fps(model, shape, 10, 50, amp=True), measure_fps(FlipTTA(model), shape, 10, 50, amp=True)
        with open(tc, "w") as f:
            json.dump({"model": best, "input": list(shape), "plain_img_per_s": plain, "tta_img_per_s": tta,
                       "forward_passes": 3, "slowdown": plain / tta}, f, indent=2)
    print("test evaluation finished")


if __name__ == "__main__":
    main()
