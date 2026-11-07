"""The single TEST evaluation of the pre-registered G2 tweaks H1-H3 (all seeds, after all training).
Each seed's last.pt plain and with flip TTA (TTA is evaluated for every variant, so picking the best one for the
TTA row needs no extra decision), plus the flip-TTA cost per variant. Existing result files are kept.

  python scripts/tweak_test.py    -> outputs/logs/tweak/test/<name>.json, outputs/logs/tweak/tta_cost_<run>.json
"""
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.push55_val import FlipTTA  # noqa: E402
from src.engine.evaluator import final_test, load_ema_model  # noqa: E402
from src.metrics.efficiency import measure_fps  # noqa: E402
from src.utils.config import load_train_config  # noqa: E402
from src.utils.logger import abspath  # noqa: E402

P = abspath("outputs/logs/tweak")
CK = abspath("outputs/checkpoints")
RUNS = ["g2_aspp128", "g2_skipatt", "g2_aspp128_skipatt"]
SEEDS = ["", "_s43", "_s44"]


def main():
    os.makedirs(os.path.join(P, "test"), exist_ok=True)
    for r in RUNS:
        for s in SEEDS:
            ck = os.path.join(CK, f"{r}{s}", "last.pt")
            for name, over in ((f"{r}{s}", []), (f"tta_{r}{s}", ["eval.tta_flip=true"])):
                out = os.path.join(P, "test", f"{name}.json")
                if os.path.exists(out) or not os.path.exists(ck):
                    continue
                cfg = load_train_config(f"configs/train/{r}.yaml", ["train.deterministic=false", "train.num_workers=2"] + over)
                print(f"=== {name}: {os.path.relpath(ck, ROOT)} {over}", flush=True)
                final_test(cfg, ck, out)
                torch.cuda.empty_cache()
        tc, ck = os.path.join(P, f"tta_cost_{r}.json"), os.path.join(CK, r, "last.pt")
        if not os.path.exists(tc) and os.path.exists(ck):  # bs 32, fp16 autocast, 448 x 448
            model, _ = load_ema_model(load_train_config(f"configs/train/{r}.yaml", ["train.deterministic=false"]), ck)
            torch.backends.cudnn.benchmark = True
            shape = (32, 3, 448, 448)
            plain, tta = measure_fps(model, shape, 10, 50, amp=True), measure_fps(FlipTTA(model), shape, 10, 50, amp=True)
            with open(tc, "w") as f:
                json.dump({"model": r, "input": list(shape), "plain_img_per_s": plain, "tta_img_per_s": tta,
                           "forward_passes": 3, "slowdown": plain / tta}, f, indent=2)
    print("test evaluation finished")


if __name__ == "__main__":
    main()
