"""The single TEST evaluation of the ASPP runs (pre-registered: all seeds of G1 and G2 are reported, no gating).
Each seed's last.pt plain and with flip TTA (both runs get TTA, so no choice is made on test), the flip-TTA cost
per model, and eff_b1 seeds 43/44 when they exist. Existing result files are kept (re-runnable).
final_e6 / final_r50 / eff_b1 seed 42 are read from their existing files, not re-run.

  python scripts/aspp_test.py      -> outputs/logs/aspp/test/<name>.json, outputs/logs/aspp/tta_cost_<run>.json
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

P = abspath("outputs/logs/aspp")
CK = abspath("outputs/checkpoints")
RUNS = ["mnv3_aspp", "mnv3_os16_aspp"]
SEEDS = ["", "_s43", "_s44"]


def main():
    jobs = []
    for r in RUNS:
        for s in SEEDS:
            ck = os.path.join(CK, f"{r}{s}", "last.pt")
            if os.path.exists(ck):
                jobs += [(f"{r}{s}", r, ck, []), (f"tta_{r}{s}", r, ck, ["eval.tta_flip=true"])]
    for s in SEEDS[1:]:  # optional eff_b1 seeds (seed 42 is outputs/logs/bigger/test/eff_b1.json)
        ck = os.path.join(CK, f"eff_b1{s}", "last.pt")
        if os.path.exists(ck):
            jobs.append((f"eff_b1{s}", "eff_b1", ck, []))
    os.makedirs(os.path.join(P, "test"), exist_ok=True)
    for name, r, ck, over in jobs:
        out = os.path.join(P, "test", f"{name}.json")
        if os.path.exists(out):
            continue
        cfg = load_train_config(f"configs/train/{r}.yaml", ["train.deterministic=false", "train.num_workers=2"] + over)
        print(f"=== {name}: {os.path.relpath(ck, ROOT)} {over}", flush=True)
        final_test(cfg, ck, out)
        torch.cuda.empty_cache()
    for r in RUNS:  # flip TTA cost (bs 32, fp16 autocast, 448 x 448)
        tc, ck = os.path.join(P, f"tta_cost_{r}.json"), os.path.join(CK, r, "last.pt")
        if os.path.exists(tc) or not os.path.exists(ck):
            continue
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
