"""Phase 2, before training: params, GFLOPs@448 (2 x thop MACs, 1x3x448x448) and, with --gpu, bs32 fp16 throughput
at 448 for every baseline (and the three main models for reference). Also checks that the ImageNet weights load
and that a non-multiple-of-32 input gives a full-size output.

  python scripts/paper_suite/baseline_cost.py          # CPU part
  python scripts/paper_suite/baseline_cost.py --gpu    # adds throughput (run only when no training runs)
  -> outputs/paper_suite/baseline_cost.json
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from scripts.paper_suite.registry import MODELS, PS  # noqa: E402
from src.metrics.efficiency import count_gflops, count_params, measure_fps  # noqa: E402
from src.models.factory import build_model  # noqa: E402
from src.utils.config import load_train_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--models", nargs="+", default=["b1", "b2", "b3", "b4", "g2", "e6", "r50"])
    a = ap.parse_args()
    out = os.path.join(PS, "baseline_cost.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    for k in a.models:
        cfg = load_train_config(MODELS[k][1], [])
        m = build_model(cfg["model"], pretrained=True).eval()
        with torch.no_grad():
            y = m(torch.randn(1, 3, 300, 420))["seg"]
        assert y.shape == (1, 5, 300, 420), y.shape
        r = res.get(k, {})
        r.update({"label": MODELS[k][0], "params_M": count_params(m),
                  "GFLOPs_448_2xMACs_thop": 2 * count_gflops(m, (1, 3, 448, 448))["gmacs_thop"]})
        if a.gpu:
            torch.backends.cudnn.benchmark = True
            r["throughput_bs32_fp16_448_img_per_s"] = measure_fps(m.cuda(), (32, 3, 448, 448), 10, 50, amp=True)
            torch.cuda.empty_cache()
        res[k] = r
        print(k, {x: round(v, 3) if isinstance(v, float) else v for x, v in r.items()}, flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
