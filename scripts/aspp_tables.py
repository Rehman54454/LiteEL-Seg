"""Tables for aspp_report.md: TEST (our protocol, last.pt) for G1/G2 (all 3 seeds, pre-registered) and eff_b1,
Welch's t-tests vs final_r50 and vs final_e6; val scores (last 5 epochs) for reference only.

  python scripts/aspp_tables.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.bigger_tables import ref, row  # noqa: E402
from scripts.push55_tables import vals  # noqa: E402
from scripts.select_push55 import last5  # noqa: E402
from src.utils.logger import abspath  # noqa: E402

P = abspath("outputs/logs/aspp")
RUNS = ["mnv3_aspp", "mnv3_os16_aspp"]
SEEDS = ["", "_s43", "_s44"]


def load(path):
    return vals(json.load(open(path))) if os.path.exists(path) else None


def main():
    print("## VAL (reference only, not used for any decision): last-5-epoch score crack/contact/interconnect, mIoU_4")
    for r in ["final_e6"] + RUNS + ["eff_b1"]:
        for s in SEEDS:
            try:
                v = last5(f"{r}{s}", r)
                print(f"  {r}{s}: score {100 * v['score']:.2f}  mIoU_4 {100 * v['mIoU_4']:.2f}")
            except (FileNotFoundError, AssertionError):
                pass
    r50_vs, e6_vs = ref("final_r50"), ref("final_e6")
    r50, e6 = [v["miou4"] for v in r50_vs], [v["miou4"] for v in e6_vs]
    h = ["Model", "n", "Params (M)", "GFLOPs @448", "R50 / model GFLOPs", "img/s bs32 fp16", "**mIoU_4**",
         "crack", "contact", "interconnect", "corrosion", "P interconnect", "R interconnect",
         "Welch vs final_r50", "Welch vs final_e6"]
    print("\n## TEST (official split, our protocol)")
    print("| " + " | ".join(h) + " |\n|" + "---|" * len(h))
    print(row("DeepLabV3+-R50: final_r50", r50_vs, None, None))
    print(row("LiteEL-Seg MNv3-L: final_e6", e6_vs, r50, e6))
    per = {"final_r50": r50, "final_e6": e6}
    groups = [(r, [os.path.join(P, "test", f"{r}{s}.json") for s in SEEDS]) for r in RUNS]
    groups.append(("eff_b1", [abspath("outputs/logs/bigger/test/eff_b1.json")]
                   + [os.path.join(P, "test", f"eff_b1{s}.json") for s in SEEDS[1:]]))
    groups += [(f"{r} + flip TTA (separate)", [os.path.join(P, "test", f"tta_{r}{s}.json") for s in SEEDS]) for r in RUNS]
    for name, paths in groups:
        vs = [v for v in map(load, paths) if v]
        if not vs:
            continue
        if "TTA" in name:  # final_test times one pass; flip TTA = 3 passes at the measured slowdown
            slow = json.load(open(os.path.join(P, f"tta_cost_{name.split(' ')[0]}.json")))["slowdown"]
            for v in vs:
                v["gflops"] *= 3
                v["thr"] /= slow
        print(row(name, vs, r50, e6))
        per[name] = [round(v["miou4"], 2) for v in vs]
    print("\nper-seed mIoU_4 (s42, s43, s44):")
    for k, a in per.items():
        print(f"  {k}: {[round(x, 2) for x in a]}")
    for r in RUNS:
        vs = [v for v in map(load, [os.path.join(P, "test", f"{r}{s}.json") for s in SEEDS]) if v]
        if vs:
            print(f"  {r} per seed interconnect IoU / P / R: "
                  + "; ".join(f"{v['iou_interconnect']:.1f} / {v['p_int']:.1f} / {v['r_int']:.1f}" for v in vs))
    print("\nfinal_e6 + flip TTA (push55):", [round(100 * json.load(open(abspath(
        f"outputs/logs/push55/test/A3_tta_final_e6{s}.json")))["test_all"]["mIoU_4"], 2) for s in SEEDS])
    print("mean of final_e6 per-seed interconnect P:", np.round([v["p_int"] for v in e6_vs], 1))


if __name__ == "__main__":
    main()
