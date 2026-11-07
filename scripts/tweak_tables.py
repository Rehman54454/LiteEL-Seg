"""Tables for tweak_report.md: H1-H3 (pre-registered, all seeds) on the official test split, our protocol, last.pt.
Welch's t-tests vs final_r50 and vs G2 (mnv3_os16_aspp), paired-by-seed vs G2 as supplementary; flip-TTA rows.

  python scripts/tweak_tables.py
"""
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.bigger_tables import R50_GFLOPS, ref  # noqa: E402
from scripts.push55_tables import C, vals  # noqa: E402
from src.utils.logger import abspath  # noqa: E402

P = abspath("outputs/logs/tweak")
A = abspath("outputs/logs/aspp")
SEEDS = ["", "_s43", "_s44"]
RUNS = [("H1 g2_aspp128", "g2_aspp128"), ("H2 g2_skipatt", "g2_skipatt"), ("H3 g2_aspp128_skipatt", "g2_aspp128_skipatt")]


def load(paths, slowdown=None):
    vs = [vals(json.load(open(p))) for p in paths if os.path.exists(p)]
    for v in vs if slowdown else []:  # final_test times one pass; flip TTA = 3 passes at the measured slowdown
        v["gflops"] *= 3
        v["thr"] /= slowdown
    return vs


def welch(a, b):
    if a == b:
        return "–"
    t = stats.ttest_ind(a, b, equal_var=False)
    return f"t={t.statistic:.2f}, df={t.df:.2f}, p={t.pvalue:.3f}"


def main():
    groups = {"DeepLabV3+-R50: final_r50": ref("final_r50"),
              "G2 mnv3_os16_aspp (reference)": load([f"{A}/test/mnv3_os16_aspp{s}.json" for s in SEEDS])}
    for name, r in RUNS:
        groups[name] = load([f"{P}/test/{r}{s}.json" for s in SEEDS])
    slow_g2 = json.load(open(f"{A}/tta_cost_mnv3_os16_aspp.json"))["slowdown"]
    groups["G2 + flip TTA (reference)"] = load([f"{A}/test/tta_mnv3_os16_aspp{s}.json" for s in SEEDS], slow_g2)
    for name, r in RUNS:
        tc = f"{P}/tta_cost_{r}.json"
        if os.path.exists(tc):
            groups[f"{name} + flip TTA"] = load([f"{P}/test/tta_{r}{s}.json" for s in SEEDS], json.load(open(tc))["slowdown"])
    r50 = [v["miou4"] for v in groups["DeepLabV3+-R50: final_r50"]]
    g2 = [v["miou4"] for v in groups["G2 mnv3_os16_aspp (reference)"]]
    h = ["Model", "n", "Params (M)", "GFLOPs @448", "R50 / model GFLOPs", "img/s bs32 fp16", "**mIoU_4**"] + C + \
        ["P interconnect", "R interconnect", "Welch vs final_r50", "Welch vs G2"]
    print("| " + " | ".join(h) + " |\n|" + "---|" * len(h))
    for name, vs in groups.items():
        if not vs:
            continue
        a = [v["miou4"] for v in vs]
        f = lambda k, nd=1: (f"{np.mean([v[k] for v in vs]):.{nd}f} ± {np.std([v[k] for v in vs], ddof=1):.{nd}f}"  # noqa: E731
                             if len(vs) > 1 else f"{vs[0][k]:.{nd}f}")
        g2ref = [v["miou4"] for v in groups["G2 + flip TTA (reference)"]] if "TTA" in name else g2
        print(f"| {name} | {len(vs)} | {vs[0]['params']:.3f} | {vs[0]['gflops']:.2f} | {R50_GFLOPS / vs[0]['gflops']:.1f}x | "
              f"{np.mean([v['thr'] for v in vs]):.0f} | **{f('miou4', 2)}** | " + " | ".join(f(f"iou_{c}") for c in C)
              + f" | {f('p_int')} | {f('r_int')} | {welch(a, r50) if name[:2] != 'De' else '–'} | {welch(a, g2ref)} |")
    print("\nper-seed mIoU_4 (s42, s43, s44) and interconnect IoU/P/R:")
    for name, vs in groups.items():
        print(f"  {name}: {[round(v['miou4'], 2) for v in vs]}  "
              + "; ".join(f"{v['iou_interconnect']:.1f}/{v['p_int']:.1f}/{v['r_int']:.1f}" for v in vs))
    print("\nsupplementary, paired by seed vs G2 (diffs, t, p):")
    for name, _ in RUNS:
        a = [v["miou4"] for v in groups[name]]
        if len(a) == 3:
            t = stats.ttest_rel(a, g2)
            print(f"  {name}: {np.round(np.subtract(a, g2), 2).tolist()} t={t.statistic:.2f} p={t.pvalue:.3f}")
        tta = groups.get(f"{name} + flip TTA") or []
        if len(tta) == 3:
            b = [v["miou4"] for v in groups["G2 + flip TTA (reference)"]]
            t = stats.ttest_rel([v["miou4"] for v in tta], b)
            print(f"  {name} + TTA vs G2 + TTA: t={t.statistic:.2f} p={t.pvalue:.3f}")


if __name__ == "__main__":
    main()
