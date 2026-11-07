"""Tables for g2_final_report.md.

  python scripts/g2final_tables.py

Part 1 (PV-S3 protocol): g2_pvs3_protocol seeds next to PV-S3's published numbers, e7_pvs3_protocol and the
pvs3_repro DeepLabV3+-R50 (both evaluated on the same PV-S3 val list, native resolution), plus our protocol.
Part 2 (our protocol, official test split): mnv3_os16 vs final_r50, G2 (mnv3_os16_aspp) and final_e6.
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

P = abspath("outputs/logs/g2final/test")
LOGS = abspath("outputs/logs")
SEEDS = ["", "_s43", "_s44"]
PUBLISHED = [("PV-S3 paper: DeepLabV3+ FSL (published)", 70.84, [88.4, 52.9, 59.7, 82.4]),
             ("PV-S3 paper: PV-S3 SSL, 100% labels (published)", 74.75, [91.8, 58.3, 53.9, 95.3]),
             ("pvs3_repro: DeepLabV3+-R50, our re-implementation (1 run, protocol_report.md)", 87.53, [94.5, 82.4, 76.4, 96.8])]


def pv(d):
    t = d["test_all"]
    p = t["pvs3_protocol"]
    return {"pvs3": 100 * p["mIoU_4"], **{f"p_{c}": 100 * p["iou"][c] for c in C},
            "ours": 100 * t["mIoU_4"], **{f"o_{c}": 100 * t["iou"][c] for c in C}, "n": t["n_images"]}


def ms(xs, nd=2):
    return f"{np.mean(xs):.{nd}f} ± {np.std(xs, ddof=1):.{nd}f}" if len(xs) > 1 else f"{xs[0]:.{nd}f}"


def welch(a, b):
    t = stats.ttest_ind(a, b, equal_var=False)
    return f"t={t.statistic:.2f}, df={t.df:.2f}, p={t.pvalue:.3f}"


def main():
    print("## PV-S3 protocol (PV-S3 split, evaluation list = their val list, native resolution, last epoch)")
    print("| Model | n | PV-S3 mIoU_4 | crack | contact | interconnect | corrosion | our-protocol mIoU_4 (same list) | per seed (PV-S3) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, m, iou in PUBLISHED:
        print(f"| {name} | 1 | {m:.2f} | " + " | ".join(f"{x:.1f}" for x in iou)
              + (" | 8.21 | – |" if "repro" in name else " | n/a | – |"))
    e7 = pv(json.load(open(os.path.join(LOGS, "e7_pvs3_protocol", "test_results_last.json"))))
    print(f"| e7_pvs3_protocol: final_e6 network (1 run) | 1 | {e7['pvs3']:.2f} | "
          + " | ".join(f"{e7['p_' + c]:.1f}" for c in C) + f" | {e7['ours']:.2f} | – |")
    g = [pv(json.load(open(p))) for p in (os.path.join(P, f"g2_pvs3_protocol{s}.json") for s in SEEDS) if os.path.exists(p)]
    if g:
        seeds = ", ".join(f"{x['pvs3']:.2f}" for x in g)
        print(f"| **g2_pvs3_protocol: G2 network** | {len(g)} | **{ms([x['pvs3'] for x in g])}** | "
              + " | ".join(ms([x['p_' + c] for x in g], 1) for c in C)
              + f" | {ms([x['ours'] for x in g])} | {seeds} |")
        print(f"\n(n images = {g[0]['n']}; e7 n = {e7['n']})")
        print("G2 PV-S3 way, our-protocol per-class IoU (same list): "
              + ", ".join(f"{c} {ms([x['o_' + c] for x in g], 1)}" for c in C))
        print("G2 PV-S3 way, our protocol per seed:", [round(x["ours"], 2) for x in g])
        print("G2 PV-S3 way vs e7 (one-sample, e7 single run):",
              stats.ttest_1samp([x["pvs3"] for x in g], e7["pvs3"]))

    print("\n## Our protocol, official UCF-EL test split (final recipe, last.pt)")
    h = ["Model", "n", "Params (M)", "GFLOPs @448", "R50 / model GFLOPs", "img/s bs32 fp16", "**mIoU_4**"] + C + \
        ["P interconnect", "R interconnect", "Welch vs final_r50", "Welch vs G2 mnv3_os16_aspp"]
    print("| " + " | ".join(h) + " |\n|" + "---|" * len(h))
    groups = {"DeepLabV3+-R50: final_r50": ref("final_r50"), "LiteEL-Seg MNv3-L: final_e6": ref("final_e6"),
              "G2: mnv3_os16_aspp": [vals(json.load(open(abspath(f"outputs/logs/aspp/test/mnv3_os16_aspp{s}.json"))))
                                     for s in SEEDS]}
    os16 = [vals(json.load(open(p))) for p in (os.path.join(P, f"mnv3_os16{s}.json") for s in SEEDS) if os.path.exists(p)]
    if os16:
        groups["**mnv3_os16 (G2 without ASPP)**"] = os16
    r50 = [v["miou4"] for v in groups["DeepLabV3+-R50: final_r50"]]
    g2 = [v["miou4"] for v in groups["G2: mnv3_os16_aspp"]]
    for name, vs in groups.items():
        a = [v["miou4"] for v in vs]
        m = lambda k: np.mean([v[k] for v in vs])  # noqa: E731
        f = lambda k, nd=1: ms([v[k] for v in vs], nd)  # noqa: E731
        print(f"| {name} | {len(vs)} | {vs[0]['params']:.2f} | {vs[0]['gflops']:.2f} | {R50_GFLOPS / vs[0]['gflops']:.1f}x | "
              f"{m('thr'):.0f} | **{f('miou4', 2)}** | " + " | ".join(f(f"iou_{c}") for c in C)
              + f" | {f('p_int')} | {f('r_int')} | "
              + ("–" if a == r50 else welch(a, r50)) + " | " + ("–" if a == g2 else welch(a, g2)) + " |")
    print("\nper-seed mIoU_4 (s42, s43, s44):")
    for name, vs in groups.items():
        print(f"  {name}: {[round(v['miou4'], 2) for v in vs]}  interconnect IoU/P/R: "
              + "; ".join(f"{v['iou_interconnect']:.1f}/{v['p_int']:.1f}/{v['r_int']:.1f}" for v in vs))
    if os16:
        e6 = [v["miou4"] for v in groups["LiteEL-Seg MNv3-L: final_e6"]]
        o = [v["miou4"] for v in os16]
        print("mnv3_os16 vs final_e6 Welch:", welch(o, e6), "| paired:", stats.ttest_rel(o, e6))
        print("mnv3_os16 vs G2 paired:", stats.ttest_rel(o, g2))


if __name__ == "__main__":
    main()
