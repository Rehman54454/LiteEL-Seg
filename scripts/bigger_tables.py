"""Tables for bigger_model_report.md: val selection and the single TEST evaluation (our protocol, last.pt),
Welch's t-tests vs final_r50 and vs final_e6 (one-sample t-test of the reference seeds for a single model).

  python scripts/bigger_tables.py
"""
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.push55_tables import C, vals  # noqa: E402
from scripts.select_bigger import RUNS, SEL  # noqa: E402
from src.utils.logger import abspath  # noqa: E402

P = abspath("outputs/logs/bigger")
LOGS = abspath("outputs/logs")
R50_GFLOPS = 56.55


def ref(run):
    return [vals(json.load(open(os.path.join(LOGS, f"{run}{s}", "test_results_last.json")))) for s in ("", "_s43", "_s44")]


def test_vs(a, b):
    if len(a) > 1:
        t = stats.ttest_ind(a, b, equal_var=False)
        return f"t={t.statistic:.2f}, df={t.df:.2f}, p={t.pvalue:.3f}"
    return f"1-sample p={stats.ttest_1samp(b, a[0]).pvalue:.3f}"


def row(name, vs, r50, e6, slowdown=None):
    n = len(vs)
    m = lambda k: np.mean([v[k] for v in vs])  # noqa: E731
    f = (lambda k, nd=1: f"{m(k):.{nd}f} ± {np.std([v[k] for v in vs], ddof=1):.{nd}f}") if n > 1 \
        else (lambda k, nd=1: f"{vs[0][k]:.{nd}f}")
    a = [v["miou4"] for v in vs]
    g = vs[0]["gflops"]
    return (f"| {name} | {n} | {vs[0]['params']:.2f} | {g:.2f} | {R50_GFLOPS / g:.1f}x | {m('thr'):.0f} | **{f('miou4', 2)}** | "
            + " | ".join(f(f"iou_{c}") for c in C) + f" | {f('p_int')} | {f('r_int')} | "
            + (f"{test_vs(a, r50)} | {test_vs(a, e6)} |" if r50 is not None else "– | – |"))


def main():
    sel = json.load(open(SEL))
    print("## VAL (last 5 epochs; score = mean IoU crack/contact/interconnect)")
    for r, s in sel["val_last5"].items():
        print(f"  {r}: score {100 * s['score']:.2f}  mIoU_4 {100 * s['mIoU_4']:.2f}"
              + (f"  margin {100 * sel['margin_vs_final_e6'][r]:+.2f} -> seeds {sel['run_seeds'][r]}" if r != "final_e6" else ""))
    print("best on val:", sel["best"])
    r50_vs, e6_vs = ref("final_r50"), ref("final_e6")
    r50, e6 = [v["miou4"] for v in r50_vs], [v["miou4"] for v in e6_vs]
    h = ["Model", "n", "Params (M)", "GFLOPs @448", "R50 / model GFLOPs", "img/s bs32 fp16", "**mIoU_4**"] + C + \
        ["P interconnect", "R interconnect", "Welch vs final_r50", "Welch vs final_e6"]
    print("\n## TEST (official split, our protocol)")
    print("| " + " | ".join(h) + " |\n|" + "---|" * len(h))
    print(row("DeepLabV3+-R50: final_r50", r50_vs, None, None))
    print(row("LiteEL-Seg MNv3-L: final_e6", e6_vs, r50, e6))
    per = {"final_r50": r50, "final_e6": e6}
    for prefix, label in [("", ""), ("tta_", " + flip TTA (separate)")]:
        for r in RUNS:
            vs = []
            for s in ("", "_s43", "_s44"):
                p = os.path.join(P, "test", f"{prefix}{r}{s}.json")
                if os.path.exists(p):
                    vs.append(vals(json.load(open(p))))
            if not vs:
                continue
            if prefix:  # final_test times one pass; flip TTA = 3 passes, slowdown measured by bigger_test.py
                slow = json.load(open(os.path.join(P, "tta_cost.json")))["slowdown"]
                for v in vs:
                    v["gflops"] *= 3
                    v["thr"] /= slow
            print(row(f"{r}{label}", vs, r50, e6))
            per[f"{prefix}{r}"] = [round(v["miou4"], 2) for v in vs]
    print("\nper-seed mIoU_4:")
    for k, a in per.items():
        print(f"  {k}: {[round(x, 2) for x in a]}")
    print("\nfinal_e6 + flip TTA (push55, reference):",
          [round(100 * json.load(open(os.path.join(LOGS, "push55", "test", f"A3_tta_final_e6{s}.json")))["test_all"]["mIoU_4"], 2)
           for s in ("", "_s43", "_s44")])


if __name__ == "__main__":
    main()
