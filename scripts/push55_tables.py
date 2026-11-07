"""Tables for push55_report.md: validation decisions and the single TEST evaluation (our protocol, last.pt),
with Welch's t-test vs final_r50 (one-sample t-test of the R50 seeds when a row has a single model).

  python scripts/push55_tables.py
"""
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.utils.logger import abspath  # noqa: E402

C = ["crack", "contact", "interconnect", "corrosion"]
P = abspath("outputs/logs/push55")


def vals(d, tta_slowdown=None):
    t, e = d["test_all"], d["efficiency"]
    a = e["at_infer_resolution"]
    v = {"params": e["inference_params_M"], "gflops": a["GFLOPs_2xMACs"], "thr": a["throughput_bs32_fp16_img_per_s"],
         "miou4": 100 * t["mIoU_4"], "p_int": 100 * t["precision"]["interconnect"],
         "r_int": 100 * t["recall"]["interconnect"]}
    if d.get("tta_flip") and tta_slowdown:  # final_test times a single pass; flip TTA runs three
        v["gflops"] *= 3
        v["thr"] /= tta_slowdown
    v.update({f"iou_{c}": 100 * t["iou"][c] for c in C})
    return v


def row(name, vs, r50):
    n = len(vs)
    m = lambda k: np.mean([v[k] for v in vs])  # noqa: E731
    f = (lambda k, nd=1: f"{m(k):.{nd}f} ± {np.std([v[k] for v in vs], ddof=1):.{nd}f}") if n > 1 \
        else (lambda k, nd=1: f"{vs[0][k]:.{nd}f}")
    a = [v["miou4"] for v in vs]
    if n > 1:
        t = stats.ttest_ind(a, r50, equal_var=False)
        test = f"Welch t={t.statistic:.2f}, df={t.df:.2f}, p={t.pvalue:.3f}"
    else:
        t = stats.ttest_1samp(r50, a[0])
        test = f"1-sample (R50 seeds vs {a[0]:.2f}) p={t.pvalue:.3f}"
    return (f"| {name} | {n} | {vs[0]['params']:.2f} | {vs[0]['gflops']:.2f} | {m('thr'):.0f} | **{f('miou4', 2)}** | "
            + " | ".join(f(f"iou_{c}") for c in C) + f" | {f('p_int')} | {f('r_int')} | {test} |")


def main():
    va = json.load(open(os.path.join(P, "val_final_e6.json")))
    sel = json.load(open(os.path.join(P, "selection.json")))
    slow = va["tta_cost"]["slowdown"]
    print("## VAL Step A (final_e6 seeds; score = mean IoU crack/contact/interconnect; last.pt)")
    print("| model | " + " | ".join(f"b={b}" for b in va["biases"]) + " | flip TTA | mIoU_4 b=0 | mIoU_4 TTA |")
    print("|" + "---|" * (len(va["biases"]) + 4))
    for r, m in list(va["models"].items()) + [(f"soup {k} {s['ingredients']} BN {s['bn_recalibrated']}", s)
                                              for k, s in va["soups"].items()]:
        tta = m.get("tta")
        sweep = " | ".join(f"{100 * m['bias'][str(b)]['score']:.2f}" for b in va["biases"])
        t_s, t_m = (f"{100 * tta['score']:.2f}", f"{100 * tta['mIoU_4']:.2f}") if tta else ("–", "–")
        print(f"| {r} | {sweep} | {t_s} | {100 * m['bias']['0.0']['mIoU_4']:.2f} | {t_m} |")
    print("decisions:", json.dumps(va["decisions"]))
    print("tta cost:", json.dumps(va["tta_cost"]))
    fam = sel["family"]
    if fam != "final_e6":
        print(f"family {fam} decisions:", json.dumps(json.load(open(os.path.join(P, f"val_{fam}.json")))["decisions"]))
    print("\n## VAL Step B (last 5 epochs)")
    for r, s in sel["val_last5"].items():
        print(f"  {r}: score {100 * s['score']:.2f}  mIoU_4 {100 * s['mIoU_4']:.2f}  ({s['epochs']} epochs)")
    print("selection:", json.dumps({k: v for k, v in sel.items() if k != "val_last5"}))

    r50 = [100 * json.load(open(os.path.join(abspath("outputs/logs"), r, "test_results_last.json")))["test_all"]["mIoU_4"]
           for r in ("final_r50", "final_r50_s43", "final_r50_s44")]
    r50_vs = [vals(json.load(open(os.path.join(abspath("outputs/logs"), r, "test_results_last.json"))))
              for r in ("final_r50", "final_r50_s43", "final_r50_s44")]
    groups = json.load(open(os.path.join(P, "test_groups.json")))
    h = ["Model", "n", "Params (M)", "GFLOPs @448", "img/s bs32 fp16", "**mIoU_4**"] + C + \
        ["P interconnect", "R interconnect", "vs final_r50 (mIoU_4)"]
    print("\n## TEST (official split, our protocol)")
    print("| " + " | ".join(h) + " |\n|" + "---|" * len(h))
    print(row("DeepLabV3+-R50: final_r50", r50_vs, r50))
    per_seed = {}
    for g, names in groups.items():
        vs = []
        for nm in dict.fromkeys(names):
            p = os.path.join(P, "test", f"{nm}.json")
            if os.path.exists(p):
                vs.append(vals(json.load(open(p)), slow))
        if vs:
            print(row(g, vs, r50))
            per_seed[g] = [round(v["miou4"], 2) for v in vs]
    print("\nper-seed mIoU_4:")
    for g, a in per_seed.items():
        print(f"  {g}: {a}")
    print(f"  final_r50: {[round(a, 2) for a in r50]}")


if __name__ == "__main__":
    main()
