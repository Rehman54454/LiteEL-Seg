"""Table for improve_report.md (official UCF-EL test, our protocol, last.pt) + Welch's t-test vs final_r50.

  python scripts/improve_tables.py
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


def load(run):
    p = os.path.join(abspath("outputs/logs"), run, "test_results_last.json")
    return json.load(open(p)) if os.path.exists(p) else None


def vals(d):
    t, e = d["test_all"], d["efficiency"]
    a = e["at_infer_resolution"]
    v = {"params": e["inference_params_M"], "gflops": a["GFLOPs_2xMACs"], "thr": a["throughput_bs32_fp16_img_per_s"],
         "miou4": 100 * t["mIoU_4"], "p_int": 100 * t["precision"]["interconnect"],
         "r_int": 100 * t["recall"]["interconnect"], "pvs3": 100 * t["pvs3_protocol"]["mIoU_4"]}
    v.update({f"iou_{c}": 100 * t["iou"][c] for c in C})
    v["cc"] = (v["iou_crack"] + v["iou_contact"]) / 2
    return v


def group(runs):
    vs = [vals(d) for d in (load(r) for r in runs) if d]
    return vs


def row(name, vs):
    n = len(vs)
    f = (lambda k, nd=1: f"{np.mean([v[k] for v in vs]):.{nd}f} ± {np.std([v[k] for v in vs], ddof=1):.{nd}f}") if n > 1 \
        else (lambda k, nd=1: f"{vs[0][k]:.{nd}f}")
    return (f"| {name} | {n} | {vs[0]['params']:.2f} | {vs[0]['gflops']:.2f} | {np.mean([v['thr'] for v in vs]):.0f} | "
            f"**{f('miou4', 2)}** | " + " | ".join(f(f"iou_{c}") for c in C) + f" | {f('cc', 2)} | {f('p_int')} | {f('r_int')} | {f('pvs3', 2)} |")


def main():
    sel_p = abspath("outputs/logs/improve_selection.json")
    sel = json.load(open(sel_p)) if os.path.exists(sel_p) else {}
    win = sel.get("winner")
    groups = [("LiteEL-Seg MNv3-L: final_e6", ["final_e6", "final_e6_s43", "final_e6_s44"]),
              ("DeepLabV3+-R50: final_r50", ["final_r50", "final_r50_s43", "final_r50_s44"]),
              ("E8: final_e6 + KD from R50 (seed 42)", ["e8_kd"]),
              ("E9: final_e6 + bottleneck context (seed 42)", ["e9_context"])]
    if win and win != "final_e6":
        groups.append((f"**{win}, 3 seeds (validation winner)**", [win, f"{win}_s43", f"{win}_s44"]))
    if load("e89_kd_context"):
        groups.append(("E8+E9: KD + bottleneck context (seed 42)", ["e89_kd_context"]))
    h = ["Model", "n", "Params (M)", "GFLOPs @448", "img/s bs32 fp16", "**mIoU_4**"] + C + \
        ["crack+contact", "P interconnect", "R interconnect", "PV-S3 mIoU_4"]
    print("| " + " | ".join(h) + " |\n|" + "---|" * len(h))
    res = {}
    for name, runs in groups:
        vs = group(runs)
        if vs:
            print(row(name, vs))
            res[name] = vs
    print("\nper-seed mIoU_4:")
    for name, vs in res.items():
        print(f"  {name}: " + ", ".join(f"{v['miou4']:.2f}" for v in vs))
    r50 = [v["miou4"] for v in res["DeepLabV3+-R50: final_r50"]]
    final = [v for k, v in res.items() if "validation winner" in k]
    final_name = "validation winner" if final else "final_e6"
    a = [v["miou4"] for v in (final[0] if final else res["LiteEL-Seg MNv3-L: final_e6"])]
    t = stats.ttest_ind(a, r50, equal_var=False)
    print(f"\nWelch t-test {final_name} vs final_r50 on mIoU_4: mean {np.mean(a):.2f} vs {np.mean(r50):.2f}, "
          f"t = {t.statistic:.3f}, df = {t.df:.2f}, p = {t.pvalue:.3f}")
    print("selection:", json.dumps(sel))


if __name__ == "__main__":
    main()
