"""Tables for final_small_report.md (official TEST split, last.pt; hold-out sanity check for E5/E6/seeds).

  python scripts/final_small_table.py [--winner e5_small448_rarefix]

Seed 42 = the E5/E6 run itself; seeds 43/44 = <winner>_s43/_s44. Mean +- std (sample std, n=3) over seeds.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.utils.logger import abspath  # noqa: E402

C = ["crack", "contact", "interconnect", "corrosion"]


def load(run, name):
    p = os.path.join(abspath("outputs/logs"), run, name)
    return json.load(open(p)) if os.path.exists(p) else None


def metrics(run, tag="_last"):
    d = load(run, f"test_results{tag}.json")
    if d is None:
        return None
    t, e = d["test_all"], d["efficiency"]
    a = e.get("at_infer_resolution")
    pv = t.get("pvs3_protocol")
    if pv is None:
        pc = json.load(open(abspath("outputs/logs/protocol_comparison.json")))
        pv = pc["calib_r50_s299_best"]["sets"]["ucf_test/s299"]["pvs3"]
    iou = [100 * t["iou"][c] for c in C]
    h = load(run, "holdout_results_last.json")
    return {"params": e["inference_params_M"],
            "gflops": a["GFLOPs_2xMACs"] if a else e["GFLOPs_2xMACs_1x3x288x288"],
            "eff_at": a["input"][-1] if a else 288,
            "thr": a["throughput_bs32_fp16_img_per_s"] if a else e["throughput_bs32_fp16_autocast_288_img_per_s"],
            "miou": 100 * t["mIoU_4"], "iou": iou, "cc": (iou[0] + iou[1]) / 2,
            "rec_int": 100 * t["recall"]["interconnect"], "rec_cor": 100 * t["recall"]["corrosion"],
            "pvs3": 100 * pv["mIoU_4"],
            "h_cor": 100 * h["recall"]["corrosion"] if h else None,
            "h_int": 100 * h["recall"]["interconnect"] if h else None,
            "h_miou": 100 * h["mIoU_4"] if h else None}


def fmt_row(name, ck, m):
    hc = f"{m['h_cor']:.1f}" if m.get("h_cor") is not None else "–"
    hi = f"{m['h_int']:.1f}" if m.get("h_int") is not None else "–"
    return (f"| {name} | {ck} | {m['params']:.2f} | {m['gflops']:.2f}@{m['eff_at']} | {m['thr']:.0f} | **{m['miou']:.2f}** | "
            + " | ".join(f"{v:.1f}" for v in m["iou"]) + f" | **{m['cc']:.2f}** | {m['rec_int']:.1f} | {m['rec_cor']:.1f}"
            f" | {m['pvs3']:.2f} | {hi} | {hc} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--winner", default=None)
    args = ap.parse_args()
    sel = load("", "final_small_selection.json") if args.winner is None else None
    win = args.winner or (sel or {}).get("winner")
    h = ["Model", "ckpt", "Params (M)", "GFLOPs", "img/s bs32 fp16", "**Ours mIoU_4**"] + C + \
        ["**crack+contact**", "interconnect recall", "corrosion recall", "PV-S3 mIoU_4",
         "hold-out inter recall", "hold-out corrosion recall"]
    print("| " + " | ".join(h) + " |\n|" + "---|" * len(h))
    for run, name in (("e2_res448", "E2 small @448 (3x cap)"), ("e3_medium", "E3 medium @448 (3x cap)"),
                      ("e5_small448_rarefix", "E5 small @448, rare cap 10x"),
                      ("e6_mnv3_448_rarefix", "E6 MNv3-L @448, rare cap 10x")):
        m = metrics(run)
        print(fmt_row(name, "last, seed 42", m) if m else f"| {name} | missing |")
    if win:
        runs = [win, f"{win}_s43", f"{win}_s44"]
        ms = [metrics(r) for r in runs]
        for r, m in zip(runs[1:], ms[1:]):
            print(fmt_row(f"{win} seed {r[-2:]}", "last", m) if m else f"| {r} | missing |")
        if all(ms):
            keys = ["miou", "cc", "rec_int", "rec_cor", "pvs3", "h_int", "h_cor"]
            agg = {k: (np.mean([m[k] for m in ms]), np.std([m[k] for m in ms], ddof=1)) for k in keys}
            iou = [(np.mean([m["iou"][i] for m in ms]), np.std([m["iou"][i] for m in ms], ddof=1)) for i in range(4)]
            f = lambda t: f"{t[0]:.2f} ± {t[1]:.2f}"
            print(f"| **{win}, 3 seeds (42/43/44)** | mean ± std | {ms[0]['params']:.2f} | {ms[0]['gflops']:.2f}@{ms[0]['eff_at']}"
                  f" | {np.mean([m['thr'] for m in ms]):.0f} | **{f(agg['miou'])}** | " + " | ".join(f(t) for t in iou)
                  + f" | **{f(agg['cc'])}** | {f(agg['rec_int'])} | {f(agg['rec_cor'])} | {f(agg['pvs3'])}"
                  f" | {f(agg['h_int'])} | {f(agg['h_cor'])} |")
    r = metrics("calib_deeplabv3plus_r50_s299", "")
    print(fmt_row("*Reference: DeepLabV3+-R50*", "best", r))


if __name__ == "__main__":
    main()
