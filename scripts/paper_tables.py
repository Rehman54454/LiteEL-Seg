"""Tables A/B/C for paper_results.md from outputs/logs/*/test_results_last.json (+ protocol_comparison.json).

  python scripts/paper_tables.py

A: our protocol, official UCF-EL test, mean +- std over seeds 42/43/44 (final_e6, final_r50) + E2/E3 size points.
B: PV-S3 protocol side experiment.   C: ablation path stage1_base_v2 -> E1 -> E2 -> E6 (final_e6).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.utils.logger import abspath  # noqa: E402

C = ["crack", "contact", "interconnect", "corrosion"]
SEEDS = {"final_e6": ["final_e6", "final_e6_s43", "final_e6_s44"],
         "final_r50": ["final_r50", "final_r50_s43", "final_r50_s44"]}


def load(run, name="test_results_last.json"):
    p = os.path.join(abspath("outputs/logs"), run, name)
    return json.load(open(p)) if os.path.exists(p) else None


def vals(d):
    t, e = d["test_all"], d["efficiency"]
    a = e.get("at_infer_resolution")
    v = {"params": e["inference_params_M"],
         "gflops": a["GFLOPs_2xMACs"] if a else e["GFLOPs_2xMACs_1x3x288x288"],
         "res": a["input"][-1] if a else 288,
         "thr": a["throughput_bs32_fp16_img_per_s"] if a else e["throughput_bs32_fp16_autocast_288_img_per_s"],
         "miou4": 100 * t["mIoU_4"], "miou5": 100 * t["mIoU_5"], "pvs3": 100 * t["pvs3_protocol"]["mIoU_4"]}
    for c in C:
        v[f"iou_{c}"], v[f"p_{c}"], v[f"r_{c}"] = (100 * t[k][c] for k in ("iou", "precision", "recall"))
    v["cc"] = (v["iou_crack"] + v["iou_contact"]) / 2
    return v


def agg(runs):
    ds = [load(r) for r in runs]
    ds = [vals(d) for d in ds if d]
    if not ds:
        return None, 0
    return {k: (float(np.mean([d[k] for d in ds])), float(np.std([d[k] for d in ds], ddof=1)) if len(ds) > 1 else 0.0)
            for k in ds[0]}, len(ds)


def pm(t, nd=2, std=True):
    return f"{t[0]:.{nd}f} ± {t[1]:.{nd}f}" if std else f"{t[0]:.{nd}f}"


def table_a():
    rows = []
    for name, runs in (("**LiteEL-Seg (MNv3-L) – final_e6**", SEEDS["final_e6"]),
                       ("DeepLabV3+-R50 – final_r50", SEEDS["final_r50"])):
        a, n = agg(runs)
        if a:
            rows.append((name, f"mean ± std (n={n})", a, n > 1))
    for name, run in (("E2: LiteEL-Seg (MNv4-S)", "e2_res448"), ("E3: LiteEL-Seg (MNv4-M)", "e3_medium")):
        d = load(run)
        if d:
            rows.append((name, "1 run (seed 42)", {k: (v, 0.0) for k, v in vals(d).items()}, False))
    h = ["Model", "runs", "Params (M)", "GFLOPs @448", "img/s bs32 fp16", "**mIoU_4**", "crack", "contact",
         "interconnect", "corrosion", "mIoU_5"]
    out = ["| " + " | ".join(h) + " |", "|" + "---|" * len(h)]
    for name, runs, a, s in rows:
        out.append(f"| {name} | {runs} | {a['params'][0]:.2f} | {a['gflops'][0]:.2f} | {a['thr'][0]:.0f} | **{pm(a['miou4'], 2, s)}** | "
                   + " | ".join(pm(a[f'iou_{c}'], 1, s) for c in C) + f" | {pm(a['miou5'], 2, s)} |")
    h2 = ["Model"] + [f"P {c}" for c in C] + [f"R {c}" for c in C]
    out += ["", "| " + " | ".join(h2) + " |", "|" + "---|" * len(h2)]
    for name, runs, a, s in rows:
        out.append(f"| {name} | " + " | ".join(pm(a[f'p_{c}'], 1, s) for c in C) + " | "
                   + " | ".join(pm(a[f'r_{c}'], 1, s) for c in C) + " |")
    return "\n".join(out)


def table_b():
    pc = json.load(open(abspath("outputs/logs/protocol_comparison.json")))
    out = ["| Model | trained | evaluated on | PV-S3 mIoU_4 | PV-S3 crack / contact / inter / corr | Ours mIoU_4 (same predictions) |",
           "|---|---|---|---|---|---|",
           "| PV-S3 paper: DeepLabV3+ FSL (published) | PV-S3 way | PV-S3 val (their masks) | 70.84 | 88.4 / 52.9 / 59.7 / 82.4 | n/a |",
           "| PV-S3 paper: PV-S3 SSL 100% (published) | PV-S3 way | PV-S3 val (their masks) | 74.75 | 91.8 / 58.3 / 53.9 / 95.3 | n/a |"]
    r = pc["pvs3_repro_r50_last_ep30"]["sets"]["pvs3_val/native"]
    out.append(f"| pvs3_repro: DeepLabV3+-R50 (ours, re-implemented) | PV-S3 way | PV-S3 val (2,202 with UCF masks), native | "
               f"{100 * r['pvs3']['mIoU_4']:.2f} | " + " / ".join(f"{100 * r['pvs3']['iou'][c]:.1f}" for c in C)
               + f" | {100 * r['ours']['mIoU_4']:.2f} |")
    d = load("e7_pvs3_protocol")
    if d:
        t = d["test_all"]
        out.append(f"| **e7: LiteEL-Seg MNv3-L trained the PV-S3 way** | PV-S3 way | PV-S3 val (2,202), native | "
                   f"**{100 * t['pvs3_protocol']['mIoU_4']:.2f}** | " + " / ".join(f"{100 * t['pvs3_protocol']['iou'][c]:.1f}" for c in C)
                   + f" | {100 * t['mIoU_4']:.2f} |")
    for name, key in (("final_e6", "final_e6"), ("final_r50", "final_r50")):
        a, n = agg(SEEDS[key])
        if a:
            out.append(f"| {name} (our recipe) | ours, official train | **official UCF-EL test**, s448 (n={n}) | {pm(a['pvs3'])} | – | {pm(a['miou4'])} |")
    for lab in ("final_e6_s42", "final_r50_s42"):
        if lab in pc:
            r = pc[lab]["sets"].get("pvs3_val_ucftest/s448")
            if r:
                out.append(f"| {lab[:-4]} seed 42 (our recipe) | ours, official train | PV-S3 val ∩ UCF test (437, unseen), s448 | "
                           f"{100 * r['pvs3']['mIoU_4']:.2f} | " + " / ".join(f"{100 * r['pvs3']['iou'][c]:.1f}" for c in C)
                           + f" | {100 * r['ours']['mIoU_4']:.2f} |")
    return "\n".join(out)


def table_c():
    steps = [("stage1_base_v2 (last.pt)", "stage1_base_v2", None, "MNv4-S, 299 multi-scale, effective-number weights (≤ 21× bg), early-stop run, last.pt"),
             ("E1", "e1_lowweight", None, "+ inverse-sqrt weights capped at 3× bg + background OHEM; fixed 100 epochs"),
             ("E2", "e2_res448", None, "+ resolution 448 (train 0.6–1.5 × 448, 416 crop; infer 448)"),
             ("(E5, side step)", "e5_small448_rarefix", None, "E2 + rare-class cap 10× (interconnect, corrosion); trained without the 504-cell hold-out"),
             ("E6 = final_e6", None, SEEDS["final_e6"], "+ encoder MobileNetV3-Large (3.17 M) + rare-class cap 10×; full train split, 3 seeds")]
    out = ["| Step | Main change | Params (M) | crack+contact | Δ crack+contact | mIoU_4 | Δ mIoU_4 |", "|---|---|---|---|---|---|---|"]
    prev = None
    for name, run, seeds, change in steps:
        if seeds:
            a, n = agg(seeds)
            if not a:
                continue
            cc, mi, par, s = a["cc"], a["miou4"], a["params"][0], True
        else:
            d = load(run)
            if not d:
                continue
            v = vals(d)
            cc, mi, par, s = (v["cc"], 0.0), (v["miou4"], 0.0), v["params"], False
        side = name.startswith("(")
        dcc = f"{cc[0] - prev[0]:+.2f}" if prev and not side else ("vs E2: " + f"{cc[0] - e2[0]:+.2f}" if side else "–")
        dmi = f"{mi[0] - prev[1]:+.2f}" if prev and not side else ("vs E2: " + f"{mi[0] - e2[1]:+.2f}" if side else "–")
        out.append(f"| {name} | {change} | {par:.2f} | {pm(cc, 2, s)} | {dcc} | {pm(mi, 2, s)} | {dmi} |")
        if not side:
            prev = (cc[0], mi[0])
        if run == "e2_res448":
            e2 = prev
    return "\n".join(out)


if __name__ == "__main__":
    print("## Table A\n" + table_a() + "\n\n## Table B\n" + table_b() + "\n\n## Table C\n" + table_c())
