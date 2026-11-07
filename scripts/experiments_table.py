"""Markdown tables for experiments_report.md from outputs/logs/<run>/test_results_{last,avg5}.json.

  python scripts/experiments_table.py

Rows: stage1_base_v2 last.pt, E1-E4 (last.pt and avg of the last 5 EMA checkpoints), DeepLabV3+-R50 reference.
Efficiency is reported at the inference resolution when the JSON has it ("at_infer_resolution"), else at 288.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.utils.logger import abspath  # noqa: E402

C = ["crack", "contact", "interconnect", "corrosion"]
ROWS = [("stage1_base_v2", "_last", "last")] + [(r, t, n) for r in ("e1_lowweight", "e2_res448", "e3_medium", "e4_losses")
                                                for t, n in (("_last", "last"), ("_avg5", "avg5"))]
REF = ("calib_deeplabv3plus_r50_s299", "", "best")


def load(run, tag):
    p = os.path.join(abspath("outputs/logs"), run, f"test_results{tag}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def summary(run, tag, ck):
    d = load(run, tag)
    if d is None:
        return None
    t, e = d["test_all"], d["efficiency"]
    m = np.array(t["confusion_matrix"], dtype=float)
    a = e.get("at_infer_resolution")
    pv = t.get("pvs3_protocol")
    if pv is None:  # reference evaluated before the PV-S3 field existed
        pc = json.load(open(abspath("outputs/logs/protocol_comparison.json")))
        pv = pc["calib_r50_s299_best"]["sets"]["ucf_test/s299"]["pvs3"]
    iou = [100 * t["iou"][c] for c in C]
    return {"run": run, "ck": ck, "epoch": d["checkpoint_epoch"], "avg": d.get("averaged_epochs"),
            "res": d.get("infer_short") or "native", "params": e["inference_params_M"],
            "gflops": a["GFLOPs_2xMACs"] if a else e["GFLOPs_2xMACs_1x3x288x288"],
            "fps": a["FPS_bs1_fp32"] if a else e["FPS_bs1_fp32_288"],
            "thr": a["throughput_bs32_fp16_img_per_s"] if a else e["throughput_bs32_fp16_autocast_288_img_per_s"],
            "eff_at": a["input"][-1] if a else 288,
            "miou": 100 * t["mIoU_4"], "iou": iou, "cc": (iou[0] + iou[1]) / 2, "miou5": 100 * t["mIoU_5"],
            "prec": [100 * t["precision"][c] for c in C], "rec": [100 * t["recall"][c] for c in C],
            "fp_crack": m[0, 1], "fp_inter": m[0, 3], "pvs3": 100 * pv["mIoU_4"]}


def main():
    rows = [s for s in (summary(*r) for r in ROWS + [REF]) if s]
    h = ["Model", "ckpt", "infer short", "Params (M)", "GFLOPs", "FPS bs1 fp32", "img/s bs32 fp16", "**Ours mIoU_4**",
         "crack", "contact", "interconnect", "corrosion", "**crack+contact**", "bg→crack FP (M px)",
         "bg→inter FP (M px)", "PV-S3 mIoU_4"]
    print("| " + " | ".join(h) + " |\n|" + "---|" * len(h))
    for s in rows:
        ck = s["ck"] + (f" (ep {s['avg'][0]}-{s['avg'][-1]})" if s["avg"] else f" (ep {s['epoch']})")
        print(f"| {s['run']} | {ck} | {s['res']} | {s['params']:.2f} | {s['gflops']:.2f}@{s['eff_at']} | {s['fps']:.0f}"
              f" | {s['thr']:.0f} | **{s['miou']:.2f}** | " + " | ".join(f"{v:.1f}" for v in s["iou"])
              + f" | **{s['cc']:.2f}** | {s['fp_crack'] / 1e6:.2f} | {s['fp_inter'] / 1e6:.2f} | {s['pvs3']:.2f} |")
    print("\n| Model | ckpt | Precision crack / contact / inter / corr | Recall crack / contact / inter / corr | ours mIoU_5 |")
    print("|---|---|---|---|---|")
    for s in rows:
        print(f"| {s['run']} | {s['ck']} | " + " / ".join(f"{v:.1f}" for v in s["prec"]) + " | "
              + " / ".join(f"{v:.1f}" for v in s["rec"]) + f" | {s['miou5']:.2f} |")


if __name__ == "__main__":
    main()
