"""Ablation table (markdown) from outputs/logs/<run>/test_results{,_last}.json.

  python scripts/ablation_table.py [--runs stage1_base_v2 stage2_structure_v2 stage3_full_v2]
                                   [--ref calib_deeplabv3plus_r50_s299]

Official UCF-EL test split; our protocol (headline) and PV-S3 protocol (secondary). The reference's PV-S3
numbers come from outputs/logs/protocol_comparison.json when its test_results.json predates that field.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.utils.logger import abspath  # noqa: E402

CLASSES = ["crack", "contact", "interconnect", "corrosion"]


def load(run, tag):
    p = os.path.join(abspath("outputs/logs"), run, f"test_results{tag}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def row(name, ck, d, pvs3=None):
    t = d["test_all"]
    p = pvs3 or t.get("pvs3_protocol")
    e = d["efficiency"]
    cells = [name, ck, str(d["checkpoint_epoch"]), f"{e['inference_params_M']:.2f}", f"{e['GFLOPs_2xMACs_1x3x288x288']:.2f}",
             f"{e['FPS_bs1_fp32_288']:.0f}", f"{e['throughput_bs32_fp16_autocast_288_img_per_s']:.0f}",
             f"**{100 * t['mIoU_4']:.2f}**"] + [f"{100 * t['iou'][c]:.1f}" for c in CLASSES] + \
            [f"{100 * t['mIoU_5']:.2f}", f"{100 * p['mIoU_4']:.2f}" if p else "n/a"] + \
            ([f"{100 * p['iou'][c]:.1f}" for c in CLASSES] if p else ["n/a"] * 4)
    return "| " + " | ".join(cells) + " |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["stage1_base_v2", "stage2_structure_v2", "stage3_full_v2"])
    ap.add_argument("--ref", default="calib_deeplabv3plus_r50_s299")
    args = ap.parse_args()
    hdr = ["Model", "ckpt", "epoch", "Params (M)", "GFLOPs @288", "FPS bs1 fp32", "img/s bs32 fp16",
           "**Ours mIoU_4**"] + [f"ours {c}" for c in CLASSES] + ["ours mIoU_5", "PV-S3 mIoU_4"] + \
          [f"PV-S3 {c}" for c in CLASSES]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for run in args.runs:
        for ck, tag in (("best.pt", ""), ("last.pt", "_last")):
            d = load(run, tag)
            lines.append(row(run, ck, d) if d else f"| {run} | {ck} | missing |")
    ref = load(args.ref, "")
    if ref:
        pv = None
        if "pvs3_protocol" not in ref["test_all"]:
            pc = json.load(open(abspath("outputs/logs/protocol_comparison.json")))
            pv = pc["calib_r50_s299_best"]["sets"]["ucf_test/s299"]["pvs3"]
        lines.append(row(f"*Reference: DeepLabV3+-R50* ({args.ref})", "best.pt", ref, pv))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
