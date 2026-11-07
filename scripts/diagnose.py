"""Diagnosis: one native-resolution pass per split, per-image confusion matrices for several decodings.

  python scripts/diagnose.py --config configs/train/stage1_base.yaml [--ckpt path] [--splits val test]

Decodings: plain argmax and background-threshold decoding (bg only if P(bg) >= t) for each --thresholds.
Writes outputs/logs/<run>/diagnosis/<split>_cms.npz (per-image 5x5 matrices, key = decoding name) and
diagnosis.json with dataset-level and per-image-averaged metrics for every decoding.
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data.dataset import build_dataset, build_loader  # noqa: E402
from src.engine.evaluator import AMP_DTYPES, decode, load_ema_model, predict_proba  # noqa: E402
from src.utils.config import load_train_config  # noqa: E402
from src.utils.logger import abspath  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)


def per_image_cms(model, loader, k, ign, amp_dtype, decodings, infer_short=None):
    out = {name: [] for name in decodings}
    with torch.no_grad():
        for x, y in loader:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            prob = predict_proba(model, x, amp_dtype, False, infer_short)
            keep = y != ign
            t = y[keep]
            for name, thr in decodings.items():
                p = decode(prob, thr)[keep]
                out[name].append(torch.bincount(t * k + p, minlength=k * k).reshape(k, k).cpu().numpy())
    return {n: np.stack(v) for n, v in out.items()}


def iou_from_cm(m):
    tp = np.diag(m).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return tp / (m.sum(0) + m.sum(1) - tp)


def summarize(cms, names):
    """cms: N,K,K per-image matrices -> dataset-level and per-image-averaged metrics."""
    m = cms.sum(0).astype(float)
    tp = np.diag(m)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (m.sum(0) + m.sum(1) - tp)
        prec, rec = tp / m.sum(0), tp / m.sum(1)
    per = np.stack([iou_from_cm(c) for c in cms])            # NaN where class absent from GT and pred
    gt_present = cms.sum(2) > 0                               # N,K
    per_gt = np.where(gt_present, per, np.nan)                # only images whose GT contains the class
    pi_all = np.nanmean(per, 0)
    pi_gt = np.nanmean(per_gt, 0)
    return {
        "dataset": {"mIoU_4": float(np.nanmean(iou[1:])), "mIoU_5": float(np.nanmean(iou)),
                    "iou": dict(zip(names, iou.tolist())), "precision": dict(zip(names, prec.tolist())),
                    "recall": dict(zip(names, rec.tolist()))},
        # union > 0 in that image (an image with only false positives counts as 0)
        "per_image_union": {"mIoU_4": float(np.nanmean(pi_all[1:])), "iou": dict(zip(names, pi_all.tolist()))},
        # only images whose GT contains the class
        "per_image_gt": {"mIoU_4": float(np.nanmean(pi_gt[1:])), "iou": dict(zip(names, pi_gt.tolist()))},
        # per-image mIoU_4 (mean over the defect classes defined in that image), averaged over images
        "per_image_mean_of_image_mIoU_4": float(np.nanmean(
            [np.nanmean(r[1:]) if np.isfinite(r[1:]).any() else np.nan for r in per])),
        "confusion_matrix": m.astype(np.int64).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--splits", nargs="*", default=["val", "test"])
    ap.add_argument("--thresholds", nargs="*", type=float, default=[0.3, 0.4, 0.5, 0.54, 0.6, 0.7, 0.8])
    ap.add_argument("--tag", default="", help="suffix of the output folder, e.g. _ep75")
    ap.add_argument("--max-images", type=int, default=None, help="evaluate a seeded random subset per split")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_train_config(args.config, args.set)
    run = cfg["run_name"]
    ckpt = args.ckpt or os.path.join(abspath(cfg["paths"]["checkpoints_dir"]), run, "best.pt")
    infer_short = cfg["eval"].get("infer_short")
    out_dir = os.path.join(abspath(cfg["paths"]["logs_dir"]), run,
                           "diagnosis" + (f"_s{infer_short}" if infer_short else "") + args.tag)
    os.makedirs(out_dir, exist_ok=True)
    model, ck = load_ema_model(cfg, ckpt)
    d = cfg["data"]
    decodings = {"argmax": None, **{f"thr{t:g}": t for t in args.thresholds}}
    amp_dtype = AMP_DTYPES[cfg["train"]["amp_dtype"]]
    report = {"checkpoint": ckpt, "epoch": ck["epoch"], "infer_short": infer_short, "splits": {}}
    for split in args.splits:
        idx = None
        if args.max_images:  # seeded subset (e.g. to measure fit on the training split)
            n = len(build_dataset(cfg, split, train=False, eval_mode="native"))
            if n > args.max_images:
                idx = np.sort(np.random.default_rng(0).choice(n, args.max_images, replace=False))
        ds = build_dataset(cfg, split, train=False, eval_mode="native", indices=idx)
        dl = build_loader(cfg, ds, train=False, eval_mode="native")
        cms = per_image_cms(model, dl, d["num_classes"], d["ignore_index"], amp_dtype, decodings, infer_short)
        np.savez_compressed(os.path.join(out_dir, f"{split}_cms.npz"), **cms)
        report["splits"][split] = {n: summarize(c, d["class_names"]) for n, c in cms.items()}
        for n, r in report["splits"][split].items():
            iou = " ".join(f"{k[:5]} {100 * v:5.2f}" for k, v in r["dataset"]["iou"].items())
            print(f"{run} s{infer_short} {split:<4} {n:<8} mIoU_4 {100 * r['dataset']['mIoU_4']:5.2f} | {iou} | per-image(union) "
                  f"{100 * r['per_image_union']['mIoU_4']:5.2f} per-image(gt) {100 * r['per_image_gt']['mIoU_4']:5.2f}")
    val = report["splits"].get("val")
    if val:
        best = max((n for n in val if n != "argmax"), key=lambda n: val[n]["dataset"]["mIoU_4"])
        report["best_val_threshold"] = {"name": best, "value": decodings[best],
                                        "val_mIoU_4": val[best]["dataset"]["mIoU_4"]}
        print("best val threshold:", report["best_val_threshold"])
    with open(os.path.join(out_dir, "diagnosis.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
