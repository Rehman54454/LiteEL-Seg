"""Step A (no training), VALIDATION split only: model soups, interconnect logit bias, flip TTA.

  python scripts/push55_val.py --tag final_e6 --config configs/train/final_e6.yaml \
      --runs final_e6 final_e6_s43 final_e6_s44

For every run's last.pt (EMA weights): val metrics for interconnect logit bias b in BIASES (single pass) and
with h+v flip TTA (b = 0). Soups of the runs' EMA weights: uniform (with / without BatchNorm re-estimation on
2,000 training images at the inference scale) and greedy (seeds added in order of their val score, kept only
if the val score improves). Val score = mean IoU of crack, contact, interconnect; mIoU_4 is logged too.
Writes outputs/logs/push55/val_<tag>.json (including the val-only decisions) and the soup checkpoints to
outputs/checkpoints/push55/. The test split is not read.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data.dataset import build_dataset, build_loader  # noqa: E402
from src.engine.evaluator import AMP_DTYPES, _predict, predict_proba  # noqa: E402
from src.engine.soup import average_state_dicts, load_ema_state, recalibrate_bn, save_soup  # noqa: E402
from src.metrics.efficiency import measure_fps  # noqa: E402
from src.metrics.segmentation_metrics import ConfusionMatrix  # noqa: E402
from src.models.factory import build_model  # noqa: E402
from src.utils.config import load_train_config  # noqa: E402
from src.utils.logger import abspath  # noqa: E402

BIASES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
INTERCONNECT = 3
N_BN = 2000


def bias_vec(b, k=5):
    v = [0.0] * k
    v[INTERCONNECT] = float(b)
    return v


def summary(res):
    iou = np.asarray(res["iou"], dtype=float)
    return {"score": float(np.mean(iou[1:4])), "mIoU_4": float(res["mIoU_4"]), "iou": iou.tolist(),
            "precision": np.asarray(res["precision"], dtype=float).tolist(),
            "recall": np.asarray(res["recall"], dtype=float).tolist()}


@torch.no_grad()
def sweep(model, loader, cfg, biases, tta=False):
    """{b: summary} for every interconnect logit bias b, in one pass over the loader."""
    model.eval()
    amp, s = AMP_DTYPES[cfg["train"]["amp_dtype"]], cfg["eval"].get("infer_short")
    cms = {b: ConfusionMatrix(cfg["data"]["num_classes"], cfg["data"]["ignore_index"]) for b in biases}
    for batch in loader:
        x, y = batch[0].cuda(non_blocking=True), batch[1].cuda(non_blocking=True)
        for b in biases:
            cms[b].update(_predict(model, x, amp, tta, None, s, bias_vec(b) if b else None), y)
    return {b: summary(cm.compute()) for b, cm in cms.items()}


class FlipTTA(nn.Module):
    """For timing only: the three forward passes of eval.tta_flip."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return {"seg": predict_proba(self.m, x, torch.float16, True)}


def fmt(d):
    return f"score {100 * d['score']:.2f} mIoU_4 {100 * d['mIoU_4']:.2f} inter {100 * d['iou'][3]:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    out_path = os.path.join(abspath("outputs/logs/push55"), f"val_{args.tag}.json")
    if os.path.exists(out_path):
        print(f"{out_path} exists, skipping")
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    soup_dir = os.path.join(abspath("outputs/checkpoints"), "push55")
    os.makedirs(soup_dir, exist_ok=True)
    cfg = load_train_config(args.config, ["train.deterministic=false", "train.num_workers=2"])
    torch.backends.cudnn.benchmark = True
    amp, s = AMP_DTYPES[cfg["train"]["amp_dtype"]], cfg["eval"].get("infer_short")
    val_dl = build_loader(cfg, build_dataset(cfg, "val", train=False, eval_mode="native"), False, "native")
    bn_idx = np.sort(np.random.default_rng(0).choice(8587, N_BN, replace=False))
    bn_dl = build_loader(cfg, build_dataset(cfg, "train", train=False, eval_mode="native", indices=bn_idx),
                         False, "native")
    model = build_model(cfg["model"], pretrained=False).cuda().eval()
    t0 = time.time()
    out = {"tag": args.tag, "config": args.config, "runs": args.runs, "biases": BIASES, "n_bn_images": N_BN,
           "score": "mean val IoU of crack, contact, interconnect", "split": "val", "models": {}}

    states = {r: load_ema_state(os.path.join(abspath("outputs/checkpoints"), r, "last.pt")) for r in args.runs}
    for r in args.runs:
        model.load_state_dict(states[r])
        sw = sweep(model, val_dl, cfg, BIASES)
        tta = sweep(model, val_dl, cfg, [0.0], tta=True)[0.0]
        out["models"][r] = {"bias": {str(b): v for b, v in sw.items()}, "tta": tta}
        print(f"[{time.time() - t0:5.0f}s] {r}: b=0 {fmt(sw[0.0])} | TTA {fmt(tta)} | best b "
              f"{max(sw, key=lambda b: sw[b]['score'])}", flush=True)

    def soup(names, bn):
        model.load_state_dict(average_state_dicts([states[n] for n in names]))
        if bn:
            recalibrate_bn(model, bn_dl, amp, s)
        return model

    soups = {}
    for name, bn in (("uniform", False), ("uniform_bn", True)):
        sw = sweep(soup(args.runs, bn), val_dl, cfg, BIASES)
        save_soup(model.state_dict(), os.path.join(soup_dir, f"{args.tag}_soup_{name}.pt"), args.runs, bn)
        soups[name] = {"ingredients": args.runs, "bn_recalibrated": bn, "bias": {str(b): v for b, v in sw.items()}}
        print(f"[{time.time() - t0:5.0f}s] soup {name}: b=0 {fmt(sw[0.0])}", flush=True)
    bn_greedy = soups["uniform_bn"]["bias"]["0.0"]["score"] > soups["uniform"]["bias"]["0.0"]["score"]

    # greedy soup: ingredients in order of their own val score (b = 0); keep a seed only if the val score improves
    order = sorted(args.runs, key=lambda r: -out["models"][r]["bias"]["0.0"]["score"])
    ing, best, trace = [order[0]], out["models"][order[0]]["bias"]["0.0"]["score"], []
    for r in order[1:]:
        sc = sweep(soup(ing + [r], bn_greedy), val_dl, cfg, [0.0])[0.0]["score"]
        trace.append({"try": ing + [r], "score": sc, "kept": sc > best})
        print(f"[{time.time() - t0:5.0f}s] greedy try {ing + [r]}: {100 * sc:.2f} (current {100 * best:.2f})", flush=True)
        if sc > best:
            ing, best = ing + [r], sc
    g_bn = bn_greedy and len(ing) > 1
    sw = sweep(soup(ing, g_bn), val_dl, cfg, BIASES)
    save_soup(model.state_dict(), os.path.join(soup_dir, f"{args.tag}_soup_greedy.pt"), ing, g_bn)
    soups["greedy"] = {"ingredients": ing, "bn_recalibrated": g_bn, "order": order, "trace": trace,
                       "bias": {str(b): v for b, v in sw.items()}}
    print(f"[{time.time() - t0:5.0f}s] greedy soup {ing}: b=0 {fmt(sw[0.0])}", flush=True)
    out["soups"] = soups

    # flip TTA cost (bs 32, fp16 autocast, at the inference scale)
    model.load_state_dict(states[args.runs[0]])
    shape = (32, 3, int(s), int(s))
    plain, tta = measure_fps(model, shape, 10, 50, amp=True), measure_fps(FlipTTA(model), shape, 10, 50, amp=True)
    out["tta_cost"] = {"input": list(shape), "plain_img_per_s": plain, "tta_img_per_s": tta,
                       "forward_passes": 3, "slowdown": plain / tta}

    # ---- validation-only decisions
    mean_b = {b: float(np.mean([out["models"][r]["bias"][str(b)]["score"] for r in args.runs])) for b in BIASES}
    chosen_b = max(BIASES, key=lambda b: (round(mean_b[b], 10), -b))  # ties -> smaller b
    mean0 = mean_b[0.0]
    soup_name = max(soups, key=lambda k: soups[k]["bias"]["0.0"]["score"])
    sp = soups[soup_name]
    soup_ok = len(sp["ingredients"]) > 1 and sp["bias"]["0.0"]["score"] > mean0
    soup_b = max(BIASES, key=lambda b: (round(sp["bias"][str(b)]["score"], 10), -b))
    tta_mean = float(np.mean([out["models"][r]["tta"]["score"] for r in args.runs]))
    out["decisions"] = {
        "mean_seed_score_by_bias": {str(b): v for b, v in mean_b.items()},
        "chosen_bias": chosen_b, "bias_helps": chosen_b > 0, "mean_seed_score_b0": mean0,
        "best_soup": soup_name, "best_soup_score_b0": sp["bias"]["0.0"]["score"],
        "soup_helps": soup_ok, "soup_rule": "best soup has >= 2 ingredients and beats the mean single-seed val score",
        "soup_bias": soup_b, "soup_bias_helps": soup_b > 0,
        "tta_mean_score": tta_mean, "tta_helps": tta_mean > mean0,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out["decisions"], indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
