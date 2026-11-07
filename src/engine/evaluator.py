"""Evaluation (optionally with flip TTA) and the final test-set report."""
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.data.dataset import build_dataset, build_loader
from src.metrics.efficiency import count_gflops, count_params, measure_fps
from src.metrics.segmentation_metrics import ConfusionMatrix
from src.models.factory import build_model
from src.utils.logger import abspath

AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


def predict_proba(model, x, amp_dtype, tta_flip, infer_short=None, logit_bias=None):
    """Softmax probabilities B,K,H,W (averaged over flips when tta_flip).

    infer_short: if set, the input is resized so its shorter side equals infer_short (the training scale),
    and the probabilities are resized back to the input size, so metrics stay at native resolution.
    A list of sizes (e.g. [299, 448]) averages the probabilities over those scales (multi-scale inference).
    logit_bias: optional list of K constants added to the logits before the softmax (e.g. [0, 0, 0, b, 0])."""
    if isinstance(infer_short, (list, tuple)):
        return sum(predict_proba(model, x, amp_dtype, tta_flip, s, logit_bias) for s in infer_short) / len(infer_short)
    h, w = x.shape[-2:]
    if infer_short and min(h, w) != infer_short:
        s = infer_short / min(h, w)
        x = F.interpolate(x, size=(max(infer_short, round(h * s)), max(infer_short, round(w * s))),
                          mode="bilinear", align_corners=False, antialias=s < 1)
    bias = None if logit_bias is None else torch.as_tensor(logit_bias, dtype=torch.float32, device=x.device).view(1, -1, 1, 1)

    def soft(logits):
        logits = logits.float()
        return (logits if bias is None else logits + bias).softmax(1)

    with torch.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
        prob = soft(model(x)["seg"])
        if tta_flip:
            prob = prob + soft(model(x.flip(-1))["seg"]).flip(-1)
            prob = prob + soft(model(x.flip(-2))["seg"]).flip(-2)
            prob = prob / 3
    if prob.shape[-2:] != (h, w):
        prob = F.interpolate(prob, size=(h, w), mode="bilinear", align_corners=False)
    return prob


def decode(prob, bg_threshold=None):
    """bg_threshold None -> argmax. Otherwise (original UCF-EL decoding) a pixel is background only if
    P(background) >= bg_threshold, else the argmax over the defect classes 1..K-1."""
    if bg_threshold is None:
        return prob.argmax(1)
    defect = prob[:, 1:].argmax(1) + 1
    return torch.where(prob[:, 0] >= bg_threshold, torch.zeros_like(defect), defect)


def _predict(model, x, amp_dtype, tta_flip, bg_threshold=None, infer_short=None, logit_bias=None):
    return decode(predict_proba(model, x, amp_dtype, tta_flip, infer_short, logit_bias), bg_threshold)


@torch.no_grad()
def evaluate(model, loader, num_classes=5, ignore_index=128, amp_dtype=torch.bfloat16, tta_flip=False,
             groups=None, bg_threshold=None, infer_short=None, logit_bias=None, per_image=False):
    """Returns metrics dict. `groups`: optional {name: bool list per dataset index} -> extra metrics
    over subsets (requires a sequential, non-shuffled loader). `bg_threshold`: see decode();
    `infer_short`, `logit_bias`: see predict_proba(). `per_image`: also return res["per_image_confusion"],
    an (N, K, K) int64 array (rows = ground truth) in dataset order, for bootstrapping over images."""
    model.eval()
    cm = ConfusionMatrix(num_classes, ignore_index)
    sub = {g: ConfusionMatrix(num_classes, ignore_index) for g in (groups or {})}
    mats = []
    i = 0
    for batch in loader:
        x, y = batch[0].cuda(non_blocking=True), batch[1].cuda(non_blocking=True)
        pred = _predict(model, x, amp_dtype, tta_flip, bg_threshold, infer_short, logit_bias)
        cm.update(pred, y)
        for g, flags in (groups or {}).items():
            for b in range(x.shape[0]):
                if flags[i + b]:
                    sub[g].update(pred[b], y[b])
        for b in range(x.shape[0]) if per_image else ():
            one = ConfusionMatrix(num_classes, ignore_index)
            one.update(pred[b], y[b])
            mats.append(one.mat.numpy())
        i += x.shape[0]
    res = cm.compute()
    for g, c in sub.items():
        res[g] = c.compute()
    if per_image:
        res["per_image_confusion"] = np.stack(mats)
    return res


def pvs3_to_json(p: dict, class_names) -> dict:
    out = {"mIoU_4": p["mIoU_4"], "mIoU_5_literal": p["mIoU_5_literal"], "pixel_acc": p["pixel_acc"]}
    for key in ("iou", "precision", "recall"):
        out[key] = {n: float(v) for n, v in zip(class_names, p[key])}
    return out


def headline(res: dict, protocol: str = "ours") -> float:
    """mIoU_4 under eval.protocol: 'ours' (dataset-level, background counted) or 'pvs3'."""
    if protocol == "pvs3":
        return res["pvs3"]["mIoU_4"]
    if protocol == "ours":
        return res["mIoU_4"]
    raise ValueError(f"unknown eval.protocol {protocol!r}")


def metrics_to_json(res: dict, class_names) -> dict:
    out = {"mIoU_4": res["mIoU_4"], "mIoU_5": res["mIoU_5"], "mF1_4": res["mF1_4"], "pixel_acc": res["pixel_acc"]}
    for key in ("iou", "f1", "precision", "recall"):
        out[key] = {n: float(v) for n, v in zip(class_names, res[key])}
    out["confusion_matrix"] = res["confusion"].tolist()
    out["pvs3_protocol"] = pvs3_to_json(res["pvs3"], class_names)
    out["pvs3_protocol_count128"] = pvs3_to_json(res["pvs3_count128"], class_names)
    return out


def overlap_flags(cfg) -> list:
    """Per test row: True if its physical cell (incl. _output_ re-crops) also appears in train or val."""
    sd = abspath(cfg["paths"]["splits_dir"])
    tr, va, te = (pd.read_csv(os.path.join(sd, f"{s}.csv")) for s in ("train", "val", "test"))
    seen = set(tr["cell"]) | set(va["cell"])
    return te["cell"].isin(seen).tolist()


def load_ema_model(cfg: dict, ckpt_path: str):
    """(model on cuda in eval mode with EMA weights, checkpoint dict)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(cfg["model"], pretrained=False)
    model.load_state_dict(ck["ema"]["module"])
    return model.cuda().eval(), ck


def split_eval(cfg: dict, ckpt_path: str, split: str, out_path: str, log=print) -> dict:
    """Accuracy only (both protocols) of a checkpoint on any split CSV in paths.splits_dir (e.g. 'holdout')."""
    model, ck = load_ema_model(cfg, ckpt_path)
    ds = build_dataset(cfg, split, train=False, eval_mode="native")
    loader = build_loader(cfg, ds, train=False, eval_mode="native")
    infer_short = cfg["eval"].get("infer_short")
    res = evaluate(model, loader, cfg["data"]["num_classes"], cfg["data"]["ignore_index"],
                   AMP_DTYPES[cfg["train"]["amp_dtype"]], cfg["eval"]["tta_flip"], infer_short=infer_short,
                   logit_bias=cfg["eval"].get("logit_bias"))
    out = {"checkpoint": os.path.abspath(ckpt_path), "checkpoint_epoch": ck["epoch"], "split": split,
           "infer_short": infer_short, "n_images": len(ds), **metrics_to_json(res, cfg["data"]["class_names"])}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    log(f"{split.upper()} (epoch {ck['epoch']}, {len(ds)} imgs): mIoU_4 {100 * res['mIoU_4']:.2f} | recall "
        + " ".join(f"{n[:5]} {100 * r:.1f}" for n, r in zip(cfg["data"]["class_names"][1:], res["recall"][1:]))
        + f" -> {out_path}")
    return out


def final_test(cfg: dict, ckpt_path: str, out_path: str, log=print, tta_flip: bool = None,
               bg_threshold: float = None, per_image_path: str = None) -> dict:
    """Load EMA weights from ckpt_path, evaluate on the test split at native resolution, add efficiency.
    bg_threshold None -> cfg eval.bg_threshold (default None = plain argmax). per_image_path: if given, the
    per-image confusion matrices are saved there (.npz: `confusion` (N, K, K), `cells`)."""
    model, ck = load_ema_model(cfg, ckpt_path)
    names = cfg["data"]["class_names"]
    tta = cfg["eval"]["tta_flip"] if tta_flip is None else tta_flip
    thr = cfg["eval"].get("bg_threshold") if bg_threshold is None else bg_threshold
    infer_short = cfg["eval"].get("infer_short")
    protocol = cfg["eval"].get("protocol", "ours")
    amp_dtype = AMP_DTYPES[cfg["train"]["amp_dtype"]]

    ds = build_dataset(cfg, "test", eval_mode="native")
    loader = build_loader(cfg, ds, train=False, eval_mode="native")
    ov = overlap_flags(cfg)
    clean = [not f for f in ov]
    logit_bias = cfg["eval"].get("logit_bias")
    res = evaluate(model, loader, cfg["data"]["num_classes"], cfg["data"]["ignore_index"], amp_dtype, tta,
                   groups={"no_overlap": clean}, bg_threshold=thr, infer_short=infer_short, logit_bias=logit_bias,
                   per_image=per_image_path is not None)
    if per_image_path is not None:
        cells = pd.read_csv(os.path.join(abspath(cfg["paths"]["splits_dir"]), "test.csv"))["cell"].astype(str).tolist()
        np.savez_compressed(per_image_path, confusion=res.pop("per_image_confusion"), cells=np.array(cells))

    infer_params = count_params(model) - sum(count_params(h) for h in (model.edge_head, model.aux_heads)
                                             if h is not None)
    fl = count_gflops(model, (1, 3, 288, 288))
    # speed is measured with the fastest kernels (deterministic mode only matters for training)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    fps1 = measure_fps(model, (1, 3, 288, 288), 50, 200, amp=False)
    thr32 = measure_fps(model, (32, 3, 288, 288), 10, 50, amp=True)
    at_infer = None
    scales = infer_short if isinstance(infer_short, (list, tuple)) else [infer_short] if infer_short else []
    if scales and scales != [288]:  # cost at the resolution(s) the model is actually run at
        g, t1, t32 = 0.0, 0.0, 0.0
        for s in map(int, scales):  # multi-scale: costs add up (time per image = sum over scales)
            g += 2 * count_gflops(model, (1, 3, s, s))["gmacs_thop"]
            t1 += 1.0 / measure_fps(model, (1, 3, s, s), 50, 200, amp=False)
            t32 += 1.0 / measure_fps(model, (32, 3, s, s), 10, 50, amp=True)
        at_infer = {"input": [1, 3, max(scales), max(scales)], "scales": list(scales), "GFLOPs_2xMACs": g,
                    "FPS_bs1_fp32": 1.0 / t1, "throughput_bs32_fp16_img_per_s": 1.0 / t32}
    out = {
        "checkpoint": os.path.abspath(ckpt_path), "checkpoint_epoch": ck["epoch"],
        "averaged_epochs": ck.get("averaged_epochs"),
        "best_smoothed_val_mIoU_4": ck.get("best_metric"), "weights": "EMA", "eval_resolution": "native",
        "tta_flip": tta, "bg_threshold": thr, "infer_short": infer_short, "logit_bias": logit_bias,
        "amp_dtype_eval": cfg["train"]["amp_dtype"],
        "protocol": protocol, "headline_mIoU_4": headline(res, protocol),
        "test_all": {"n_images": len(ds), **metrics_to_json(res, names)},
        "test_excluding_overlap": {"n_images": sum(clean), "n_excluded": sum(ov),
                                   "note": "test cells whose physical cell (incl. _output_ re-crops) is in train/val removed",
                                   **metrics_to_json(res["no_overlap"], names)},
        "efficiency": {
            "inference_params_M": infer_params,
            "GMACs_thop_1x3x288x288": fl["gmacs_thop"],
            "GFLOPs_2xMACs_1x3x288x288": 2 * fl["gmacs_thop"],
            "GFLOPs_torch_counter_1x3x288x288": fl["gflops"],
            "FPS_bs1_fp32_288": fps1,
            "throughput_bs32_fp16_autocast_288_img_per_s": thr32,
            "at_infer_resolution": at_infer,
            "gpu": torch.cuda.get_device_name(0),
        },
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    log(f"TEST (native, EMA, epoch {ck['epoch']}, bg_threshold {thr}, infer_short {infer_short}): mIoU_4 {100 * res['mIoU_4']:.2f} | mIoU_5 {100 * res['mIoU_5']:.2f}"
        f" | PV-S3 protocol mIoU_4 {100 * res['pvs3']['mIoU_4']:.2f} (headline: {protocol})"
        f" | excl. overlap ({sum(clean)} imgs): mIoU_4 {100 * res['no_overlap']['mIoU_4']:.2f}"
        f" mIoU_5 {100 * res['no_overlap']['mIoU_5']:.2f} | params {infer_params:.3f}M"
        f" GMACs {fl['gmacs_thop']:.3f} GFLOPs {2 * fl['gmacs_thop']:.3f} | FPS bs1 fp32 {fps1:.0f}"
        f" | bs32 fp16 {thr32:.0f} img/s -> {out_path}")
    return out
