"""End-to-end pipeline smoke test with the tiny baseline (NOT a real experiment).

Trains TinyUNet for 1 epoch on a seeded subset of train, evaluates on val (pad_crop and native),
and reports metrics + efficiency. Results also go to outputs/logs/smoke_results.json.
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
from src.metrics.efficiency import count_gflops, count_params, measure_fps  # noqa: E402
from src.metrics.segmentation_metrics import ConfusionMatrix, format_metrics  # noqa: E402
from src.models.tiny_baseline import TinyUNet  # noqa: E402
from src.utils.logger import abspath, get_logger, load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


@torch.no_grad()
def evaluate(model, loader, cfg, device, amp):
    d = cfg["data"]
    cm = ConfusionMatrix(d["num_classes"], d["ignore_index"])
    model.eval()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = model(x)
        cm.update(logits.argmax(1), y)
    return cm.compute()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"], cfg["train"]["deterministic"])
    log = get_logger("smoke_test", cfg["paths"]["logs_dir"])
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available - smoke test must run on the GPU")
    device = "cuda"
    log.info("torch %s | CUDA %s | %s", torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
    d, sm, amp = cfg["data"], cfg["smoke"], cfg["train"]["amp"]

    full_train = build_dataset(cfg, "train")
    idx = np.sort(np.random.default_rng(cfg["seed"]).choice(len(full_train), sm["n_train"], replace=False))
    train_ds = build_dataset(cfg, "train", indices=idx)
    val_ds = build_dataset(cfg, "val", eval_mode="pad_crop")
    val_native = build_dataset(cfg, "val", eval_mode="native")
    train_dl = build_loader(cfg, train_ds, train=True)
    val_dl = build_loader(cfg, val_ds, train=False, eval_mode="pad_crop")
    native_dl = build_loader(cfg, val_native, train=False, eval_mode="native")
    log.info("train subset %d imgs (%d batches) | val %d imgs", len(train_ds), len(train_dl), len(val_ds))

    x0, y0 = train_ds[0]
    log.info("sample tensors: image %s %s [%.2f, %.2f] | mask %s %s values %s", tuple(x0.shape), x0.dtype,
             x0.min(), x0.max(), tuple(y0.shape), y0.dtype, sorted(torch.unique(y0).tolist()))

    model = TinyUNet(d["in_channels"], d["num_classes"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=sm["lr"], weight_decay=sm["weight_decay"])
    crit = nn.CrossEntropyLoss(ignore_index=d["ignore_index"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    t0 = time.time()
    for epoch in range(sm["epochs"]):
        model.train()
        losses = []
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        log.info("epoch %d | loss first %.4f last %.4f mean %.4f | %.1fs", epoch + 1, losses[0], losses[-1],
                 float(np.mean(losses)), time.time() - t0)
    assert np.isfinite(losses).all(), "non-finite loss"

    res = evaluate(model, val_dl, cfg, device, amp)
    log.info("VAL (pad_crop 288) metrics:\n%s", format_metrics(res, d["class_names"]))
    res_n = evaluate(model, native_dl, cfg, device, amp)
    log.info("VAL (native resolution) metrics:\n%s", format_metrics(res_n, d["class_names"]))

    e = cfg["efficiency"]
    params = count_params(model)
    fl = count_gflops(model, tuple(e["input_shape"]))
    fps = measure_fps(model, tuple(e["input_shape"]), e["warmup"], e["runs"])
    log.info("params %.4f M | GFLOPs (2xMAC, torch) %.4f | GMACs (thop) %s | FPS (bs1, fp32, %s) %.1f",
             params, fl["gflops"], f"{fl['gmacs_thop']:.4f}" if fl["gmacs_thop"] is not None else "n/a",
             "x".join(map(str, e["input_shape"])), fps)

    ck = os.path.join(abspath(cfg["paths"]["checkpoints_dir"]), "smoke_tiny_unet.pt")
    os.makedirs(os.path.dirname(ck), exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg}, ck)

    def pack(r):
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
    out = {"val_pad_crop": pack(res), "val_native": pack(res_n), "params_M": params, **fl, "fps": fps,
           "train_loss_mean": float(np.mean(losses))}
    with open(os.path.join(abspath(cfg["paths"]["logs_dir"]), "smoke_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    log.info("SMOKE TEST PASSED (checkpoint %s)", os.path.relpath(ck, ROOT))


if __name__ == "__main__":
    main()
