"""Phase 6: efficiency and deployment numbers for every main model and baseline (seed-42 last.pt EMA weights).

Per model: params; GFLOPs @448 (2 x thop MACs, and torch FlopCounterMode for comparison); fp32 state_dict size (MB);
peak inference memory (bs 1 and bs 32, fp16 autocast); GPU latency bs 1 (fp32 and fp16 autocast; 50 warm-up + 200
timed, median); throughput bs 32 fp16; ONNX export (opset 17, 1x3x448x448) with the max |PyTorch - ONNX| logit
difference on 5 test images; CPU latency bs 1 with ONNX Runtime (CPUExecutionProvider, all cores; median of 100).

  python scripts/paper_suite/efficiency.py --models g2 e6 r50 b1 b2 b3 b4
  -> outputs/paper_suite/efficiency/efficiency.json, onnx/<key>.onnx
"""
import argparse
import io
import json
import os
import platform
import statistics
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from scripts.paper_suite.registry import MODELS, PS, checkpoint, overrides  # noqa: E402
from src.data.dataset import build_dataset  # noqa: E402
from src.engine.evaluator import load_ema_model  # noqa: E402
from src.metrics.efficiency import count_gflops, count_params  # noqa: E402
from src.utils.config import load_train_config  # noqa: E402

S = 448


class SegOnly(torch.nn.Module):
    """Plain-tensor output for export / timing."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)["seg"]


@torch.no_grad()
def gpu_latency(m, x, amp, warm=50, runs=200):
    ts = []
    for i in range(warm + runs):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast("cuda", torch.float16, enabled=amp):
            m(x)
        torch.cuda.synchronize()
        if i >= warm:
            ts.append(time.perf_counter() - t)
    return 1000 * statistics.median(ts)


@torch.no_grad()
def peak_mem(m, x):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.autocast("cuda", torch.float16):
        m(x)
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20, torch.cuda.max_memory_allocated() / 2**20


def check_images(cfg, n=5):
    """First n test images, short side -> 448, centre crop 448, normalised like the eval transform."""
    ds = build_dataset(cfg, "test", eval_mode="native")
    out = []
    for i in range(n):
        x = ds[i][0]  # C,H,W normalised (eval transform); resize the tensor
        h, w = x.shape[-2:]
        r = S / min(h, w)
        x = torch.nn.functional.interpolate(x[None], size=(max(S, round(h * r)), max(S, round(w * r))), mode="bilinear",
                                            align_corners=False)
        t, l = (x.shape[-2] - S) // 2, (x.shape[-1] - S) // 2
        out.append(x[..., t:t + S, l:l + S])
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["g2", "e6", "r50", "b1", "b2", "b3", "b4"])
    a = ap.parse_args()
    import onnxruntime as ort
    out_dir = os.path.join(PS, "efficiency")
    os.makedirs(os.path.join(out_dir, "onnx"), exist_ok=True)
    path = os.path.join(out_dir, "efficiency.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    torch.backends.cudnn.benchmark = True
    for k in a.models:
        cfg = load_train_config(MODELS[k][1], ["train.deterministic=false", "train.num_workers=0"] + overrides(k, 42))
        model, ck = load_ema_model(cfg, checkpoint(k, 42))
        m = SegOnly(model).eval()
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        fl = count_gflops(model, (1, 3, S, S))
        r = {"label": MODELS[k][0], "checkpoint": os.path.relpath(checkpoint(k, 42), ROOT), "epoch": ck["epoch"],
             "params_M": count_params(model), "GFLOPs_448_thop": 2 * fl["gmacs_thop"], "GFLOPs_448_torch_counter": fl["gflops"],
             "state_dict_MB": buf.getbuffer().nbytes / 2**20}
        x1, x32 = torch.randn(1, 3, S, S, device="cuda"), torch.randn(32, 3, S, S, device="cuda")
        r["gpu_latency_bs1_fp32_ms"] = gpu_latency(m, x1, False)
        r["gpu_latency_bs1_fp16_ms"] = gpu_latency(m, x1, True)
        t32 = gpu_latency(m, x32, True, 10, 50)
        r["gpu_throughput_bs32_fp16_img_s"] = 32 / (t32 / 1000)
        r["peak_inference_mem_bs1_fp16_MB"], _ = peak_mem(m, x1)
        r["peak_inference_mem_bs32_fp16_MB"], _ = peak_mem(m, x32)
        # ONNX export + check + CPU latency
        mc = SegOnly(model.cpu()).eval()
        onnx_path = os.path.join(out_dir, "onnx", f"{k}.onnx")
        torch.onnx.export(mc, torch.randn(1, 3, S, S), onnx_path, opset_version=17, input_names=["image"],
                          output_names=["logits"], dynamo=False)
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count()
        sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        imgs = check_images(cfg)
        diffs = []
        with torch.no_grad():
            for i in range(len(imgs)):
                ref = mc(imgs[i:i + 1]).numpy()
                got = sess.run(None, {"image": imgs[i:i + 1].numpy()})[0]
                diffs.append(float(np.abs(ref - got).max()))
        xin = np.random.randn(1, 3, S, S).astype(np.float32)
        for _ in range(10):
            sess.run(None, {"image": xin})
        ts = []
        for _ in range(100):
            t = time.perf_counter()
            sess.run(None, {"image": xin})
            ts.append(time.perf_counter() - t)
        r.update({"onnx_file_MB": os.path.getsize(onnx_path) / 2**20, "onnx_max_abs_diff_5_test_images": max(diffs),
                  "cpu_latency_bs1_ort_ms": 1000 * statistics.median(ts), "ort_threads": so.intra_op_num_threads})
        r["environment"] = {"gpu": torch.cuda.get_device_name(0), "cpu": platform.processor(), "torch": torch.__version__,
                            "onnxruntime": ort.__version__, "flops_tool": "thop (2 x MACs) + torch.utils.flop_counter"}
        res[k] = r
        print(k, {x: (round(v, 4) if isinstance(v, float) else v) for x, v in r.items() if x != "environment"}, flush=True)
        del model, m, mc, sess
        torch.cuda.empty_cache()
        with open(path, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
