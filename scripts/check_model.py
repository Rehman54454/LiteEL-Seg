"""Check every encoder x ablation stage of LiteEL-Seg: shapes, params, MACs/FLOPs, FPS, training memory.

Also runs one real batch from data_splits/ucf_el/train.csv through the stage-3 model.
Writes outputs/logs/model_check.json.
"""
import argparse
import glob
import json
import os
import sys
import warnings

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data.dataset import build_dataset, build_loader  # noqa: E402
from src.metrics.efficiency import count_gflops, count_params, measure_fps, train_step_peak_memory  # noqa: E402
from src.models.encoders import ENCODERS  # noqa: E402
from src.models.liteel_seg import LiteELSeg  # noqa: E402
from src.utils.logger import abspath, get_logger, load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

PARAM_LIMIT = 5.0
SAFE_FRACTION = 0.85  # of total GPU memory


def assert_on_gpu(model, out):
    cpu = [n for n, p in model.named_parameters() if p.device.type != "cuda"]
    cpu += [n for n, b in model.named_buffers() if b.device.type != "cuda"]
    assert not cpu, f"tensors left on CPU: {cpu[:5]}"
    for v in out.values():
        for t in (v if isinstance(v, list) else [v]):
            assert t.is_cuda, "output on CPU"


@torch.no_grad()
def shape_checks(model, k):
    model.train()
    x = torch.randn(2, 3, 288, 288, device="cuda")
    out = model(x)
    assert_on_gpu(model, out)
    assert out["seg"].shape == (2, k, 288, 288), out["seg"].shape
    if model.edge_head is not None:
        assert out["edge"].shape == (2, 1, 288, 288)
    if model.aux_heads is not None:
        assert [tuple(a.shape) for a in out["aux"]] == [(2, k, 288, 288)] * 2
    model.eval()
    shapes = []
    for hw in [(296, 295), (600, 600), (251, 252), (405, 406)]:
        out = model(torch.randn(1, 3, *hw, device="cuda"))
        assert set(out) == {"seg"}, f"eval mode returned {set(out)}"
        assert out["seg"].shape == (1, k, *hw), (hw, out["seg"].shape)
        shapes.append(f"{hw[0]}x{hw[1]}")
    return shapes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--stages", default="configs/model/stage*.yaml")
    ap.add_argument("--batch-sizes", default="8,16,32")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    cfg = load_config(args.config)
    set_seed(cfg["seed"], deterministic=False)
    torch.backends.cudnn.benchmark = True  # timing only; training scripts keep deterministic mode
    log = get_logger("check_model", cfg["paths"]["logs_dir"])

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / 1024**3
    log.info("device: %s | CUDA %s | torch %s | cuDNN %s | total memory %.1f GB",
             torch.cuda.get_device_name(0), torch.version.cuda, torch.__version__,
             torch.backends.cudnn.version(), total_gb)
    import timm
    log.info("timm %s | encoders: %s", timm.__version__, ENCODERS)

    stage_files = sorted(glob.glob(os.path.join(ROOT, args.stages)))
    bss = [int(b) for b in args.batch_sizes.split(",")]
    k = cfg["data"]["num_classes"]
    results = []
    for enc in ENCODERS:
        for sf in stage_files:
            stage = os.path.splitext(os.path.basename(sf))[0]
            mcfg = load_config(sf)["model"]
            model = LiteELSeg.from_config(mcfg, encoder=enc).cuda()
            shapes = shape_checks(model, k)
            model.eval()
            params = count_params(model)
            # inference-only params (training heads excluded)
            infer_params = params - sum(count_params(h) for h in [model.edge_head, model.aux_heads] if h is not None)
            fl = count_gflops(model, (1, 3, 288, 288))
            fps32 = measure_fps(model, (1, 3, 288, 288), 50, 200, amp=False)
            fps16 = measure_fps(model, (1, 3, 288, 288), 50, 200, amp=True)
            mem = {bs: train_step_peak_memory(model, bs, (288, 288), k) for bs in bss}
            ok = [(b, m) for b, m in mem.items() if m is not None]
            if len(ok) >= 2:
                (b0, m0), (b1, m1) = ok[0], ok[-1]
                slope = (m1 - m0) / (b1 - b0)
                max_bs = int((SAFE_FRACTION * total_gb - (m0 - slope * b0)) / slope)
            else:
                max_bs = None
            r = dict(encoder=enc, stage=stage, params_M=params, infer_params_M=infer_params,
                     gmacs_thop=fl["gmacs_thop"], gflops_2x_thop=2 * fl["gmacs_thop"],
                     gflops_torch=fl["gflops"], fps_fp32=fps32, fps_fp16=fps16,
                     mem_gb={str(b): m for b, m in mem.items()}, max_safe_bs_est=max_bs,
                     over_limit=params > PARAM_LIMIT, eval_shapes_ok=shapes)
            results.append(r)
            log.info("%-24s %-17s params %.3fM (infer %.3fM)%s | GMACs %.3f GFLOPs(2x) %.3f [torch %.3f] | "
                     "FPS fp32 %.0f fp16 %.0f | mem GB %s | est. max bs %s | eval shapes OK %s",
                     enc, stage, params, infer_params, "  <-- OVER 5M" if r["over_limit"] else "",
                     fl["gmacs_thop"], 2 * fl["gmacs_thop"], fl["gflops"], fps32, fps16,
                     {b: (round(m, 2) if m else "OOM") for b, m in mem.items()}, max_bs, shapes)
            del model
            torch.cuda.empty_cache()

    # One real batch from the train loader through the default stage-3 model
    set_seed(cfg["seed"], deterministic=False)
    mcfg = load_config(os.path.join(ROOT, "configs/model/stage3_full.yaml"))["model"]
    model = LiteELSeg.from_config(mcfg).cuda().train()
    cfg["train"]["num_workers"] = 0
    ds = build_dataset(cfg, "train")
    x, y = next(iter(build_loader(cfg, ds, train=True)))
    x, y = x.cuda(), y.cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(x)
        loss = torch.nn.functional.cross_entropy(out["seg"], y, ignore_index=cfg["data"]["ignore_index"])
    loss.backward()
    assert_on_gpu(model, out)
    real = {"x": list(x.shape), "x_dtype": str(x.dtype), "y": list(y.shape), "y_values": sorted(torch.unique(y).tolist()),
            "out": {kk: (list(v.shape) if not isinstance(v, list) else [list(a.shape) for a in v]) for kk, v in out.items()},
            "loss": float(loss), "grad_finite": all(torch.isfinite(p.grad).all().item()
                                                    for p in model.parameters() if p.grad is not None)}
    log.info("real batch: %s", real)
    vds = build_dataset(cfg, "val", eval_mode="native")
    vx, vy = vds[0]
    model.eval()
    with torch.no_grad():
        vo = model(vx[None].cuda())
    real["val_native"] = {"image": vds.df.loc[0, "imagename"], "x": list(vx.shape), "seg": list(vo["seg"].shape)}
    log.info("val native sample: %s", real["val_native"])

    over = [f"{r['encoder']}/{r['stage']} ({r['params_M']:.3f}M)" for r in results if r["over_limit"]]
    log.info("configs over %.0fM params: %s", PARAM_LIMIT, over or "none")
    with open(os.path.join(abspath(cfg["paths"]["logs_dir"]), "model_check.json"), "w") as f:
        json.dump({"device": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "torch": torch.__version__,
                   "timm": timm.__version__, "total_mem_gb": total_gb, "results": results, "real_batch": real,
                   "over_limit": over}, f, indent=2)
    log.info("ALL MODEL CHECKS PASSED")


if __name__ == "__main__":
    main()
