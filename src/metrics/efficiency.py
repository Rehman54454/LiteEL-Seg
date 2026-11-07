"""Model efficiency: parameters, FLOPs/MACs and GPU FPS.

FLOP conventions differ between papers. torch's FlopCounterMode counts one multiply-add as 2 FLOPs;
thop (and most segmentation papers that say "GFLOPs") actually report MACs. Both are returned so the
paper can state which one it uses.
"""
import copy
import time

import torch
from torch.utils.flop_counter import FlopCounterMode


def count_params(model: torch.nn.Module, trainable_only: bool = False) -> float:
    """Parameter count in millions."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only) / 1e6


@torch.no_grad()
def count_gflops(model: torch.nn.Module, input_shape=(1, 3, 288, 288)) -> dict:
    """Returns {'gflops': 2*MAC based (torch FlopCounterMode), 'gmacs_thop': thop MACs or None}."""
    m = copy.deepcopy(model).eval().cpu()
    x = torch.randn(*input_shape)
    with FlopCounterMode(display=False) as fc:
        m(x)
    out = {"gflops": fc.get_total_flops() / 1e9, "gmacs_thop": None}
    try:
        from thop import profile
        macs, _ = profile(copy.deepcopy(model).eval().cpu(), inputs=(x,), verbose=False)
        out["gmacs_thop"] = macs / 1e9
    except ImportError:
        pass
    return out


def train_step_peak_memory(model: torch.nn.Module, batch_size: int, size=(288, 288), num_classes: int = 5,
                           ignore_index: int = 128, steps: int = 2, device: str = "cuda"):
    """Peak allocated GPU memory (GB) over `steps` AMP training steps (forward + backward + AdamW step).

    Uses CE on "seg" and every "aux" output and BCE on "edge" when present. Returns None on OOM.
    Two steps are run so AdamW state is included in the peak.
    """
    m = copy.deepcopy(model).to(device).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    x = torch.randn(batch_size, 3, *size, device=device)
    y = torch.randint(0, num_classes, (batch_size, *size), device=device)
    y[:, :8] = ignore_index
    ce = torch.nn.CrossEntropyLoss(ignore_index=ignore_index)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        for _ in range(steps):
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(x)
                loss = ce(out["seg"], y)
                for a in out.get("aux", []):
                    loss = loss + 0.4 * ce(a, y)
                if "edge" in out:
                    loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(
                        out["edge"][:, 0], (y == 1).float())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024**3
    except torch.OutOfMemoryError:
        peak = None
    del m, opt, x, y
    torch.cuda.empty_cache()
    return peak


@torch.no_grad()
def measure_fps(model: torch.nn.Module, input_shape=(1, 3, 288, 288), warmup: int = 50, runs: int = 200,
                device: str = "cuda", amp: bool = False) -> float:
    """Images/second at batch size 1 (input_shape[0]), timed with torch.cuda.synchronize."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    m = copy.deepcopy(model).eval().to(device)
    x = torch.randn(*input_shape, device=device)
    ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if amp else torch.autocast("cuda", enabled=False)
    with ctx:
        for _ in range(warmup):
            m(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            m(x)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return runs * input_shape[0] / dt
