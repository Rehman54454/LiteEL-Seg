"""Atomic checkpoint saving, rotation (keep last N) and resume discovery."""
import glob
import os
import random
import re

import numpy as np
import torch

EPOCH_RE = re.compile(r"epoch_(\d{4})\.pt$")


def atomic_save(obj, path: str):
    """torch.save to a temp file in the same folder, fsync, then os.replace (atomic on NTFS/POSIX)."""
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def epoch_checkpoints(ckpt_dir: str):
    """Sorted list of (epoch, path) for epoch_XXXX.pt files."""
    out = []
    for p in glob.glob(os.path.join(ckpt_dir, "epoch_*.pt")):
        m = EPOCH_RE.search(os.path.basename(p))
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)


def latest_checkpoint(ckpt_dir: str):
    ck = epoch_checkpoints(ckpt_dir)
    return ck[-1][1] if ck else None


def average_ema_checkpoints(ckpt_dir: str, n: int, out_path: str):
    """Uniform average of the EMA weights of the n most recent epoch checkpoints (floating-point tensors,
    including BN running statistics; integer buffers are taken from the newest). Writes a checkpoint that
    load_ema_model / final_test can read. Returns (out_path, averaged epochs)."""
    ck = epoch_checkpoints(ckpt_dir)[-n:]
    if len(ck) < n:
        raise RuntimeError(f"need {n} epoch checkpoints in {ckpt_dir}, found {len(ck)}")
    avg, newest = None, None
    for _, p in ck:
        sd = torch.load(p, map_location="cpu", weights_only=False)
        newest = sd
        ema = sd["ema"]["module"]
        if avg is None:
            avg = {k: v.clone().double() if v.is_floating_point() else v.clone() for k, v in ema.items()}
        else:
            for k, v in ema.items():
                if v.is_floating_point():
                    avg[k] += v.double()
                else:
                    avg[k] = v.clone()
    ref = newest["ema"]["module"]
    avg = {k: (v / len(ck)).to(ref[k].dtype) if ref[k].is_floating_point() else v for k, v in avg.items()}
    epochs = [e for e, _ in ck]
    atomic_save({"ema": {"module": avg}, "epoch": epochs[-1], "averaged_epochs": epochs,
                 "best_metric": None, "config": newest.get("config")}, out_path)
    return out_path, epochs


def rotate(ckpt_dir: str, keep_last: int):
    """Delete all but the `keep_last` most recent epoch checkpoints (best.pt is never touched)."""
    ck = epoch_checkpoints(ckpt_dir)
    for _, p in ck[:-keep_last] if keep_last > 0 else []:
        os.remove(p)
    for tmp in glob.glob(os.path.join(ckpt_dir, "*.tmp")):  # leftovers from an interrupted save
        os.remove(tmp)


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s: dict):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def load_checkpoint(path: str, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)  # own files; contains numpy/config
