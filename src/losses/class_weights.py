"""Class weights from training-split pixel counts (data_splits/ucf_el/train.csv px_* columns), cached as JSON."""
import json
import os

import numpy as np
import pandas as pd


def _weights_from_counts(counts: np.ndarray, mode: str, beta: float) -> np.ndarray:
    freq = counts / counts.sum()
    if mode == "inverse_freq":
        w = 1.0 / freq
    elif mode == "inverse_sqrt_freq":
        w = 1.0 / np.sqrt(freq)
    elif mode == "effective_number":
        # Cui et al., CVPR 2019: E_n = (1 - beta^n) / (1 - beta); w = 1 / E_n. Computed in log space.
        eff = -np.expm1(counts * np.log(beta)) / (1.0 - beta)
        w = 1.0 / eff
    else:
        raise ValueError(f"unknown class weight mode {mode!r}")
    return w / w.mean()  # mean weight over classes = 1


def compute_class_weights(train_csv: str, num_classes: int, mode: str = "effective_number",
                          beta: float = 0.9999999, max_weight: float = 50.0, cache_path: str = None,
                          max_ratio_to_bg: float = None) -> list:
    """Returns a list of num_classes weights. Cached per (mode, beta, max_weight, ratio cap, csv mtime).
    max_ratio_to_bg: if set, class weights are capped at max_ratio_to_bg x the background (class 0) weight;
    a number caps every class, a list gives one cap per class (e.g. [1, 3, 3, 10, 10])."""
    key = f"{mode}|{beta}|{max_weight}|{num_classes}|{os.path.abspath(train_csv)}|{os.path.getmtime(train_csv):.0f}"
    if max_ratio_to_bg:
        key += f"|bgx{max_ratio_to_bg}"
    cache = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)
        if key in cache:
            return cache[key]["weights"]
    df = pd.read_csv(train_csv)
    counts = np.array([df[f"px_{k}"].sum() for k in range(num_classes)], dtype=np.float64)
    w = _weights_from_counts(counts, mode, beta)
    w = np.minimum(w, max_weight)
    if max_ratio_to_bg:
        w = np.minimum(w, np.asarray(max_ratio_to_bg, dtype=np.float64) * w[0])
    w = (w / w.mean()).tolist()
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        cache[key] = {"weights": w, "pixel_counts": counts.tolist(), "mode": mode, "beta": beta,
                      "max_weight": max_weight, "max_ratio_to_bg": max_ratio_to_bg,
                      "train_csv": os.path.basename(train_csv)}
        with open(cache_path, "w") as f:
            json.dump(cache, f, indent=2)
    return w
