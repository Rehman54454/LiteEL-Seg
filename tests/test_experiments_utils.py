"""Background OHEM, capped class weights and EMA checkpoint averaging (E1-E4 experiments)."""
import math
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.engine.checkpoint import atomic_save, average_ema_checkpoints  # noqa: E402
from src.losses.class_weights import compute_class_weights  # noqa: E402
from src.losses.ohem import BackgroundOHEM  # noqa: E402


def test_ohem_is_mean_of_hardest_background_ce():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 5, 6, 7, generator=g)
    target = torch.randint(0, 5, (2, 6, 7), generator=g)
    target[0, 0, :3] = 128
    loss = BackgroundOHEM(top_frac=0.2)(logits, target)
    nll = -F.log_softmax(logits, 1)[:, 0][target == 0]
    k = math.ceil(0.2 * nll.numel())
    assert torch.isclose(loss, nll.sort(descending=True).values[:k].mean())


def test_ohem_without_background_is_zero_and_differentiable():
    logits = torch.randn(1, 5, 4, 4, requires_grad=True)
    target = torch.full((1, 4, 4), 2)
    loss = BackgroundOHEM()(logits, target)
    loss.backward()
    assert loss.item() == 0.0


def test_inverse_sqrt_weights_capped_relative_to_background(tmp_path):
    csv = tmp_path / "train.csv"
    pd.DataFrame({"px_0": [880000], "px_1": [55000], "px_2": [21000], "px_3": [900], "px_4": [500]}).to_csv(csv)
    w = np.array(compute_class_weights(str(csv), 5, "inverse_sqrt_freq", max_ratio_to_bg=3.0))
    assert np.isclose(w.mean(), 1.0)
    assert (w / w[0] <= 3.0 + 1e-9).all()
    assert np.isclose(w[4] / w[0], 3.0)  # rarest class hits the cap


def test_per_class_caps_relative_to_background(tmp_path):
    csv = tmp_path / "train.csv"
    pd.DataFrame({"px_0": [880000], "px_1": [55000], "px_2": [21000], "px_3": [900], "px_4": [500]}).to_csv(csv)
    w = np.array(compute_class_weights(str(csv), 5, "inverse_sqrt_freq", max_ratio_to_bg=[1, 3, 3, 10, 10]))
    assert np.allclose(w / w[0], [1, 3, 3, 10, 10])  # all caps bind for these frequencies


def test_average_ema_checkpoints(tmp_path):
    for e in range(1, 7):
        sd = {"w": torch.full((2,), float(e)), "n": torch.tensor(e)}
        atomic_save({"ema": {"module": sd}, "epoch": e}, str(tmp_path / f"epoch_{e:04d}.pt"))
    out, epochs = average_ema_checkpoints(str(tmp_path), 5, str(tmp_path / "avg.pt"))
    ck = torch.load(out, weights_only=False)
    assert epochs == [2, 3, 4, 5, 6]
    assert torch.allclose(ck["ema"]["module"]["w"], torch.full((2,), 4.0))
    assert ck["ema"]["module"]["n"].item() == 6 and ck["epoch"] == 6
