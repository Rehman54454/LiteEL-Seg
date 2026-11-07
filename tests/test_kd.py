"""Pixel-wise KD loss: zero for identical logits, equals T^2 * KL over valid pixels, ignores 128, no teacher grad."""
import os
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.losses.kd import pixel_kd  # noqa: E402


def test_kd_zero_for_identical_logits():
    s = torch.randn(2, 5, 6, 6)
    assert pixel_kd(s, s.clone(), torch.zeros(2, 6, 6, dtype=torch.long)).abs() < 1e-6


def test_kd_matches_reference_and_ignores_128():
    g = torch.Generator().manual_seed(0)
    s = torch.randn(1, 5, 4, 4, generator=g, requires_grad=True)
    t = torch.randn(1, 5, 4, 4, generator=g, requires_grad=True)
    y = torch.zeros(1, 4, 4, dtype=torch.long)
    y[0, 0] = 128
    T = 2.0
    loss = pixel_kd(s, t, y, T)
    pt = F.softmax(t.detach() / T, 1)
    ref = (pt * (pt.log() - F.log_softmax(s / T, 1))).sum(1)[y != 128].mean() * T * T
    assert torch.isclose(loss, ref, atol=1e-6)
    loss.backward()
    assert s.grad is not None and t.grad is None
