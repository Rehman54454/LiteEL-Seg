"""Background hard-negative mining: mean CE over the hardest top_frac of ground-truth background pixels.

Added on top of the (class-weighted) CE so that false positives on background (dark cell borders, busbars)
keep a gradient even after most background pixels are easy. Unweighted, computed in fp32, ignores
ignore_index; returns 0 for a batch without background pixels.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class BackgroundOHEM(nn.Module):
    def __init__(self, top_frac: float = 0.2, background: int = 0, ignore_index: int = 128):
        super().__init__()
        self.top_frac, self.background, self.ignore_index = top_frac, background, ignore_index

    def forward(self, logits, target):
        bg = target == self.background
        n = int(bg.sum())
        if n == 0:
            return logits.sum() * 0.0
        nll = -F.log_softmax(logits.float(), 1)[:, self.background]  # CE of the background class, B,H,W
        k = max(1, math.ceil(self.top_frac * n))
        return torch.topk(nll[bg], k, sorted=False).values.mean()
