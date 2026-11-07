"""Multi-class soft Dice loss, ignoring target == ignore_index.

Statistics are summed over the whole batch (batch Dice), which is more stable for rare classes than
per-image Dice. By default only classes present in the batch ground truth are averaged.
"""
import torch
from torch import nn
from torch.nn import functional as F


class DiceLoss(nn.Module):
    def __init__(self, num_classes: int = 5, ignore_index: int = 128, include_background: bool = False,
                 smooth: float = 1.0, present_only: bool = True):
        super().__init__()
        self.k, self.ignore_index = num_classes, ignore_index
        self.include_background, self.smooth, self.present_only = include_background, smooth, present_only

    def forward(self, logits, target):
        valid = (target != self.ignore_index)
        prob = logits.float().softmax(1) * valid.unsqueeze(1)
        onehot = F.one_hot(target.masked_fill(~valid, 0), self.k).permute(0, 3, 1, 2).float()
        onehot = onehot * valid.unsqueeze(1)
        dims = (0, 2, 3)
        inter = (prob * onehot).sum(dims)
        denom = prob.sum(dims) + onehot.sum(dims)
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        loss = 1 - dice
        start = 0 if self.include_background else 1
        loss, gt = loss[start:], onehot.sum(dims)[start:]
        if self.present_only:
            present = gt > 0
            if present.sum() == 0:
                return logits.sum() * 0.0
            return loss[present].mean()
        return loss.mean()
