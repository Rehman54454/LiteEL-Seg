"""Cross-entropy with ignore_index and optional class weights (computed in fp32).

Implemented as an explicit one-hot weighted mean instead of F.cross_entropy: CUDA's nll_loss2d forward uses
atomic adds (non-deterministic), which made training runs differ bit-wise. Same value as
F.cross_entropy(weight=w, ignore_index=ignore): sum_i w[t_i] * -log p_i[t_i] / sum_i w[t_i] over valid i.
"""
import torch
from torch import nn
from torch.nn import functional as F


class WeightedCrossEntropy(nn.Module):
    def __init__(self, weight=None, ignore_index: int = 128):
        super().__init__()
        self.ignore_index = ignore_index
        self.register_buffer("weight", torch.as_tensor(weight, dtype=torch.float32) if weight is not None else None)

    def forward(self, logits, target):
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return logits.sum() * 0.0
        k = logits.shape[1]
        logp = F.log_softmax(logits.float(), 1)
        onehot = F.one_hot(target.masked_fill(~valid, 0), k).permute(0, 3, 1, 2).to(logp.dtype)
        nll = -(logp * onehot).sum(1)                                   # B,H,W
        w = (self.weight.view(1, k, 1, 1) * onehot).sum(1) if self.weight is not None else torch.ones_like(nll)
        w = w * valid
        return (nll * w).sum() / w.sum()
