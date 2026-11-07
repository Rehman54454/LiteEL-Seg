"""Multi-class focal loss (Lin et al. 2017), ignoring target == ignore_index."""
import torch
from torch import nn
from torch.nn import functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight=None, ignore_index: int = 128):
        super().__init__()
        self.gamma, self.ignore_index = gamma, ignore_index
        self.register_buffer("weight", torch.as_tensor(weight, dtype=torch.float32) if weight is not None else None)

    def forward(self, logits, target):
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return logits.sum() * 0.0
        logp = F.log_softmax(logits.float(), 1)
        t = target.masked_fill(~valid, 0)
        logpt = logp.gather(1, t.unsqueeze(1)).squeeze(1)
        loss = -((1 - logpt.exp()) ** self.gamma) * logpt
        if self.weight is not None:
            w = self.weight[t]
            return (loss * w)[valid].sum() / w[valid].sum()
        return loss[valid].mean()
