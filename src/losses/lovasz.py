"""Lovasz-softmax loss (Berman et al., CVPR 2018): a convex surrogate of the per-class Jaccard loss.

Computed over the whole batch (not per image) for the given classes that are present in the batch
(Berman's 'present' mode); pixels labelled ignore_index are removed.
"""
import torch
from torch import nn
from torch.nn import functional as F


def lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Gradient of the Lovasz extension of the Jaccard loss w.r.t. sorted errors."""
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    if gt_sorted.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_softmax(logits: torch.Tensor, target: torch.Tensor, classes=(1, 2, 3, 4), ignore_index: int = 128):
    """logits B,K,H,W; target B,H,W. Mean over the present classes of the Lovasz hinge on |fg - p_c|."""
    prob = F.softmax(logits.float(), 1)
    k = prob.shape[1]
    prob = prob.permute(0, 2, 3, 1).reshape(-1, k)
    lab = target.reshape(-1)
    valid = lab != ignore_index
    prob, lab = prob[valid], lab[valid]
    losses = []
    for c in classes:
        fg = (lab == c).float()
        if fg.sum() == 0:
            continue
        errors = (fg - prob[:, c]).abs()
        errors_sorted, perm = torch.sort(errors, 0, descending=True)
        losses.append(torch.dot(errors_sorted, lovasz_grad(fg[perm])))
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


class LovaszSoftmaxLoss(nn.Module):
    def __init__(self, classes=(1, 2, 3, 4), ignore_index: int = 128):
        super().__init__()
        self.classes, self.ignore_index = tuple(classes), ignore_index

    def forward(self, logits, target):
        return lovasz_softmax(logits, target, self.classes, self.ignore_index)
