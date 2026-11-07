"""Boundary loss for the edge head: BCE + binary Dice against GT edges.

GT edges = morphological gradient of the label map (dilation != erosion in a k x k window). Pixels whose
window touches an ignore (128) pixel are excluded, so ignore-region borders are neither edge nor non-edge.
"""
import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def edges_from_mask(target: torch.Tensor, ignore_index: int = 128, kernel: int = 3):
    """target: B,H,W int. Returns (edge B,H,W float {0,1}, valid B,H,W bool)."""
    pad = kernel // 2
    ign = (target == ignore_index).float().unsqueeze(1)
    near_ign = F.max_pool2d(ign, kernel, 1, pad) > 0
    lab = target.masked_fill(target == ignore_index, 0).float().unsqueeze(1)
    dil = F.max_pool2d(lab, kernel, 1, pad)
    ero = -F.max_pool2d(-lab, kernel, 1, pad)
    edge = (dil != ero) & ~near_ign
    return edge.squeeze(1).float(), ~near_ign.squeeze(1)


class BoundaryLoss(nn.Module):
    def __init__(self, ignore_index: int = 128, kernel: int = 3, bce_weight: float = 1.0, dice_weight: float = 1.0,
                 pos_weight: float = None, smooth: float = 1.0):
        super().__init__()
        self.ignore_index, self.kernel = ignore_index, kernel
        self.bce_weight, self.dice_weight, self.smooth = bce_weight, dice_weight, smooth
        self.pos_weight = pos_weight

    def forward(self, edge_logits, target):
        """edge_logits: B,1,H,W; target: B,H,W class labels (with ignore)."""
        edge, valid = edges_from_mask(target, self.ignore_index, self.kernel)
        x = edge_logits.float().squeeze(1)
        if valid.sum() == 0:
            return x.sum() * 0.0
        pw = torch.tensor(self.pos_weight, device=x.device) if self.pos_weight else None
        bce = F.binary_cross_entropy_with_logits(x[valid], edge[valid], pos_weight=pw)
        p = torch.sigmoid(x) * valid
        e = edge * valid
        dice = 1 - (2 * (p * e).sum() + self.smooth) / (p.sum() + e.sum() + self.smooth)
        return self.bce_weight * bce + self.dice_weight * dice
