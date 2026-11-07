"""Combined loss built from config weights.

total = ce*CE(seg) + dice*Dice(seg) + focal*Focal(seg) + bg_ohem*BackgroundOHEM(seg)
        + lovasz*LovaszSoftmax(seg, classes lovasz_classes) + skeleton_recall*SkelRecall(seg, tube)
        + boundary*Boundary(edge) + deep_supervision * sum_i [CE(aux_i) + Dice(aux_i)]
A term with weight 0 (or whose model output is absent) is skipped. Returns (total, dict of terms).
"""
import torch
from torch import nn

from src.losses.boundary import BoundaryLoss
from src.losses.ce import WeightedCrossEntropy
from src.losses.dice import DiceLoss
from src.losses.focal import FocalLoss
from src.losses.lovasz import LovaszSoftmaxLoss
from src.losses.ohem import BackgroundOHEM
from src.losses.skeleton_recall import SkeletonRecallLoss


class CombinedLoss(nn.Module):
    def __init__(self, loss_cfg: dict, num_classes: int = 5, ignore_index: int = 128, class_weights=None):
        super().__init__()
        w = loss_cfg["weights"]
        self.w = {k: float(w.get(k, 0.0)) for k in
                  ["ce", "dice", "focal", "skeleton_recall", "boundary", "deep_supervision", "bg_ohem", "lovasz"]}
        self.bg_ohem = BackgroundOHEM(loss_cfg.get("bg_ohem_top_frac", 0.2), 0, ignore_index)
        self.lovasz = LovaszSoftmaxLoss(loss_cfg.get("lovasz_classes", [1, 2, 3, 4]), ignore_index)
        self.ce = WeightedCrossEntropy(class_weights, ignore_index)
        self.dice = DiceLoss(num_classes, ignore_index, loss_cfg.get("dice_include_background", False))
        self.focal = FocalLoss(loss_cfg.get("focal_gamma", 2.0), class_weights, ignore_index)
        self.skel = SkeletonRecallLoss(loss_cfg.get("skeleton_class", 1), ignore_index)
        self.boundary = BoundaryLoss(ignore_index, loss_cfg.get("edge_kernel", 3))

    def forward(self, out: dict, target: torch.Tensor, extras: dict = None):
        terms = {}
        seg = out["seg"]
        if self.w["ce"]:
            terms["ce"] = self.ce(seg, target)
        if self.w["dice"]:
            terms["dice"] = self.dice(seg, target)
        if self.w["focal"]:
            terms["focal"] = self.focal(seg, target)
        if self.w["bg_ohem"]:
            terms["bg_ohem"] = self.bg_ohem(seg, target)
        if self.w["lovasz"]:
            terms["lovasz"] = self.lovasz(seg, target)
        if self.w["skeleton_recall"] and extras is not None and "skel" in extras:
            terms["skeleton_recall"] = self.skel(seg, target, extras["skel"])
        if self.w["boundary"] and "edge" in out:
            terms["boundary"] = self.boundary(out["edge"], target)
        if self.w["deep_supervision"] and "aux" in out:
            terms["deep_supervision"] = sum(self.ce(a, target) + self.dice(a, target) for a in out["aux"])
        total = sum(self.w[k] * v for k, v in terms.items())
        return total, {k: v.detach() for k, v in terms.items()}
