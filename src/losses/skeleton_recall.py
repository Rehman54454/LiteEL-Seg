"""Skeleton Recall Loss (Kirchhoff et al., ECCV 2024) for thin structures (here: cracks).

The tubed skeleton is computed on the CPU in the data pipeline (skeleton_tube); the loss is the soft
recall of the predicted class probability on that tube: 1 - sum(p * tube) / sum(tube).
"""
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize
from torch import nn

_CROSS = ndimage.generate_binary_structure(2, 1)


def skeleton_tube(mask: np.ndarray, class_id: int = 1, tube_iters: int = 1) -> np.ndarray:
    """uint8 HxW: skeleton of (mask == class_id), dilated with a 3x3 cross `tube_iters` times and
    clipped to the class mask (as in the reference implementation: tube = dilate(skel) * gt)."""
    fg = mask == class_id
    if not fg.any():
        return np.zeros(mask.shape, np.uint8)
    sk = skeletonize(fg)
    if tube_iters > 0:
        sk = ndimage.binary_dilation(sk, _CROSS, iterations=tube_iters)
    return (sk & fg).astype(np.uint8)


class SkeletonRecallLoss(nn.Module):
    def __init__(self, class_id: int = 1, ignore_index: int = 128, smooth: float = 1.0):
        super().__init__()
        self.class_id, self.ignore_index, self.smooth = class_id, ignore_index, smooth

    def forward(self, logits, target, tube):
        """tube: B,H,W uint8/bool from skeleton_tube. Pixels with target == ignore are excluded."""
        valid = target != self.ignore_index
        t = tube.float() * valid
        if t.sum() == 0:
            return logits.sum() * 0.0
        p = logits.float().softmax(1)[:, self.class_id]
        recall = ((p * t).sum() + self.smooth) / (t.sum() + self.smooth)
        return 1.0 - recall
