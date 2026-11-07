"""Prediction heads. All return logits upsampled (bilinear) to the requested output size."""
from torch import nn
from torch.nn import functional as F

from src.models.blocks import ConvBNAct


class SegHead(nn.Module):
    """dw3x3 + pw refinement -> dropout -> 1x1 classifier. Used for the main seg and the edge head."""

    def __init__(self, cin, out_channels, dropout: float = 0.1):
        super().__init__()
        self.refine = nn.Sequential(ConvBNAct(cin, cin, 3, groups=cin), ConvBNAct(cin, cin, 1))
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.cls = nn.Conv2d(cin, out_channels, 1)

    def forward(self, x, size):
        y = self.cls(self.drop(self.refine(x)))
        return F.interpolate(y, size=size, mode="bilinear", align_corners=False)


class AuxHead(nn.Module):
    """Deep-supervision head on an intermediate decoder stage (training only)."""

    def __init__(self, cin, num_classes, dropout: float = 0.1):
        super().__init__()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.cls = nn.Conv2d(cin, num_classes, 1)

    def forward(self, x, size):
        return F.interpolate(self.cls(self.drop(x)), size=size, mode="bilinear", align_corners=False)
