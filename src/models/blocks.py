"""Building blocks for LiteEL-Seg."""
import torch
from torch import nn
from torch.nn import functional as F


class ConvBNAct(nn.Sequential):
    def __init__(self, cin, cout, k=1, stride=1, groups=1, act=True):
        super().__init__(
            nn.Conv2d(cin, cout, k, stride, padding=k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True) if act else nn.Identity(),
        )


def dw_bn(c, kernel_size, padding):
    return nn.Sequential(nn.Conv2d(c, c, kernel_size, padding=padding, groups=c, bias=False), nn.BatchNorm2d(c))


class LightASPP(nn.Module):
    """DeepLabV3-style ASPP with depthwise-separable atrous branches (as in DeepLabV3+ / Xception):
    1x1 branch, one dw3x3(dilation r) -> BN -> ReLU -> pw1x1 -> BN -> ReLU branch per rate, and an
    image-level pooling branch (global average pool -> 1x1 -> BN -> ReLU -> upsample). The 2 + len(rates)
    branches (`mid` channels each) are concatenated and projected by 1x1 -> BN -> ReLU to `cout`."""

    def __init__(self, cin, mid, cout, rates=(6, 12, 18)):
        super().__init__()
        self.branches = nn.ModuleList([ConvBNAct(cin, mid, 1)] + [
            nn.Sequential(nn.Conv2d(cin, cin, 3, padding=r, dilation=r, groups=cin, bias=False), nn.BatchNorm2d(cin),
                          nn.ReLU(inplace=True), ConvBNAct(cin, mid, 1)) for r in rates])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), ConvBNAct(cin, mid, 1))
        self.project = ConvBNAct(mid * (len(rates) + 2), cout, 1)

    def forward(self, x):
        p = F.interpolate(self.pool(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.project(torch.cat([b(x) for b in self.branches] + [p], 1))


class DWSepBlock(nn.Module):
    """Plain residual refinement: dw3x3 -> pw1x1. Baseline counterpart of StripConvBlock."""

    def __init__(self, c):
        super().__init__()
        self.dw = dw_bn(c, 3, 1)
        self.pw = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.pw(self.dw(x)))


class StripConvBlock(nn.Module):
    """Parallel depthwise 1xk, kx1 and 3x3 branches, concatenated and fused by a 1x1 conv, residual.

    The strip branches give long, axis-aligned receptive fields for cracks, contact fingers and
    interconnect ribbons, which follow the cell's busbar/finger grid.
    """

    def __init__(self, c, k: int = 11):
        super().__init__()
        self.h = dw_bn(c, (1, k), (0, k // 2))
        self.v = dw_bn(c, (k, 1), (k // 2, 0))
        self.sq = dw_bn(c, 3, 1)
        self.fuse = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(3 * c, c, 1, bias=False), nn.BatchNorm2d(c))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        y = torch.cat([self.h(x), self.v(x), self.sq(x)], 1)
        return self.act(x + self.fuse(y))


class CoordinateAttention(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021): direction-aware pooling along H and W."""

    def __init__(self, c, reduction: int = 8, min_mid: int = 8):
        super().__init__()
        mid = max(min_mid, c // reduction)
        self.conv1 = nn.Conv2d(c, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.Hardswish(inplace=True)
        self.conv_h = nn.Conv2d(mid, c, 1)
        self.conv_w = nn.Conv2d(mid, c, 1)

    def forward(self, x):
        _, _, h, w = x.shape
        xh = x.mean(3, keepdim=True)                      # B,C,H,1
        xw = x.mean(2, keepdim=True).transpose(2, 3)      # B,C,W,1
        y = self.act(self.bn1(self.conv1(torch.cat([xh, xw], 2))))
        yh, yw = torch.split(y, [h, w], 2)
        ah = torch.sigmoid(self.conv_h(yh))               # B,C,H,1
        aw = torch.sigmoid(self.conv_w(yw.transpose(2, 3)))  # B,C,1,W
        return x * ah * aw


class LSConv(nn.Module):
    """LS convolution (LSNet-style), pure PyTorch.

    Large-kernel perception: pw reduce -> depthwise lk x lk -> pw, predicting per-pixel small kernels
    (one sk x sk kernel per channel group). Small-kernel aggregation: those dynamic kernels are applied to
    the sk x sk neighbourhood of every pixel (implemented with unfold; cheap at the stride-32 bottleneck).
    """

    def __init__(self, c, lk: int = 7, sk: int = 3, groups: int = 8):
        super().__init__()
        assert c % groups == 0, f"channels {c} must be divisible by groups {groups}"
        mid = max(8, c // 2)
        self.sk, self.groups = sk, groups
        self.lkp = nn.Sequential(
            ConvBNAct(c, mid, 1),
            dw_bn(mid, lk, lk // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, groups * sk * sk, 1, bias=False),
            nn.BatchNorm2d(groups * sk * sk),
        )
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        b, c, h, w = x.shape
        k2 = self.sk * self.sk
        wgt = self.lkp(x).view(b, self.groups, 1, k2, h, w)
        xu = F.unfold(x, self.sk, padding=self.sk // 2).view(b, self.groups, c // self.groups, k2, h, w)
        return self.bn((xu * wgt).sum(3).view(b, c, h, w))


class LightContextBlock(nn.Module):
    """Bottleneck context: depth x [x + LSConv(x); x + FFN(x)]."""

    def __init__(self, c, lk: int = 7, sk: int = 3, groups: int = 8, depth: int = 1, ffn_ratio: int = 2):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleDict({
                "ls": LSConv(c, lk, sk, groups),
                "ffn": nn.Sequential(ConvBNAct(c, c * ffn_ratio, 1), nn.Conv2d(c * ffn_ratio, c, 1, bias=False),
                                     nn.BatchNorm2d(c)),
            }))

    def forward(self, x):
        for layer in self.layers:
            x = x + layer["ls"](x)
            x = x + layer["ffn"](x)
        return x
