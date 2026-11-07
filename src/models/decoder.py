"""Light U-Net/FPN-style decoder: top-down upsampling with skip fusion at strides 16, 8, 4."""
import torch
from torch import nn
from torch.nn import functional as F

from src.models.blocks import (ConvBNAct, CoordinateAttention, DWSepBlock, LightASPP, LightContextBlock,
                               StripConvBlock)


class DecoderStage(nn.Module):
    def __init__(self, c_up, c_skip, c_out, use_strip, strip_kernel, use_coord_att, n_refine=1):
        super().__init__()
        self.skip_att = CoordinateAttention(c_skip) if use_coord_att else nn.Identity()
        self.fuse = ConvBNAct(c_up + c_skip, c_out, 1)
        block = (lambda: StripConvBlock(c_out, strip_kernel)) if use_strip else (lambda: DWSepBlock(c_out))
        self.refine = nn.Sequential(*[block() for _ in range(n_refine)])

    def forward(self, up, skip):
        up = F.interpolate(up, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(self.fuse(torch.cat([up, self.skip_att(skip)], 1)))


class LiteDecoder(nn.Module):
    """Inputs: encoder features at strides (4, 8, 16, 32). Returns [d16, d8, d4] (coarse -> fine)."""

    def __init__(self, enc_channels, channels=(32, 48, 64, 96), use_strip=False, strip_kernel=11,
                 use_coord_att=False, use_context=False, context_kernel=7, context_depth=1, context_groups=8,
                 n_refine=1, use_aspp=False, aspp_channels=128, aspp_rates=(6, 12, 18), coord_att_strides=()):
        super().__init__()
        if isinstance(channels, int):
            channels = [channels] * 4
        assert len(channels) == 4 and len(enc_channels) == 4
        self.channels = list(channels)
        c4, c8, c16, c32 = channels
        e4, e8, e16, e32 = enc_channels
        # deepest lateral: plain 1x1 projection, or a light ASPP projected to the same decoder channels
        self.lat32 = LightASPP(e32, aspp_channels, c32, tuple(aspp_rates)) if use_aspp else ConvBNAct(e32, c32, 1)
        self.context = (LightContextBlock(c32, context_kernel, 3, context_groups, context_depth)
                        if use_context else nn.Identity())
        self.lat16 = ConvBNAct(e16, c16, 1)
        self.lat8 = ConvBNAct(e8, c8, 1)
        self.lat4 = ConvBNAct(e4, c4, 1)
        kw = dict(use_strip=use_strip, strip_kernel=strip_kernel, n_refine=n_refine)
        # coordinate attention on every skip (use_coord_att) or only on the skips at coord_att_strides, e.g. [8]
        att = {s: use_coord_att or s in (coord_att_strides or ()) for s in (16, 8, 4)}
        self.up16 = DecoderStage(c32, c16, c16, use_coord_att=att[16], **kw)
        self.up8 = DecoderStage(c16, c8, c8, use_coord_att=att[8], **kw)
        self.up4 = DecoderStage(c8, c4, c4, use_coord_att=att[4], **kw)

    def forward(self, feats):
        f4, f8, f16, f32 = feats
        p = self.context(self.lat32(f32))
        d16 = self.up16(p, self.lat16(f16))
        d8 = self.up8(d16, self.lat8(f8))
        d4 = self.up4(d8, self.lat4(f4))
        return [d16, d8, d4]
