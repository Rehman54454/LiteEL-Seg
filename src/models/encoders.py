"""timm backbones returning multi-scale features at strides 4, 8, 16, 32.

Names verified against timm 1.0.30. LSNet (jameslahm/lsnet) is not in timm and needs Triton for its
SKA kernel, so it is not offered here (see model_report.md).
"""
import timm
import torch
from torch import nn

# short name -> timm name with pretrained tag (ImageNet-1k weights)
ENCODERS = {
    "mobilenetv4_conv_small": "mobilenetv4_conv_small.e2400_r224_in1k",
    "mobilenetv4_conv_medium": "mobilenetv4_conv_medium.e500_r256_in1k",
    "efficientvit_b0": "efficientvit_b0.r224_in1k",
    "repvit_m0_9": "repvit_m0_9.dist_450e_in1k",
    "mobilenetv3_large_100": "mobilenetv3_large_100.ra4_e3600_r224_in1k",
    "efficientnet_b1": "efficientnet_b1.ra4_e3600_r240_in1k",
    "efficientnet_b2": "efficientnet_b2.ra_in1k",
}

STRIDES = (4, 8, 16, 32)


class TimmEncoder(nn.Module):
    """output_stride 16 dilates the last stage (timm output_stride): features at strides 4, 8, 16, 16."""

    def __init__(self, name: str = "mobilenetv4_conv_small", pretrained: bool = True, in_chans: int = 3,
                 output_stride: int = 32):
        super().__init__()
        timm_name = ENCODERS.get(name, name)
        probe = timm.create_model(timm_name, pretrained=False, features_only=True, in_chans=in_chans)
        red = probe.feature_info.reduction()
        idx = probe.feature_info.out_indices
        out_indices = tuple(idx[red.index(s)] for s in STRIDES)  # KeyError-like ValueError if a stride is missing
        del probe
        kw = {} if output_stride == 32 else {"output_stride": output_stride}
        self.body = timm.create_model(timm_name, pretrained=pretrained, features_only=True,
                                      out_indices=out_indices, in_chans=in_chans, **kw)
        self.channels = list(self.body.feature_info.channels())
        self.strides = list(self.body.feature_info.reduction())
        assert self.strides == [min(s, output_stride) for s in STRIDES], (name, self.strides)
        self.name = name

    def forward(self, x: torch.Tensor):
        return self.body(x)
