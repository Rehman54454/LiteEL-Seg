"""LiteEL-Seg: lightweight encoder-decoder for 5-class EL solar-cell defect segmentation.

forward(x) returns a dict:
  train mode: {"seg": B,K,H,W [, "edge": B,1,H,W] [, "aux": [B,K,H,W (stride 16), B,K,H,W (stride 8)]]}
  eval mode:  {"seg": B,K,H,W}
Any input size is accepted: the input is padded (bottom/right) to a multiple of pad_divisor and all
outputs are cropped back to the original H x W.
"""
from torch import nn
from torch.nn import functional as F

from src.models.decoder import LiteDecoder
from src.models.encoders import TimmEncoder
from src.models.heads import AuxHead, SegHead

DEFAULTS = dict(
    encoder="mobilenetv4_conv_small", pretrained=True, in_chans=3, num_classes=5,
    decoder_channels=(32, 48, 64, 96), n_refine=1,
    use_strip=False, strip_kernel=11, use_coord_att=False,
    use_context=False, context_kernel=7, context_depth=1, context_groups=8,
    use_boundary_head=False, use_deep_supervision=False,
    head_dropout=0.1, pad_divisor=32, pad_mode="constant",
    output_stride=32, use_aspp=False, aspp_channels=128, aspp_rates=(6, 12, 18), coord_att_strides=(),
)


class LiteELSeg(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        unknown = set(kwargs) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown LiteELSeg options: {sorted(unknown)}")
        cfg = {**DEFAULTS, **kwargs}
        self.cfg = cfg
        self.pad_divisor, self.pad_mode = cfg["pad_divisor"], cfg["pad_mode"]
        self.encoder = TimmEncoder(cfg["encoder"], cfg["pretrained"], cfg["in_chans"], cfg["output_stride"])
        self.decoder = LiteDecoder(
            self.encoder.channels, cfg["decoder_channels"], cfg["use_strip"], cfg["strip_kernel"],
            cfg["use_coord_att"], cfg["use_context"], cfg["context_kernel"], cfg["context_depth"],
            cfg["context_groups"], cfg["n_refine"], cfg["use_aspp"], cfg["aspp_channels"], cfg["aspp_rates"],
            cfg["coord_att_strides"])
        c4, c8, c16, _ = self.decoder.channels
        k = cfg["num_classes"]
        self.seg_head = SegHead(c4, k, cfg["head_dropout"])
        self.edge_head = SegHead(c4, 1, 0.0) if cfg["use_boundary_head"] else None
        self.aux_heads = (nn.ModuleList([AuxHead(c16, k, cfg["head_dropout"]), AuxHead(c8, k, cfg["head_dropout"])])
                          if cfg["use_deep_supervision"] else None)

    @classmethod
    def from_config(cls, model_cfg: dict, **overrides):
        cfg = {k: v for k, v in model_cfg.items() if k != "name"}
        cfg.update(overrides)
        return cls(**cfg)

    def forward(self, x):
        h, w = x.shape[-2:]
        d = self.pad_divisor
        ph, pw = (-h) % d, (-w) % d
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode=self.pad_mode)
        size = x.shape[-2:]
        d16, d8, d4 = self.decoder(self.encoder(x))
        out = {"seg": self.seg_head(d4, size)[..., :h, :w]}
        if self.training:
            if self.edge_head is not None:
                out["edge"] = self.edge_head(d4, size)[..., :h, :w]
            if self.aux_heads is not None:
                out["aux"] = [head(f, size)[..., :h, :w] for head, f in zip(self.aux_heads, (d16, d8))]
        return out
