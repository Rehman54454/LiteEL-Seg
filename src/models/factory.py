"""Model factory: model.name selects LiteEL-Seg or an smp reference model (calibration baselines).

Every model returns {"seg": B,K,H,W} and exposes `edge_head` / `aux_heads` (None if absent) so the
trainer and final_test treat them uniformly.
"""
from torch import nn
from torch.nn import functional as F

from src.models.liteel_seg import LiteELSeg

SMP_ARCHS = {"smp_deeplabv3plus": "DeepLabV3Plus", "smp_deeplabv3": "DeepLabV3", "smp_unet": "Unet",
             "smp_segformer": "Segformer"}


class SMPSeg(nn.Module):
    """segmentation_models_pytorch model wrapped to the LiteEL-Seg output contract."""

    def __init__(self, arch="DeepLabV3Plus", encoder="resnet50", pretrained=True, in_chans=3, num_classes=5,
                 pad_divisor=32, **kwargs):
        super().__init__()
        import segmentation_models_pytorch as smp
        net = getattr(smp, arch)(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                                 in_channels=in_chans, classes=num_classes, **kwargs)
        # top-level `encoder` keeps the trainer's encoder/decoder param-group split working
        self.encoder, self.decoder, self.segmentation_head = net.encoder, net.decoder, net.segmentation_head
        self.pad_divisor = pad_divisor
        self.edge_head = self.aux_heads = None

    def forward(self, x):
        h, w = x.shape[-2:]
        d = self.pad_divisor
        ph, pw = (-h) % d, (-w) % d
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph))
        dec = self.decoder(self.encoder(x))
        return {"seg": self.segmentation_head(dec)[..., :h, :w]}


class TVLRASPP(nn.Module):
    """torchvision LR-ASPP MobileNetV3-Large (ImageNet backbone, segmentation head from scratch), same contract."""

    def __init__(self, pretrained=True, in_chans=3, num_classes=5, pad_divisor=32):
        super().__init__()
        from torchvision.models import MobileNet_V3_Large_Weights
        from torchvision.models.segmentation import lraspp_mobilenet_v3_large
        assert in_chans == 3, "LR-ASPP uses the 3-channel ImageNet stem"
        net = lraspp_mobilenet_v3_large(weights=None, num_classes=num_classes,
                                        weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None)
        self.encoder, self.decoder = net.backbone, net.classifier  # `encoder` for the trainer's param-group split
        self.pad_divisor = pad_divisor
        self.edge_head = self.aux_heads = None

    def forward(self, x):
        h, w = x.shape[-2:]
        d = self.pad_divisor
        ph, pw = (-h) % d, (-w) % d
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph))
        out = self.decoder(self.encoder(x))
        return {"seg": F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)[..., :h, :w]}


def build_model(model_cfg: dict, **overrides) -> nn.Module:
    name = model_cfg.get("name", "liteel_seg")
    if name == "liteel_seg":
        return LiteELSeg.from_config(model_cfg, **overrides)
    cfg = {k: v for k, v in model_cfg.items() if k != "name"}
    cfg.update(overrides)
    if name in SMP_ARCHS:
        return SMPSeg(arch=SMP_ARCHS[name], **cfg)
    if name == "tv_lraspp_mnv3l":
        return TVLRASPP(**cfg)
    raise ValueError(f"unknown model.name {name!r}")
