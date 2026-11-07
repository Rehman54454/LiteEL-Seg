"""LightASPP and output_stride 16: shapes, defaults unchanged, configs build. CPU, no weight downloads."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.blocks import ConvBNAct, LightASPP  # noqa: E402
from src.models.factory import build_model  # noqa: E402
from src.models.liteel_seg import LiteELSeg  # noqa: E402
from src.utils.logger import load_config  # noqa: E402


def test_light_aspp_shape_and_branches():
    m = LightASPP(40, 16, 24, (2, 4)).eval()
    assert len(m.branches) == 3  # 1x1 + one per rate (pooling branch separate)
    assert m(torch.randn(2, 40, 9, 11)).shape == (2, 24, 9, 11)


def test_defaults_keep_plain_lateral_and_stride_32():
    m = LiteELSeg(encoder="mobilenetv3_large_100", pretrained=False)
    assert isinstance(m.decoder.lat32, ConvBNAct) and m.encoder.strides == [4, 8, 16, 32]


def test_os16_aspp_model_from_config():
    cfg = load_config("configs/model/stage1_mnv3l_os16_aspp.yaml")["model"]
    m = build_model(cfg, pretrained=False).eval()
    assert m.encoder.strides == [4, 8, 16, 16] and isinstance(m.decoder.lat32, LightASPP)
    with torch.no_grad():
        feats = m.encoder(torch.randn(1, 3, 96, 96))
        assert feats[-1].shape[-1] == 6  # 96 / 16
        assert m(torch.randn(1, 3, 100, 90))["seg"].shape == (1, 5, 100, 90)


def test_coord_att_strides_only_on_selected_skip():
    from src.models.blocks import CoordinateAttention
    m = LiteELSeg(encoder="mobilenetv3_large_100", pretrained=False, coord_att_strides=[8])
    assert isinstance(m.decoder.up8.skip_att, CoordinateAttention)
    assert all(isinstance(s.skip_att, torch.nn.Identity) for s in (m.decoder.up16, m.decoder.up4))
    d = LiteELSeg(encoder="mobilenetv3_large_100", pretrained=False)
    assert all(isinstance(s.skip_att, torch.nn.Identity) for s in (d.decoder.up16, d.decoder.up8, d.decoder.up4))


def test_aspp_state_dict_differs_only_in_lat32():
    a = LiteELSeg(encoder="mobilenetv3_large_100", pretrained=False).state_dict()
    b = LiteELSeg(encoder="mobilenetv3_large_100", pretrained=False, use_aspp=True, aspp_channels=32).state_dict()
    assert {k for k in a if not k.startswith("decoder.lat32")} == {k for k in b if not k.startswith("decoder.lat32")}
