"""LiteEL-Seg unit tests: output shapes, config switches, eval output format. CPU, no weight downloads."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.blocks import CoordinateAttention, LightContextBlock, LSConv, StripConvBlock  # noqa: E402
from src.models.encoders import ENCODERS  # noqa: E402
from src.models.liteel_seg import LiteELSeg  # noqa: E402
from src.utils.logger import load_config  # noqa: E402

K = 5
FLAGS = ["use_strip", "use_coord_att", "use_context", "use_boundary_head", "use_deep_supervision"]


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def build(**kw):
    torch.manual_seed(0)
    return LiteELSeg(pretrained=False, **kw)


@pytest.fixture(scope="module")
def full():
    return build(**{f: True for f in FLAGS})


def test_blocks_preserve_shape():
    x = torch.randn(2, 32, 17, 23)
    for blk in [StripConvBlock(32, 11), CoordinateAttention(32), LSConv(32, 7, 3, 8), LightContextBlock(32, depth=2)]:
        assert blk(x).shape == x.shape


def test_lsconv_matches_naive_dynamic_conv():
    torch.manual_seed(0)
    blk = LSConv(16, lk=5, sk=3, groups=4).eval()
    x = torch.randn(1, 16, 6, 7)
    wgt = blk.lkp(x).view(1, 4, 9, 6, 7)
    xp = torch.nn.functional.pad(x, (1, 1, 1, 1))
    ref = torch.zeros_like(x)
    for c in range(16):
        g = c // 4
        for dy in range(3):
            for dx in range(3):
                ref[0, c] += xp[0, c, dy:dy + 6, dx:dx + 7] * wgt[0, g, dy * 3 + dx]
    torch.testing.assert_close(blk(x), blk.bn(ref), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("hw", [(288, 288), (296, 295), (251, 252), (200, 333), (600, 600)])
def test_eval_output_matches_input_size(full, hw):
    full.eval()
    with torch.no_grad():
        out = full(torch.randn(1, 3, *hw))
    assert set(out) == {"seg"}
    assert out["seg"].shape == (1, K, *hw)


def test_train_output_format(full):
    full.train()
    out = full(torch.randn(2, 3, 296, 295))
    assert set(out) == {"seg", "edge", "aux"}
    assert out["seg"].shape == (2, K, 296, 295)
    assert out["edge"].shape == (2, 1, 296, 295)
    assert len(out["aux"]) == 2 and all(a.shape == (2, K, 296, 295) for a in out["aux"])
    out["seg"].sum().backward()


def test_base_train_returns_only_seg():
    m = build().train()
    assert set(m(torch.randn(2, 3, 64, 64))) == {"seg"}


@pytest.mark.parametrize("flag", FLAGS)
def test_each_switch_adds_parameters(flag):
    assert nparams(build(**{flag: True})) > nparams(build())


def test_switch_param_deltas_are_exact():
    base = build()
    c4, c8, c16, c32 = base.decoder.channels
    # boundary head = SegHead(c4 -> 1): dw3x3+BN, pw+BN, 1x1 cls
    edge = nparams(build(use_boundary_head=True)) - nparams(base)
    assert edge == (9 * c4 + 2 * c4) + (c4 * c4 + 2 * c4) + (c4 + 1)
    # deep supervision = 1x1 classifiers on d16 and d8
    ds = nparams(build(use_deep_supervision=True)) - nparams(base)
    assert ds == (c16 * K + K) + (c8 * K + K)


def test_strip_kernel_changes_params():
    assert nparams(build(use_strip=True, strip_kernel=11)) > nparams(build(use_strip=True, strip_kernel=7))


def test_decoder_channels_configurable():
    m = build(decoder_channels=64)
    assert m.decoder.channels == [64, 64, 64, 64]
    m.eval()
    with torch.no_grad():
        assert m(torch.randn(1, 3, 64, 64))["seg"].shape == (1, K, 64, 64)


def test_unknown_option_rejected():
    with pytest.raises(ValueError):
        build(use_mamba=True)


@pytest.mark.parametrize("stage", ["stage1_base", "stage2_structure", "stage3_full"])
def test_stage_configs_build_and_respect_limit(stage):
    cfg = load_config(f"configs/model/{stage}.yaml")["model"]
    m = LiteELSeg.from_config(cfg, pretrained=False).eval()
    assert nparams(m) / 1e6 < 5.0
    with torch.no_grad():
        assert m(torch.randn(1, 3, 296, 295))["seg"].shape == (1, K, 296, 295)


@pytest.mark.parametrize("enc", list(ENCODERS))
def test_every_encoder_gives_strides_4_to_32(enc):
    m = build(encoder=enc)
    assert m.encoder.strides == [4, 8, 16, 32]
