"""Paper-suite additions: per-image confusion matrices (bootstrap input)."""
import os
import sys

import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.engine.evaluator import evaluate  # noqa: E402


class _Seg(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Conv2d(3, 5, 1)

    def forward(self, x):
        return {"seg": self.head(x)}


@pytest.mark.parametrize("name", ["ps_b1_lraspp", "ps_b2_segformer_b0", "ps_b3_unet_r18", "ps_b4_dlv3p_mnv2"])
def test_baseline_builds_and_keeps_input_size(name):
    from src.models.factory import build_model
    from src.utils.logger import load_config
    m = build_model(load_config(f"configs/model/{name}.yaml")["model"], pretrained=False).eval()
    assert m.encoder is not None and m.edge_head is None and m.aux_heads is None
    with torch.no_grad():
        assert m(torch.randn(1, 3, 70, 90))["seg"].shape == (1, 5, 70, 90)


def test_existing_model_names_unchanged():
    from src.models.factory import SMP_ARCHS
    assert SMP_ARCHS["smp_deeplabv3plus"] == "DeepLabV3Plus" and SMP_ARCHS["smp_unet"] == "Unet"


def test_stats_helpers_match_references():
    import numpy as np
    from scripts.paper_suite.stats import holm, iou_from_cm, tost_welch
    from src.metrics.segmentation_metrics import ConfusionMatrix, pvs3_metrics
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    g = np.random.default_rng(1)
    cm = ConfusionMatrix(5)
    cm.update(torch.from_numpy(g.integers(0, 5, 500)), torch.from_numpy(g.integers(0, 5, 500)))
    ref = cm.compute()
    assert np.allclose(iou_from_cm(ref["confusion"], "ours"), ref["iou"])
    assert np.allclose(iou_from_cm(ref["confusion"], "pvs3"), pvs3_metrics(ref["confusion"])["iou"])
    t = tost_welch([50.0, 50.2, 49.9, 50.1, 50.0], [50.1, 49.8, 50.0, 50.2, 49.9], margin=2.0)
    assert t["equivalent"] and t["ci90"][0] < t["diff"] < t["ci90"][1] < 2.0
    assert not tost_welch([46.0, 47.0, 45.5, 46.5, 46.2], [50.1, 49.8, 50.0, 50.2, 49.9])["equivalent"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_per_image_confusion_sums_to_dataset_confusion():
    g = torch.Generator().manual_seed(0)
    data = []
    for _ in range(3):
        y = torch.randint(0, 5, (2, 8, 8), generator=g)
        y[0, 0] = 128
        data.append((torch.randn(2, 3, 8, 8, generator=g), y))
    m = _Seg().cuda()
    res = evaluate(m, data, amp_dtype=None, per_image=True)
    pi = res["per_image_confusion"]
    assert pi.shape == (6, 5, 5)
    assert (pi.sum(0) == res["confusion"]).all()
    assert pi[0].sum() == 64 - 8  # the ignore row of image 0 is excluded
    assert "per_image_confusion" not in evaluate(m, data, amp_dtype=None)
