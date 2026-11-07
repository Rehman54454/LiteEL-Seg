"""Lovasz-softmax, weight soups, BatchNorm re-estimation and the inference-time logit bias."""
import os
import sys

import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.engine.evaluator import predict_proba  # noqa: E402
from src.engine.soup import average_state_dicts, recalibrate_bn  # noqa: E402
from src.losses.lovasz import lovasz_softmax  # noqa: E402


def hard_logits(pred, k=5):
    return torch.nn.functional.one_hot(pred, k).permute(0, 3, 1, 2).float() * 50.0


def test_lovasz_zero_for_perfect_prediction():
    y = torch.randint(0, 5, (2, 8, 8))
    assert lovasz_softmax(hard_logits(y), y) < 1e-5


def test_lovasz_equals_jaccard_loss_on_hard_predictions_and_ignores_128():
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 5, (1, 16, 16), generator=g)
    p = torch.randint(0, 5, (1, 16, 16), generator=g)
    y[0, :2] = 128
    v = y != 128
    ref = []
    for c in (1, 2, 3, 4):
        gt, pr = (y == c) & v, (p == c) & v
        if gt.sum():
            ref.append(1 - (gt & pr).sum().float() / (gt | pr).sum().float())
    assert torch.isclose(lovasz_softmax(hard_logits(p), y), torch.stack(ref).mean(), atol=1e-4)


def test_lovasz_has_gradient():
    x = torch.randn(1, 5, 6, 6, requires_grad=True)
    lovasz_softmax(x, torch.randint(0, 5, (1, 6, 6))).backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_average_state_dicts():
    a = {"w": torch.ones(3), "n": torch.tensor(5)}
    b = {"w": torch.full((3,), 3.0), "n": torch.tensor(7)}
    s = average_state_dicts([a, b])
    assert torch.allclose(s["w"], torch.full((3,), 2.0)) and s["n"].item() == 5


class _Seg(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(3)
        self.head = nn.Conv2d(3, 5, 1)

    def forward(self, x):
        return {"seg": self.head(self.bn(x))}


def test_logit_bias_shifts_only_the_biased_class():
    m = _Seg().eval()
    x = torch.randn(1, 3, 8, 8)
    p0 = predict_proba(m, x, None, False)
    p1 = predict_proba(m, x, None, False, logit_bias=[0, 0, 0, 1.0, 0])
    assert (p1[:, 3] > p0[:, 3]).all() and (p1[:, 0] < p0[:, 0]).all()
    # equivalent to multiplying the interconnect probability by e^b and renormalising
    q = p0.clone()
    q[:, 3] *= torch.e
    assert torch.allclose(p1, q / q.sum(1, keepdim=True), atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_recalibrate_bn_matches_data_statistics():
    m = _Seg().cuda()
    data = [(torch.randn(2, 3, 8, 8) * 2 + 1,) for _ in range(5)]
    n = recalibrate_bn(m, data, None)
    x = torch.cat([d[0] for d in data])
    assert n == 10 and not m.bn.training
    assert torch.allclose(m.bn.running_mean.cpu(), x.mean((0, 2, 3)), atol=1e-4)
