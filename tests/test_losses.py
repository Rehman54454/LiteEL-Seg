"""Loss tests: hand-checkable cases and ignore-128 handling."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.losses import (BoundaryLoss, CombinedLoss, DiceLoss, FocalLoss, SkeletonRecallLoss,  # noqa: E402
                        WeightedCrossEntropy, compute_class_weights, edges_from_mask, skeleton_tube)

K, IGN = 5, 128


def logits_for(target, k=K, scale=20.0):
    """Confident logits predicting `target` (ignored pixels get class 0)."""
    t = target.masked_fill(target == IGN, 0)
    return F.one_hot(t, k).permute(0, 3, 1, 2).float() * scale


def rand_target(seed=0, shape=(2, 16, 16), with_ignore=True):
    g = torch.Generator().manual_seed(seed)
    t = torch.randint(0, K, shape, generator=g)
    if with_ignore:
        t[:, :3] = IGN
    return t


# ---------------------------------------------------------------- cross-entropy
def test_ce_equals_ce_over_valid_pixels_only():
    t = rand_target()
    x = torch.randn(2, K, 16, 16, generator=torch.Generator().manual_seed(1))
    valid = t != IGN
    ref = F.cross_entropy(x.permute(0, 2, 3, 1)[valid], t[valid])
    assert WeightedCrossEntropy(None, IGN)(x, t).item() == pytest.approx(ref.item(), rel=1e-5)


def test_ce_all_ignored_is_zero_and_differentiable():
    x = torch.randn(1, K, 4, 4, requires_grad=True)
    loss = WeightedCrossEntropy([1.0] * K, IGN)(x, torch.full((1, 4, 4), IGN))
    loss.backward()
    assert loss.item() == 0.0


def test_ce_class_weights_applied():
    t = torch.tensor([[[0, 4]]])
    x = torch.zeros(1, K, 1, 2)
    w = [1, 1, 1, 1, 3.0]
    # uniform logits: per-pixel CE = log(5); weighted mean = log(5) regardless of weights
    assert WeightedCrossEntropy(w, IGN)(x, t).item() == pytest.approx(np.log(5), rel=1e-6)
    x[0, 0, 0, 0] = 5.0  # make pixel 0 (class 0) easy -> weighted mean shifts towards pixel 1
    l_w = WeightedCrossEntropy(w, IGN)(x, t).item()
    l_u = WeightedCrossEntropy(None, IGN)(x, t).item()
    assert l_w > l_u


# ---------------------------------------------------------------- class weights
def test_class_weights_modes(tmp_path):
    df = pd.DataFrame({"px_0": [900], "px_1": [90], "px_2": [9], "px_3": [1]})
    csv = tmp_path / "train.csv"
    df.to_csv(csv, index=False)
    w = compute_class_weights(str(csv), 4, "inverse_freq", max_weight=1e9)
    inv = np.array([1 / 900, 1 / 90, 1 / 9, 1 / 1])
    np.testing.assert_allclose(w, inv / inv.mean(), rtol=1e-9)
    e = compute_class_weights(str(csv), 4, "effective_number", beta=0.99, max_weight=1e9,
                              cache_path=str(tmp_path / "cw.json"))
    assert all(a <= b for a, b in zip(e, e[1:]))          # rarer class -> larger weight
    assert np.mean(e) == pytest.approx(1.0)
    assert json.load(open(tmp_path / "cw.json"))          # cached


# ---------------------------------------------------------------- dice
def test_dice_perfect_and_wrong():
    t = rand_target(with_ignore=False)
    assert DiceLoss(K, IGN)(logits_for(t), t).item() < 1e-3
    wrong = (t + 1) % K
    assert DiceLoss(K, IGN)(logits_for(wrong), t).item() > 0.95


def test_dice_ignores_ignored_pixels():
    t = rand_target()
    x = torch.randn(2, K, 16, 16, generator=torch.Generator().manual_seed(2))
    x2 = x.clone()
    x2[:, :, :3] = torch.randn(2, K, 3, 16) * 50  # only change logits where target == 128
    d = DiceLoss(K, IGN)
    assert d(x, t).item() == pytest.approx(d(x2, t).item(), abs=1e-6)


def test_dice_background_excluded_by_default():
    t = torch.zeros(1, 8, 8, dtype=torch.long)
    t[0, 0, 0] = 1
    x = logits_for(torch.zeros_like(t))  # predicts all background -> misses the single crack pixel
    assert DiceLoss(K, IGN)(x, t).item() == pytest.approx(1 - 1 / 2, abs=1e-3)  # (0+1)/(1+1)


# ---------------------------------------------------------------- focal
def test_focal_gamma0_equals_ce_and_ignores():
    t = rand_target()
    x = torch.randn(2, K, 16, 16, generator=torch.Generator().manual_seed(3))
    assert FocalLoss(0.0, None, IGN)(x, t).item() == pytest.approx(WeightedCrossEntropy(None, IGN)(x, t).item(),
                                                                   rel=1e-5)
    assert FocalLoss(2.0, None, IGN)(x, t).item() < FocalLoss(0.0, None, IGN)(x, t).item()
    assert FocalLoss(2.0, None, IGN)(x, torch.full_like(t, IGN)).item() == 0.0


# ---------------------------------------------------------------- skeleton recall
def bar_mask():
    m = np.zeros((32, 32), np.uint8)
    m[14:19, 4:28] = 1      # 5-px thick horizontal crack
    m[0:4, :] = IGN
    return m


def test_skeleton_tube_is_thin_and_inside_crack():
    m = bar_mask()
    tube = skeleton_tube(m, 1, tube_iters=1)
    assert tube.sum() > 0
    assert (tube.astype(bool) <= (m == 1)).all()          # clipped to the crack mask
    assert tube.sum() < (m == 1).sum()                    # thinner than the crack
    assert set(np.unique(tube)) <= {0, 1}
    assert skeleton_tube(np.zeros((8, 8), np.uint8)).sum() == 0


def test_skeleton_recall_values():
    m = torch.from_numpy(bar_mask()).long()[None]
    tube = torch.from_numpy(skeleton_tube(bar_mask()))[None]
    loss = SkeletonRecallLoss(1, IGN)
    assert loss(logits_for(m), m, tube).item() < 1e-3                           # crack predicted
    assert loss(logits_for(torch.zeros_like(m)), m, tube).item() > 0.95         # crack missed
    assert loss(torch.randn(1, K, 32, 32), m, torch.zeros_like(tube)).item() == 0.0  # no crack in batch


def test_skeleton_recall_excludes_ignore():
    m = torch.from_numpy(bar_mask()).long()[None]
    tube = torch.ones(1, 32, 32, dtype=torch.uint8)   # tube covering ignore rows too
    x = logits_for(m)
    x[:, :, 0:4] = 0.0                               # garbage prediction only on ignored rows
    t_only_valid = tube.clone()
    t_only_valid[:, 0:4] = 0
    l = SkeletonRecallLoss(1, IGN)
    assert l(x, m, tube).item() == pytest.approx(l(x, m, t_only_valid).item(), abs=1e-6)


# ---------------------------------------------------------------- boundary
def test_edges_from_mask_square_and_ignore():
    t = torch.zeros(1, 12, 12, dtype=torch.long)
    t[0, 4:8, 4:8] = 2
    t[0, 0, :] = IGN
    edge, valid = edges_from_mask(t, IGN, 3)
    assert edge[0, 4, 4] == 1 and edge[0, 3, 4] == 1     # both sides of the class border
    assert edge[0, 5:7, 5:7].sum() == 0                  # interior
    assert edge[0, 10, 10] == 0                           # far background
    assert not valid[0, 0].any() and not valid[0, 1].any() and valid[0, 2].all()


def test_boundary_loss_good_vs_bad_and_ignore():
    t = torch.zeros(2, 16, 16, dtype=torch.long)
    t[:, 5:11, 5:11] = 1
    edge, _ = edges_from_mask(t, IGN)
    good = (edge * 2 - 1).unsqueeze(1) * 10
    bl = BoundaryLoss(IGN)
    assert bl(good, t).item() < 0.05
    assert bl(-good, t).item() > 1.0
    assert bl(good, torch.full_like(t, IGN)).item() == 0.0


# ---------------------------------------------------------------- combined
def test_combined_terms_and_total():
    cfg = {"weights": {"ce": 1.0, "dice": 0.5, "skeleton_recall": 1.0, "boundary": 0.5, "deep_supervision": 0.4}}
    t = rand_target()
    g = torch.Generator().manual_seed(4)
    out = {"seg": torch.randn(2, K, 16, 16, generator=g), "edge": torch.randn(2, 1, 16, 16, generator=g),
           "aux": [torch.randn(2, K, 16, 16, generator=g) for _ in range(2)]}
    extras = {"skel": (t == 1).to(torch.uint8)}
    crit = CombinedLoss(cfg, K, IGN)
    total, terms = crit(out, t, extras)
    assert set(terms) == {"ce", "dice", "skeleton_recall", "boundary", "deep_supervision"}
    expected = terms["ce"] + 0.5 * terms["dice"] + terms["skeleton_recall"] + 0.5 * terms["boundary"] \
        + 0.4 * terms["deep_supervision"]
    assert total.item() == pytest.approx(expected.item(), rel=1e-6)
    total2, terms2 = crit({"seg": out["seg"]}, t)            # missing outputs / extras -> skipped
    assert set(terms2) == {"ce", "dice"}
