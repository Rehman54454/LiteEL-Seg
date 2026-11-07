"""Hand-checked tests for the confusion-matrix metrics and ignore-128 handling."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics.segmentation_metrics import ConfusionMatrix  # noqa: E402

# 3x3 example. The centre pixel is ignored (target 128) but predicted as class 4: it must not count.
TARGET = np.array([[0, 1, 1],
                   [2, 128, 3],
                   [4, 4, 0]])
PRED = np.array([[0, 1, 0],
                 [2, 4, 3],
                 [4, 1, 0]])
# Valid (t, p) pairs: (0,0) (1,1) (1,0) (2,2) (3,3) (4,4) (4,1) (0,0)
# TP = [2,1,1,1,1]  FP = [1,1,0,0,0]  FN = [0,1,0,0,1]


def cm_for(target, pred, k=5):
    cm = ConfusionMatrix(k, 128)
    cm.update(torch.as_tensor(pred), torch.as_tensor(target))
    return cm


def test_confusion_matrix_entries():
    expected = np.zeros((5, 5), dtype=np.int64)
    for t, p in [(0, 0), (1, 1), (1, 0), (2, 2), (3, 3), (4, 4), (4, 1), (0, 0)]:
        expected[t, p] += 1
    np.testing.assert_array_equal(cm_for(TARGET, PRED).mat.numpy(), expected)


def test_iou_precision_recall_f1():
    r = cm_for(TARGET, PRED).compute()
    np.testing.assert_allclose(r["iou"], [2 / 3, 1 / 3, 1, 1, 1 / 2])
    np.testing.assert_allclose(r["precision"], [2 / 3, 1 / 2, 1, 1, 1])
    np.testing.assert_allclose(r["recall"], [1, 1 / 2, 1, 1, 1 / 2])
    np.testing.assert_allclose(r["f1"], [4 / 5, 1 / 2, 1, 1, 2 / 3])
    assert r["pixel_acc"] == pytest.approx(6 / 8)


def test_miou_4_and_5():
    r = cm_for(TARGET, PRED).compute()
    assert r["mIoU_4"] == pytest.approx((1 / 3 + 1 + 1 + 1 / 2) / 4)  # background excluded
    assert r["mIoU_5"] == pytest.approx((2 / 3 + 1 / 3 + 1 + 1 + 1 / 2) / 5)


def test_all_ignored_counts_nothing():
    t = np.full((4, 4), 128)
    p = np.random.default_rng(0).integers(0, 5, (4, 4))
    assert cm_for(t, p).mat.sum() == 0


def test_ignore_changes_nothing_vs_dropping_pixels():
    # Same result whether ignored pixels are present (with arbitrary predictions) or removed.
    keep = TARGET != 128
    a = cm_for(TARGET, PRED).mat
    b = cm_for(TARGET[keep], PRED[keep]).mat
    torch.testing.assert_close(a, b)


def test_absent_class_is_nan_and_excluded_from_means():
    t = np.array([0, 0, 1, 1])
    r = cm_for(t, t.copy()).compute()
    assert np.isnan(r["iou"][2:]).all()
    assert r["mIoU_4"] == pytest.approx(1.0)
    assert r["mIoU_5"] == pytest.approx(1.0)


def test_missed_class_gets_zero_iou():
    t = np.array([0, 0, 3, 3])
    p = np.array([0, 0, 0, 0])
    r = cm_for(t, p).compute()
    assert r["iou"][3] == 0.0
    assert r["recall"][3] == 0.0
    assert r["mIoU_4"] == pytest.approx(0.0)  # only class 3 defined among 1-4


def test_accumulation_over_batches_equals_single_update():
    rng = np.random.default_rng(42)
    t = rng.choice([0, 1, 2, 3, 4, 128], size=(6, 8, 8))
    p = rng.integers(0, 5, size=(6, 8, 8))
    whole = cm_for(t, p).mat
    cm = ConfusionMatrix(5, 128)
    for i in range(6):
        cm.update(torch.as_tensor(p[i]), torch.as_tensor(t[i]))
    torch.testing.assert_close(cm.mat, whole)
    # dataset-level, not mean of per-image IoUs
    r = cm.compute()
    tp = np.diag(whole.numpy())
    iou = tp / (whole.numpy().sum(0) + whole.numpy().sum(1) - tp)
    np.testing.assert_allclose(r["iou"], iou)


def test_255_in_target_is_rejected():
    with pytest.raises(ValueError):
        cm_for(np.array([0, 255]), np.array([0, 0]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_gpu_tensors():
    cm = ConfusionMatrix(5, 128)
    cm.update(torch.as_tensor(PRED, device="cuda"), torch.as_tensor(TARGET, device="cuda"))
    torch.testing.assert_close(cm.mat, cm_for(TARGET, PRED).mat)
