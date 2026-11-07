"""pvs3_metrics (from our confusion matrix) must equal PV-S3's own eval_metrics accumulated over images.

_pvs3_eval_metrics is a verbatim port of external/PV-S3/main/Utils/metrics.py (batch_intersection_union +
eval_metrics with ignore_index=0), so this test pins our re-implementation to their code.
"""
import numpy as np
import torch

from src.metrics.segmentation_metrics import ConfusionMatrix


def _pvs3_eval_metrics(output, target, num_class=5, ignore_index=0):
    target = target.clone()
    target[target == ignore_index] = -1
    _, predict = torch.max(output, 1)
    predict = predict + 1
    target = target + 1
    predict = predict * (target > 0).long()
    intersection = predict * (predict == target).long()
    area_inter = torch.histc(intersection.float(), bins=num_class, max=num_class, min=1)
    area_pred = torch.histc(predict.float(), bins=num_class, max=num_class, min=1)
    area_lab = torch.histc(target.float(), bins=num_class, max=num_class, min=1)
    return area_inter.numpy(), (area_pred + area_lab - area_inter).numpy()


def _random_case(seed, with_128):
    g = torch.Generator().manual_seed(seed)
    out = torch.randn(1, 5, 37, 41, generator=g)
    tgt = torch.randint(0, 5, (1, 37, 41), generator=g)
    tgt[:, :10, :] = 0  # plenty of background
    if with_128:
        tgt[:, 20:25, 5:15] = 128
    return out, tgt


def _ours(cases, count_ignore):
    cm = ConfusionMatrix(5, 128)
    for out, tgt in cases:
        cm.update(out.argmax(1), tgt)
    return cm.compute()["pvs3_count128" if count_ignore else "pvs3"]


def test_pvs3_matches_reference_without_128():
    cases = [_random_case(s, False) for s in range(6)]
    inter = union = 0
    for out, tgt in cases:
        i, u = _pvs3_eval_metrics(out, tgt)
        inter, union = inter + i, union + u
    ref = inter / (np.spacing(1) + union)
    r = _ours(cases, count_ignore=False)
    assert np.allclose(r["iou"], ref)
    assert np.isclose(r["mIoU_5_literal"], ref.mean())
    assert np.isclose(r["mIoU_4"], ref[1:].mean())
    assert r["iou"][0] == 0.0


def test_pvs3_literal_128_counts_predictions_on_ignore():
    cases = [_random_case(s, True) for s in range(6)]
    inter = union = 0
    for out, tgt in cases:
        i, u = _pvs3_eval_metrics(out, tgt)
        inter, union = inter + i, union + u
    ref = inter / (np.spacing(1) + union)
    assert np.allclose(_ours(cases, count_ignore=True)["iou"], ref)
    # default variant (128 ignored) can only be >= the literal one
    assert (_ours(cases, count_ignore=False)["iou"] >= ref - 1e-12).all()


def test_background_false_positives_are_free_under_pvs3():
    tgt = torch.zeros(1, 8, 8, dtype=torch.long)
    tgt[0, :2, :2] = 1
    pred = torch.ones(1, 8, 8, dtype=torch.long)  # crack everywhere
    cm = ConfusionMatrix(5, 128)
    cm.update(pred, tgt)
    res = cm.compute()
    assert res["pvs3"]["iou"][1] == 1.0       # PV-S3: perfect crack IoU
    assert res["iou"][1] == 4 / 64           # dataset-level IoU: 4 TP / 64 union
