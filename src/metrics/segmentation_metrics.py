"""Dataset-level segmentation metrics from an accumulated confusion matrix.

Rows = ground truth, columns = prediction. Pixels whose target equals ignore_index are dropped.
A class with an undefined score (0/0, i.e. absent from both GT and prediction) gets NaN and is
skipped by the means (np.nanmean). A class present in GT but never predicted gets IoU 0.
"""
import numpy as np
import torch


def pvs3_metrics(mat, ignore_pred=None, count_ignore: bool = False) -> dict:
    """PV-S3 protocol (external/PV-S3/main/Utils/metrics.py eval_metrics, train.py _valid_epoch).

    Background is their ignore_index (0): GT-background pixels are dropped, so a defect predicted on
    background is never a false positive. Areas are summed over the whole set; IoU_c = inter/(eps + union)
    with no NaN skipping (a class absent from GT and prediction scores 0). Their Mean_IoU averages all 5
    entries (the background entry is always 0); their per-class table and the 70.84 headline are the mean of
    classes 1-4 (= "mIoU_4" here). count_ignore=True reproduces the literal code on masks that contain 128:
    predictions on 128 pixels are counted in area_pred (their masks cannot contain 128, since their CE loss
    would fail on a target >= num_classes, so the default treats 128 as ignored).
    """
    m = np.asarray(mat, dtype=np.float64)
    k = m.shape[0]
    inter = np.diag(m).copy()
    inter[0] = 0.0
    lab = m.sum(1)
    lab[0] = 0.0
    pred = m[1:].sum(0)
    if count_ignore and ignore_pred is not None:
        pred = pred + np.asarray(ignore_pred, dtype=np.float64)
    union = pred + lab - inter
    eps = np.spacing(1)
    iou, prec, rec = inter / (eps + union), inter / (eps + pred), inter / (eps + lab)
    return {"iou": iou, "precision": prec, "recall": rec, "mIoU_4": float(iou[1:].mean()),
            "mIoU_5_literal": float(iou.mean()), "pixel_acc": float(inter.sum() / (eps + lab.sum())),
            "count_ignore": count_ignore, "num_classes": k}


class ConfusionMatrix:
    def __init__(self, num_classes: int = 5, ignore_index: int = 128):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.mat = torch.zeros((num_classes, num_classes), dtype=torch.int64)
        self.ignore_pred = torch.zeros(num_classes, dtype=torch.int64)  # predictions on ignore pixels

    def reset(self):
        self.mat.zero_()
        self.ignore_pred.zero_()

    @torch.no_grad()
    def update(self, pred, target):
        """pred, target: integer tensors/arrays of identical shape (class ids, not logits)."""
        pred = torch.as_tensor(pred).flatten().long()
        target = torch.as_tensor(target).flatten().long().to(pred.device)
        if pred.shape != target.shape:
            raise ValueError(f"shape mismatch {pred.shape} vs {target.shape}")
        k = self.num_classes
        keep = target != self.ignore_index
        ign_pred = pred[~keep]
        if ign_pred.numel():
            self.ignore_pred += torch.bincount(ign_pred.clamp(0, k - 1), minlength=k).cpu()
        pred, target = pred[keep], target[keep]
        if target.numel() and (target.min() < 0 or target.max() >= k):
            raise ValueError("target contains values outside [0, num_classes) other than ignore_index")
        if pred.numel() and (pred.min() < 0 or pred.max() >= k):
            raise ValueError("pred contains values outside [0, num_classes)")
        bins = torch.bincount(target * k + pred, minlength=k * k).reshape(k, k)
        self.mat += bins.cpu()

    def compute(self) -> dict:
        m = self.mat.double().numpy()
        tp = np.diag(m)
        fp = m.sum(0) - tp
        fn = m.sum(1) - tp
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = tp / (tp + fp + fn)
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            f1 = 2 * tp / (2 * tp + fp + fn)
            pixel_acc = tp.sum() / m.sum()
        return {
            "iou": iou, "precision": precision, "recall": recall, "f1": f1,
            "pixel_acc": float(pixel_acc),
            "mIoU_4": float(np.nanmean(iou[1:])) if np.isfinite(iou[1:]).any() else float("nan"),
            "mIoU_5": float(np.nanmean(iou)) if np.isfinite(iou).any() else float("nan"),
            "mF1_4": float(np.nanmean(f1[1:])) if np.isfinite(f1[1:]).any() else float("nan"),
            "confusion": self.mat.clone().numpy(),
            "ignore_pred": self.ignore_pred.clone().numpy(),
            "pvs3": pvs3_metrics(m, self.ignore_pred.numpy()),
            "pvs3_count128": pvs3_metrics(m, self.ignore_pred.numpy(), count_ignore=True),
        }


def format_metrics(res: dict, class_names) -> str:
    lines = [f"{'class':<14}{'IoU':>8}{'F1':>8}{'Prec':>8}{'Recall':>8}"]
    for i, n in enumerate(class_names):
        lines.append(f"{n:<14}{100 * res['iou'][i]:8.2f}{100 * res['f1'][i]:8.2f}"
                     f"{100 * res['precision'][i]:8.2f}{100 * res['recall'][i]:8.2f}")
    lines.append(f"mIoU_4 (classes 1-4, headline): {100 * res['mIoU_4']:.2f}")
    lines.append(f"mIoU_5 (all 5 classes)        : {100 * res['mIoU_5']:.2f}")
    lines.append(f"mF1_4                         : {100 * res['mF1_4']:.2f}")
    lines.append(f"pixel accuracy                : {100 * res['pixel_acc']:.2f}")
    return "\n".join(lines)
