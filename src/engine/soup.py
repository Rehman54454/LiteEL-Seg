"""Model soups: uniform weight averaging of several checkpoints' EMA weights, and BatchNorm re-estimation."""
import torch
from torch import nn

from src.engine.checkpoint import atomic_save
from src.engine.evaluator import predict_proba


def average_state_dicts(state_dicts: list) -> dict:
    """Uniform average of floating-point tensors (incl. BN running stats); integer buffers from the first."""
    ref = state_dicts[0]
    out = {}
    for k, v in ref.items():
        if v.is_floating_point():
            out[k] = (sum(sd[k].double() for sd in state_dicts) / len(state_dicts)).to(v.dtype)
        else:
            out[k] = v.clone()
    return out


def load_ema_state(path: str) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)["ema"]["module"]


def save_soup(state: dict, path: str, ingredients: list, bn_recalibrated: bool):
    """Checkpoint readable by load_ema_model / final_test."""
    atomic_save({"ema": {"module": state}, "epoch": 100, "soup_ingredients": list(ingredients),
                 "bn_recalibrated": bn_recalibrated, "best_metric": None}, path)


@torch.no_grad()
def recalibrate_bn(model: nn.Module, loader, amp_dtype, infer_short=None, max_images: int = None) -> int:
    """Re-estimate every BatchNorm's running mean/var as the cumulative average over `loader` (momentum=None),
    with the same preprocessing as inference (predict_proba at infer_short). Other layers stay in eval mode.
    Returns the number of images used."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    model.eval()
    saved = []
    for m in bns:
        m.reset_running_stats()
        saved.append(m.momentum)
        m.momentum = None
        m.train()
    n = 0
    for batch in loader:
        predict_proba(model, batch[0].cuda(non_blocking=True), amp_dtype, False, infer_short)
        n += batch[0].shape[0]
        if max_images and n >= max_images:
            break
    for m, mom in zip(bns, saved):
        m.momentum = mom
    model.eval()
    return n
