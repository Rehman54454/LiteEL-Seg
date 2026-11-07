"""Pixel-wise knowledge distillation: T^2 * KL(softmax(teacher/T) || softmax(student/T)), averaged over the
pixels whose target is not ignore_index. Computed in fp32; the teacher logits carry no gradient."""
import torch
from torch.nn import functional as F


def pixel_kd(student_logits, teacher_logits, target, temperature: float = 2.0, ignore_index: int = 128):
    valid = target != ignore_index
    if valid.sum() == 0:
        return student_logits.sum() * 0.0
    t = temperature
    log_ps = F.log_softmax(student_logits.float() / t, 1)
    log_pt = F.log_softmax(teacher_logits.detach().float() / t, 1)
    kl = (log_pt.exp() * (log_pt - log_ps)).sum(1)  # B,H,W
    return kl[valid].mean() * (t * t)
