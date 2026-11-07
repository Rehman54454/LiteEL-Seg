"""Per-iteration linear warm-up + cosine decay, as a LambdaLR (its state is saved in checkpoints)."""
import math

from torch.optim.lr_scheduler import LambdaLR


def warmup_cosine(optimizer, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> LambdaLR:
    def f(step):
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        t = min(1.0, t)
        return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t))
    return LambdaLR(optimizer, f)


def warmup_poly(optimizer, total_steps: int, warmup_steps: int, min_lr_ratio: float, power: float = 0.9) -> LambdaLR:
    """Per-iteration poly decay (1 - t)^power (PV-S3 / UCF-EL), floored at min_lr_ratio, optional warm-up."""
    def f(step):
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        t = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return max(min_lr_ratio, (1 - t) ** power)
    return LambdaLR(optimizer, f)
