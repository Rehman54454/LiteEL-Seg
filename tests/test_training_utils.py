"""Copy-paste validity, seeded sampler/augmentation reproducibility, checkpoint rotation, LR schedule."""
import os
import random
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data.copy_paste import RareCopyPaste  # noqa: E402
from src.data.dataset import EpochSeededSampler, build_dataset  # noqa: E402
from src.engine.checkpoint import atomic_save, epoch_checkpoints, latest_checkpoint, rotate  # noqa: E402
from src.engine.scheduler import warmup_cosine  # noqa: E402
from src.utils.config import load_train_config  # noqa: E402

VALID = {0, 1, 2, 3, 4, 128}
from src.utils.logger import abspath, load_config  # noqa: E402
HAVE_SPLITS = (os.path.exists(os.path.join(ROOT, "data_splits", "ucf_el", "train.csv"))
               and os.path.isdir(abspath(load_config()["paths"]["data_root"])))  # needs DATA_ROOT (UCF-EL images)


def synthetic_source(seed):
    rng = np.random.default_rng(seed)
    h, w = rng.integers(200, 610, 2)
    img = rng.integers(0, 256, (h, w)).astype(np.uint8)
    mask = np.zeros((h, w), np.uint8)
    mask[h // 4: h // 4 + 6, : w // 2] = 3          # interconnect ribbon
    mask[h // 2: h // 2 + 20, w // 2: w // 2 + 20] = 4  # corrosion blob
    mask[:5] = 128
    return img, mask


def test_copy_paste_masks_stay_valid_synthetic():
    df = pd.DataFrame({"px_3": [1, 1, 0], "px_4": [1, 0, 0]})
    srcs = [synthetic_source(i) for i in range(3)]
    cp = RareCopyPaste(df, lambda j: srcs[j], classes=(3, 4), p=1.0, max_pastes=2)
    assert cp.sources == [0, 1]
    random.seed(0)
    changed_any = False
    for i in range(50):
        rng = np.random.default_rng(100 + i)
        img = rng.integers(0, 256, (296, 295)).astype(np.uint8)
        mask = rng.choice([0, 1, 2, 128], (296, 295)).astype(np.uint8)
        out_img, out_mask = cp(img, mask)
        assert out_img.shape == img.shape and out_mask.shape == mask.shape
        assert out_img.dtype == np.uint8 and out_mask.dtype == np.uint8
        assert set(np.unique(out_mask)) <= VALID
        diff = out_mask != mask
        assert set(np.unique(out_mask[diff])) <= {3, 4}       # only rare classes are written
        assert (out_img[~diff] == img[~diff]).all()          # image untouched outside pasted region
        changed_any |= diff.any()
    assert changed_any


def test_copy_paste_p0_is_identity():
    df = pd.DataFrame({"px_3": [1], "px_4": [0]})
    cp = RareCopyPaste(df, lambda j: synthetic_source(0), p=0.0)
    img = np.full((50, 60), 7, np.uint8)
    mask = np.zeros((50, 60), np.uint8)
    o_img, o_mask = cp(img, mask)
    assert (o_img == img).all() and (o_mask == mask).all()


@pytest.mark.skipif(not HAVE_SPLITS, reason="UCF-EL data not found (set DATA_ROOT)")
def test_copy_paste_and_skeleton_on_real_data():
    cfg = load_train_config("configs/train/stage3_full.yaml")
    ds = build_dataset(cfg, "train", indices=np.arange(40), copy_paste=cfg["augment"]["copy_paste"] | {"p": 1.0},
                       skeleton={"enabled": True, "class_id": 1, "tube_iters": 1})
    rare = 0
    for i in range(len(ds)):
        x, y, ex = ds[(i, 1000 + i)]
        vals = set(torch.unique(y).tolist())
        assert vals <= VALID
        rare += bool(vals & {3, 4})
        assert ex["skel"].shape == y.shape and set(torch.unique(ex["skel"]).tolist()) <= {0, 1}
        assert (ex["skel"].bool() <= (y == 1)).all()
    assert rare >= 10  # p=1: most samples receive a rare-class paste


@pytest.mark.skipif(not HAVE_SPLITS, reason="UCF-EL data not found (set DATA_ROOT)")
def test_seeded_augmentation_is_reproducible():
    cfg = load_train_config("configs/train/stage3_full.yaml")
    ds = build_dataset(cfg, "train", indices=np.arange(10), copy_paste=cfg["augment"]["copy_paste"])
    a = ds[(3, 12345)]
    random.seed(999)  # global state must not matter
    b = ds[(3, 12345)]
    c = ds[(3, 54321)]
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not torch.equal(a[0], c[0])


def test_epoch_seeded_sampler():
    s = EpochSeededSampler(100, seed=42)
    s.set_epoch(3)
    e3 = list(s)
    s.set_epoch(4)
    e4 = list(s)
    s.set_epoch(3)
    assert list(s) == e3 and e3 != e4
    assert sorted(i for i, _ in e3) == list(range(100))
    w = np.ones(100)
    w[:5] = 50
    sw = EpochSeededSampler(100, seed=42, weights=w)
    counts = np.bincount([i for i, _ in sw], minlength=100)
    assert counts[:5].sum() > 25  # strongly oversampled


def test_checkpoint_rotation_keeps_last5_and_best(tmp_path):
    d = str(tmp_path)
    atomic_save({"epoch": 2}, os.path.join(d, "best.pt"))
    for e in range(1, 10):
        atomic_save({"epoch": e}, os.path.join(d, f"epoch_{e:04d}.pt"))
        rotate(d, 5)
    assert [e for e, _ in epoch_checkpoints(d)] == [5, 6, 7, 8, 9]
    assert os.path.exists(os.path.join(d, "best.pt"))
    assert latest_checkpoint(d).endswith("epoch_0009.pt")
    assert not [f for f in os.listdir(d) if f.endswith(".tmp")]


def test_warmup_cosine_schedule():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1e-3)
    s = warmup_cosine(opt, total_steps=100, warmup_steps=10, min_lr_ratio=1e-3)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        s.step()
    assert lrs[0] == pytest.approx(1e-4) and lrs[9] == pytest.approx(1e-3)
    assert max(lrs) == pytest.approx(1e-3) and lrs[-1] < 2e-5
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))
