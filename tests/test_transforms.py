"""Mask-safety tests for the paired transforms."""
import os
import random
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import transforms as T  # noqa: E402
from src.data.split import cell_id, module_id  # noqa: E402

VALUES = {0, 1, 2, 3, 4, 128}


def random_mask(h, w, seed=0):
    return np.random.default_rng(seed).choice([0, 1, 2, 3, 4, 128], size=(h, w)).astype(np.uint8)


def test_resize_keeps_mask_values_and_short_side():
    m = random_mask(295, 404)
    img, out = T.ResizeShortSide(299)(m.copy(), m)
    assert min(out.shape) == 299 and out.shape == img.shape
    assert set(np.unique(out)) <= VALUES


def test_random_crop_pads_mask_with_ignore():
    random.seed(0)
    m = np.ones((100, 120), np.uint8)
    img, out = T.RandomCrop(288, 128)(np.full_like(m, 200), m)
    assert out.shape == (288, 288)
    assert set(np.unique(out)) == {1, 128}
    assert (img[out == 128] == 0).all()
    assert 255 not in out


def test_center_pad_crop():
    m = np.ones((200, 400), np.uint8)
    _, out = T.CenterPadCrop(288, 128)(m.copy(), m)
    assert out.shape == (288, 288)
    assert (out[:44] == 128).all() and (out[44:244] == 1).all() and (out[244:] == 128).all()


def test_pad_to_multiple():
    m = np.ones((295, 296), np.uint8)
    _, out = T.PadToMultiple(32, 128)(m.copy(), m)
    assert out.shape == (320, 320)
    assert (out[295:] == 128).all() and (out[:, 296:] == 128).all() and (out[:295, :296] == 1).all()


def test_geometric_augs_keep_image_and_mask_aligned():
    random.seed(1)
    m = random_mask(288, 288, 3)
    aug = T.Compose([T.RandomFlip(1.0, 1), T.RandomFlip(1.0, 0), T.RandomRot90(1.0)])
    img, out = aug(m.copy(), m)
    np.testing.assert_array_equal(img, out)


def test_full_train_and_eval_pipelines():
    cfg = {"data": {"ignore_index": 128, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
                    "in_channels": 3, "resize_short": 299, "crop_size": 288, "eval_mode": "pad_crop",
                    "native_pad_divisor": 32},
           "augment": {"hflip_p": .5, "vflip_p": .5, "rot90_p": .5, "brightness": .1, "contrast": .1, "jitter_p": 1}}
    m = random_mask(296, 295)
    img = np.random.default_rng(1).integers(0, 256, (296, 295)).astype(np.uint8)
    for train, mode, shape in [(True, None, (288, 288)), (False, "pad_crop", (288, 288)), (False, "native", (320, 320))]:
        x, y = T.build_transforms(cfg, train, mode)(img, m)
        assert x.shape == (3, *shape) and x.dtype == torch.float32
        assert y.shape == shape and y.dtype == torch.int64
        assert set(torch.unique(y).tolist()) <= VALUES
        mean = torch.tensor(cfg["data"]["mean"]).view(3, 1, 1)
        std = torch.tensor(cfg["data"]["std"]).view(3, 1, 1)
        raw = x * std + mean  # undo normalisation: all 3 channels must be the same grayscale image
        torch.testing.assert_close(raw[0], raw[1])
        torch.testing.assert_close(raw[1], raw[2])


def test_grayscale_from_rgb_is_exact():
    g = np.random.default_rng(0).integers(0, 256, (50, 50)).astype(np.uint8)
    bgr = np.stack([g, g, g], -1)
    np.testing.assert_array_equal(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), g)


def test_module_and_cell_ids():
    assert module_id("M0644C048000.jpg") == "M0644"
    assert cell_id("M0644C048000.jpg") == "M0644C048"
    a = "Bent Cure 0Pa TestName_20201222_165250.586_C001.jpg"
    b = "Bent Cure 0Pa TestName_20201222_165250.586_output_20201228_123225_C001.jpg"
    c = "Control 0Pa TestName_20201207_141716.316_output_20201228_123306_altered_C007.jpg"
    assert module_id(a) == module_id(b) == "Bent Cure 0Pa TestName_20201222_165250.586"
    assert cell_id(a) == cell_id(b)
    assert module_id(c) == "Control 0Pa TestName_20201207_141716.316"
