"""Test prediction figures: image | ground truth | model A | model B (4 images per defect class).

  python scripts/diagnosis_figures.py --a configs/train/stage1_base.yaml --b configs/train/calib_deeplabv3plus_r50.yaml \
      [--infer-short 299] [--per-class 4]

Images are picked (seeded) among test images whose GT has a sizeable area of the class, one per module where
possible. Each figure shows 4 rows; files go to outputs/figures/diagnosis/pred_<class>.png.
"""
import argparse
import os
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data.dataset import build_dataset  # noqa: E402
from src.engine.evaluator import AMP_DTYPES, load_ema_model, predict_proba  # noqa: E402
from src.utils.config import load_train_config  # noqa: E402
from src.utils.logger import abspath  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

NAMES = ["background", "crack", "contact", "interconnect", "corrosion"]
COLORS = {1: "#e34948", 2: "#2a78d6", 3: "#1baf7a", 4: "#eda100"}
IGNORE_RGB = (0.6, 0.6, 0.6)


def overlay(gray, mask, ign=128):
    rgb = np.repeat((gray.astype(np.float32) / 255.0)[..., None], 3, 2)
    out = rgb.copy()
    for c, hx in COLORS.items():
        col = np.array(matplotlib.colors.to_rgb(hx))
        sel = mask == c
        out[sel] = 0.35 * rgb[sel] + 0.65 * col
    sel = mask == ign
    out[sel] = 0.5 * rgb[sel] + 0.5 * np.array(IGNORE_RGB)
    return out


def pick(df, per_class, seed=0):
    rng = np.random.default_rng(seed)
    chosen = {}
    used = set()
    for c in (1, 2, 3, 4):
        px = df[f"px_{c}"]
        cand = df[(px >= max(200, px[px > 0].quantile(0.25)))].sample(frac=1, random_state=int(rng.integers(1e9)))
        rows = []
        for distinct in (True, False):  # one per module first, then fill up from any module
            for i, r in cand.iterrows():
                if len(rows) == per_class:
                    break
                if i in used or (distinct and r["module"] in {df.at[j, "module"] for j in rows}):
                    continue
                rows.append(i)
                used.add(i)
        chosen[c] = rows
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--infer-short", type=int, default=299)
    ap.add_argument("--per-class", type=int, default=4)
    ap.add_argument("--a-set", nargs="*", default=[], help="overrides for model A, e.g. run_name=...")
    ap.add_argument("--b-set", nargs="*", default=[])
    ap.add_argument("--ckpt-name", default="best.pt", help="checkpoint file in each run folder (e.g. last.pt)")
    ap.add_argument("--labels", nargs=2, default=None, help="column titles for model A and B")
    ap.add_argument("--out-dir", default="outputs/figures/diagnosis")
    args = ap.parse_args()
    over = ["train.deterministic=false", f"eval.infer_short={args.infer_short}"]
    cfgs = [load_train_config(p, over + s) for p, s in ((args.a, args.a_set), (args.b, args.b_set))]
    labels = args.labels or [c["run_name"] for c in cfgs]
    models = []
    for cfg in cfgs:
        ck = os.path.join(abspath(cfg["paths"]["checkpoints_dir"]), cfg["run_name"], args.ckpt_name)
        models.append(load_ema_model(cfg, ck))
    ds = build_dataset(cfgs[0], "test", eval_mode="native")
    df = ds.df
    chosen = pick(df, args.per_class)
    out_dir = abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    listing = []
    for c, rows in chosen.items():
        fig, axes = plt.subplots(len(rows), 4, figsize=(12, 3.1 * len(rows)))
        for r, idx in enumerate(rows):
            img_raw, mask = ds.load_raw(idx)
            x, _ = ds[idx]
            preds = []
            with torch.no_grad():
                for (model, ck), cfg in zip(models, cfgs):
                    p = predict_proba(model, x[None].cuda(), AMP_DTYPES[cfg["train"]["amp_dtype"]], False,
                                      args.infer_short)
                    preds.append(p[0].argmax(0).cpu().numpy()[:mask.shape[0], :mask.shape[1]])
            name = df.at[idx, "imagename"]
            panels = [(np.repeat(img_raw[..., None], 3, 2), f"{name} ({mask.shape[1]}x{mask.shape[0]})"),
                      (overlay(img_raw, mask), "ground truth"),
                      (overlay(img_raw, preds[0]), labels[0]),
                      (overlay(img_raw, preds[1]), labels[1])]
            for a, (im, title) in zip(axes[r], panels):
                a.imshow(im, interpolation="nearest")
                a.set_title(title, fontsize=8)
                a.axis("off")
            # one standalone figure per image as well
            f1, ax1 = plt.subplots(1, 4, figsize=(12, 3.4))
            for a, (im, title) in zip(ax1, panels):
                a.imshow(im, interpolation="nearest")
                a.set_title(title, fontsize=8)
                a.axis("off")
            leg = [matplotlib.patches.Patch(color=COLORS[k], label=NAMES[k]) for k in COLORS]
            leg.append(matplotlib.patches.Patch(color=IGNORE_RGB, label="ignore (128)"))
            f1.legend(handles=leg, loc="lower center", ncol=5, frameon=False, fontsize=8)
            f1.tight_layout(rect=(0, 0.07, 1, 1))
            single = os.path.join(out_dir, f"pred_{NAMES[c]}_{r + 1}_{os.path.splitext(name)[0]}.png")
            f1.savefig(single, dpi=100)
            plt.close(f1)
            listing.append((NAMES[c], name, os.path.basename(single)))
        handles = [matplotlib.patches.Patch(color=COLORS[k], label=NAMES[k]) for k in COLORS]
        handles.append(matplotlib.patches.Patch(color=IGNORE_RGB, label="ignore (128)"))
        fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
        fig.suptitle(f"Test images with {NAMES[c]} (inference at short side {args.infer_short}, argmax)", y=0.995)
        fig.tight_layout(rect=(0, 0.03, 1, 0.99))
        path = os.path.join(out_dir, f"pred_{NAMES[c]}.png")
        fig.savefig(path, dpi=100)
        plt.close(fig)
        print("saved", path)
    pd.DataFrame(listing, columns=["class", "image", "figure"]).to_csv(os.path.join(out_dir, "pred_images.csv"), index=False)


if __name__ == "__main__":
    main()
