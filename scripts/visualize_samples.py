"""Save image / mask / overlay figures for samples of every defect class to outputs/figures/."""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data.dataset import ELSegDataset  # noqa: E402
from src.utils.logger import abspath, get_logger, load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

# Fixed colours (RGB 0-1): background transparent, ignore grey.
COLORS = {0: (0, 0, 0), 1: (0.89, 0.10, 0.11), 2: (0.22, 0.49, 0.72),
          3: (0.60, 0.31, 0.64), 4: (1.00, 0.50, 0.00), 128: (0.6, 0.6, 0.6)}


def colorize(mask):
    rgba = np.zeros((*mask.shape, 4), np.float32)
    for v, c in COLORS.items():
        if v == 0:
            continue
        rgba[mask == v] = (*c, 1.0)
    return rgba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--split", default="train")
    ap.add_argument("--per-class", type=int, default=3)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    log = get_logger("visualize_samples", cfg["paths"]["logs_dir"])
    names = cfg["data"]["class_names"]
    out_dir = abspath(cfg["paths"]["figures_dir"])
    os.makedirs(out_dir, exist_ok=True)

    csv = os.path.join(abspath(cfg["paths"]["splits_dir"]), f"{args.split}.csv")
    ds = ELSegDataset(csv, abspath(cfg["paths"]["data_root"]), transform=None)
    df = ds.df
    rng = np.random.default_rng(cfg["seed"])
    picked = []
    for c in range(1, cfg["data"]["num_classes"]):
        # random draw among the images where class c covers the most pixels (top 50), seeded
        cand = df[df[f"px_{c}"] > 0].sort_values(f"px_{c}", ascending=False).head(50).index.to_numpy()
        cand = [i for i in cand if i not in {p for p, _ in picked}]
        for i in rng.choice(cand, size=min(args.per_class, len(cand)), replace=False):
            picked.append((int(i), c))

    legend = [Patch(color=COLORS[k], label=names[k]) for k in range(1, len(names))] + \
             [Patch(color=COLORS[128], label="ignore (128)")]
    for n, (i, c) in enumerate(picked):
        img, mask = ds[i]
        present = [names[k] for k in range(len(names)) if (mask == k).any()] + (["ignore"] if (mask == 128).any() else [])
        fig, ax = plt.subplots(1, 3, figsize=(12, 4.4))
        ax[0].imshow(img, cmap="gray", vmin=0, vmax=255)
        ax[0].set_title("image")
        ax[1].imshow(np.zeros_like(img), cmap="gray", vmin=0, vmax=1)
        ax[1].imshow(colorize(mask))
        ax[1].set_title("mask")
        ax[2].imshow(img, cmap="gray", vmin=0, vmax=255)
        ax[2].imshow(colorize(mask), alpha=0.45)
        ax[2].set_title("overlay")
        for a in ax:
            a.axis("off")
        name = df.loc[i, "imagename"]
        fig.suptitle(f"[{names[c]}] {name}  {img.shape[1]}x{img.shape[0]}  present: {', '.join(present)}", fontsize=9)
        fig.legend(handles=legend, loc="lower center", ncol=5, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.06, 1, 0.95))
        fn = os.path.join(out_dir, f"sample_{n:02d}_{names[c]}.png")
        fig.savefig(fn, dpi=110)
        plt.close(fig)
        log.info("saved %s (%s)", os.path.relpath(fn, ROOT), name)


if __name__ == "__main__":
    main()
