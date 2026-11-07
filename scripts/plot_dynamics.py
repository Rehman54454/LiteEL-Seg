"""Training dynamics of a run: train loss, val mIoU_4 (raw + smoothed) and per-class val IoU per epoch,
plus the best epoch under alternative monitored metrics.

  python scripts/plot_dynamics.py --run stage1_base [--window 3]
"""
import argparse
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.utils.logger import abspath  # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"crack": "#2a78d6", "contact": "#eb6834", "interconnect": "#1baf7a", "corrosion": "#eda100"}


def best_epoch(series: pd.Series, window: int):
    sm = series.rolling(window, min_periods=1).mean()
    return int(series.idxmax()), float(series.max()), int(sm.idxmax()), float(sm.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="stage1_base")
    ap.add_argument("--window", type=int, default=3)
    args = ap.parse_args()
    df = pd.read_csv(os.path.join(abspath("outputs/logs"), args.run, "metrics.csv")).set_index("epoch")
    cls = ["crack", "contact", "interconnect", "corrosion"]
    iou = df[[f"val_iou_{c}" for c in cls]]
    iou.columns = cls
    monitors = {
        "mIoU_4 (crack, contact, interconnect, corrosion)": iou.mean(1),
        "mIoU_3 without corrosion (crack, contact, interconnect)": iou[["crack", "contact", "interconnect"]].mean(1),
        "crack + contact only": iou[["crack", "contact"]].mean(1),
    }
    out = {"run": args.run, "epochs_run": int(df.index.max()), "window": args.window,
           "stopped_best_epoch": int(df["best_epoch"].iloc[-1]),
           "val_iou_std_last_30": {c: float(100 * iou[c].iloc[-30:].std()) for c in cls}, "monitors": {}}
    for name, s in monitors.items():
        e_raw, v_raw, e_sm, v_sm = best_epoch(s, args.window)
        # epoch at which patience 30 would have fired for the smoothed version of this monitor
        sm = s.rolling(args.window, min_periods=1).mean()
        best, cnt, stop = -1, 0, None
        for e, v in sm.items():
            if v > best:
                best, cnt = v, 0
            else:
                cnt += 1
                if cnt >= 30 and stop is None:
                    stop = int(e)
        out["monitors"][name] = {"best_raw_epoch": e_raw, "best_raw": 100 * v_raw, "best_smoothed_epoch": e_sm,
                                 "best_smoothed": 100 * v_sm, "would_stop_at": stop,
                                 "mIoU_4_at_best_smoothed_epoch": float(100 * iou.mean(1).loc[e_sm])}

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    for ax in axes:
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
    a = axes[0]
    a.plot(df.index, df["train_loss"], color=SERIES["crack"], lw=2, label="total (CE + Dice)")
    a.plot(df.index, df["loss_ce"], color=SERIES["contact"], lw=2, label="CE")
    a.plot(df.index, df["loss_dice"], color=SERIES["interconnect"], lw=2, label="Dice")
    a.set_ylabel("train loss", color=INK)
    a.legend(frameon=False)
    a.set_title(f"{args.run}: training dynamics", color=INK, loc="left")
    a = axes[1]
    raw = 100 * df["val_mIoU_4"]
    a.plot(df.index, raw, color=SERIES["crack"], lw=1, alpha=0.45, label="val mIoU_4 (raw)")
    a.plot(df.index, raw.rolling(args.window, min_periods=1).mean(), color=SERIES["crack"], lw=2,
           label=f"val mIoU_4 (mean of last {args.window})")
    m3 = 100 * monitors["mIoU_3 without corrosion (crack, contact, interconnect)"]
    a.plot(df.index, m3.rolling(args.window, min_periods=1).mean(), color=SERIES["contact"], lw=2,
           label="val mean(crack, contact, interconnect), smoothed")
    be = out["stopped_best_epoch"]
    a.axvline(be, color=MUTED, lw=1, ls="--")
    a.annotate(f"best.pt (epoch {be})", (be, a.get_ylim()[1]), xytext=(4, -12), textcoords="offset points",
               color=MUTED, fontsize=9)
    a.set_ylabel("IoU (%)", color=INK)
    a.legend(frameon=False, fontsize=9)
    a = axes[2]
    for c in cls:
        a.plot(df.index, 100 * iou[c], color=SERIES[c], lw=2 if c != "corrosion" else 1.2, label=c)
    a.set_ylabel("val IoU per class (%)", color=INK)
    a.set_xlabel("epoch", color=INK)
    a.legend(frameon=False, ncol=4, fontsize=9)
    fig.tight_layout()
    fig_dir = os.path.join(abspath("outputs/figures"), "diagnosis")
    os.makedirs(fig_dir, exist_ok=True)
    path = os.path.join(fig_dir, f"dynamics_{args.run}.png")
    fig.savefig(path, dpi=110, facecolor="#fcfcfb")
    with open(os.path.join(abspath("outputs/logs"), args.run, "dynamics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("figure:", path)


if __name__ == "__main__":
    main()
