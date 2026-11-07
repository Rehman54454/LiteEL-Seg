"""Phase 7: paper figures (PNG 300 dpi + PDF) -> outputs/paper_suite/figures/.

  python scripts/paper_suite/figures.py --only 1 2 3 4 5 6 7 8

1 protocol illustration (PV-S3-way model vs ours on the same cell, background false positives highlighted)
2 qualitative grid: image | GT | G2 | final_r50 | best baseline, 2 cells per class, seeded draw (seed 0)
3 failure cases by a fixed rule on G2 seed-42 per-image results (no hand picking):
  interconnect = the 2 test cells with interconnect GT and the lowest interconnect IoU;
  small-spot corrosion = the 2 cells with corrosion GT below the median corrosion area and the lowest corrosion recall
4 row-normalised confusion matrices (5 seeds summed) of G2 and final_r50
5 mIoU_4 vs GFLOPs@448 (log x), error bars = 95 % t-CI over seeds
6 training curves (val mIoU_4, train loss; mean and range over 5 seeds) of G2 and final_r50
7 architecture diagram of G2 (vector)
8 2x2 ablation (output stride x LightASPP, seeds 42-44 as in the original ablation) and the ablation path
Cells use the seed-42 models; figures 1-3 need the GPU, the rest only read result files.
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from scripts.paper_suite.registry import MODELS, PS, SEEDS, checkpoint, overrides, run_name  # noqa: E402
from scripts.paper_suite.stats import iou_from_cm  # noqa: E402

OUT = os.path.join(PS, "figures")
CLASSES = ["background", "crack", "contact", "interconnect", "corrosion"]
COL = ["#000000", "#D55E00", "#0072B2", "#009E73", "#E69F00"]  # Okabe-Ito
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def overlay(gray, mask, alpha=0.55):
    g = gray.astype(np.float32)
    g = (g - g.min()) / max(g.max() - g.min(), 1)  # same contrast stretch as imshow(cmap="gray") on the raw image
    rgb = np.repeat(g[..., None], 3, -1)
    for c in range(1, 5):
        col = np.array(matplotlib.colors.to_rgb(COL[c]))
        rgb[mask == c] = (1 - alpha) * rgb[mask == c] + alpha * col
    rgb[mask == 128] = 0.5 * rgb[mask == 128] + 0.5 * np.array([0.6, 0.6, 0.6])
    return rgb


class Predictor:
    """Seed-42 model of a registry key; predicts test cells at the model's own inference setting."""

    def __init__(self, key):
        import torch
        from src.data.dataset import build_dataset
        from src.engine.evaluator import AMP_DTYPES, load_ema_model
        from src.utils.config import load_train_config
        self.torch = torch
        self.cfg = load_train_config(MODELS[key][1], ["train.deterministic=false", "train.num_workers=0"] + overrides(key, 42))
        self.model, _ = load_ema_model(self.cfg, checkpoint(key, 42))
        self.ds = build_dataset(self.cfg, "test", eval_mode="native")
        self.amp = AMP_DTYPES[self.cfg["train"]["amp_dtype"]]

    def index(self, image):
        return int(np.flatnonzero(self.ds.df["imagename"].to_numpy() == image)[0])

    def __call__(self, image):
        from src.engine.evaluator import _predict
        i = self.index(image)
        x, _ = self.ds[i]
        gray, mask = self.ds.load_raw(i)
        with self.torch.no_grad():
            p = _predict(self.model, x[None].cuda(), self.amp, False, None, self.cfg["eval"].get("infer_short"))[0]
        p = p.cpu().numpy().astype(np.uint8)
        if p.shape != mask.shape:  # the PV-S3-way configs evaluate at their own resolution; nearest keeps labels intact
            p = np.array(Image.fromarray(p).resize(mask.shape[::-1], Image.NEAREST))
        return gray, mask, p


def per_image_scores(mask, pred):
    from src.metrics.segmentation_metrics import ConfusionMatrix
    cm = ConfusionMatrix(5)
    cm.update(pred, mask)
    r = cm.compute()
    return 100 * r["mIoU_4"], 100 * r["pvs3"]["mIoU_4"]


def fig1():
    """Seeded draw (seed 0) of one cell in PV-S3 eval list ∩ official test (unseen by both models) with >= 2 defect classes."""
    pv = pd.read_csv(os.path.join(ROOT, "data_splits", "pvs3", "test.csv"))
    te = pd.read_csv(os.path.join(ROOT, "data_splits", "ucf_el", "test.csv"))
    cand = te[te["imagename"].isin(set(pv["imagename"])) & ((te[[f"px_{c}" for c in range(1, 5)]] > 0).sum(1) >= 2)]
    image = cand.sample(1, random_state=0)["imagename"].iloc[0]
    rows = [("PV-S3 way (e7)", Predictor("e6_pvs3")), ("Ours: G2", Predictor("g2"))]
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.4))
    gray, mask, _ = rows[1][1](image)
    ax[0].imshow(gray, cmap="gray")
    ax[0].set_title(f"EL image\n{image[:-4]}")
    ax[1].imshow(overlay(gray, mask))
    ax[1].set_title("Ground truth")
    for j, (title, pr) in enumerate(rows):
        g, m, p = pr(image)
        o = overlay(g, p)
        fp = (m == 0) & (p > 0)
        o[fp] = [1.0, 0.0, 1.0]
        ours, pvs3 = per_image_scores(m, p)
        ax[2 + j].imshow(o)
        ax[2 + j].set_title(f"{title}\nours {ours:.1f}\nPV-S3 metric {pvs3:.1f}")
    for a in ax:
        a.axis("off")
    fig.legend(handles=[Patch(color=COL[c], label=CLASSES[c]) for c in range(1, 5)] + [Patch(color="#FF00FF", label="defect predicted on background (FP)")],
               loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.08))
    save(fig, "fig1_protocol_illustration")


def fig2(best):
    te = pd.read_csv(os.path.join(ROOT, "data_splits", "ucf_el", "test.csv"))
    picks = [(c, im) for c in range(1, 5) for im in te[te[f"px_{c}"] > 0].sample(2, random_state=0)["imagename"]]
    cols = [("G2 (ours)", "g2"), ("DeepLabV3+-R50", "r50"), (MODELS[best][0], best)]
    preds = {k: Predictor(k) for _, k in cols}
    fig, ax = plt.subplots(len(picks), 5, figsize=(7.2, 1.45 * len(picks)))
    for r, (c, im) in enumerate(picks):
        gray, mask, _ = preds["g2"](im)
        ax[r, 0].imshow(gray, cmap="gray")
        ax[r, 1].imshow(overlay(gray, mask))
        ax[r, 0].set_ylabel(f"{CLASSES[c]}\n{im[:-4]}", fontsize=6)
        for j, (_, k) in enumerate(cols):
            ax[r, 2 + j].imshow(overlay(*preds[k](im)[::2]))
    for j, t in enumerate(["EL image", "Ground truth"] + [t.replace(" ", "\n", 1) for t, _ in cols]):  # 2 lines: long names overlap
        ax[0, j].set_title(t)
    for a in ax.ravel():
        a.set_xticks([]), a.set_yticks([])
    fig.legend(handles=[Patch(color=COL[c], label=CLASSES[c]) for c in range(1, 5)], loc="lower center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, -0.01))
    save(fig, "fig2_qualitative")
    pd.DataFrame(picks, columns=["class", "imagename"]).to_csv(os.path.join(OUT, "fig2_cells.csv"), index=False)


def fig3():
    te = pd.read_csv(os.path.join(ROOT, "data_splits", "ucf_el", "test.csv"))
    cm = np.load(os.path.join(PS, "test", run_name("g2", 42) + ".npz"))["confusion"].astype(float)
    tp = cm[:, np.arange(5), np.arange(5)]
    gt, pr = cm.sum(2), cm.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou, rec = tp / (gt + pr - tp), tp / gt
    inter = te.index[te["px_3"] > 0]
    inter = sorted(inter, key=lambda i: (iou[i, 3], -te.at[i, "px_3"]))[:2]
    cor = te[te["px_4"] > 0]
    small = cor.index[cor["px_4"] < cor["px_4"].median()]
    small = sorted(small, key=lambda i: (rec[i, 4], te.at[i, "px_4"]))[:2]
    picks = [("interconnect", i) for i in inter] + [("small-spot corrosion", i) for i in small]
    pr_g2, pr_r50 = Predictor("g2"), Predictor("r50")
    fig, ax = plt.subplots(len(picks), 4, figsize=(6.0, 1.5 * len(picks)))
    for r, (kind, i) in enumerate(picks):
        im = te.at[i, "imagename"]
        gray, mask, p = pr_g2(im)
        ax[r, 0].imshow(gray, cmap="gray")
        ax[r, 0].set_ylabel(f"{kind}\n{im[:-4]}", fontsize=6)
        ax[r, 1].imshow(overlay(gray, mask))
        ax[r, 2].imshow(overlay(gray, p))
        ax[r, 3].imshow(overlay(gray, pr_r50(im)[2]))
    for j, t in enumerate(["EL image", "Ground truth", "G2 (ours)", "DeepLabV3+-R50"]):
        ax[0, j].set_title(t)
    for a in ax.ravel():
        a.set_xticks([]), a.set_yticks([])
    save(fig, "fig3_failure_cases")
    pd.DataFrame([(k, te.at[i, "imagename"], float(iou[i, 3]), float(rec[i, 4])) for k, i in picks],
                 columns=["kind", "imagename", "g2_inter_iou", "g2_corr_recall"]).to_csv(os.path.join(OUT, "fig3_cells.csv"), index=False)


def fig4():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for a, (k, t) in zip(ax, [("g2", "G2 (ours)"), ("r50", "DeepLabV3+-R50")]):
        cm = sum(np.array(json.load(open(os.path.join(PS, "test", run_name(k, s) + ".json")))["test_all"]["confusion_matrix"], float)
                 for s in SEEDS)
        n = cm / cm.sum(1, keepdims=True)
        a.imshow(n, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                a.text(j, i, f"{100 * n[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color="white" if n[i, j] > 0.6 else "black")
        a.set_xticks(range(5), [c[:5] for c in CLASSES], rotation=45)
        a.set_yticks(range(5), [c[:5] for c in CLASSES])
        a.set_xlabel("predicted")
        a.set_ylabel("ground truth")
        a.set_title(f"{t} (5 seeds, row %)")
    save(fig, "fig4_confusion_matrices")


def fig5():
    st = json.load(open(os.path.join(PS, "stats", "main.json")))["models"]
    ef = json.load(open(os.path.join(PS, "efficiency", "efficiency.json")))
    fig, a = plt.subplots(figsize=(4.6, 3.2))
    for k, s in st.items():
        g = ef[k]["GFLOPs_448_thop"]
        m, (lo, hi) = s["mIoU"]["mean"], s["mIoU"]["t_ci95"]
        ours = k in ("g2", "e6")
        a.errorbar(g, m, yerr=[[m - lo], [hi - m]], fmt="o" if ours else "s", color="#D55E00" if ours else "#4D4D4D",
                   ms=6 if ours else 5, capsize=2.5, lw=1)
        if k == "b1":  # B1, G2 and final_e6 sit close together: B1's label goes to the empty top-left with a leader
            a.annotate(s["label"], (g, m), xytext=(2.05, 55.0), fontsize=6.5,
                       arrowprops=dict(arrowstyle="-", color="#4D4D4D", lw=0.5))
            continue
        off = (6, -10) if k == "g2" else (5, 4)
        a.annotate(s["label"], (g, m), textcoords="offset points", xytext=off, fontsize=6.5)
    a.set_xscale("log")
    ticks = [2, 3, 5, 10, 20, 50]
    a.set_xticks(ticks)
    a.set_xticklabels([str(t) for t in ticks])
    a.minorticks_off()
    a.set_xlabel("GFLOPs at 448 × 448 (log scale)")
    a.set_ylabel("test mIoU$_4$ (%)  ± 95 % CI, 5 seeds")
    a.grid(alpha=0.3, which="both")
    save(fig, "fig5_accuracy_vs_gflops")


def curves(key):
    out = []
    for s in SEEDS:
        old = os.path.join(ROOT, "outputs", "logs", run_name(key, s), "metrics.csv")
        new = os.path.join(PS, "logs", run_name(key, s), "metrics.csv")
        out.append(pd.read_csv(old if s in MODELS[key][3] else new).drop_duplicates("epoch", keep="last"))
    return out


def fig6():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for k, t, c in [("g2", "G2 (ours)", "#D55E00"), ("r50", "DeepLabV3+-R50", "#0072B2")]:
        cs = curves(k)
        for a, col, sc in [(ax[0], "val_mIoU_4", 100), (ax[1], "train_loss", 1)]:
            v = np.stack([d[col].to_numpy()[:100] * sc for d in cs])
            e = cs[0]["epoch"].to_numpy()[:100]
            a.plot(e, v.mean(0), color=c, lw=1.2, label=t)
            a.fill_between(e, v.min(0), v.max(0), color=c, alpha=0.2, lw=0)
    ax[0].set_ylabel("val mIoU$_4$ (%)")
    ax[1].set_ylabel("training loss")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    ax[0].legend(frameon=False)
    save(fig, "fig6_training_curves")


def box(a, x, y, w, h, text, fc, fs=6):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#333333", lw=0.8))
    a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(a, p, q, **kw):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#333333", **kw))


def fig7():
    fig, a = plt.subplots(figsize=(7.2, 3.4))
    a.set_xlim(0, 16)
    a.set_ylim(0, 7.2)
    a.axis("off")
    enc, dec, ctx, head = "#DCEAF7", "#FBE3D6", "#E2F0D9", "#EDE4F2"
    box(a, 0.1, 3.0, 1.3, 1.0, "input\n3×H×W", "#FFFFFF")
    stages = [("stage 1\nstride 4 · 24 ch", 5.6), ("stage 2\nstride 8 · 40 ch", 4.3), ("stage 3\nstride 16 · 112 ch", 3.0),
              ("stage 4, dilated\nstride 16 · 960 ch", 1.7)]
    a.text(2.9, 6.85, "MobileNetV3-Large encoder\n(output stride 16)", ha="center", fontsize=7, weight="bold")
    for i, (t, y) in enumerate(stages):
        box(a, 1.9, y, 2.0, 0.95, t, enc, 5.5)
        if i:
            arrow(a, (2.9, stages[i - 1][1]), (2.9, y + 0.95))
    arrow(a, (1.4, 3.5), (1.9, 6.05))
    box(a, 4.3, 0.3, 3.6, 2.5, "LightASPP\n1×1 conv\nDW-sep 3×3, r = 6, 12, 18\nimage pooling\n5 × 64 ch → 1×1 → 128 ch", ctx, 5.5)
    arrow(a, (3.9, 2.15), (4.3, 1.9))
    lat = [("lateral 1×1 → 48 ch", 5.6), ("lateral 1×1 → 64 ch", 4.3), ("lateral 1×1 → 96 ch", 3.0)]
    for t, y in lat:
        box(a, 4.3, y + 0.15, 2.7, 0.65, t, dec, 5.5)
        arrow(a, (3.9, y + 0.47), (4.3, y + 0.47))
    a.text(9.75, 6.85, "lightweight decoder", ha="center", fontsize=7, weight="bold")
    ups = [("concat @ 1/16\n1×1 → 96 ch\nDW-sep refine", 3.0), ("↑2, concat @ 1/8\n1×1 → 64 ch\nDW-sep refine", 4.3),
           ("↑2, concat @ 1/4\n1×1 → 48 ch\nDW-sep refine", 5.6)]
    for i, (t, y) in enumerate(ups):
        box(a, 8.4, y, 2.7, 0.95, t, dec, 5.5)
        arrow(a, (7.0, y + 0.47), (8.4, y + 0.47))
        if i:
            arrow(a, (9.75, ups[i - 1][1] + 0.95), (9.75, y))
    arrow(a, (7.9, 1.6), (9.75, 3.0), connectionstyle="arc3,rad=0.25")
    box(a, 11.6, 5.6, 2.2, 0.95, "seg head\nDW 3×3 + 1×1\n1×1 → 5 classes", head, 5.5)
    arrow(a, (11.1, 6.07), (11.6, 6.07))
    box(a, 14.3, 5.6, 1.6, 0.95, "↑4 bilinear\n5 × H × W", "#FFFFFF", 5.5)
    arrow(a, (13.8, 6.07), (14.3, 6.07))
    a.text(13.1, 2.2, "LiteEL-Seg G2\n3.43 M parameters\n3.85 GFLOPs @ 448²", ha="center", fontsize=7)
    save(fig, "fig7_architecture")


def miou_files(paths):
    return [100 * json.load(open(os.path.join(ROOT, p)))["test_all"]["mIoU_4"] for p in paths]


def fig8():
    L = "outputs/logs"
    cells = {("32", "no"): [f"{L}/final_e6{s}/test_results_last.json" for s in ("", "_s43", "_s44")],
             ("32", "yes"): [f"{L}/aspp/test/mnv3_aspp{s}.json" for s in ("", "_s43", "_s44")],
             ("16", "no"): [f"{L}/g2final/test/mnv3_os16{s}.json" for s in ("", "_s43", "_s44")],
             ("16", "yes"): [f"{L}/aspp/test/mnv3_os16_aspp{s}.json" for s in ("", "_s43", "_s44")]}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1, 1.6]})
    for j, os_ in enumerate(("32", "16")):
        for i, asp in enumerate(("no", "yes")):
            v = miou_files(cells[(os_, asp)])
            x = j + (i - 0.5) * 0.35
            ax[0].bar(x, np.mean(v), 0.33, yerr=np.std(v, ddof=1), capsize=2, color=["#BBBBBB", "#D55E00"][i],
                      label=["plain lateral", "+ LightASPP"][i] if j == 0 else None)
            ax[0].scatter([x] * 3, v, s=6, color="black", zorder=3)
    ax[0].set_xticks([0, 1], ["output stride 32", "output stride 16"])
    ax[0].set_ylim(44, 57)
    ax[0].set_ylabel("test mIoU$_4$ (%), seeds 42-44")
    ax[0].legend(frameon=False, fontsize=6.5)
    ax[0].set_title("2 × 2 ablation")
    path = [("stage1_base_v2", [f"{L}/stage1_base_v2/test_results_last.json"]), ("E1 weights+OHEM", [f"{L}/e1_lowweight/test_results_last.json"]),
            ("E2 448 px", [f"{L}/e2_res448/test_results_last.json"]), ("E6 MNv3-L + cap 10×", cells[("32", "no")]),
            ("G2 OS16 + LightASPP", cells[("16", "yes")])]
    for i, (t, ps) in enumerate(path):
        v = miou_files(ps)
        sd = np.std(v, ddof=1) if len(v) > 1 else 0.0
        ax[1].bar(i, np.mean(v), 0.6, yerr=sd, capsize=2, color="#D55E00" if i == 4 else "#7F7F7F")
        ax[1].text(i, np.mean(v) + sd + 0.4, f"{np.mean(v):.1f}" + (f" (n={len(v)})" if len(v) > 1 else ""), ha="center", fontsize=6)
    ax[1].set_xticks(range(len(path)), [t for t, _ in path], rotation=20, ha="right", fontsize=6.5)
    ax[1].set_ylim(35, 58)
    ax[1].set_title("ablation path (single runs unless n given)")
    save(fig, "fig8_ablation")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", type=int, default=list(range(1, 9)))
    a = ap.parse_args()
    sel = json.load(open(os.path.join(PS, "selection.json")))["best_two"] if os.path.exists(os.path.join(PS, "selection.json")) else ["b1"]
    fns = {1: fig1, 2: lambda: fig2(sel[0]), 3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7, 8: fig8}
    for k in a.only:
        fns[k]()


if __name__ == "__main__":
    main()
