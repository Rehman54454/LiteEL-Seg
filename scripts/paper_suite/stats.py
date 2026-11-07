"""Phase 5: the pre-registered statistics (PREREGISTRATION.md section 4), from outputs/paper_suite/test/<run>.json/.npz.

Per model: mean, sample std, 95 % t-CI over seeds; bootstrap 95 % CI over test images (1,000 resamples, numpy seed 0,
the same resample for every seed, statistic = seed-mean); per-class IoU / P / R / F1 with both CIs.
Comparisons vs final_r50: Welch and paired-by-seed t-tests, Holm-corrected within each family; TOST (margin 2.0,
Welch-type, alpha 0.05) for G2 and final_e6 vs final_r50, plus the smallest margin at which equivalence would hold.

  python scripts/paper_suite/stats.py --group main            -> outputs/paper_suite/stats/main.json
  python scripts/paper_suite/stats.py --group pvs3            (PV-S3-way models, PV-S3 metric headline)
  python scripts/paper_suite/stats.py --group csb
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from scripts.paper_suite.registry import MODELS, PS, SEEDS, run_name  # noqa: E402

MARGIN, ALPHA, N_BOOT = 2.0, 0.05, 1000


def load(key, test_dir):
    """Per-seed JSON results and per-image confusion stacks (seeds missing on disk are skipped)."""
    js, cms = [], []
    for s in SEEDS:
        p = os.path.join(test_dir, run_name(key, s))
        if os.path.exists(p + ".json"):
            js.append(json.load(open(p + ".json")))
            cms.append(np.load(p + ".npz")["confusion"].astype(np.float64))
    return js, cms


def iou_from_cm(cm, protocol):
    """Per-class IoU (K,) from a summed confusion matrix; 'pvs3' = background rows/cols removed as in their code."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm).copy()
    if protocol == "pvs3":
        tp[0] = 0.0
        lab, pred = cm.sum(1), cm[1:].sum(0)
        lab[0] = 0.0
        return tp / (np.spacing(1) + pred + lab - tp)
    with np.errstate(divide="ignore", invalid="ignore"):
        return tp / (cm.sum(0) + cm.sum(1) - tp)


def t_ci(x, level=0.95):
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return [float("nan"), float("nan")]
    h = stats.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


def bootstrap(cms, protocol, rng):
    """(N_BOOT, K) seed-mean per-class IoU over image resamples; nan-safe class means are taken later."""
    n = cms[0].shape[0]
    out = np.empty((N_BOOT, cms[0].shape[1]))
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
        out[b] = np.mean([iou_from_cm(np.tensordot(w, c, axes=1), protocol) for c in cms], axis=0)
    return 100 * out


def welch(a, b):
    r = stats.ttest_ind(a, b, equal_var=False)
    return {"t": float(r.statistic), "df": float(r.df), "p": float(r.pvalue)}


def paired(a, b):
    r = stats.ttest_rel(a, b)
    return {"t": float(r.statistic), "df": len(a) - 1, "p": float(r.pvalue), "diffs": np.round(np.subtract(a, b), 3).tolist()}


def tost_welch(a, b, margin=MARGIN):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d = a.mean() - b.mean()
    p_low = 1 - stats.t.cdf((d + margin) / se, df)
    p_high = stats.t.cdf((d - margin) / se, df)
    h = stats.t.ppf(1 - ALPHA, df) * se
    lo, hi = d - h, d + h
    return {"diff": float(d), "se": float(se), "df": float(df), "ci90": [float(lo), float(hi)], "margin": margin,
            "p_lower": float(p_low), "p_upper": float(p_high), "p_tost": float(max(p_low, p_high)),
            "equivalent": bool(max(p_low, p_high) < ALPHA), "smallest_equivalence_margin": float(max(abs(lo), abs(hi)))}


def tost_paired(a, b, margin=MARGIN):
    d = np.subtract(a, b).astype(float)
    se, df = d.std(ddof=1) / np.sqrt(len(d)), len(d) - 1
    m = d.mean()
    p_low, p_high = 1 - stats.t.cdf((m + margin) / se, df), stats.t.cdf((m - margin) / se, df)
    h = stats.t.ppf(1 - ALPHA, df) * se
    return {"diff": float(m), "ci90": [float(m - h), float(m + h)], "p_tost": float(max(p_low, p_high)),
            "equivalent": bool(max(p_low, p_high) < ALPHA), "smallest_equivalence_margin": float(max(abs(m - h), abs(m + h)))}


def holm(ps):
    """Holm-Bonferroni adjusted p-values, same order as the input."""
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj, run = np.empty_like(ps), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj.tolist()


def summarize(key, test_dir, protocol, rng):
    js, cms = load(key, test_dir)
    if not js:
        return None
    names = list(js[0]["test_all"]["iou"])
    src = (lambda j: j["test_all"]["pvs3_protocol"]) if protocol == "pvs3" else (lambda j: j["test_all"])
    head = [100 * src(j)["mIoU_4"] for j in js]
    boot = bootstrap(cms, protocol, rng)
    boot_m = np.nanmean(boot[:, 1:], axis=1)
    s = {"label": MODELS[key][0], "n": len(js), "seeds": SEEDS[:len(js)], "protocol": protocol,
         "mIoU": {"per_seed": head, "mean": float(np.mean(head)), "std": float(np.std(head, ddof=1)) if len(js) > 1 else None,
                  "t_ci95": t_ci(head), "boot_ci95": np.percentile(boot_m, [2.5, 97.5]).tolist()},
         "per_class": {}}
    for ci, c in enumerate(names):
        row = {}
        for m in ("iou", "precision", "recall") + (("f1",) if protocol == "ours" else ()):
            v = [100 * src(j)[m][c] for j in js]
            row[m] = {"per_seed": v, "mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                      "t_ci95": t_ci(v)}
        row["iou"]["boot_ci95"] = np.nanpercentile(boot[:, ci], [2.5, 97.5]).tolist()
        s["per_class"][c] = row
    if protocol == "ours":
        s["mIoU_5"] = {"per_seed": [100 * j["test_all"]["mIoU_5"] for j in js]}
        e = js[0]["efficiency"]
        s["efficiency"] = {"params_M": e["inference_params_M"], "GFLOPs_448": (e.get("at_infer_resolution") or {}).get("GFLOPs_2xMACs"),
                           "img_s_bs32_fp16": float(np.mean([(j["efficiency"].get("at_infer_resolution") or {}).get("throughput_bs32_fp16_img_per_s", np.nan) for j in js]))}
    return s


GROUPS = {"main": (["g2", "e6", "r50", "b1", "b2", "b3", "b4"], "ours", "r50"),
          "pvs3": (["e6_pvs3", "g2_pvs3", "b1_pvs3", "b2_pvs3", "b3_pvs3", "b4_pvs3"], "pvs3", None),
          "csb": (["csb_g2", "csb_e6", "csb_r50", "csb_b1", "csb_b2", "csb_b3", "csb_b4"], "ours", "csb_r50")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=list(GROUPS), required=True)
    a = ap.parse_args()
    keys, protocol, ref = GROUPS[a.group]
    test_dir = os.path.join(PS, "test")
    rng = np.random.default_rng(0)
    res = {k: s for k in keys if k in MODELS and (s := summarize(k, test_dir, protocol, rng))}
    out = {"group": a.group, "protocol": protocol, "reference": ref, "margin": MARGIN, "n_boot": N_BOOT, "models": res}
    if ref and ref in res:
        r = res[ref]["mIoU"]["per_seed"]
        others = [k for k in res if k != ref]
        tests = {k: {"welch": welch(res[k]["mIoU"]["per_seed"], r)} for k in others}
        for k in others:
            if len(res[k]["mIoU"]["per_seed"]) == len(r):
                tests[k]["paired"] = paired(res[k]["mIoU"]["per_seed"], r)
        for fam in ("welch", "paired"):
            ks = [k for k in others if fam in tests[k]]
            for k, p in zip(ks, holm([tests[k][fam]["p"] for k in ks])):
                tests[k][fam]["p_holm"] = p
        for k in [x for x in ("g2", "e6", "csb_g2", "csb_e6") if x in others]:
            tests[k]["tost_welch"] = tost_welch(res[k]["mIoU"]["per_seed"], r)
            if "paired" in tests[k]:
                tests[k]["tost_paired"] = tost_paired(res[k]["mIoU"]["per_seed"], r)
        out["tests_vs_reference"] = tests
    os.makedirs(os.path.join(PS, "stats"), exist_ok=True)
    with open(os.path.join(PS, "stats", f"{a.group}.json"), "w") as f:
        json.dump(out, f, indent=2)
    for k, s in res.items():
        m = s["mIoU"]
        print(f"{k:10s} n={s['n']} {m['mean']:.2f} ± {m['std'] or 0:.2f}  t-CI {np.round(m['t_ci95'], 2).tolist()}  "
              f"boot {np.round(m['boot_ci95'], 2).tolist()}")


if __name__ == "__main__":
    main()
