"""Phase 8: paper tables T1-T8 as Markdown and LaTeX (booktabs) -> outputs/paper_suite/tables/T<k>_<name>.{md,tex}.
Reads only result files (stats/*.json, efficiency/efficiency.json, test/*.json, existing logs, split summaries).

  python scripts/paper_suite/tables.py
"""
import ast
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from scripts.paper_suite.registry import MODELS, PS, SEEDS, run_name  # noqa: E402

OUT = os.path.join(PS, "tables")
C4 = ["crack", "contact", "interconnect", "corrosion"]


FROM_RESULTS = False  # --from-results: read the files shipped in results/ (and data_splits/, docs/) instead of outputs/
REMAP = [(r"^outputs/paper_suite/stats/(.+)$", r"results/stats/\1"),
         (r"^outputs/paper_suite/efficiency/efficiency\.json$", "results/efficiency.json"),
         (r"^outputs/paper_suite/test/(.+)\.json$", r"results/per_run/\1/test_paper_suite.json"),
         (r"^outputs/paper_suite/errata/(.+)$", r"results/errata/\1"),
         (r"^outputs/paper_suite/EXISTING_RESULTS\.md$", "docs/EXISTING_RESULTS.md"),
         (r"^outputs/paper_suite/pvs3_official/run\.log$", "results/pvs3_official/final_evaluation.txt"),
         (r"^outputs/logs/protocol_comparison\.json$", "results/dev/protocol_comparison.json"),
         (r"^outputs/logs/([^/]+)/test/(.+)\.json$", r"results/per_run/\2/test_\1.json"),
         (r"^outputs/logs/([^/]+)/([^/]+\.json)$", r"results/per_run/\1/\2")]


def rp(p):
    """Absolute path of a result file; with --from-results the outputs/ layout is mapped onto results/."""
    p = p if os.path.isabs(p) else os.path.join(ROOT, p)
    if not FROM_RESULTS:
        return p
    rel = os.path.relpath(p, ROOT).replace("\\", "/")
    for a, b in REMAP:
        if re.match(a, rel):
            return os.path.join(ROOT, re.sub(a, b, rel))
    return p


def jl(p):
    p = rp(p)
    return json.load(open(p)) if os.path.exists(p) else None


def tex_escape(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("±", r"$\pm$"),
                 ("×", r"$\times$"), ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("−", "--"), ("→", r"$\rightarrow$"), ("Δ", r"$\Delta$"),
                 ("∩", r"$\cap$"), ("²", r"$^2$"), ("–", "--")]:
        s = s.replace(a, b)
    return re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)


def write(name, title, header, rows, notes=""):
    os.makedirs(OUT, exist_ok=True)
    md = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    if notes:
        md += ["", notes]
    with open(os.path.join(OUT, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    tex = [r"\begin{table*}[t]", r"\centering", r"\small", rf"\caption{{{tex_escape(title)}}}", rf"\label{{tab:{name.lower()}}}",
           r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{" + "l" + "c" * (len(header) - 1) + "}", r"\toprule",
           " & ".join(tex_escape(h) for h in header) + r" \\", r"\midrule"]
    tex += [" & ".join(tex_escape(c) for c in r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}}"]
    if notes:
        tex.append(r"\par\smallskip\footnotesize " + tex_escape(notes))
    tex.append(r"\end{table*}")
    with open(os.path.join(OUT, f"{name}.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")
    print("wrote", name)


def pm(m, s, nd=2):
    return f"{m:.{nd}f}" if s is None else f"{m:.{nd}f} ± {s:.{nd}f}"


def fp(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def t1():
    rows = []
    sets = [("UCF-EL official (ours)", jl("data_splits/ucf_el/split_summary.json"), ["train", "val", "test"],
             ["background", "crack", "contact", "interconnect", "corrosion"]),
            ("UCF-EL, PV-S3 lists ∩ UCF masks", jl("data_splits/pvs3/split_summary.json"), ["train", "val"], None),
            ("CSB dataset_20221008", jl("data_splits/csb/split_summary.json"), ["train", "val", "test"],
             ["background", "crack", "gridline", "inactive"])]
    for name, s, splits, cls in sets:
        if not s:
            continue
        for sp in splits:
            d = s.get(sp, {})
            if cls and "pixel_pct" in d:
                px = "; ".join(f"{c} {d['pixel_pct'][c]:.3f}" for c in cls[1:])
                im = "; ".join(f"{c} {d['images_with_class'][c]}" for c in cls[1:])
                n = d["images"]
            else:
                n = d.get("with_mask", "")
                px = "–"
                im = "; ".join(f"{C4[int(k) - 1]} {v}" for k, v in d.get("images_with_class", {}).items())
            rows.append([name, sp, n, px, im])
    write("T1_dataset_statistics", "Dataset statistics: images and pixel share (%) of each defect class per split",
          ["Dataset", "Split", "Images", "Pixel share of defect classes (%)", "Images containing the class"], rows,
          "UCF-EL val is a module-disjoint 10 % hold-out of the official training split; the official test split is used only for "
          "the single evaluation per phase. CSB train includes the dataset's own flip / mirror / rotate copies (553 originals).")


def pvs3_official():
    log = rp(os.path.join(PS, "pvs3_official", "run.log"))
    if not os.path.exists(log):
        return None
    txt = open(log, encoding="utf-8", errors="ignore").read()
    m = re.findall(r"Class_IoU\s*:\s*(\{[^}]*\})", txt)
    if not m:
        return None
    iou = {int(k): float(v) for k, v in ast.literal_eval(m[-1]).items()}
    return {"iou": [100 * iou[c] for c in (1, 2, 3, 4)], "mIoU_4": 100 * float(np.mean([iou[c] for c in (1, 2, 3, 4)]))}


def t2_t3():
    st = (jl(os.path.join(PS, "stats", "pvs3.json")) or {}).get("models", {})
    rows = [["PV-S3 paper: DeepLabV3+ FSL (published)", "1", "70.84", "88.4 / 52.9 / 59.7 / 82.4", "PV-S3 val (their masks)"],
            ["PV-S3 paper: PV-S3 SSL, 100 % labels (published)", "1", "74.75", "91.8 / 58.3 / 53.9 / 95.3", "PV-S3 val (their masks)"]]
    off = pvs3_official()
    if off:
        rows.append(["Official PV-S3 code, all labels, unsup. weight 0 (this work)", "1", f"{off['mIoU_4']:.2f}",
                     " / ".join(f"{v:.1f}" for v in off["iou"]), "PV-S3 val ∩ UCF masks (2,202)"])
    pc = jl("outputs/logs/protocol_comparison.json")
    if pc:
        r = pc["pvs3_repro_r50_last_ep30"]["sets"]["pvs3_val/native"]
        rows.append(["DeepLabV3+-R50, our re-implementation of their recipe", "1", f"{100 * r['pvs3']['mIoU_4']:.2f}",
                     " / ".join(f"{100 * r['pvs3']['iou'][c]:.1f}" for c in C4), "PV-S3 val ∩ UCF masks (2,202)"])
    for k, s in st.items():
        rows.append([s["label"], str(s["n"]), pm(s["mIoU"]["mean"], s["mIoU"]["std"]),
                     " / ".join(f"{s['per_class'][c]['iou']['mean']:.1f}" for c in C4), "PV-S3 val ∩ UCF masks (2,202)"])
    write("T2_pvs3_protocol", "PV-S3 protocol (background excluded from loss and metric): published numbers and models trained the PV-S3 way",
          ["Model", "n", "PV-S3 mIoU_4", "crack / contact / interconnect / corrosion IoU", "Evaluated on"], rows,
          "Mean ± sample std over seeds. Under this protocol a defect predicted on background is never a false positive; "
          "these numbers are not comparable with Table 4.")
    rows3 = []
    for k, s in st.items():
        ours = [100 * jl(os.path.join(PS, "test", run_name(k, sd) + ".json"))["test_all"]["mIoU_4"] for sd in SEEDS[:s["n"]]]
        rows3.append([s["label"], "PV-S3 way", "PV-S3 list (2,202)", pm(s["mIoU"]["mean"], s["mIoU"]["std"]), pm(np.mean(ours), np.std(ours, ddof=1))])
    sm = (jl(os.path.join(PS, "stats", "main.json")) or {}).get("models", {})
    for k in ("g2", "e6", "r50"):
        if k in sm:
            pv = [100 * jl(os.path.join(PS, "test", run_name(k, sd) + ".json"))["test_all"]["pvs3_protocol"]["mIoU_4"] for sd in SEEDS]
            rows3.append([sm[k]["label"], "final recipe (ours)", "official test (2,289)", pm(np.mean(pv), np.std(pv, ddof=1)),
                          pm(sm[k]["mIoU"]["mean"], sm[k]["mIoU"]["std"])])
    write("T3_both_protocols", "The same predictions scored under both protocols",
          ["Model", "Training", "Evaluated on", "PV-S3 metric mIoU_4", "Our metric mIoU_4 (background counted)"], rows3,
          "Models trained with background ignored score high under the PV-S3 metric but label almost every pixel as a defect, "
          "which only the protocol that counts background reveals.")


def t4_t5():
    S = jl(os.path.join(PS, "stats", "main.json"))
    E = jl(os.path.join(PS, "efficiency", "efficiency.json")) or {}
    if not S:
        return
    ref = S["models"]["r50"]
    rows = []
    for k, s in S["models"].items():
        e, m = E.get(k, {}), s["mIoU"]
        rows.append([("**" + s["label"] + "**") if k == "g2" else s["label"], f"{e.get('params_M', s['efficiency']['params_M']):.2f}",
                     f"{e.get('GFLOPs_448_thop', s['efficiency']['GFLOPs_448']):.2f}",
                     f"{ref['efficiency']['GFLOPs_448'] / s['efficiency']['GFLOPs_448']:.1f}×",
                     f"{e['cpu_latency_bs1_ort_ms']:.1f}" if e else "–", f"{e['gpu_latency_bs1_fp16_ms']:.2f}" if e else "–",
                     f"{e['gpu_throughput_bs32_fp16_img_s']:.0f}" if e else "–",
                     f"{pm(m['mean'], m['std'])} [{m['t_ci95'][0]:.1f}, {m['t_ci95'][1]:.1f}]"]
                    + [f"{s['per_class'][c]['iou']['mean']:.1f}" for c in C4])
    write("T4_main_comparison", "Main comparison on the official UCF-EL test split (our protocol, final recipe for every model, 5 seeds)",
          ["Model", "Params (M)", "GFLOPs @448", "R50 / model", "CPU ms (ORT, bs 1)", "GPU ms (fp16, bs 1)", "img/s (bs 32, fp16)",
           "mIoU_4 ± std [95 % CI]", "crack", "contact", "interconnect", "corrosion"], rows,
          "GFLOPs = 2 × MACs counted with thop at 1×3×448×448. CPU: AMD Ryzen 7 7700, ONNX Runtime, all cores; GPU: RTX 5060 Ti. "
          "Per-class columns are IoU (%), seed means; seed std, t-CIs and image-bootstrap CIs are in stats/main.json.")
    T = S.get("tests_vs_reference", {})
    rows = []
    for k, t in T.items():
        w, p = t["welch"], t.get("paired")
        row = [S["models"][k]["label"], f"{S['models'][k]['mIoU']['mean'] - ref['mIoU']['mean']:+.2f}",
               f"t={w['t']:.2f}, df={w['df']:.1f}, p={fp(w['p'])}", fp(w["p_holm"]),
               f"t={p['t']:.2f}, p={fp(p['p'])}" if p else "–", fp(p["p_holm"]) if p else "–"]
        tw = t.get("tost_welch")
        row += [f"[{tw['ci90'][0]:.2f}, {tw['ci90'][1]:.2f}], p={fp(tw['p_tost'])}, ±{tw['smallest_equivalence_margin']:.2f}" if tw else "–"]
        rows.append(row)
    write("T5_statistical_tests", "Statistical tests against DeepLabV3+-R50 (test mIoU_4, 5 seeds per model)",
          ["Model", "Δ mean", "Welch", "Welch p (Holm)", "Paired by seed", "Paired p (Holm)",
           "TOST ±2.0: 90 % CI of Δ, p, smallest equivalence margin"], rows,
          "Holm–Bonferroni correction within each family (Welch, paired) across all models in the table. TOST is pre-registered "
          "for G2 and final_e6 only (margin ±2.0 mIoU_4 points, Welch–Satterthwaite df).")


def mean3(paths):
    v = [100 * jl(p)["test_all"]["mIoU_4"] for p in paths if jl(p)]
    return (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else None, len(v)) if v else None


def t6():
    L = "outputs/logs"
    s3 = ("", "_s43", "_s44")
    items = [
        ("Path", "stage1_base_v2 (MNv4-S, 299 px)", [f"{L}/stage1_base_v2/test_results_last.json"]),
        ("Path", "E1: inverse-sqrt weights capped 3× + background OHEM", [f"{L}/e1_lowweight/test_results_last.json"]),
        ("Path", "E2: resolution 448", [f"{L}/e2_res448/test_results_last.json"]),
        ("Path", "E6 = final_e6: MobileNetV3-L + rare-class cap 10×", [f"{L}/final_e6{s}/test_results_last.json" for s in s3]),
        ("Path", "G2: + output stride 16 + LightASPP-64", [f"{L}/aspp/test/mnv3_os16_aspp{s}.json" for s in s3]),
        ("2×2", "OS 32, plain lateral (final_e6)", [f"{L}/final_e6{s}/test_results_last.json" for s in s3]),
        ("2×2", "OS 32 + LightASPP (G1)", [f"{L}/aspp/test/mnv3_aspp{s}.json" for s in s3]),
        ("2×2", "OS 16, plain lateral (mnv3_os16)", [f"{L}/g2final/test/mnv3_os16{s}.json" for s in s3]),
        ("2×2", "OS 16 + LightASPP (G2)", [f"{L}/aspp/test/mnv3_os16_aspp{s}.json" for s in s3]),
        ("Negative", "E5: cap 10× on MNv4-S", [f"{L}/e5_small448_rarefix/test_results_last.json"]),
        ("Negative", "E3: MobileNetV4-M encoder", [f"{L}/e3_medium/test_results_last.json"]),
        ("Negative", "E4: extra losses", [f"{L}/e4_losses/test_results_last.json"]),
        ("Negative", "E8: knowledge distillation from R50", [f"{L}/e8_kd{s}/test_results_last.json" for s in s3]),
        ("Negative", "E9: context block", [f"{L}/e9_context/test_results_last.json"]),
        ("Negative", "EfficientNet-B1 encoder (s43 re-evaluated at epoch 100)",
         [f"{L}/bigger/test/eff_b1.json", "outputs/paper_suite/errata/eff_b1_s43_last.json", f"{L}/aspp/test/eff_b1_s44.json"]),
        ("Negative", "MobileNetV3-L, wide decoder", [f"{L}/bigger/test/mnv3_wide.json"]),
        ("Negative", "G2 + ASPP 128 (H1)", [f"{L}/tweak/test/g2_aspp128{s}.json" for s in s3]),
        ("Negative", "G2 + stride-8 coordinate attention (H2)", [f"{L}/tweak/test/g2_skipatt{s}.json" for s in s3]),
        ("Negative", "G2 + both (H3)", [f"{L}/tweak/test/g2_aspp128_skipatt{s}.json" for s in s3]),
        ("Negative", "final_e6 + Lovász fine-tune", [f"{L}/push55/test/lovasz_ft.json"]),
        ("Negative", "final_e6, 200 epochs", [f"{L}/push55/test/long200.json"]),
        ("Negative", "final_e6, interconnect cap 20×", [f"{L}/push55/test/inter_cap20.json"]),
        ("Negative", "final_e6 greedy weight soup", [f"{L}/push55/test/A1_soup_greedy.json"]),
        ("Negative", "final_e6 uniform weight soup", [f"{L}/push55/test/A1_soup_uniform.json"]),
    ]
    rows = []
    for g, t, ps in items:
        r = mean3(ps)
        if r:
            rows.append([g, t, r[2], pm(r[0], r[1])])
    write("T6_ablation", "Ablation on the official UCF-EL test split (our protocol, mIoU_4)", ["Group", "Variant", "n seeds", "mIoU_4"], rows,
          "Ablation rows use the seeds available from the development phase (42-44); the main comparison (Table 4) uses 5 seeds.")


def t7():
    S = jl(os.path.join(PS, "stats", "csb.json"))
    if not S:
        return
    T = S.get("tests_vs_reference", {})
    rows = []
    for k, s in S["models"].items():
        js = [jl(os.path.join(PS, "test", run_name(k, sd) + ".json")) for sd in SEEDS[:s["n"]]]
        pv = [100 * j["test_all"]["pvs3_protocol"]["mIoU_4"] for j in js]
        t = T.get(k, {}).get("welch")
        rows.append([s["label"], s["n"], f"{pm(s['mIoU']['mean'], s['mIoU']['std'])} [{s['mIoU']['t_ci95'][0]:.1f}, {s['mIoU']['t_ci95'][1]:.1f}]"]
                    + [f"{s['per_class'][c]['iou']['mean']:.1f}" for c in ("crack", "gridline", "inactive")]
                    + [pm(np.mean(pv), np.std(pv, ddof=1)), f"p={fp(t['p'])} (Holm {fp(t['p_holm'])})" if t else "–"])
    write("T7_csb", "Second dataset: CSB dataset_20221008 (official split, 72 test images), final recipe, 5 seeds",
          ["Model", "n", "mIoU_3 ± std [95 % CI] (ours)", "crack", "gridline", "inactive", "PV-S3 metric mIoU_3", "Welch vs R50"], rows,
          "Our protocol counts background; mIoU_3 is the mean IoU of the three defect classes. 36 of the 72 test cells come from "
          "modules that also appear in train (the benchmark splits by cell).")


def t8():
    rows = []
    idx = rp(os.path.join(PS, "EXISTING_RESULTS.md"))
    if os.path.exists(idx):
        for line in open(idx, encoding="utf-8"):
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) == 10 and c[0] not in ("Run", "---"):
                rows.append(["development", c[0], c[1], c[2], c[4], c[6], c[8], c[9]])
    if FROM_RESULTS:
        files = sorted(glob.glob(os.path.join(ROOT, "results", "per_run", "*", "test_paper_suite.json")),
                       key=lambda f: os.path.basename(os.path.dirname(f)) + ".json")
    else:
        files = sorted(glob.glob(os.path.join(PS, "test", "*.json")))
    for f in files:
        j = json.load(open(f))
        name = os.path.basename(os.path.dirname(f)) if FROM_RESULTS else os.path.splitext(os.path.basename(f))[0]
        rows.append(["paper suite", name, "", "", os.path.basename(j["checkpoint"]) + f" @ep{j['checkpoint_epoch']}", j.get("protocol", ""),
                     f"{100 * j['test_all']['mIoU_4']:.2f}", f"{100 * j['test_all']['pvs3_protocol']['mIoU_4']:.2f}"])
    write("T8_all_experiments", "Every experiment run in the project (supplementary)",
          ["Phase", "Run", "Seed", "Config", "Checkpoint", "Protocol", "mIoU (ours)", "PV-S3 metric"], rows,
          "Development runs are indexed read-only from outputs/logs (EXISTING_RESULTS.md); paper-suite runs from outputs/paper_suite/test.")


def main():
    global FROM_RESULTS, OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-results", action="store_true", help="rebuild the tables from the shipped results/ folder")
    ap.add_argument("--only", nargs="+", default=None, help="e.g. T4 T7 (T2/T3 and T4/T5 are built together)")
    ap.add_argument("--out", default=None, help="output folder (default outputs/paper_suite/tables)")
    a = ap.parse_args()
    FROM_RESULTS = a.from_results
    if a.out:
        OUT = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    fns = {"T1": t1, "T2": t2_t3, "T3": t2_t3, "T4": t4_t5, "T5": t4_t5, "T6": t6, "T7": t7, "T8": t8}
    todo = [fns[t.upper()] for t in a.only] if a.only else [t1, t2_t3, t4_t5, t6, t7, t8]
    for f in dict.fromkeys(todo):
        f()


if __name__ == "__main__":
    main()
