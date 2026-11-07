"""Phase 9: build release/ for GitHub by COPYING (originals are never moved). No dataset files, no checkpoints.

release/
  src/ tests/ configs/ (only the configs behind the paper tables) scripts/ (train + split + paper_suite scripts)
  reproduce/T1.py ... T8.py (one per table), environment.yml, README.md (expected numbers filled from the stats),
  LICENSE (MIT), CITATION.cff, MODEL_CARD.md, RELEASE_ASSETS.md (checkpoints to attach, with size and sha256)

  python scripts/paper_suite/make_release.py
"""
import glob
import hashlib
import json
import os
import shutil
import sys
from importlib import metadata

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from scripts.paper_suite.registry import MODELS, PS, SEEDS, checkpoint  # noqa: E402

REL = os.path.join(ROOT, "release")
TRAIN_CFGS = ["final_e6", "final_r50", "mnv3_os16_aspp", "e7_pvs3_protocol", "g2_pvs3_protocol", "pvs3_repro_deeplabv3plus_r50",
              "mnv3_aspp", "mnv3_os16", "stage1_base_v2", "e1_lowweight", "e2_res448", "e5_small448_rarefix",
              "g2_aspp128", "g2_skipatt", "g2_aspp128_skipatt"] + \
             [os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(ROOT, "configs", "train", "ps_*.yaml"))]
SCRIPTS = ["train.py", "evaluate.py", "make_val_split.py", "make_pvs3_split.py", "eval_protocols.py"]
PKGS = ["torch", "torchvision", "timm", "segmentation-models-pytorch", "numpy", "pandas", "scipy", "opencv-python", "PyYAML",
        "thop", "matplotlib", "onnx", "onnxruntime", "pytest", "tensorboard", "pillow", "tqdm"]

TABLE_STEPS = {
    "T1": ("dataset statistics", ["python scripts/make_val_split.py", "python scripts/make_pvs3_split.py",
                                  "python scripts/paper_suite/csb_download.py", "python scripts/paper_suite/csb_prepare.py"]),
    "T2": ("PV-S3 protocol", ["TRAIN pvs3", "powershell scripts/paper_suite/pvs3_official_run.ps1  # official code, conda env pvs3",
                              "python scripts/paper_suite/test_eval.py --models e6_pvs3 g2_pvs3 {best_pvs3}",
                              "python scripts/paper_suite/stats.py --group pvs3"]),
    "T3": ("both protocols", ["(needs the runs of T2 and T4)"]),
    "T4": ("main comparison", ["TRAIN main", "python scripts/paper_suite/test_eval.py --models g2 e6 r50 b1 b2 b3 b4",
                               "python scripts/paper_suite/stats.py --group main",
                               "python scripts/paper_suite/efficiency.py --models g2 e6 r50 b1 b2 b3 b4"]),
    "T5": ("statistical tests", ["(needs the runs of T4) python scripts/paper_suite/stats.py --group main"]),
    "T6": ("ablation", ["TRAIN ablation"]),
    "T7": ("second dataset (CSB)", ["TRAIN csb", "python scripts/paper_suite/test_eval.py --models {csb_keys}",
                                    "python scripts/paper_suite/stats.py --group csb"]),
    "T8": ("all experiments", ["(index of every run) python scripts/paper_suite/tables.py"]),
}


def copytree(src, dst):
    shutil.copytree(os.path.join(ROOT, src), os.path.join(REL, dst), dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def train_cmds(keys):
    out = []
    for k in keys:
        for s in SEEDS:
            name = MODELS[k][2] if s == 42 else f"{MODELS[k][2]}_s{s}"
            out.append(f"python scripts/train.py --config {MODELS[k][1]} --resume --no-test --set seed={s} run_name={name} "
                       "paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs")
    return out


def main():
    sel = json.load(open(os.path.join(PS, "selection.json")))["best_two"]
    if os.path.exists(REL):
        shutil.rmtree(REL)
    os.makedirs(REL)
    copytree("src", "src")
    copytree("tests", "tests")
    os.makedirs(os.path.join(REL, "configs", "train"))
    shutil.copy(os.path.join(ROOT, "configs", "default.yaml"), os.path.join(REL, "configs"))
    models = set()
    for c in TRAIN_CFGS:
        p = os.path.join(ROOT, "configs", "train", c + ".yaml")
        shutil.copy(p, os.path.join(REL, "configs", "train"))
        for line in open(p, encoding="utf-8-sig"):
            if line.startswith("model_config:"):
                models.add(line.split(":", 1)[1].strip())
    os.makedirs(os.path.join(REL, "configs", "model"))
    for m in sorted(models):
        shutil.copy(os.path.join(ROOT, m), os.path.join(REL, "configs", "model"))
    os.makedirs(os.path.join(REL, "scripts", "paper_suite"))
    for s in SCRIPTS:
        shutil.copy(os.path.join(ROOT, "scripts", s), os.path.join(REL, "scripts"))
    for p in glob.glob(os.path.join(ROOT, "scripts", "paper_suite", "*.p*")):
        shutil.copy(p, os.path.join(REL, "scripts", "paper_suite"))
    # one reproduce script per table
    groups = {"main": ["g2", "e6", "r50", "b1", "b2", "b3", "b4"], "pvs3": ["e6_pvs3", "g2_pvs3"] + [f"{b}_pvs3" for b in sel],
              "csb": [f"csb_{k}" for k in ["g2", "e6", "r50"] + sel]}
    os.makedirs(os.path.join(REL, "reproduce"))
    for t, (title, steps) in TABLE_STEPS.items():
        cmds = []
        for st in steps:
            if st.startswith("TRAIN "):
                g = st.split()[1]
                cmds += train_cmds(groups[g]) if g in groups else [
                    f"python scripts/train.py --config configs/train/{c}.yaml --no-test" for c in
                    ("stage1_base_v2", "e1_lowweight", "e2_res448", "final_e6", "mnv3_aspp", "mnv3_os16", "mnv3_os16_aspp")]
            else:
                cmds.append(st.format(best_pvs3=" ".join(f"{b}_pvs3" for b in sel), csb_keys=" ".join(groups["csb"])))
        cmds.append("python scripts/paper_suite/tables.py")
        body = (f'"""Reproduce Table {t} ({title}). Runs each command in order from the repository root; training commands '
                f'use --resume, so the script can be re-run after an interruption."""\n'
                "import subprocess\nimport sys\n\nCMDS = [\n" + "".join(f"    {c!r},\n" for c in cmds) + "]\n\n"
                "for c in CMDS:\n    if c.startswith('('):\n        print('note:', c)\n        continue\n"
                "    print('>>', c, flush=True)\n    if subprocess.call(c, shell=True) != 0:\n        sys.exit(f'failed: {c}')\n")
        with open(os.path.join(REL, "reproduce", f"{t}.py"), "w", encoding="utf-8") as f:
            f.write(body)
    vers = {}
    for p in PKGS:
        try:
            vers[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    env = ["name: liteel-seg", "channels:", "  - conda-forge", "dependencies:", "  - python=3.10", "  - pip", "  - pip:",
           "      - --extra-index-url https://download.pytorch.org/whl/cu128"]
    env += [f"      - {p}=={v}" for p, v in vers.items()]
    open(os.path.join(REL, "environment.yml"), "w").write("\n".join(env) + "\n")
    S = json.load(open(os.path.join(PS, "stats", "main.json")))["models"]
    C = json.load(open(os.path.join(PS, "stats", "csb.json")))["models"]
    P = json.load(open(os.path.join(PS, "stats", "pvs3.json")))["models"]
    exp = "\n".join(f"| {s['label']} | {s['mIoU']['mean']:.2f} ± {s['mIoU']['std']:.2f} |" for s in S.values())
    expc = "\n".join(f"| {s['label']} | {s['mIoU']['mean']:.2f} ± {s['mIoU']['std']:.2f} |" for s in C.values())
    expp = "\n".join(f"| {s['label']} | {s['mIoU']['mean']:.2f} ± {s['mIoU']['std']:.2f} |" for s in P.values())
    readme = open(os.path.join(ROOT, "scripts", "paper_suite", "release_README.template.md"), encoding="utf-8").read()
    readme = readme.replace("{{MAIN}}", exp).replace("{{CSB}}", expc).replace("{{PVS3}}", expp)
    open(os.path.join(REL, "README.md"), "w", encoding="utf-8").write(readme)
    open(os.path.join(REL, "LICENSE"), "w").write(MIT)
    open(os.path.join(REL, "CITATION.cff"), "w", encoding="utf-8").write(CFF)
    g2 = S["g2"]
    card = open(os.path.join(ROOT, "scripts", "paper_suite", "release_MODEL_CARD.template.md"), encoding="utf-8").read()
    card = card.replace("{{G2}}", f"{g2['mIoU']['mean']:.2f} ± {g2['mIoU']['std']:.2f}").replace(
        "{{G2_CLASSES}}", ", ".join(f"{c} {g2['per_class'][c]['iou']['mean']:.1f}" for c in ("crack", "contact", "interconnect", "corrosion")))
    open(os.path.join(REL, "MODEL_CARD.md"), "w", encoding="utf-8").write(card)
    rows = ["| Asset name | Source checkpoint | MB | sha256 |", "|---|---|---|---|"]
    for k in ["g2", "e6", "r50"] + sel + ["g2_pvs3", "e6_pvs3"] + [f"csb_{x}" for x in ["g2", "e6", "r50"] + sel]:
        for s in SEEDS:
            p = checkpoint(k, s)
            if os.path.exists(p):
                rows.append(f"| {MODELS[k][2]}_seed{s}_last.pt | `{os.path.relpath(p, ROOT)}` | {os.path.getsize(p) / 2**20:.1f} | `{sha256(p)}` |")
    open(os.path.join(REL, "RELEASE_ASSETS.md"), "w", encoding="utf-8").write(
        "# Checkpoints to attach as GitHub release assets\n\nNothing has been uploaded. Attach these files (EMA weights inside "
        "`ema.module`; load with `src.engine.evaluator.load_ema_model`).\n\n" + "\n".join(rows) + "\n")
    print("release/ written")


MIT = """MIT License

Copyright (c) 2026 Muhammad Abdul Rehman Zafar

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

CFF = """cff-version: 1.2.0
message: "If you use this software, please cite it as below."
title: "LiteEL-Seg: lightweight semantic segmentation of electroluminescence images of solar cells"
type: software
license: MIT
authors:
  - family-names: "Zafar"
    given-names: "Muhammad Abdul Rehman"
    affiliation: "Department of Computer Engineering, Capital University of Science and Technology (CUST), Islamabad, Pakistan"
version: "1.0.0"
date-released: "2026-11-01"
keywords: [photovoltaics, electroluminescence, semantic segmentation, lightweight, UCF-EL]
"""

if __name__ == "__main__":
    main()
