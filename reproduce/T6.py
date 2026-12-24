"""Reproduce Table T6 (ablation).

  python reproduce/T6.py                 # full pipeline: train (with --resume) -> test -> statistics -> table
  python reproduce/T6.py --from-results  # only rebuild the table from the shipped results/ folder (no data, no GPU)

Paper name = config name: LiteEL-Seg = mnv3_os16_aspp, LiteEL-Seg-S32 = final_e6. Configs g2_* are variants of LiteEL-Seg.

Run from the LiteEL-Seg/ folder. Training commands use --resume, so the script can be re-run after an interruption.
"""
import os
import subprocess
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CMDS = [
    'python scripts/train.py --config configs/train/stage1_base_v2.yaml',
    'python scripts/train.py --config configs/train/e1_lowweight.yaml',
    'python scripts/train.py --config configs/train/e2_res448.yaml',
    'python scripts/train.py --config configs/train/e3_medium.yaml',
    'python scripts/train.py --config configs/train/e4_losses.yaml',
    'python scripts/train.py --config configs/train/e5_small448_rarefix.yaml',
    'python scripts/train.py --config configs/train/e8_kd.yaml',
    'python scripts/train.py --config configs/train/e9_context.yaml',
    'python scripts/train.py --config configs/train/eff_b1.yaml',
    'python scripts/train.py --config configs/train/mnv3_wide.yaml',
    'python scripts/train.py --config configs/train/mnv3_aspp.yaml',
    'python scripts/train.py --config configs/train/mnv3_os16.yaml',
    'python scripts/train.py --config configs/train/g2_aspp128.yaml',
    'python scripts/train.py --config configs/train/g2_skipatt.yaml',
    'python scripts/train.py --config configs/train/g2_aspp128_skipatt.yaml',
    'python scripts/train.py --config configs/train/lovasz_ft.yaml',
    'python scripts/train.py --config configs/train/long200.yaml',
    'python scripts/train.py --config configs/train/inter_cap20.yaml',
    '(multi-seed rows, soups and test-time variants: scripts/run_*.ps1 and scripts/*_test.py; see configs/INDEX.md)',
]

if "--from-results" in sys.argv:
    CMDS = []
CMDS.append("python scripts/paper_suite/tables.py --only T6" + (" --from-results --out outputs/regenerated_tables" if "--from-results" in sys.argv else ""))
for c in CMDS:
    if c.startswith("("):
        print("note:", c)
        continue
    print(">>", c, flush=True)
    if subprocess.call(c.replace("python ", f'"{sys.executable}" ', 1) if c.startswith("python ") else c, shell=True) != 0:
        sys.exit(f"failed: {c}")
