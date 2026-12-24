"""Reproduce Table T5 (statistical tests).

  python reproduce/T5.py                 # full pipeline: train (with --resume) -> test -> statistics -> table
  python reproduce/T5.py --from-results  # only rebuild the table from the shipped results/ folder (no data, no GPU)

Every model is tested against DeepLabV3+ ResNet-50 (config final_r50). LiteEL-Seg is config mnv3_os16_aspp and
LiteEL-Seg-S32 is config final_e6.

Run from the LiteEL-Seg/ folder. Training commands use --resume, so the script can be re-run after an interruption.
"""
import os
import subprocess
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CMDS = [
    '(needs the runs of Table 4)',
    'python scripts/paper_suite/stats.py --group main',
]

if "--from-results" in sys.argv:
    CMDS = []
CMDS.append("python scripts/paper_suite/tables.py --only T5" + (" --from-results --out outputs/regenerated_tables" if "--from-results" in sys.argv else ""))
for c in CMDS:
    if c.startswith("("):
        print("note:", c)
        continue
    print(">>", c, flush=True)
    if subprocess.call(c.replace("python ", f'"{sys.executable}" ', 1) if c.startswith("python ") else c, shell=True) != 0:
        sys.exit(f"failed: {c}")
