"""Reproduce Table T1 (dataset statistics).

  python reproduce/T1.py                 # full pipeline: train (with --resume) -> test -> statistics -> table
  python reproduce/T1.py --from-results  # only rebuild the table from the shipped results/ folder (no data, no GPU)

Run from the LiteEL-Seg/ folder. Training commands use --resume, so the script can be re-run after an interruption.
"""
import os
import subprocess
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CMDS = [
    'python scripts/make_val_split.py',
    'python scripts/make_pvs3_split.py',
    'python scripts/paper_suite/csb_download.py',
    'python scripts/paper_suite/csb_prepare.py',
]

if "--from-results" in sys.argv:
    CMDS = []
CMDS.append("python scripts/paper_suite/tables.py --only T1" + (" --from-results --out outputs/regenerated_tables" if "--from-results" in sys.argv else ""))
for c in CMDS:
    if c.startswith("("):
        print("note:", c)
        continue
    print(">>", c, flush=True)
    if subprocess.call(c.replace("python ", f'"{sys.executable}" ', 1) if c.startswith("python ") else c, shell=True) != 0:
        sys.exit(f"failed: {c}")
