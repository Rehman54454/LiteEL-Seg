"""Reproduce Table T8 (index of every run).

  python reproduce/T8.py                 # full pipeline: train (with --resume) -> test -> statistics -> table
  python reproduce/T8.py --from-results  # only rebuild the table from the shipped results/ folder (no data, no GPU)

Run from the Paper-code/ folder. Training commands use --resume, so the script can be re-run after an interruption.
"""
import os
import subprocess
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CMDS = [
    '(index of every run; development runs via scripts/run_*.ps1)',
]

if "--from-results" in sys.argv:
    CMDS = []
CMDS.append("python scripts/paper_suite/tables.py --only T8" + (" --from-results --out outputs/regenerated_tables" if "--from-results" in sys.argv else ""))
for c in CMDS:
    if c.startswith("("):
        print("note:", c)
        continue
    print(">>", c, flush=True)
    if subprocess.call(c.replace("python ", f'"{sys.executable}" ', 1) if c.startswith("python ") else c, shell=True) != 0:
        sys.exit(f"failed: {c}")
