"""Reproduce Table T7 (second dataset (CSB)).

  python reproduce/T7.py                 # full pipeline: train (with --resume) -> test -> statistics -> table
  python reproduce/T7.py --from-results  # only rebuild the table from the shipped results/ folder (no data, no GPU)

Paper name = config name: LiteEL-Seg = ps_csb_g2, LiteEL-Seg-S32 = ps_csb_e6, DeepLabV3+ ResNet-50 = ps_csb_r50,
LR-ASPP MobileNetV3-L = ps_csb_b1, DeepLabV3+ MobileNetV2 = ps_csb_b4.

Run from the LiteEL-Seg/ folder. Training commands use --resume, so the script can be re-run after an interruption.
"""
import os
import subprocess
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CMDS = [
    'python scripts/train.py --config configs/train/ps_csb_g2.yaml --resume --no-test --set seed=42 run_name=ps_csb_g2 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_g2.yaml --resume --no-test --set seed=43 run_name=ps_csb_g2_s43 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_g2.yaml --resume --no-test --set seed=44 run_name=ps_csb_g2_s44 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_g2.yaml --resume --no-test --set seed=45 run_name=ps_csb_g2_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_g2.yaml --resume --no-test --set seed=46 run_name=ps_csb_g2_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_e6.yaml --resume --no-test --set seed=42 run_name=ps_csb_e6 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_e6.yaml --resume --no-test --set seed=43 run_name=ps_csb_e6_s43 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_e6.yaml --resume --no-test --set seed=44 run_name=ps_csb_e6_s44 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_e6.yaml --resume --no-test --set seed=45 run_name=ps_csb_e6_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_e6.yaml --resume --no-test --set seed=46 run_name=ps_csb_e6_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_r50.yaml --resume --no-test --set seed=42 run_name=ps_csb_r50 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_r50.yaml --resume --no-test --set seed=43 run_name=ps_csb_r50_s43 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_r50.yaml --resume --no-test --set seed=44 run_name=ps_csb_r50_s44 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_r50.yaml --resume --no-test --set seed=45 run_name=ps_csb_r50_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_r50.yaml --resume --no-test --set seed=46 run_name=ps_csb_r50_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_b1.yaml --resume --no-test --set seed=42 run_name=ps_csb_b1 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_b1.yaml --resume --no-test --set seed=43 run_name=ps_csb_b1_s43 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_b1.yaml --resume --no-test --set seed=44 run_name=ps_csb_b1_s44 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_b1.yaml --resume --no-test --set seed=45 run_name=ps_csb_b1_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_b1.yaml --resume --no-test --set seed=46 run_name=ps_csb_b1_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_b4.yaml --resume --no-test --set seed=42 run_name=ps_csb_b4 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_b4.yaml --resume --no-test --set seed=43 run_name=ps_csb_b4_s43 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_b4.yaml --resume --no-test --set seed=44 run_name=ps_csb_b4_s44 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_b4.yaml --resume --no-test --set seed=45 run_name=ps_csb_b4_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_csb_b4.yaml --resume --no-test --set seed=46 run_name=ps_csb_b4_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/paper_suite/test_eval.py --models csb_g2 csb_e6 csb_r50 csb_b1 csb_b4',
    'python scripts/paper_suite/stats.py --group csb',
]

if "--from-results" in sys.argv:
    CMDS = []
CMDS.append("python scripts/paper_suite/tables.py --only T7" + (" --from-results --out outputs/regenerated_tables" if "--from-results" in sys.argv else ""))
for c in CMDS:
    if c.startswith("("):
        print("note:", c)
        continue
    print(">>", c, flush=True)
    if subprocess.call(c.replace("python ", f'"{sys.executable}" ', 1) if c.startswith("python ") else c, shell=True) != 0:
        sys.exit(f"failed: {c}")
