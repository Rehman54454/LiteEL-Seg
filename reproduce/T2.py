"""Reproduce Table T2 (PV-S3 protocol).

  python reproduce/T2.py                 # full pipeline: train (with --resume) -> test -> statistics -> table
  python reproduce/T2.py --from-results  # only rebuild the table from the shipped results/ folder (no data, no GPU)

Paper name = config name: LiteEL-Seg = g2_pvs3_protocol, LiteEL-Seg-S32 = e7_pvs3_protocol,
LR-ASPP MobileNetV3-L = ps_b1_lraspp_pvs3, DeepLabV3+ MobileNetV2 = ps_b4_dlv3p_mnv2_pvs3,
DeepLabV3+ ResNet-50 = pvs3_repro_deeplabv3plus_r50.

Run from the LiteEL-Seg/ folder. Training commands use --resume, so the script can be re-run after an interruption.
"""
import os
import subprocess
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CMDS = [
    'python scripts/train.py --config configs/train/e7_pvs3_protocol.yaml --resume --no-test --set seed=42 run_name=e7_pvs3_protocol',
    'python scripts/train.py --config configs/train/e7_pvs3_protocol.yaml --resume --no-test --set seed=43 run_name=e7_pvs3_protocol_s43 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/e7_pvs3_protocol.yaml --resume --no-test --set seed=44 run_name=e7_pvs3_protocol_s44 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/e7_pvs3_protocol.yaml --resume --no-test --set seed=45 run_name=e7_pvs3_protocol_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/e7_pvs3_protocol.yaml --resume --no-test --set seed=46 run_name=e7_pvs3_protocol_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/g2_pvs3_protocol.yaml --resume --no-test --set seed=42 run_name=g2_pvs3_protocol',
    'python scripts/train.py --config configs/train/g2_pvs3_protocol.yaml --resume --no-test --set seed=43 run_name=g2_pvs3_protocol_s43',
    'python scripts/train.py --config configs/train/g2_pvs3_protocol.yaml --resume --no-test --set seed=44 run_name=g2_pvs3_protocol_s44',
    'python scripts/train.py --config configs/train/g2_pvs3_protocol.yaml --resume --no-test --set seed=45 run_name=g2_pvs3_protocol_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/g2_pvs3_protocol.yaml --resume --no-test --set seed=46 run_name=g2_pvs3_protocol_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b1_lraspp_pvs3.yaml --resume --no-test --set seed=42 run_name=ps_b1_lraspp_pvs3 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b1_lraspp_pvs3.yaml --resume --no-test --set seed=43 run_name=ps_b1_lraspp_pvs3_s43 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b1_lraspp_pvs3.yaml --resume --no-test --set seed=44 run_name=ps_b1_lraspp_pvs3_s44 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b1_lraspp_pvs3.yaml --resume --no-test --set seed=45 run_name=ps_b1_lraspp_pvs3_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b1_lraspp_pvs3.yaml --resume --no-test --set seed=46 run_name=ps_b1_lraspp_pvs3_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b4_dlv3p_mnv2_pvs3.yaml --resume --no-test --set seed=42 run_name=ps_b4_dlv3p_mnv2_pvs3 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b4_dlv3p_mnv2_pvs3.yaml --resume --no-test --set seed=43 run_name=ps_b4_dlv3p_mnv2_pvs3_s43 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b4_dlv3p_mnv2_pvs3.yaml --resume --no-test --set seed=44 run_name=ps_b4_dlv3p_mnv2_pvs3_s44 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b4_dlv3p_mnv2_pvs3.yaml --resume --no-test --set seed=45 run_name=ps_b4_dlv3p_mnv2_pvs3_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b4_dlv3p_mnv2_pvs3.yaml --resume --no-test --set seed=46 run_name=ps_b4_dlv3p_mnv2_pvs3_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/pvs3_repro_deeplabv3plus_r50.yaml --no-test',
    'python scripts/eval_protocols.py',
    'python scripts/paper_suite/pvs3_official_prepare.py',
    'powershell -ExecutionPolicy Bypass -File scripts/paper_suite/pvs3_official_run.ps1',
    'python scripts/paper_suite/test_eval.py --models e6_pvs3 g2_pvs3 b1_pvs3 b4_pvs3',
    'python scripts/paper_suite/stats.py --group pvs3',
]

if "--from-results" in sys.argv:
    CMDS = []
CMDS.append("python scripts/paper_suite/tables.py --only T2" + (" --from-results --out outputs/regenerated_tables" if "--from-results" in sys.argv else ""))
for c in CMDS:
    if c.startswith("("):
        print("note:", c)
        continue
    print(">>", c, flush=True)
    if subprocess.call(c.replace("python ", f'"{sys.executable}" ', 1) if c.startswith("python ") else c, shell=True) != 0:
        sys.exit(f"failed: {c}")
