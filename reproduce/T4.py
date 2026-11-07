"""Reproduce Table T4 (main comparison).

  python reproduce/T4.py                 # full pipeline: train (with --resume) -> test -> statistics -> table
  python reproduce/T4.py --from-results  # only rebuild the table from the shipped results/ folder (no data, no GPU)

Run from the LiteEL-Seg/ folder. Training commands use --resume, so the script can be re-run after an interruption.
"""
import os
import subprocess
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CMDS = [
    'python scripts/train.py --config configs/train/mnv3_os16_aspp.yaml --resume --no-test --set seed=42 run_name=mnv3_os16_aspp',
    'python scripts/train.py --config configs/train/mnv3_os16_aspp.yaml --resume --no-test --set seed=43 run_name=mnv3_os16_aspp_s43',
    'python scripts/train.py --config configs/train/mnv3_os16_aspp.yaml --resume --no-test --set seed=44 run_name=mnv3_os16_aspp_s44',
    'python scripts/train.py --config configs/train/mnv3_os16_aspp.yaml --resume --no-test --set seed=45 run_name=mnv3_os16_aspp_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/mnv3_os16_aspp.yaml --resume --no-test --set seed=46 run_name=mnv3_os16_aspp_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/final_e6.yaml --resume --no-test --set seed=42 run_name=final_e6',
    'python scripts/train.py --config configs/train/final_e6.yaml --resume --no-test --set seed=43 run_name=final_e6_s43',
    'python scripts/train.py --config configs/train/final_e6.yaml --resume --no-test --set seed=44 run_name=final_e6_s44',
    'python scripts/train.py --config configs/train/final_e6.yaml --resume --no-test --set seed=45 run_name=final_e6_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/final_e6.yaml --resume --no-test --set seed=46 run_name=final_e6_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/final_r50.yaml --resume --no-test --set seed=42 run_name=final_r50',
    'python scripts/train.py --config configs/train/final_r50.yaml --resume --no-test --set seed=43 run_name=final_r50_s43',
    'python scripts/train.py --config configs/train/final_r50.yaml --resume --no-test --set seed=44 run_name=final_r50_s44',
    'python scripts/train.py --config configs/train/final_r50.yaml --resume --no-test --set seed=45 run_name=final_r50_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/final_r50.yaml --resume --no-test --set seed=46 run_name=final_r50_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b1_lraspp.yaml --resume --no-test --set seed=42 run_name=ps_b1_lraspp paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b1_lraspp.yaml --resume --no-test --set seed=43 run_name=ps_b1_lraspp_s43 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b1_lraspp.yaml --resume --no-test --set seed=44 run_name=ps_b1_lraspp_s44 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b1_lraspp.yaml --resume --no-test --set seed=45 run_name=ps_b1_lraspp_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b1_lraspp.yaml --resume --no-test --set seed=46 run_name=ps_b1_lraspp_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b2_segformer_b0.yaml --resume --no-test --set seed=42 run_name=ps_b2_segformer_b0 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b2_segformer_b0.yaml --resume --no-test --set seed=43 run_name=ps_b2_segformer_b0_s43 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b2_segformer_b0.yaml --resume --no-test --set seed=44 run_name=ps_b2_segformer_b0_s44 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b2_segformer_b0.yaml --resume --no-test --set seed=45 run_name=ps_b2_segformer_b0_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b2_segformer_b0.yaml --resume --no-test --set seed=46 run_name=ps_b2_segformer_b0_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b3_unet_r18.yaml --resume --no-test --set seed=42 run_name=ps_b3_unet_r18 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b3_unet_r18.yaml --resume --no-test --set seed=43 run_name=ps_b3_unet_r18_s43 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b3_unet_r18.yaml --resume --no-test --set seed=44 run_name=ps_b3_unet_r18_s44 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b3_unet_r18.yaml --resume --no-test --set seed=45 run_name=ps_b3_unet_r18_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b3_unet_r18.yaml --resume --no-test --set seed=46 run_name=ps_b3_unet_r18_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b4_dlv3p_mnv2.yaml --resume --no-test --set seed=42 run_name=ps_b4_dlv3p_mnv2 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b4_dlv3p_mnv2.yaml --resume --no-test --set seed=43 run_name=ps_b4_dlv3p_mnv2_s43 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b4_dlv3p_mnv2.yaml --resume --no-test --set seed=44 run_name=ps_b4_dlv3p_mnv2_s44 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b4_dlv3p_mnv2.yaml --resume --no-test --set seed=45 run_name=ps_b4_dlv3p_mnv2_s45 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/train.py --config configs/train/ps_b4_dlv3p_mnv2.yaml --resume --no-test --set seed=46 run_name=ps_b4_dlv3p_mnv2_s46 paths.checkpoints_dir=outputs/paper_suite/checkpoints paths.logs_dir=outputs/paper_suite/logs',
    'python scripts/paper_suite/test_eval.py --models g2 e6 r50 b1 b2 b3 b4',
    'python scripts/paper_suite/stats.py --group main',
    'python scripts/paper_suite/efficiency.py --models g2 e6 r50 b1 b2 b3 b4',
]

if "--from-results" in sys.argv:
    CMDS = []
CMDS.append("python scripts/paper_suite/tables.py --only T4" + (" --from-results --out outputs/regenerated_tables" if "--from-results" in sys.argv else ""))
for c in CMDS:
    if c.startswith("("):
        print("note:", c)
        continue
    print(">>", c, flush=True)
    if subprocess.call(c.replace("python ", f'"{sys.executable}" ', 1) if c.startswith("python ") else c, shell=True) != 0:
        sys.exit(f"failed: {c}")
