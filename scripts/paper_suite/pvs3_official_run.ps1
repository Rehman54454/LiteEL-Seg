# Phase 3 faithfulness check: the OFFICIAL PV-S3 code (verbatim copy in $PVS3_WORKSPACE/PV-S3/main), in the
# separate conda env `pvs3`, never c2f-seg. Their code has no working fully supervised path (mode "sup" crashes in
# train.py:218/253 and EntireModel.forward), so the closest unmodified run is their own trainer with all labels and the
# unsupervised loss weight set to 0 via their CLI (--unsup_weight 0): student trained with CE ignore_index=0, two EMA
# teachers, evaluated once after the last epoch with the mean of the teachers on the val list (their metric).
# Their code cannot resume; an interrupted run restarts (about 1-2 h). Done = outputs/paper_suite/pvs3_official/run.log
# contains the final evaluation.
$ws = if ($env:PVS3_WORKSPACE) { $env:PVS3_WORKSPACE } else { Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) "data\pvs3_official_workspace" }
$out = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) "outputs\paper_suite\pvs3_official"
New-Item -ItemType Directory -Force $out | Out-Null
$log = Join-Path $out "run.log"
if ((Test-Path $log) -and (Select-String -Path $log -Pattern "Class_IoU" -Quiet)) { Write-Host "official PV-S3 run already done"; exit 0 }
$n = (Get-Content (Join-Path $ws "workspace_summary.json") -Raw | ConvertFrom-Json).labeled_examples
$p = if ($env:PVS3_PY) { $env:PVS3_PY } else { "$env:USERPROFILE\miniconda3\envs\pvs3\python.exe" }  # python of the separate pvs3 env
Set-Location $ws
$env:PYTHONCASEOK = "1"      # main.py:7 imports `DataLoader.pvs3` but the released folder is `Dataloader`; Python imports are case-sensitive unless this is set
$env:WANDB_MODE = "offline"
$env:WANDB_SILENT = "true"
$env:PYTHONUNBUFFERED = "1"  # stdout goes to a file; unbuffered so progress is visible while it runs
$cmd = "`"$p`" PV-S3/main/main.py -g 1 --batch_size 16 --epochs 30 --labeled_examples $n -lr 0.01 --unsup_weight 0"
Set-Content -Path (Join-Path $out "command.txt") -Value "cwd: $ws`nenv: PYTHONCASEOK=1 WANDB_MODE=offline`n$cmd"
cmd /c "$cmd > `"$log`" 2>&1"
if (-not (Select-String -Path $log -Pattern "Class_IoU" -Quiet)) { Write-Host "official PV-S3 run FAILED, see $log" -ForegroundColor Red; exit 1 }
exit 0
