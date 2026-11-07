# Train stage2_structure_v2 then stage3_full_v2, one at a time, always with --resume.
# Safe to re-run after a crash: a finished run is skipped (only its test is repeated), an interrupted one
# continues from its newest epoch checkpoint. Stops at the first failure so nothing runs on top of it.
#   powershell -NoExit -File scripts\run_stage23_v2.ps1
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = if ($env:PAPER_PY) { $env:PAPER_PY } elseif (Test-Path "$env:USERPROFILE\miniconda3\envs\c2f-seg\python.exe") { "$env:USERPROFILE\miniconda3\envs\c2f-seg\python.exe" } else { "python" }  # set PAPER_PY to choose the interpreter
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
foreach ($cfg in @("configs/train/stage2_structure_v2.yaml", "configs/train/stage3_full_v2.yaml")) {
    Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') start $cfg (--resume) ==="
    & $py scripts/train.py --config $cfg --resume
    if ($LASTEXITCODE -ne 0) {
        Write-Host "=== $cfg FAILED (exit $LASTEXITCODE). Re-run this script to resume. ===" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') done $cfg ==="
}
Write-Host "=== stage2_structure_v2 and stage3_full_v2 finished ===" -ForegroundColor Green
