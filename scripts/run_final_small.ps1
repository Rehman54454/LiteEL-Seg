# E5 -> E6 -> (winner on VAL crack+contact with a hold-out corrosion check) seeds 43 and 44.
# One training job at a time, always --resume; re-run after a crash to continue.
#   powershell -NoExit -ExecutionPolicy Bypass -File scripts\run_final_small.ps1
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = if ($env:PAPER_PY) { $env:PAPER_PY } elseif (Test-Path "$env:USERPROFILE\miniconda3\envs\c2f-seg\python.exe") { "$env:USERPROFILE\miniconda3\envs\c2f-seg\python.exe" } else { "python" }  # set PAPER_PY to choose the interpreter
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

function Train($cfg, $extra) {
    $cmd = @("scripts/train.py", "--config", $cfg, "--resume")
    if ($extra) { $cmd += @("--set") + $extra }
    Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') start $cfg $extra ==="
    & $py @cmd
    if ($LASTEXITCODE -ne 0) {
        Write-Host "=== $cfg $extra FAILED (exit $LASTEXITCODE). Re-run this script to resume. ===" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

Train "configs/train/e5_small448_rarefix.yaml" $null
Train "configs/train/e6_mnv3_448_rarefix.yaml" $null
$win = (& $py scripts/select_e56.py).Trim()
if ($LASTEXITCODE -ne 0 -or -not $win) { Write-Host "selection failed" -ForegroundColor Red; exit 1 }
Write-Host "=== selected on validation: $win ===" -ForegroundColor Cyan
foreach ($seed in 43, 44) {
    Train "configs/train/$win.yaml" @("seed=$seed", "run_name=${win}_s$seed")
}
Write-Host "=== E5, E6 and seeds 43/44 of $win finished ===" -ForegroundColor Green
