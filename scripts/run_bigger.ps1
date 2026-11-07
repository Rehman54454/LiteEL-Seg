# Bigger efficient models: F1 eff_b1, F3 mnv3_wide (seed 42; F2 eff_b2 skipped: 5.60 GFLOPs @448 > 3.8)
# -> validation-only check vs final_e6 seed 42 -> seeds 43/44 for every run >= +0.5 -> the single TEST evaluation.
# One job at a time, always --resume --no-test. Re-run after a crash.
#   powershell -NoExit -ExecutionPolicy Bypass -File scripts\run_bigger.ps1
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = if ($env:PAPER_PY) { $env:PAPER_PY } elseif (Test-Path "$env:USERPROFILE\miniconda3\envs\c2f-seg\python.exe") { "$env:USERPROFILE\miniconda3\envs\c2f-seg\python.exe" } else { "python" }  # set PAPER_PY to choose the interpreter
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

function Check($what) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host "=== $what FAILED (exit $LASTEXITCODE). Re-run this script to resume. ===" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

function Train($cfg, $extra) {
    $cmd = @("scripts/train.py", "--config", $cfg, "--resume", "--no-test")
    if ($extra) { $cmd += @("--set") + $extra }
    Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') start $cfg $extra ==="
    & $py @cmd
    Check "$cfg $extra"
}

$runs = @("eff_b1", "mnv3_wide")
foreach ($r in $runs) { Train "configs/train/$r.yaml" $null }
foreach ($r in $runs) {
    $s = (& $py scripts/select_bigger.py seeds $r).Trim()
    Check "selection $r"
    Write-Host "=== $r beats final_e6 seed 42 on val by >= 0.5: $s ===" -ForegroundColor Cyan
    if ($s -eq "yes") {
        foreach ($seed in 43, 44) { Train "configs/train/$r.yaml" @("seed=$seed", "run_name=${r}_s$seed") }
    }
}
$best = (& $py scripts/select_bigger.py best).Trim()
Write-Host "=== val-best run (gets flip TTA on test): $best ===" -ForegroundColor Cyan
Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') single TEST evaluation ==="
& $py scripts/bigger_test.py
Check "test evaluation"
Set-Content -Path "outputs/logs/bigger/bigger_done.txt" -Value "finished $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "=== bigger-model runs finished ===" -ForegroundColor Green
