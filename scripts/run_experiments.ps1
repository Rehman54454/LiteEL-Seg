# E1 -> E2 -> E3 -> E4, one training job at a time, always with --resume (re-run this script after a crash:
# finished runs only repeat their test evaluation, an interrupted run continues from its newest checkpoint).
# E3/E4 overrides (resolution / encoder) are chosen on VALIDATION by scripts/e_variants.py.
#   powershell -NoExit -ExecutionPolicy Bypass -File scripts\run_experiments.ps1
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = if ($env:PAPER_PY) { $env:PAPER_PY } elseif (Test-Path "$env:USERPROFILE\miniconda3\envs\c2f-seg\python.exe") { "$env:USERPROFILE\miniconda3\envs\c2f-seg\python.exe" } else { "python" }  # set PAPER_PY to choose the interpreter
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$runs = @("e1_lowweight", "e2_res448", "e3_medium", "e4_losses")
foreach ($run in $runs) {
    $ovr = (& $py scripts/e_variants.py $run).Trim()
    $cmd = @("scripts/train.py", "--config", "configs/train/$run.yaml", "--resume")
    if ($ovr) { $cmd += @("--set") + ($ovr -split " ") }
    Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') start $run | overrides: '$ovr' ==="
    & $py @cmd
    if ($LASTEXITCODE -ne 0) {
        Write-Host "=== $run FAILED (exit $LASTEXITCODE). Re-run this script to resume. ===" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') done $run ==="
}
Write-Host "=== E1-E4 finished ===" -ForegroundColor Green
