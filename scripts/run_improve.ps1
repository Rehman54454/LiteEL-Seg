# E8 (KD) and E9 (bottleneck context), seed 42 -> validation-only pick vs final_e6 seed 42 ->
# winner seeds 43/44 (if E8 or E9 wins) -> E8+E9 seed 42 (if both beat final_e6 clearly on val).
# One training job at a time, always --resume. Re-run after a crash.
#   powershell -NoExit -ExecutionPolicy Bypass -File scripts\run_improve.ps1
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

Train "configs/train/e8_kd.yaml" $null
Train "configs/train/e9_context.yaml" $null
$win = (& $py scripts/select_e89.py winner).Trim()
$combo = (& $py scripts/select_e89.py combo).Trim()
if (-not $win) { Write-Host "selection failed" -ForegroundColor Red; exit 1 }
Write-Host "=== validation winner: $win | both win clearly: $combo ===" -ForegroundColor Cyan
if ($win -ne "final_e6") {
    foreach ($seed in 43, 44) { Train "configs/train/$win.yaml" @("seed=$seed", "run_name=${win}_s$seed") }
}
if ($combo -eq "yes") { Train "configs/train/e89_kd_context.yaml" $null }
Set-Content -Path "outputs/logs/improve_done.txt" -Value "finished $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "=== improvement runs finished ===" -ForegroundColor Green
