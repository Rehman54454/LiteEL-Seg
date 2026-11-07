# Paper runs, one training job at a time, always --resume (re-run this script after a crash):
#   final_e6 seeds 42/43/44 -> e7_pvs3_protocol (side experiment) -> final_r50 seeds 42/43/44
#   powershell -NoExit -ExecutionPolicy Bypass -File scripts\run_paper.ps1
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = if ($env:PAPER_PY) { $env:PAPER_PY } elseif (Test-Path "$env:USERPROFILE\miniconda3\envs\c2f-seg\python.exe") { "$env:USERPROFILE\miniconda3\envs\c2f-seg\python.exe" } else { "python" }  # set PAPER_PY to choose the interpreter
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

$jobs = @(
    @("configs/train/final_e6.yaml", @()),
    @("configs/train/final_e6.yaml", @("seed=43", "run_name=final_e6_s43")),
    @("configs/train/final_e6.yaml", @("seed=44", "run_name=final_e6_s44")),
    @("configs/train/e7_pvs3_protocol.yaml", @()),
    @("configs/train/final_r50.yaml", @()),
    @("configs/train/final_r50.yaml", @("seed=43", "run_name=final_r50_s43")),
    @("configs/train/final_r50.yaml", @("seed=44", "run_name=final_r50_s44"))
)
foreach ($j in $jobs) {
    $cfg, $extra = $j[0], $j[1]
    $cmd = @("scripts/train.py", "--config", $cfg, "--resume")
    if ($extra.Count -gt 0) { $cmd += @("--set") + $extra }
    Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') start $cfg $extra ==="
    & $py @cmd
    if ($LASTEXITCODE -ne 0) {
        Write-Host "=== $cfg $extra FAILED (exit $LASTEXITCODE). Re-run this script to resume. ===" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}
Write-Host "=== all paper runs finished ===" -ForegroundColor Green
