# Shared helpers for the paper-suite phase scripts (dot-sourced). One job at a time, always --resume --no-test.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$py = if ($env:PAPER_PY) { $env:PAPER_PY } elseif (Test-Path "$env:USERPROFILE\miniconda3\envs\c2f-seg\python.exe") { "$env:USERPROFILE\miniconda3\envs\c2f-seg\python.exe" } else { "python" }  # set PAPER_PY to choose the interpreter
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$PSPaths = @("paths.checkpoints_dir=outputs/paper_suite/checkpoints", "paths.logs_dir=outputs/paper_suite/logs")

function Check($what) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host "=== $what FAILED (exit $LASTEXITCODE). Re-run run_suite.ps1 to resume. ===" -ForegroundColor Red
        & $py scripts/paper_suite/progress.py --note "FAILED: $what (exit $LASTEXITCODE)"
        exit 1
    }
}

# Train one paper-suite run: config, seed, run name (always into outputs/paper_suite/).
function Train($cfg, $seed, $run, $more) {
    $set = @("seed=$seed", "run_name=$run") + $PSPaths
    if ($more) { $set += $more }
    Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') start $run ($cfg) ==="
    & $py scripts/train.py --config $cfg --resume --no-test --set @set
    Check $run
    & $py scripts/paper_suite/progress.py --note "finished $run"
}

function PhaseDone($k) {
    Set-Content -Path "outputs/paper_suite/phase${k}_done.txt" -Value "finished $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    & $py scripts/paper_suite/progress.py --note "Phase $k complete"
}
