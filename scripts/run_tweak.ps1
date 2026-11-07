# G2 tweaks, pre-registered (no validation gating, all reported): H1 g2_aspp128, H2 g2_skipatt,
# H3 g2_aspp128_skipatt, seeds 42/43/44 each -> the single TEST evaluation.
# One job at a time, always --resume --no-test. Re-run after a crash.
#   powershell -NoExit -ExecutionPolicy Bypass -File scripts\run_tweak.ps1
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

foreach ($r in "g2_aspp128", "g2_skipatt", "g2_aspp128_skipatt") {
    Train "configs/train/$r.yaml" $null
    foreach ($seed in 43, 44) { Train "configs/train/$r.yaml" @("seed=$seed", "run_name=${r}_s$seed") }
}
Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') single TEST evaluation ==="
& $py scripts/tweak_test.py
Check "test evaluation"
Set-Content -Path "outputs/logs/tweak/tweak_done.txt" -Value "finished $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "=== tweak runs finished ===" -ForegroundColor Green
