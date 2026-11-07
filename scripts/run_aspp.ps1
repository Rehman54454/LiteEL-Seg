# ASPP runs, pre-registered (no validation gating, every result reported):
# G1 mnv3_aspp and G2 mnv3_os16_aspp, seeds 42/43/44 -> the single TEST evaluation of G1/G2 ->
# optional eff_b1 seeds 43/44 (new run names eff_b1_s43/_s44; eff_b1 itself untouched) -> their TEST evaluation.
# One job at a time, always --resume --no-test. Re-run after a crash.
#   powershell -NoExit -ExecutionPolicy Bypass -File scripts\run_aspp.ps1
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

foreach ($r in "mnv3_aspp", "mnv3_os16_aspp") {
    Train "configs/train/$r.yaml" $null
    foreach ($seed in 43, 44) { Train "configs/train/$r.yaml" @("seed=$seed", "run_name=${r}_s$seed") }
}
Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') TEST evaluation of G1/G2 ==="
& $py scripts/aspp_test.py
Check "test evaluation G1/G2"
Set-Content -Path "outputs/logs/aspp/g_done.txt" -Value "finished $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"

foreach ($seed in 43, 44) { Train "configs/train/eff_b1.yaml" @("seed=$seed", "run_name=eff_b1_s$seed") }
& $py scripts/aspp_test.py
Check "test evaluation eff_b1 seeds"
Set-Content -Path "outputs/logs/aspp/aspp_done.txt" -Value "finished $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "=== ASPP runs finished ===" -ForegroundColor Green
