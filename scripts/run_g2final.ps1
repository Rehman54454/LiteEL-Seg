# g2_final: G2 (mnv3_os16_aspp) trained the PV-S3 way (= e7_pvs3_protocol recipe), seeds 42/43/44, then
# mnv3_os16 (G2 without ASPP) with the final_e6 recipe, seeds 42/43/44, then one evaluation pass.
# One job at a time, always --resume --no-test. Re-run after a crash.
#   powershell -NoExit -ExecutionPolicy Bypass -File scripts\run_g2final.ps1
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

foreach ($r in "g2_pvs3_protocol", "mnv3_os16") {
    Train "configs/train/$r.yaml" $null
    foreach ($seed in 43, 44) { Train "configs/train/$r.yaml" @("seed=$seed", "run_name=${r}_s$seed") }
}
Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') evaluation ==="
& $py scripts/g2final_test.py
Check "evaluation"
Set-Content -Path "outputs/logs/g2final/g2final_done.txt" -Value "finished $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "=== g2_final runs finished ===" -ForegroundColor Green
