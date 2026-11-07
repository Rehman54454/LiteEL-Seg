# Paper-suite master runner: runs phase scripts 1..9 in order, each in a fresh child process (so phase scripts
# written while an earlier phase runs are picked up), skipping phases with outputs/paper_suite/phase<k>_done.txt.
# Stops at the first phase whose script does not exist yet. Safe to re-run at any time (power cuts).
#   powershell -NoExit -ExecutionPolicy Bypass -File scripts\paper_suite\run_suite.ps1
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
foreach ($k in 1..9) {
    if (Test-Path "outputs/paper_suite/phase${k}_done.txt") { continue }
    $script = "scripts/paper_suite/phase$k.ps1"
    if (-not (Test-Path $script)) {
        Write-Host "=== phase $k script not written yet; runner stops here ===" -ForegroundColor Yellow
        exit 0
    }
    Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') PHASE $k ===" -ForegroundColor Cyan
    powershell -ExecutionPolicy Bypass -File $script
    if ($LASTEXITCODE -ne 0) { Write-Host "=== phase $k failed; re-run this script ===" -ForegroundColor Red; exit 1 }
}
Write-Host "=== all phases finished ===" -ForegroundColor Green
