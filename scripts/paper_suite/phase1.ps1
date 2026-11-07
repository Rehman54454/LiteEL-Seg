# Phase 1: seeds 45 and 46 of G2, final_e6 and final_r50 (configs unchanged), then the Phase-1 TEST pass over all
# five seeds of the three models (seeds 42-44 read in place from outputs/checkpoints).
. "$PSScriptRoot\common.ps1"

foreach ($m in @(@("configs/train/mnv3_os16_aspp.yaml", "mnv3_os16_aspp"), @("configs/train/final_e6.yaml", "final_e6"),
                 @("configs/train/final_r50.yaml", "final_r50"))) {
    foreach ($seed in 45, 46) { Train $m[0] $seed "$($m[1])_s$seed" $null }
}
Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') Phase 1 TEST evaluation ==="
& $py scripts/paper_suite/test_eval.py --models g2 e6 r50
Check "phase 1 test evaluation"
PhaseDone 1
