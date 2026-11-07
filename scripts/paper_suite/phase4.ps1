# Phase 4: CSB dataset_20221008 (official split, prepared by csb_prepare.py): G2, final_e6, final_r50 and the two
# baselines selected by validation in Phase 2, final recipe adapted only for the class count, seeds 42-46; one TEST pass.
. "$PSScriptRoot\common.ps1"

$best = (Get-Content outputs/paper_suite/selection.json -Raw | ConvertFrom-Json).best_two
$keys = @("g2", "e6", "r50") + $best
foreach ($k in $keys) {
    foreach ($seed in 42, 43, 44, 45, 46) {
        $run = if ($seed -eq 42) { "ps_csb_$k" } else { "ps_csb_${k}_s$seed" }
        Train "configs/train/ps_csb_$k.yaml" $seed $run $null
    }
}
Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') Phase 4 TEST evaluation (CSB) ==="
& $py scripts/paper_suite/test_eval.py --models ($keys | ForEach-Object { "csb_$_" })
Check "phase 4 test evaluation"
PhaseDone 4
