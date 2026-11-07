# Phase 2: lightweight baselines B1-B4 (+ B5 PV-MambaSeg if its config exists and it is not marked skipped),
# final recipe, seeds 42-46; GPU throughput before training; val-only selection of the best two; one TEST pass.
. "$PSScriptRoot\common.ps1"

$keys = @(@("b1", "ps_b1_lraspp"), @("b2", "ps_b2_segformer_b0"), @("b3", "ps_b3_unet_r18"), @("b4", "ps_b4_dlv3p_mnv2"))
$b5skip = Test-Path "outputs/paper_suite/skipped/ps_b5_pvmambaseg.txt"
if (-not $b5skip) {
    if (-not (Test-Path "configs/train/ps_b5_pvmambaseg.yaml")) {
        Write-Host "=== B5 undecided: neither configs/train/ps_b5_pvmambaseg.yaml nor a skip note exists ===" -ForegroundColor Red
        exit 1
    }
    $keys += , @("b5", "ps_b5_pvmambaseg")
}

& $py scripts/paper_suite/baseline_cost.py --gpu --models ($keys | ForEach-Object { $_[0] })
Check "baseline cost (GPU throughput)"

foreach ($k in $keys) {
    foreach ($seed in 42, 43, 44, 45, 46) {
        $run = if ($seed -eq 42) { $k[1] } else { "$($k[1])_s$seed" }
        Train "configs/train/$($k[1]).yaml" $seed $run $null
    }
}
& $py scripts/paper_suite/select_baselines.py
Check "baseline selection (validation only)"
& $py scripts/paper_suite/progress.py --note "baseline selection by validation: $(Get-Content outputs/paper_suite/selection.json -Raw | ConvertFrom-Json | ForEach-Object { $_.best_two -join ', ' })"

Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') Phase 2 TEST evaluation ==="
& $py scripts/paper_suite/test_eval.py --models ($keys | ForEach-Object { $_[0] })
Check "phase 2 test evaluation"
PhaseDone 2
