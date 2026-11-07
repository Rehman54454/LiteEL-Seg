# Phase 3: PV-S3-way training (e7 recipe) for 5 seeds of the final_e6 network, G2 and the two baselines chosen by
# validation in Phase 2; the official PV-S3 code run; then one evaluation pass (PV-S3 evaluation list, both metrics).
. "$PSScriptRoot\common.ps1"

foreach ($seed in 43, 44, 45, 46) { Train "configs/train/e7_pvs3_protocol.yaml" $seed "e7_pvs3_protocol_s$seed" $null }
foreach ($seed in 45, 46) { Train "configs/train/g2_pvs3_protocol.yaml" $seed "g2_pvs3_protocol_s$seed" $null }

$names = @{ b1 = "ps_b1_lraspp"; b2 = "ps_b2_segformer_b0"; b3 = "ps_b3_unet_r18"; b4 = "ps_b4_dlv3p_mnv2" }
$best = (Get-Content outputs/paper_suite/selection.json -Raw | ConvertFrom-Json).best_two
foreach ($b in $best) {
    foreach ($seed in 42, 43, 44, 45, 46) {
        $run = if ($seed -eq 42) { "$($names[$b])_pvs3" } else { "$($names[$b])_pvs3_s$seed" }
        Train "configs/train/$($names[$b])_pvs3.yaml" $seed $run $null
    }
}

Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') official PV-S3 code (env pvs3) ==="
powershell -ExecutionPolicy Bypass -File "$PSScriptRoot\pvs3_official_run.ps1"
Check "official PV-S3 run"
& $py scripts/paper_suite/progress.py --note "official PV-S3 code run finished"

Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') Phase 3 evaluation (PV-S3 list) ==="
& $py scripts/paper_suite/test_eval.py --models e6_pvs3 g2_pvs3 ($best | ForEach-Object { "${_}_pvs3" })
Check "phase 3 evaluation"
PhaseDone 3
