# Phase 5: pre-registered statistics (CPU only) for the main fair comparison, the PV-S3-way table and CSB.
. "$PSScriptRoot\common.ps1"
foreach ($g in "main", "pvs3", "csb") {
    & $py scripts/paper_suite/stats.py --group $g
    Check "stats $g"
}
PhaseDone 5
