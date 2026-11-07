# Phase 6: efficiency / deployment numbers (GPU + ONNX Runtime CPU) for every main model and baseline.
. "$PSScriptRoot\common.ps1"
$keys = @("g2", "e6", "r50", "b1", "b2", "b3", "b4")
& $py scripts/paper_suite/efficiency.py --models $keys
Check "efficiency"
PhaseDone 6
