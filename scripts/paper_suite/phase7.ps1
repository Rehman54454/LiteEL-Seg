# Phase 7: all paper figures (1-3 run seed-42 models on the GPU; 4-8 read result files).
. "$PSScriptRoot\common.ps1"
& $py scripts/paper_suite/figures.py --only 1 2 3 4 5 6 7 8
Check "figures"
PhaseDone 7
