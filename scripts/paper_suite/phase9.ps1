# Phase 9: reproducibility package release/ (copies only; nothing is uploaded).
. "$PSScriptRoot\common.ps1"
& $py scripts/paper_suite/make_release.py
Check "release package"
PhaseDone 9
