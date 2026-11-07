# Phase 8: paper tables T1-T8 (Markdown + LaTeX booktabs), CPU only.
. "$PSScriptRoot\common.ps1"
& $py scripts/paper_suite/tables.py
Check "tables"
PhaseDone 8
