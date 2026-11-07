# push55: Step A (soups / interconnect bias / flip TTA on VAL) -> Step B retrains (lovasz_ft, long200, inter_cap20,
# seed 42) -> validation-only pick -> winner seeds 43/44 (if >= +0.5 over final_e6 on val) + Step A on its family
# -> final combination (val) -> the single TEST evaluation.
# One job at a time, always --resume, training runs skip the test split (--no-test). Re-run after a crash.
#   powershell -NoExit -ExecutionPolicy Bypass -File scripts\run_push55.ps1
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = if ($env:PAPER_PY) { $env:PAPER_PY } elseif (Test-Path "$env:USERPROFILE\miniconda3\envs\c2f-seg\python.exe") { "$env:USERPROFILE\miniconda3\envs\c2f-seg\python.exe" } else { "python" }  # set PAPER_PY to choose the interpreter
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

function Check($what) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host "=== $what FAILED (exit $LASTEXITCODE). Re-run this script to resume. ===" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

function Train($cfg, $extra) {
    $cmd = @("scripts/train.py", "--config", $cfg, "--resume", "--no-test")
    if ($extra) { $cmd += @("--set") + $extra }
    Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') start $cfg $extra ==="
    & $py @cmd
    Check "$cfg $extra"
}

Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') Step A on VAL: final_e6 seeds ==="
& $py scripts/push55_val.py --tag final_e6 --config configs/train/final_e6.yaml --runs final_e6 final_e6_s43 final_e6_s44
Check "Step A final_e6"

Train "configs/train/lovasz_ft.yaml" $null
Train "configs/train/long200.yaml" $null
Train "configs/train/inter_cap20.yaml" $null

$win = (& $py scripts/select_push55.py winner).Trim()
$seeds = (& $py scripts/select_push55.py seeds).Trim()
if (-not $win) { Write-Host "selection failed" -ForegroundColor Red; exit 1 }
Write-Host "=== validation winner of Step B: $win | >= +0.5 over final_e6: $seeds ===" -ForegroundColor Cyan
if ($seeds -eq "yes") {
    foreach ($seed in 43, 44) {
        $extra = @("seed=$seed", "run_name=${win}_s$seed")
        if ($win -eq "lovasz_ft") { $extra += "train.init_from=outputs/checkpoints/final_e6_s$seed/last.pt" }
        Train "configs/train/$win.yaml" $extra
    }
    Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') Step A on VAL: $win seeds ==="
    & $py scripts/push55_val.py --tag $win --config "configs/train/$win.yaml" --runs $win "${win}_s43" "${win}_s44"
    Check "Step A $win"
}
$final = (& $py scripts/select_push55.py final).Trim()
Check "final selection"
Write-Host "=== final combination (val): $final ===" -ForegroundColor Cyan

Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') single TEST evaluation ==="
& $py scripts/push55_test.py
Check "test evaluation"
Set-Content -Path "outputs/logs/push55/push55_done.txt" -Value "finished $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "=== push55 finished ===" -ForegroundColor Green
