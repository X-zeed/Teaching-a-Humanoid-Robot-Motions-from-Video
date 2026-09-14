# Play the newest trained policy in the Isaac Sim GUI.
#
#   powershell -File pipeline\m3_play.ps1              # newest checkpoint
#   powershell -File pipeline\m3_play.ps1 -Run 2026-09-14_09-32-05_x-w1 -Checkpoint model_7200.pt
#
# play.py resolves --load_run against ./logs, so this has to run from the repo.

param(
    [string]$Run        = "",
    [string]$Checkpoint = "",
    [string]$Clip       = "MOVE2",
    [int]$NumEnvs       = 2
)

$ErrorActionPreference = "Stop"

$root    = Split-Path -Parent $PSScriptRoot
$repo    = Join-Path $root "third_party\whole_body_tracking"
$motion  = Join-Path $root "data\npz\$Clip\$Clip.npz"
$logRoot = Join-Path $repo "logs\rsl_rl\g1_flat"

if (-not (Test-Path $motion)) {
    Write-Host "No motion file at $motion - run the M2 stage for '$Clip' first." -ForegroundColor Red
    exit 1
}

if (Get-Process kit -ErrorAction SilentlyContinue) {
    Write-Host "Isaac Sim (kit.exe) is already running - close it first, only one instance can run." -ForegroundColor Red
    exit 1
}

if (-not $Run -or -not $Checkpoint) {
    # Newest model_N.pt ranked by N across every run folder, ignoring model_0.
    $best = $null
    foreach ($d in Get-ChildItem $logRoot -Directory -ErrorAction SilentlyContinue) {
        foreach ($f in Get-ChildItem (Join-Path $d.FullName "model_*.pt") -ErrorAction SilentlyContinue) {
            if ($f.Name -match '^model_(\d+)\.pt$') {
                $n = [int]$Matches[1]
                if ($n -gt 0 -and (-not $best -or $n -gt $best.Iter)) {
                    $best = [PSCustomObject]@{ Run = $d.Name; File = $f.Name; Iter = $n }
                }
            }
        }
    }
    if (-not $best) { Write-Host "No checkpoint found under $logRoot" -ForegroundColor Red; exit 1 }
    if (-not $Run)        { $Run = $best.Run }
    if (-not $Checkpoint) { $Checkpoint = $best.File }
    Write-Host "newest checkpoint: $Run / $Checkpoint (iteration $($best.Iter))" -ForegroundColor Cyan
}

Push-Location $repo
try {
    Write-Host "launching Isaac Sim - first start can take a few minutes while shaders compile..." -ForegroundColor Cyan
    & C:\isaacsim\python.bat scripts\rsl_rl\play.py `
        --task=Tracking-Flat-G1-v0 --num_envs=$NumEnvs `
        --load_run $Run --checkpoint $Checkpoint `
        --motion_file $motion
}
finally { Pop-Location }
