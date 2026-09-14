# M2 - turn a retargeted csv into the npz the training stage consumes.
#
#   powershell -File pipeline\m2_csv_to_npz.ps1 -Clip MOVE2
#
# Runs headless and writes locally; upload with m2_upload.ps1 afterwards.

param(
    [string]$Clip     = "MOVE2",
    [string]$Robot    = "unitree_g1",
    [int]$InputFps    = 30
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$repo = Join-Path $root "third_party\whole_body_tracking"
$csv  = Join-Path $root "data\retargeted\$Clip\csv\${Robot}_$Clip.csv"
$npz  = Join-Path $root "data\npz\$Clip\$Clip.npz"
$log  = Join-Path $root "experiments\csv_to_npz_$Clip.log"

if (-not (Test-Path $csv)) { throw "missing csv: $csv  (run M1 first)" }
if (Get-Process kit -ErrorAction SilentlyContinue) {
    throw "Isaac Sim (kit.exe) is already running. Close it first."
}
New-Item -ItemType Directory -Force -Path (Split-Path $npz), (Split-Path $log) | Out-Null

Push-Location $repo
try {
    & C:\isaacsim\python.bat scripts\csv_to_npz.py `
        --input_file $csv --input_fps $InputFps `
        --output_name $Clip --output_file $npz `
        --no_wandb --headless *> $log
}
finally { Pop-Location }

if (Test-Path $npz) { "wrote $npz" } else { throw "no npz produced - see $log" }
