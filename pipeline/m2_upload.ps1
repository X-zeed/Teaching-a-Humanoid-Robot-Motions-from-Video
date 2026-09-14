# M2 - publish a motion npz to the WandB registry so training can pull it.
#
#   powershell -File pipeline\m2_upload.ps1 -Clip MOVE2
#
# Requires `C:\isaacsim\python.bat -m wandb login` to have been run once, and a
# registry named "Motions" (artifact type: All Types) to exist in the org.

param(
    [string]$Clip   = "MOVE2",
    [string]$Entity = "billwachi2550-"
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$repo = Join-Path $root "third_party\whole_body_tracking"
$npz  = Join-Path $root "data\npz\$Clip\$Clip.npz"

if (-not (Test-Path $npz)) { throw "missing npz: $npz  (run m2_csv_to_npz.ps1 first)" }

$env:WANDB_ENTITY = $Entity
Push-Location $repo
try {
    & C:\isaacsim\python.bat scripts\upload_npz.py --input_file $npz --output_name $Clip
}
finally { Pop-Location }
