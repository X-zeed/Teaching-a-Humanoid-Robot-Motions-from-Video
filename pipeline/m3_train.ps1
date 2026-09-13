# M3 - train the motion-tracking policy, detached from the calling session.
#
# A plain foreground launch dies when the shell that started it goes away
# (that is how the MOVE2-v2 run was lost at iteration 185). Start-Process
# detaches it, so the run survives the session.
#
#   powershell -File pipeline\m3_train.ps1 -RunName MOVE2-v3

param(
    [string]$Motion  = "MOVE2",
    [string]$RunName = "MOVE2-v1",
    [int]$NumEnvs    = 2048,
    [string]$Entity  = "billwachi2550-",
    [string]$Org     = "billwachi2550--org",
    [string]$Project = "g1-video2motion"
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$repo = Join-Path $root "third_party\whole_body_tracking"
$log  = Join-Path $root "experiments\train_$RunName.log"

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $log) | Out-Null

# Only one Isaac Sim instance can run at a time; a second dies with an
# unhelpful one-line error.
if (Get-Process -Name kit -ErrorAction SilentlyContinue) {
    throw "Isaac Sim (kit.exe) is already running. Close it before training."
}

$cmd = "set WANDB_ENTITY=$Entity&& C:\isaacsim\python.bat scripts\rsl_rl\train.py " +
       "--task=Tracking-Flat-G1-v0 " +
       "--registry_name $Org/wandb-registry-motions/$Motion " +
       "--num_envs $NumEnvs --headless --logger wandb " +
       "--log_project_name $Project --run_name $RunName > `"$log`" 2>&1"

$p = Start-Process -FilePath "cmd.exe" -ArgumentList "/c", $cmd `
     -WorkingDirectory $repo -WindowStyle Hidden -PassThru

"started $RunName as PID $($p.Id)"
"log: $log"
