# M3 - train the motion-tracking policy, outside this session's process tree.
#
#   powershell -File pipeline\m3_train.ps1 -RunName MOVE2-v5
#   powershell -File pipeline\m3_train.ps1 -RunName MOVE2-v5 -LoadRun 2026-09-14_01-02-30_MOVE2-v3 -LoadCheckpoint model_1000.pt
#
# Why WMI and not Start-Process: Claude Code (and most terminals) put their
# children in a Windows Job Object, and closing the session kills everything in
# that job - Start-Process included. That is how MOVE2-v2 died at iteration 185
# and MOVE2-v3 at 1490. A process created through Win32_Process.Create is
# parented to WmiPrvSE instead, so it is outside the job and survives.

param(
    [string]$Motion         = "MOVE2",
    [Parameter(Mandatory = $true)][string]$RunName,
    [int]$NumEnvs           = 2048,
    [string]$LoadRun        = "",
    [string]$LoadCheckpoint = "",
    [string]$Entity         = "billwachi2550-",
    [string]$Org            = "billwachi2550--org",
    [string]$Project        = "g1-video2motion"
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$repo = Join-Path $root "third_party\whole_body_tracking"
$log  = Join-Path $root "experiments\train_$RunName.log"

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $log) | Out-Null

# Only one Isaac Sim instance can run at a time; a second dies with a one-line
# error that explains nothing.
if (Get-Process -Name kit -ErrorAction SilentlyContinue) {
    throw "Isaac Sim (kit.exe) is already running. Close it before training."
}

$resume = ""
if ($LoadRun) {
    $resume = " --resume True --load_run $LoadRun"
    if ($LoadCheckpoint) { $resume += " --load_checkpoint $LoadCheckpoint" }
}

$inner = "set WANDB_ENTITY=$Entity&& C:\isaacsim\python.bat scripts\rsl_rl\train.py " +
         "--task=Tracking-Flat-G1-v0 " +
         "--registry_name $Org/wandb-registry-motions/$Motion " +
         "--num_envs $NumEnvs --headless --logger wandb " +
         "--log_project_name $Project --run_name $RunName$resume > `"$log`" 2>&1"

$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine      = "cmd.exe /c `"$inner`""
    CurrentDirectory = $repo
}

if ($r.ReturnValue -ne 0) { throw "Win32_Process.Create failed with $($r.ReturnValue)" }

"started $RunName as PID $($r.ProcessId) (detached via WMI)"
"log: $log"
