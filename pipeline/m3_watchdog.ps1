# Keep an M3 training run alive across the hard power-offs this machine suffers.
#
#   powershell -File pipeline\m3_watchdog.ps1 -RunName MOVE2
#
# The machine has hard-powered-off three times mid-training (no bluescreen, no
# WHEA error, no thermal event, plugged in each time), so the run has to be
# treated as something that can vanish at any moment. This watchdog:
#   1. starts (or resumes from the newest checkpoint) a training run,
#   2. holds a real power request while it lives (see keep_awake.ps1),
#   3. restarts it from the newest checkpoint whenever it disappears.
#
# Run it from a scheduled task at logon to also survive a reboot.

param(
    [string]$RunName    = "MOVE2",
    [string]$Motion     = "MOVE2",
    # Tracking-Flat-G1-v0 observes motion_anchor_pos_b and base_lin_vel, which only a simulator
    # knows exactly. Anything that leaves Isaac Sim needs the Wo-State-Estimation variant, which
    # drops both - a policy trained with them falls immediately in MuJoCo.
    [string]$Task       = "Tracking-Flat-G1-Wo-State-Estimation-v0",
    [int]$NumEnvs       = 1024,
    [int]$PollSeconds   = 60,
    [int]$StartGrace    = 300,   # seconds to allow Isaac Sim to boot before judging it dead
    [string]$Entity     = "billwachi2550-",
    [string]$Org        = "billwachi2550--org",
    [string]$Project    = "g1-video2motion",
    # Record a clip every -VideoInterval iterations and upload it to W&B, so the robot can be
    # watched from a browser while the run stays headless. Rendering costs a few seconds per clip.
    [switch]$Video,
    [int]$VideoInterval = 2000,
    [int]$VideoLength   = 300,
    # Open Isaac Sim's own window and watch every environment live. This renders all -NumEnvs robots
    # each frame and makes training several times slower; use a small -NumEnvs with it.
    [switch]$ShowWindow
)

$ErrorActionPreference = "Stop"

$root    = Split-Path -Parent $PSScriptRoot
$repo    = Join-Path $root "third_party\whole_body_tracking"
$logRoot = Join-Path $repo "logs\rsl_rl\g1_flat"
$expDir  = Join-Path $root "experiments"
New-Item -ItemType Directory -Force -Path $expDir | Out-Null

function Get-NewestCheckpoint {
    # Newest model_N.pt ranked by N, not by file time, and only among runs of this RunName.
    # Scanning every run folder would resume a fresh motion from a policy trained on a different
    # one - the checkpoint loads fine and the training silently continues from the wrong reference.
    $best = $null
    foreach ($d in Get-ChildItem $logRoot -Directory -ErrorAction SilentlyContinue |
                   Where-Object { $_.Name -like "*_$RunName-w*" }) {
        foreach ($f in Get-ChildItem (Join-Path $d.FullName "model_*.pt") -ErrorAction SilentlyContinue) {
            if ($f.Name -match '^model_(\d+)\.pt$') {
                $n = [int]$Matches[1]
                if ($n -gt 0 -and (-not $best -or $n -gt $best.Iter)) {
                    $best = [PSCustomObject]@{ Run = $d.Name; File = $f.Name; Iter = $n }
                }
            }
        }
    }
    $best
}

function Start-Run([string]$tag) {
    # A unique log per launch. Reusing one name silently loses the run: if anything still holds the
    # previous file, cmd's redirect fails and the process exits before writing a single line.
    $stamp  = Get-Date -Format "yyyyMMdd_HHmmss"
    $log    = Join-Path $expDir "train_${tag}_$stamp.log"
    $resume = ""
    $ckpt   = Get-NewestCheckpoint
    if ($ckpt) {
        $resume = " --resume True --load_run $($ckpt.Run) --checkpoint $($ckpt.File)"
        "resuming from $($ckpt.Run)/$($ckpt.File) (iteration $($ckpt.Iter))"
    } else {
        "no checkpoint found - starting fresh"
    }

    # Isaac Sim renders nothing unless asked. --headless is the fast path and the default; a window
    # draws every environment each frame, and recording draws one of them every -VideoInterval.
    $displayFlag = if ($ShowWindow) { "" } else { "--headless" }
    $videoFlags  = if ($Video) { "--video --video_interval $VideoInterval --video_length $VideoLength " } else { "" }
    if ($Video -and -not $ShowWindow) { $displayFlag = "--headless --enable_cameras" }

    $inner = "set WANDB_ENTITY=$Entity&& C:\isaacsim\python.bat scripts\rsl_rl\train.py " +
             "--task=$Task " +
             "--registry_name $Org/wandb-registry-motions/$Motion " +
             "--num_envs $NumEnvs $displayFlag --logger wandb " + $videoFlags +
             "--log_project_name $Project --run_name $tag$resume > `"$log`" 2>&1"

    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine      = "cmd.exe /c `"$inner`""
        CurrentDirectory = $repo
    }
    if ($r.ReturnValue -ne 0) { throw "Win32_Process.Create failed with $($r.ReturnValue)" }
    "started $tag (PID $($r.ProcessId)), log $log"
}

function Start-KeepAwake {
    if (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" |
        Where-Object { $_.CommandLine -like "*keep_awake.ps1*" }) { return }
    $ka = Join-Path $PSScriptRoot "keep_awake.ps1"
    [void](Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$ka`" -Process kit"
    })
    "keep_awake started"
}

$attempt = 0
while ($true) {
    $attempt++
    $tag = "$RunName-w$attempt"

    if (Get-Process kit -ErrorAction SilentlyContinue) {
        "kit.exe already running - watching it instead of starting a new run"
    } else {
        Start-Run $tag
        Start-Sleep -Seconds $StartGrace
    }

    Start-KeepAwake

    while (Get-Process kit -ErrorAction SilentlyContinue) {
        Start-Sleep -Seconds $PollSeconds
    }

    "$(Get-Date -Format o)  run ended - restarting from the newest checkpoint"
    Start-Sleep -Seconds 20
}
