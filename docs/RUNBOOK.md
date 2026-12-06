# Runbook - running the whole pipeline yourself

Every stage is a script in `pipeline/`. Nothing here needs Claude; this file is the whole procedure.
Background on *why* each choice was made is in [PLAN.md](PLAN.md).

`<clip>` below is a short name for one motion, e.g. `MOVE2`. Keep it consistent across all stages -
every script derives its paths from it.

## The short version - three icons on the Desktop

| Icon | What it does |
|---|---|
| **G1 - Train Policy** | asks for the motion name and robot count, then trains. Resumes from the newest checkpoint and restarts itself if the machine dies. |
| **G1 - Stop Training** | stops the watchdog and Isaac Sim. Checkpoints are kept. |
| **G1 - Play Policy** | opens Isaac Sim and plays the newest trained policy under full physics. |
| **G1 - Train (record video)** | trains headless, but renders a clip every 2000 iterations and uploads it to the W&B run, so the robot can be watched from a browser. |
| **G1 - Train (watch live)** | opens Isaac Sim's window on 64 environments and trains in view. Drawing every robot each frame makes this several times slower - it is for looking, not for producing a policy. |

Stages 1-3 (video to motion file) still need a terminal - they run in WSL and only happen once per
new clip. Stages 4-5 are the loop you repeat, and those are the icons above.

**There is no way to train from inside the Isaac Sim window.** Isaac Sim has no RL training UI; the
training script launches Isaac Sim, not the other way round. The icons are the closest thing to a
GUI, and they run exactly the commands documented below.

---

## One-time setup (already done on this machine)

| What | How |
|---|---|
| Isaac Sim 5.0 + Isaac Lab 2.2.1 | installed at `C:\isaacsim`, `C:\IsaacLab` - see [SETUP_WINDOWS.md](SETUP_WINDOWS.md) |
| GVHMR + GMR in WSL | conda envs `gvhmr`, `gmr` - see [SETUP_WSL.md](SETUP_WSL.md) |
| BeyondMimic installed | `C:\isaacsim\python.bat -m pip install -e source/whole_body_tracking torch==2.7.0 torchvision==0.22.0` |
| W&B | `C:\isaacsim\python.bat -m wandb login`, plus a registry named `Motions` (type: All Types) |
| Power settings | sleep/screen-off = 0 on AC and battery; CPU capped at 80% |

**Always pin torch** when pip-installing into Isaac Sim's python, or pip silently swaps in a CPU build.

**Only one Isaac Sim can run at a time.** A second instance dies with a one-line
`There was an error running python.` and nothing else. Close `kit.exe` before starting anything.

---

## Stage 1 - video to human pose (WSL)

```bash
wsl
conda activate gvhmr && cd ~/GVHMR
python tools/demo/demo.py --video=<your_video.mp4> -s
```
Copy the result to `data/gvhmr/<clip>/hmr4d_results.pt` and the source video to `data/raw/`.

## Stage 2 - retarget to the G1 (WSL)

```bash
wsl
bash /mnt/c/Bill/Project/g1-video2motion/pipeline/m1_retarget.sh <clip>
bash /mnt/c/Bill/Project/g1-video2motion/pipeline/m1_pkl_to_csv.sh <clip>
```
Produces `data/retargeted/<clip>/csv/unitree_g1_<clip>.csv`.
Add `--record_video` to the first script to get a MuJoCo playback to eyeball (it drops to ~1.5 FPS,
so only do that when you want the video).

## Stage 3 - build the motion file and publish it (Windows)

```bash
powershell -File C:\Bill\Project\g1-video2motion\pipeline\m2_csv_to_npz.ps1 -Clip <clip>
powershell -File C:\Bill\Project\g1-video2motion\pipeline\m2_upload.ps1 -Clip <clip>
```
The npz must contain a file named literally `motion.npz` - `m2_upload.ps1` handles that. To sanity-check
it in the GUI before training:
```bash
cd C:\Bill\Project\g1-video2motion\third_party\whole_body_tracking
C:\isaacsim\python.bat scripts\replay_npz.py --motion_file ..\..\data\npz\<clip>\<clip>.npz
```
This is kinematic playback - the robot is posed frame by frame, gravity is not applied. It is not
the robot balancing.

### Ground the motion before training

GVHMR's vertical translation drifts, which leaves the retargeted motion floating. Check it, and fix it
if the lower foot is not roughly flat:

```bash
C:\isaacsim\python.bat C:\Bill\Project\g1-video2motion\pipeline\m2_ground_csv.py --clip <clip>
```
Then re-run `m2_csv_to_npz.ps1` against `<robot>_<clip>_grounded.csv` and upload that.
On MOVE2 this cut the lower foot's height range from 9 cm to 2 mm.

**Only use it when at least one foot is on the floor throughout** - it would flatten a real jump.

## Stage 4 - train (Windows, hours)

```bash
powershell -File C:\Bill\Project\g1-video2motion\pipeline\m3_watchdog.ps1 -RunName <clip> -NumEnvs 1024
```
Use the watchdog rather than `m3_train.ps1`: this machine hard-powers-off under sustained load, and the
watchdog restarts the run from the newest checkpoint and keeps `keep_awake.ps1` alongside it.
Checkpoints land every 100 iterations, so a crash costs minutes.

Watch progress on <https://wandb.ai/billwachi2550-/g1-video2motion>, or read the log:
```bash
powershell -Command "Get-Content C:\Bill\Project\g1-video2motion\experiments\train_*.log -Tail 40"
```

**Reading the numbers**
- `Mean episode length` maxes out at **500** (`episode_length_s` 10 s x 50 Hz), not at the clip's
  frame count. 465+ means the robot is surviving to timeout almost every episode.
- Once episode length is near 500, `Mean reward` is the metric that matters - it tracks how *accurately*
  the motion is followed. Stop when it stops climbing over a few thousand iterations.
- Both numbers wobble run to run; one dip is noise, not a plateau.

To stop: `taskkill /F /IM kit.exe`, and stop the watchdog first or it will restart the run.

## Stage 5 - watch the trained policy

Double-click **`G1 - Play Policy`** on the Desktop, or:
```bash
powershell -File C:\Bill\Project\g1-video2motion\pipeline\m3_play.ps1
```
It picks the newest checkpoint by iteration number on its own, and passes the clip's npz as
`--motion_file` (required: only `--wandb_path` can resolve the motion from a run's artifacts, so a
local checkpoint has no other way to know which motion to track). To pin one:
```bash
powershell -File C:\Bill\Project\g1-video2motion\pipeline\m3_play.ps1 -Run <run_folder> -Checkpoint model_7200.pt
```

Unlike stage 3's replay, this one runs full physics - the robot is balancing itself.

**Pass `--start_frame 0` when comparing against the source video.** By default every episode starts at
a randomly sampled point in the motion, so the playback begins mid-motion and repeats sections after a
reset - it looks like the policy is doing extra moves when it is replaying the same one.

To build the side-by-side:
```bash
wsl bash /mnt/c/Bill/Project/g1-video2motion/pipeline/compare_playback.sh MOVE2 <policy_video.mp4>
```

---

## Watch the policy live in MuJoCo, without ROS

This is the check that matters for the real robot, and it costs no GPU - MuJoCo is CPU-only, so it
runs alongside a training job without slowing it down.

```bash
wsl -d Ubuntu-24.04 -- bash -lc "cd /mnt/c/Bill/Project/g1-video2motion && ~/mjsim/bin/python pipeline/m4_standalone_sim2sim.py --policy experiments/final/<policy>/policy.onnx --motion data/npz/MOVE2g/MOVE2g.npz --model experiments/simcheck/mjcf/g1.xml --live"
```

Drop `--live` and pass `--video out.mp4` to record instead of watching. `--live` paces the control
loop against wall-clock time, waits 3 s before the robot moves, and holds the window open after the
motion ends - the motion is only 11 s, and closing on the last frame made the window look like it had
never opened. The tilt report prints after the window is closed.

The venv is `~/mjsim` inside Ubuntu-24.04 (`mujoco`, `onnxruntime`, `imageio`); rebuild it with
`python3 -m venv ~/mjsim && ~/mjsim/bin/pip install mujoco onnxruntime imageio imageio-ffmpeg numpy`.

---

## After a sim2sim run, check the simulator actually died

Closing the MuJoCo window does not stop `mujoco_sim`. Two of them survived a test here and sat at
~400% CPU each, starving the trainer's data loading - iteration time went from 4.7 s to 5.5 s, about
14% slower, with no sign of it on the Windows side.

```bash
wsl -d Ubuntu-24.04 -e bash -c 'ps -eo comm,pcpu --sort=-pcpu | head -5'
wsl -d Ubuntu-24.04 -e bash -c 'pkill -f mujoco_sim; pkill -f "ros2 launch"'
```

`nvidia-smi` will not show these - they burn CPU, not GPU. Check with `ps` inside the distro.

## When something breaks

| Symptom | Cause | Do this |
|---|---|---|
| `There was an error running python.` and nothing else | a second Isaac Sim, or an argparse error Kit swallowed | `taskkill /F /IM kit.exe`, then re-run and read the log from the top |
| Training stops with no error, log ends mid-line | the machine hard-powered off | the watchdog resumes on its own; if it was not running, restart it |
| Machine sleeps during a run | nothing is holding a power request | `keep_awake.ps1` must be running - the watchdog starts it |
| `IndexError` on a path, or `/tmp` not found | upstream assumes Linux | look for a patch on the fork's `isaaclab-2.2.1-windows` branch before writing a new one |
| `FileNotFoundError: ...\logs\rsl_rl\g1_flat` | `play.py` and `train.py` resolve `logs/` against the **current directory**, so running them from anywhere else (e.g. `C:\Windows\System32`) looks in the wrong place | use the Desktop icons, or `cd /d C:\Bill\Project\g1-video2motion\third_party\whole_body_tracking` first |
| Training resumes but reward reads ~0 | the stats buffer restarts empty | wait a few iterations; the weights are intact |
| A Linux GUI window never appears, but penguin icons sit on the taskbar and will not open | WSLg is wedged - the window exists, the compositor cannot show it | `wsl --shutdown`, wait ~10 s, then re-run. Training is unaffected: it runs on Windows, not in WSL |
| `OSError: [WinError 4551] An Application Control policy has blocked this file` | Windows Application Control refuses to load `mujoco.dll` under `C:\isaacsim` | run MuJoCo from WSL instead (above). Changing that policy is a machine security setting, not a project fix |

## Where things live

| Path | What |
|---|---|
| `data/raw/` | source videos |
| `data/gvhmr/<clip>/` | GVHMR output |
| `data/retargeted/<clip>/` | GMR pickles and csv |
| `data/npz/<clip>/` | motion files for training |
| `third_party/whole_body_tracking/logs/rsl_rl/g1_flat/<run>/` | checkpoints (`model_N.pt`) and onnx exports |
| `experiments/` | training logs |

`data/` and `experiments/` are gitignored. Our patches to BeyondMimic live on
`X-zeed/whole_body_tracking`, branch `isaaclab-2.2.1-windows`.
