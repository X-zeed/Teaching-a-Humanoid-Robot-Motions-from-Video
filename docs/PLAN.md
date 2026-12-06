# Plan & decision log

Owner: Bill (github: `X-zeed`). Started 2026-09-13.

## Goal
Turn a monocular video of a human into a policy that makes a real Unitree G1 (29 dof)
reproduce that motion.

## Milestones

### M1 - Retarget (GMR, in WSL)
Input: `data/gvhmr/MOVE2/hmr4d_results.pt` (328 frames @ 30 fps, `smpl_params_global` present).
1. Clone GMR (`YanjieZe/GMR`) into `third_party/GMR` (fork under `X-zeed`).
2. Own conda env, Python 3.10, MuJoCo + mink. GMR is Ubuntu-only -> runs in WSL.
3. Obtain SMPL-X body models (requires an account at smpl-x.is.tue.mpg.de) -> place per GMR README.
4. `scripts/gvhmr_to_robot.py --robot unitree_g1 ...` -> `.pkl`, visually verify in MuJoCo viewer.
5. `scripts/batch_gmr_pkl_to_csv.py` -> `.csv` in the layout BeyondMimic expects.
**Done when:** a G1 csv exists and the MuJoCo playback looks like the source video.

**Result (2026-09-13):** done.
- `data/retargeted/MOVE2/unitree_g1_MOVE2.pkl` - 327 frames, 29 dof, all finite,
  joint range +/-1.73 rad, root height ~0.83 m.
- `data/retargeted/MOVE2/csv/unitree_g1_MOVE2.csv` - 327 x 36 = root_pos(3) + root_rot(4) + dof_pos(29).
- `data/retargeted/MOVE2/retarget_check_MOVE2.mp4` - MuJoCo playback for visual check.
- Retarget ran at ~65 FPS headless; `--record_video` drops to ~1.5 FPS (offscreen GL), so record only when needed.
- IK config used: `general_motion_retargeting/ik_configs/smplx_to_g1.json`. No patches to GMR were needed.

### M2 - Replay in Isaac Sim
1. Fork + clone `HybridRobotics/whole_body_tracking` into `third_party/whole_body_tracking`.
2. It targets Isaac Lab 2.1 / Isaac Sim 4.5 / Linux; we run 2.2.1 / 5.0 / Windows -> expect patches.
   Keep every patch as a commit on our fork, and record it in the Patch log below.
3. `csv_to_npz.py` needs a **W&B registry** for motions -> create one, log the MOVE2 motion.
4. Replay the npz in Isaac Sim and compare against the csv.
**Done when:** the G1 in Isaac Sim plays the motion kinematically without drift or joint-limit blowups.

**Progress (2026-09-13):**
- The package imports cleanly on Isaac Lab 2.2.1 / Isaac Sim 5.0 / Windows and registers
  `Tracking-Flat-G1-v0` - no porting patches were needed for import.
- `unitree_description.tar.gz` extracted into `source/whole_body_tracking/whole_body_tracking/assets/`.
  It ships URDF/MJCF only; `G1_CYLINDER_CFG` uses `UrdfFileCfg`, so Isaac Sim converts at runtime and no
  USD is required.
- Installed into Isaac Sim's python with torch pinned; only `onnx_ir` and `onnxscript` were added.
- `data/npz/MOVE2/MOVE2.npz` produced: 544 frames @ 50 fps (= 327 @ 30 fps), 29 joints, 30 bodies,
  all finite, unit quaternions, root height 0.80-0.92 m.
- **Verified numerically against the source csv:** root_pos matches to 6.3e-07; joint_pos is an exact
  1:1 permutation of the csv columns with a 1.1e-05 residual (float32). Isaac Lab orders joints
  breadth-first, the csv uses Unitree motor order - not a bug. Peak |joint_vel| 14.2 rad/s,
  |body_lin_vel| 4.4 m/s.
- **Visual replay confirmed (2026-09-14):** `replay_npz.py --motion_file ...` in the GUI shows the G1
  reproducing the MOVE2 motion, no drift or joint-limit blowups. M2's kinematic check is done.
- **W&B registry done (2026-09-14):** registry `Motions` (type All) created, `MOVE2.npz` uploaded and
  linked. Verified by downloading it back: `billwachi2550--org/wandb-registry-motions/MOVE2:latest`
  contains `motion.npz` with joint_pos (544, 29) @ 50 fps.
  - Account `billwachi2550`, team entity `billwachi2550-`, so `WANDB_ENTITY=billwachi2550-` and the
    registry path uses the org form `billwachi2550--org` (note the double dash).
  - The artifact must contain a file literally named `motion.npz` - `replay_npz.py` and `train.py`
    look that name up inside the downloaded artifact.

**M2 is complete.**

**Gotcha:** only one Isaac Sim instance can run at a time. Launching a second one (e.g. the desktop
shortcut plus a script) makes the second die immediately with only `There was an error running python.`
in the log - the contention shows up earlier as `DriverShaderCacheManager::init() called with a
different graphics interface`. Close all `kit.exe` before running a script.

**Gotcha:** scripts must be run as `C:\isaacsim\python.bat <script>`. The desktop shortcut opens a bare
editor with an empty Stage and runs nothing.

Pre-existing, unrelated: `isaaclab_tasks` fails to import one Franka stack task because
typing_extensions 4.16.0 breaks `torch._dynamo` on torch 2.7.0. It does not affect this pipeline.

### M3 - Train
`Tracking-Flat-G1-v0`, ~2048 envs, headless, expect hours on the RTX 3080 laptop.
**Done when:** tracking reward plateaus and `play.py` shows the motion tracked in sim.

**M3 result (2026-09-14):** trained to ~7,200 iterations on the MOVE2 motion
(`logs/rsl_rl/g1_flat/2026-09-14_09-32-05_x-w1/model_7200.pt`).
Mean reward 29.0, mean episode length 494.6 / 500 (99%).

Visual check in `play.py`: the G1 reproduces the motion under full physics.
**Observed artifact: a small hop during the kick.** Reward and episode length cannot see this - the
policy is scored on tracking error, and a brief airborne moment that still tracks the reference
closely costs it almost nothing. Things to weigh before M5:
- It may be faithful: if the source motion shifts weight sharply, a real person's foot does leave the
  ground, and the retarget may have preserved that.
- It may be the policy cheating: hopping is a cheap way to hit an anchor position the legs cannot
  reach by shifting weight, and it is exactly the kind of behaviour that does not survive contact
  with real hardware.
Compare the recorded playback against `data/raw/Move2.mp4` at that moment before deciding. If it is
the second case, candidates are a contact/feet-airtime penalty or more training - not more reward.

**Two playback gotchas found while reviewing M3 (2026-09-14):**

1. **The playback started mid-motion and repeated a section.** `_adaptive_sampling` draws a random
   phase on every reset - correct for training, since the policy must learn every part of the motion,
   but it makes an evaluation replay begin partway through and, after a reset, replay a section it
   already did. On MOVE2 this showed up as the robot kicking twice (~3 s and ~8 s) while the source
   video kicks once, which looks exactly like the policy inventing a move. Fixed with
   `MotionCommandCfg.fixed_start_step` / `play.py --start_frame 0`; unset by default, so training is
   unchanged. **Always pass `--start_frame 0` when comparing against a source video.**

2. **The reference motion itself leaves the ground.** Measured on `MOVE2.npz`: the lower foot's height
   swings between 0.054 and 0.144 m and both feet rise together, while the root climbs from 0.80 m to
   0.91 m and peaks at the kick. So the hop seen during the kick is the policy *tracking* the
   reference, not the policy cheating - the reference has it. Whether the reference is faithful to the
   video (a boxer really does bounce, and the pelvis does rise on a kick) or is vertical drift from
   GVHMR's global translation is still open, and it is an M1 data question, not an RL one. More
   training will not change it.

### M1 defect found and fixed: vertical drift in the reference motion (2026-09-14)

The hop during the kick traced back to the data, not the policy. Measured on `MOVE2.npz`, the lower
foot's height wanders over a 9 cm range (0.054-0.144 m) - 74% of frames sit more than 2 cm above the
clip minimum, and it drifts slowly (mean |dz/dt| 0.045 m/s) rather than bouncing. Cropping the source
video to the feet over 4.6-7.0 s shows both feet flat on the floor for that entire window, so the
motion is wrong, not the person.

This is GVHMR's global translation: vertical position recovered from a single camera drifts. The
policy was being trained to follow a target that floats up and down by 9 cm, so it learned to bob -
and that is exactly the kind of behaviour that breaks on hardware.

**Fix:** `pipeline/m2_ground_csv.py` computes, per frame, how far the lower foot sits above its
contact height and subtracts that from the csv's root height; re-running `csv_to_npz` then produces
velocities consistent with the corrected positions.

| | before | after |
|---|---|---|
| lower-foot height range | 0.090 m | **0.002 m** |
| std | 0.0215 | 0.0002 |
| joint angle range | +/-1.73 rad | +/-1.73 rad (unchanged) |

It assumes at least one foot is on the floor at all times - true for MOVE2, wrong for any motion with
a real jump. Check before reusing it.

Training restarted from scratch on the grounded motion (`MOVE2g`); the old 7,200 iterations were
trained against the drifting reference and cannot be resumed onto a different one. The watchdog now
only resumes from runs matching its own `-RunName`, so a fresh motion cannot silently pick up a policy
trained on another.

**M3 is done (2026-09-15).** Trained on the grounded motion `MOVE2g` to iteration 12,000.

| Metric | Value |
|---|---|
| Mean reward | 31.96 (best on the drifting motion was 29.00) |
| Mean episode length | 488 / 500 (98%) |
| Foot within 2 cm of the floor | 98.4% of steps (22.4% of steps were above it at iteration 1,000) |
| Peak support-foot lift during the kick | 4.1 cm (7.6 cm at iteration 1,000) |

Artifacts (gitignored, on disk):
```
experiments/final/MOVE2g/model_12000.pt   rsl_rl checkpoint
experiments/final/MOVE2g/policy.onnx      exported policy for M4/M5
experiments/final/MOVE2g/MOVE2g.npz       the reference it tracks
```
Source run `logs/rsl_rl/g1_flat/2026-09-15_09-09-04_MOVE2G-w1`; registry
`billwachi2550--org/wandb-registry-motions/MOVE2g`.

**The one open deviation:** the support foot lifts ~4 cm during the kick against a reference that
never exceeds 0.2 cm. It fell steadily with training (7.6 -> 5.8 -> 3.2 cm) and has sat between 3 and
5 cm since iteration 5,000, so it looks like this motion's floor rather than something more training
fixes - the G1's hip cannot reach the human's kick height, and lifting slightly is how it closes the
gap. Watch it in M4 and M5: landing impact is exactly where engines and reality disagree most.

### M4 - sim2sim
Run the exported policy in MuJoCo via `motion_tracking_controller`, and check it survives a different
physics engine before touching hardware.

**Blocker found (2026-09-15): the deployment stack needs Ubuntu 24.04, our WSL is 26.04.**

`motion_tracking_controller` is not a Python tool - it is a C++ ROS 2 **Jazzy** package built on
`legged_control2`, and it is what M5 uses too:
```
ros2 launch motion_tracking_controller mujoco.launch.py policy_path:=<onnx>   # M4
ros2 launch motion_tracking_controller real.launch.py  network_interface:=... # M5
```
ROS 2 Jazzy targets Ubuntu 24.04 (Noble), and the `legged_control2` and Unitree apt sources it needs
are published for `noble-jazzy-amd64` only. Our WSL distro is Ubuntu 26.04 ("resolute"), so those
packages cannot be installed there.

**Options:**
1. Install `Ubuntu-24.04` as a second WSL distro and build the ROS stack there. Matches upstream, and
   M5 needs this same stack regardless. `wsl --install -d Ubuntu-24.04`; ~760 GB free on C:.
2. Do M4 with a plain MuJoCo Python harness (or mjlab) instead. Lighter, but it is not the path M5
   runs on, so a pass there proves less.

Option 1 is the one that carries forward. Note for M5: the real robot connects over ethernet at a
static 192.168.123.11, and WSL's NAT networking will need bridging or a native Linux boot - check
before relying on WSL for hardware.

**Done (2026-09-15): `Ubuntu-24.04` installed as a second WSL distro** (the 26.04 one keeps GVHMR/GMR
and is untouched), ROS 2 Jazzy + legged_control2 + Unitree + MuJoCo installed, and `unitree_bringup`
and our `motion_tracking_controller` fork built. `pipeline/m4_install_ros.sh` does the whole thing
after one sudo prompt.

**The sim2sim launch runs and loads our policy:**
```
Successfully loaded 1 physics plugin(s)
Configured and activated state_estimator / walking_controller
Load Onnx model from .../policy.onnx successfully !
```
The controller reports `joint_pos 29, joint_vel 29, actions 29`, matching the G1 the policy was
trained on, and ran for 2.5 minutes with no error, fall or e-stop.

**The real cause: the policy was being started at t=0 (2026-09-16).**
`mujoco.launch.py` activated `walking_controller` immediately. On hardware the operator brings the
robot up in standby (`L1+A`) and only hands over to the policy (`R1+A`) once it is settled - the
launch skipped that. Started cold, the robot was at hip **+2.85 rad** (folded) on the very first
`/joint_states` message, which looked exactly like "the policy is bad" and cost a retrain to chase.

With `start_standby:=true` on our fork:

| moment | hip | knee | |
|---|---|---|---|
| standby settled | +0.31 | +0.66 | standing |
| 1 s after handover | +0.17 | +0.17 | standing |
| 6 s after handover | +0.58 | +0.39 | standing |

```
ros2 launch motion_tracking_controller mujoco.launch.py policy_path:=<onnx> start_standby:=true
ros2 control switch_controllers --deactivate standby_controller --activate walking_controller
```

Two things made this take far longer than it should have:
- `mujoco_sim` opens a **Wayland** window under WSLg, so `xlsclients` shows nothing and it looks
  headless. It is not - the window is there.
- `/odom` is the state estimator's output and diverges once the robot is down (x=175 m, z=-624 m
  here), and `/wrench_L*_FOOT` is not a ground-contact force. Neither can referee "is it standing".
  `/joint_states` can: a standing G1 sits near hip -0.3, knee +0.7; a hip past ~1.5 rad has folded.

**Still unresolved:** whether the Wo-State-Estimation retrain was necessary at all. It is the right
task for deployment regardless, so the run is not wasted, but the original policy was never given a
fair test.

**Earlier (wrong) conclusion, kept for the record: the policy falls immediately in MuJoCo (2026-09-15).** Not a packaging problem - the observation
vector assembles correctly (58+3+6+3+3+29+29+29 = 160, matching the ONNX input) and the metadata
carries the right joint order, gains, action scale and default pose.

The cause is the task we trained. `Tracking-Flat-G1-v0` observes **`motion_anchor_pos_b`** and
**`base_lin_vel`**, and both need to know where the robot is in the world:
- In Isaac Sim they are ground truth, and the robot's origin coincides with the motion's.
- Under `legged_control2` they come from a state estimator whose origin is its own, so at the very
  first step `motion_anchor_pos_b` is far from anything seen in training. The policy is immediately
  out of distribution, which is why it collapses instantly rather than drifting and falling later.

BeyondMimic ships the fix as a separate task:
```python
class G1FlatWoStateEstimationEnvCfg(G1FlatEnvCfg):
    self.observations.policy.motion_anchor_pos_b = None
    self.observations.policy.base_lin_vel = None
```
**Anything that leaves Isaac Sim must be trained on `Tracking-Flat-G1-Wo-State-Estimation-v0`.**
`m3_watchdog.ps1` now defaults to it; pass `-Task` to override. Retraining on it started as run `WSE`.

**Three environment traps hit on the way, all now handled by the script:**
1. `mujoco.launch.py` needs `ros-jazzy-mujoco-sim-ros2` (the simulator app), not just
   `ros-jazzy-mujoco-ros2-control` (the ros2_control plugin). Missing it fails with
   `package 'mujoco_sim_ros2' not found`.
2. The three buildfarms publish independently, so versions must be aligned together.
3. **packages.ros.org carries an unrelated project under the same `ros-jazzy-mujoco-ros2-control`
   name, with a version string that sorts higher**, so plain apt installs the wrong one and the
   physics plugin fails to register against `mujoco_sim_ros2::MujocoPhysicsPlugin` - the sim then
   starts with no controllers. An apt preference pins these names to the buildfarm.

**M4 is done (2026-09-25).** The fall in MuJoCo turned out to be a bug in our own sim2sim harness,
and training moved to MuJoCo Warp along the way - see
[The real cause, and training in MuJoCo Warp](#the-real-cause-and-training-in-mujoco-warp-2026-09-19-to-09-25)
below. The deployable policy is MW4 iteration 7,500.

### M5 - Real robot  *(deferred - needs the robot on site)*
Deploy via `HybridRobotics/motion_tracking_controller` onto the real G1. Safety first: hoist/gantry,
start from a slow/scaled motion.

Fallback prepared (2026-09-20): `pipeline/m5_npz_to_action.py` writes the motion as an (N, 17)
waist-and-arms action file at ~500 Hz for the motion player already on the robot
(`flyos_motion.service`). The twelve leg joints are never written, so Unitree's own balance
controller keeps the robot standing. It reproduces the upper body only, smoothed to the robot's own
1.52 deg/frame ceiling.

## Decision log
| Date | Decision | Why |
|---|---|---|
| 2026-09-13 | Isaac Sim 5.0 standalone zip + Isaac Lab 2.2.1 on Windows | Verified working; do not reinstall. |
| 2026-09-13 | Pin driver at 581.42 | R590/595.x crashes Isaac Sim's RTX renderer. |
| 2026-09-13 | GVHMR and GMR run in WSL, RL runs on Windows | Both are Ubuntu-only; Isaac Sim is the Windows install. |
| 2026-09-13 | `third_party/` = submodules on our own forks | We must patch BeyondMimic for Isaac Lab 2.2.1; upstream pins would fight us. |
| 2026-09-13 | Start with M1 before M2 | Retarget has no dependency on the Isaac Lab port; unblocks everything downstream. |
| 2026-09-13 | Fork GMR + whole_body_tracking to `X-zeed`, add as submodules | Patches must live on our own branch. |
| 2026-09-13 | Reuse GVHMR's `SMPLX_NEUTRAL.npz` for GMR via symlink | GVHMR already ships it; GMR's `smplx.create(..., ext="npz")` wants exactly that filename, so no SMPL-X account or README `ext` edit is needed. |
| 2026-09-13 | CPU-only torch in the `gmr` conda env | Default wheel drags ~4 GB of CUDA deps; at the measured 180 kB/s that is 6+ h. GMR is CPU-only work (SMPL-X forward + MuJoCo/mink IK); the GPU is used in M3, in a separate env on Windows. |

## Patch log (our changes to third_party forks)
All on branch `isaaclab-2.2.1-windows` of `X-zeed/whole_body_tracking` and
`X-zeed/motion_tracking_controller`.

| Repo | File | What | Why |
|---|---|---|---|
| whole_body_tracking | `scripts/csv_to_npz.py` | Added `--output_file` (default: system temp dir) and `--no_wandb`; return once written instead of looping forever | Output path was hard-coded to `/tmp/motion.npz`, which does not exist on Windows, and the registry upload was unconditional, so no npz could be produced without W&B |
| whole_body_tracking | `scripts/replay_npz.py` | `--registry_name` made optional, added `--motion_file` | Could not check an npz locally before a registry existed |
| whole_body_tracking | `scripts/upload_npz.py` | Rewrote as a CLI (`--input_file`, `--output_name`); adds the file into the artifact as `motion.npz` | Path and collection name were hard-coded, and logging under the local basename produced an artifact the replay/train scripts cannot read |
| whole_body_tracking | `utils/my_on_policy_runner.py` | Derive the ONNX filename with `os.path` instead of `split("/")` | POSIX-only path handling raised `IndexError` at the first checkpoint save on Windows |
| whole_body_tracking | `config/g1/agents/rsl_rl_ppo_cfg.py` | `save_interval` 500 -> 100 | The machine hard-powers-off under load; a crash now costs minutes, not ~390 iterations |
| whole_body_tracking | `scripts/rsl_rl/play.py` | Honour `--motion_file` when loading a local checkpoint | It was only read in the `--wandb_path` branch, so local playback failed config validation |
| whole_body_tracking | `mdp/commands.py`, `scripts/rsl_rl/play.py` | `MotionCommandCfg.fixed_start_step`, exposed as `--start_frame` | Random start phase made evaluation playback start mid-motion and repeat the kick |
| whole_body_tracking | `robots/g1.py`, `tracking_env_cfg.py` | Ankle trained against 40 Nm; wider friction; randomized actuator gains and link masses | Leave motor headroom and stop the policy assuming one contact model |
| whole_body_tracking | `tracking_env_cfg.py` | Pushes doubled and landed every 0.6-2.0 s; wider reset pose | Make recovery a skill the tracking reward cannot paper over |
| motion_tracking_controller | `launch/mujoco.launch.py` | `start_standby:=true` starts in standby, then hands over to the policy | Matches the hardware bring-up (`L1+A`, then `R1+A`); starting the policy at t=0 folded the robot |

GMR needed **no patches** - the stock `smplx_to_g1.json` IK config works as-is.

## Why training runs kept dying (investigated 2026-09-14)

Two runs died mid-training. The Windows System event log gives the real cause, and it is **not** the
job-object theory the launcher was first written against.

| Event | Time | What it says |
|---|---|---|
| MOVE2-v2 log stops mid-line | 00:51 | iteration 185 |
| Kernel-Power 41 | 00:59:25 | "rebooted without cleanly shutting down first" |
| Kernel-Power 109/577/578 | 00:59:59-01:00:18 | a separate *system-initiated* reboot from Active |
| MOVE2-v3 starts | 01:02:30 | |
| Kernel-Power 566 + 506 | 01:05:08 | **entered Modern Standby**, 2.5 min after training started |
| MOVE2-v3 log stops | 02:16 | iteration 1490 |
| Kernel-Power 41 | 08:53:52 | second unclean shutdown - it never left standby cleanly |

Supporting facts: no Kernel-Power 105 events, so the machine stayed on AC the whole time; no `Display`
TDR events, so the GPU driver did not reset; no minidumps, so there was no blue screen - the system
hung or lost power.

**Conclusion:** the machine entered Modern Standby (S0) while Isaac Sim was saturating the dGPU, and
hung. Both deaths fit this. `powercfg /a` confirms S0 low-power idle is the only standby state this
firmware offers, and S3 is disabled because of it.

Why the earlier power settings did not help: `Sleep after = 0` only blocks *idle-timeout* sleep.
On a Modern Standby machine the screen-off timeout (it was 60 s on AC) leads into standby on its own,
and `powercfg /requests` was empty - Isaac Sim never asserts a power request, so Windows considered the
machine idle while it was training.

**Fix applied:**
```
powercfg /setacvalueindex SCHEME_CURRENT SUB_VIDEO  VIDEOIDLE   0   # screen never off
powercfg /setdcvalueindex SCHEME_CURRENT SUB_VIDEO  VIDEOIDLE   0
powercfg /setdcvalueindex SCHEME_CURRENT SUB_SLEEP  STANDBYIDLE 0   # battery was still 180 s
powershell -File pipeline\keep_awake.ps1 -Process kit              # holds the actual request
```

`powercfg /requestsoverride PROCESS kit.exe SYSTEM AWAYMODE` was tried first and **does not work**:
an override only cancels requests a process already makes, and Isaac Sim makes none. Running
`powercfg /requests` as admin with the override in place still printed `SYSTEM: None.`

`pipeline/keep_awake.ps1` is the working fix - it calls `SetThreadExecutionState` with
`ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED`, holds it while `kit.exe` lives, and
releases it afterwards. Launch it (detached, via WMI) alongside every training run. Verify with
`powercfg /requests` from an elevated prompt: `kit`'s stand-in should appear under SYSTEM.

Note for anyone editing that script: Windows PowerShell 5.1 parses `0x80000000` as a negative Int32,
which will not convert to the `uint32` the API takes - the flags are built with explicit casts.

If a run dies again despite this, the next step is to disable Modern Standby outright
(`HKLM\SYSTEM\CurrentControlSet\Control\Power` -> `PlatformAoAcOverride` = 0, then reboot), which
makes the machine fall back to S3.

## Hard power-offs under load (2026-09-14)

After the Modern Standby fix, the machine hard-powered-off again at 09:26 - and this time with **no**
standby event beforehand, so standby does not explain it. What the logs rule out:

| Checked | Result |
|---|---|
| `Kernel-Power 41` | present at 00:59, 08:53, 09:26 - three unclean shutdowns |
| Minidumps | none - not a bluescreen |
| WHEA-Logger | no hardware errors |
| `Display` TDR | no GPU driver resets |
| Thermal events | none |
| Power source (`Kernel-Power 105`) | on AC throughout; charging normally at 27.6 W |
| GPU power limit | firmware-locked at 80 W, not adjustable |

All three deaths happened under sustained GPU load, while plugged in, with no software trace. That
pattern fits a power-delivery or thermal limit at the hardware level, which the event log cannot
confirm. **Root cause is unresolved**; the response is to make a crash cheap rather than keep hunting.

**Mitigations in place:**
- `save_interval` 500 -> 100, so a crash costs minutes rather than ~25 min of training.
- `pipeline/m3_watchdog.ps1` restarts the run from the newest `model_N.pt` whenever `kit.exe`
  disappears, and keeps `keep_awake.ps1` running alongside it. It picks the checkpoint by iteration
  number across all run folders, not by file time.
- Load reduced: `--num_envs` 2048 -> 1024, and CPU max processor state capped at 80% on both AC and
  battery (`powercfg ... SUB_PROCESSOR PROCTHROTTLEMAX 80`).

To survive a reboot as well, register the watchdog as a scheduled task at logon.

## Why the policy falls in MuJoCo (investigated 2026-09-16 to 09-18)

> **Superseded.** The conclusion at the end of this section is wrong: the Isaac policies were being
> fed a wrong observation by our own sim2sim harness. See the next section.

The policy tracks MOVE2 well in Isaac Sim and falls in MuJoCo between 2.4 s and 3.0 s, every time.
Five hypotheses, each with the measurement that settled it, in the order they were tested.

| Hypothesis | Measurement | Result |
| --- | --- | --- |
| Not trained long enough | sim2sim at 7k, 12k, 20.3k of the WSE run | ruled out - reward rose 22.6 -> 32.7, the fall did not move |
| The ankle has no torque left | `eval_headroom.py` on WSE 20.3k | **true but not the cause** - left_ankle_pitch at 100% of 50 Nm inside Isaac, where the robot stays up |
| ...so give it margin | retrained as A40 with a 40 Nm ankle, 20.1k iterations | fix worked, fall did not - peak use 80% of 40 Nm (32 Nm of the real 50), and the weak point moved from the ankle to the knee |
| The reference is not physically doable | `check_feasibility.py` | ruled out - every joint inside its limit, feet never above 3.7 cm, and through the fall the motion asks 0.36 friction against the 0.7 a floor gives, CoM 3 cm inside the feet |
| The foot slips, or the ground is wrong | `--floor-friction` 0.3/0.8/5.0, `--floor-solref` 0.002/0.005/0.02 | ruled out - all six fall between 2.5 s and 3.0 s, and a **grippier** floor is worse, which is the opposite of a slip |

What is left: the policy tracks the motion and does not balance. In training a push is 0.5 m/s every
1-3 s, which the tracking reward absorbs on its own, so recovery is never worth learning - and then
a simulator whose contact resolves differently knocks it over. The `PUSH` run doubles the push and
lands one every 0.6-2.0 s, with wider actuator gains and a wider reset pose, so that staying upright
has to be a skill of its own. The 40 Nm ankle stays: hardware wants that margin regardless.

**Two ways this investigation produced confident wrong answers, both worth remembering.**

The npz stores joints in the training order, which shares 2 of 29 positions with the MJCF's own
order. Read positionally it reported the ankle roll commanded to 86 deg against a 15 deg limit, and
the CoM outside the stance foot in 96% of single-support frames - both scrambled joints, neither
real. Take the order from the exported policy's `joint_names` metadata, never from the model.

A second difference of a 50 Hz capture turns one jittery frame into an acceleration of thousands of
g: the same instant that read as needing friction 4.04 asks for 0.24 once smoothed over 100 ms.
Anything computed from a reference's acceleration needs smoothing before it means anything.

## The real cause, and training in MuJoCo Warp (2026-09-19 to 09-25)

### Train in the engine we test in (09-19 to 09-21)
With every measurable hypothesis ruled out, the explanation left was that Isaac and MuJoCo resolve a
loaded foot differently and the policy had only ever seen one of them. `--freeze-frame` and
`--time-scale` narrowed it: all four policies hold the frame-0 pose in MuJoCo for 10 s, none can hold
the 2.2 s pose, and quarter speed does not help. So the decision was to train in the engine the
sim2sim check runs.

| Simulator (G1) | Environments | Control steps / s |
|---|---|---|
| Isaac Lab | 1,024 | 5,851 |
| MJX (solver 10 iterations / 8 line searches) | 8,192 | 2,589 |
| **MuJoCo Warp** | 16,384 | **47,943** |

MuJoCo Warp is about 8x faster than Isaac here, and driven from one start with one PD law it agrees
with CPU MuJoCo to 0.07 deg of pelvis tilt and 1.8 mm of pelvis position over 4 s
(`pipeline/mjwarp/check_fidelity.py`). The first Warp numbers looked like 5,000 steps/s because an
overflow warning was printing from the GPU every step; `njmax 256` and `warn_overflow 0` fix both.

`pipeline/mjwarp/env.py` produces the same 154-number actor observation as Isaac, so an Isaac actor
warm-starts unchanged (`check_obs.py` compares the two block by block). Only the actor transfers:
Isaac's critic reads 286 privileged numbers. PPO settings are Isaac's, unchanged, so a different
result means different physics, not a different recipe.

- **MW1** tracks MOVE2 through all 11 s in MuJoCo - the first policy to do so - but falls as soon as a
  command arrives two control steps late, which is what the G1's bus does.
- **MW2** adds what really is a parameter: command delay of 1-2 control steps, IMU and encoder noise,
  a per-episode calibration offset, gear friction, per-world mass, contact friction and PD gains, and
  a shove every 0.6-2.0 s. Every checkpoint from 2,100 on survives all of it. Checkpoints are compared
  over 8 seeds under delay and noise (`pick.py`), because a single run puts them inside one draw of
  noise of each other.

### The real cause: the harness read the wrong body (09-22)
The npz stores 30 bodies in Isaac Lab's order; the policy metadata lists the 14 tracked bodies in a
different order. The sim2sim harness took the anchor's index from the metadata and used it on the
npz, so `torso_link` (metadata index 7) read npz row 7, which is a different link - `torso_link` is
npz row 9. Six of the 154 observations had been wrong since the harness was written, and they are the
six that tell the policy which way its torso should face.

With the anchor read from the policy's own embedded motion - the copy the deployed controller reads -
WSE 20k, A40 20k and PUSH 30k all track MOVE2 through all 11 s. **The Isaac policies never failed;
the test told them the wrong thing.**

`check_obs.py` had reported a match to 1e-7, which was true and useless: both sides used the same
wrong index. Agreement between two pieces of code I wrote is not correctness - check against a source
of truth from outside, here the motion embedded in the exported policy.

The move to MuJoCo Warp still paid off: MW2's peak torso tilt is 15.1 deg against 41.8-47.4 deg for
the Isaac policies, because it trained under delay and noise, and PUSH_30k falls as soon as a command
is late.

### Fidelity: the kick and the torso (09-22 to 09-25)
MW2 kicked to only 45.6 deg of right-knee flexion where the reference asks 98.9, and held the waist
22.9 deg back. The reward ported to MuJoCo Warp had five terms and none said where any body part
should be. MW3 restores BeyondMimic's terms: anchor position and orientation, plus the tracked bodies'
positions and orientations in the anchor frame.

The same ordering fault appeared one layer further out: `export_onnx.py` embedded all 30 bodies while
the metadata listed 14, so MW3 fell in every condition in the harness while its training log read
471 / 500 steps. The exporter now embeds only the tracked bodies and prints which npz row the anchor
came from. Three copies of that indexing existed (harness, environment, `track_error.py`); the body
mapping is now derived by matching rows, and refuses to guess.

MW3 at 4,500 reached 94.4 deg of knee with the waist 2.1 deg off, but drifted 53 cm. MW4 reweights
the anchor-position term (1.5, width 0.2), because an environment that shoves the robot also teaches
it that being displaced costs little.

### Result
**`DEPLOY` = MW4 iteration 7,500**, measured against the MOVE2 reference in CPU MuJoCo:

| | value | reference |
|---|---|---|
| peak right-knee flexion | 101.2 deg | 98.9 deg |
| waist pitch, mean error | +5.0 deg | - |
| joint tracking, mean error | 9.4 deg | - |
| drift in the plane, mean | 22.8 cm | - |
| upright under delay and noise | 8 / 8 seeds | - |

It survives all seven contact conditions in `pipeline/mjwarp/sweep.py`, including a command applied
two control steps late. Alternatives kept, each better at exactly one thing:

| policy | better at | cost |
|---|---|---|
| `MW3_4500` | steadiest under delay and noise, 34.0 deg mean tilt against 37.3 | drifts 53 cm |
| `MW4_8700` | least drift, 19.4 cm | overshoots the kick to 108.3 deg |
| `PUSH_30k` | closest to the reference: 5.8 deg joint error, 10.7 cm drift | falls as soon as a command is late - trained in Isaac, without latency |

## Risks / open questions
- SMPL-X body model download requires a registered account (manual step for Bill). *Resolved: GVHMR's
  `SMPLX_NEUTRAL.npz` is reused - see the decision log.*
- BeyondMimic on Isaac Lab 2.2.1 / Windows is unproven. Fallback: **mjlab** (BeyondMimic on MuJoCo-Warp).
  *Resolved: it runs with the patches in the patch log.*
- W&B registry is mandatory for the BeyondMimic scripts - not optional.
- 16 GB VRAM may cap the env count in M3; tune `--num_envs` down if OOM.
