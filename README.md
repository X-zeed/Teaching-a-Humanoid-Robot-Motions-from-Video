# Teaching a Humanoid Robot Motions from Video

**g1-video2motion**: a single-camera video of a person → **GVHMR** → **GMR** → **reinforcement learning** → a **Unitree G1** humanoid (29 DOF) that performs the same move under full physics.

![Robot](https://img.shields.io/badge/Robot-Unitree%20G1%20%2829%20DOF%29-444)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-5.0-76B900?logo=nvidia&logoColor=white)
![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-2.2.1-76B900?logo=nvidia&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-MJX%20%C2%B7%20Warp-1f6feb)
![ROS 2](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005CED?logo=onnx&logoColor=white)

<p align="center">
  <img src="docs/media/pipeline.webp" width="100%"
       alt="Three panels playing side by side. Left: a gray SMPL-X human body model raises a guard and kicks. Middle: the G1 robot performs the same move after retargeting. Right: the G1, driven by the trained policy, performs the move on a checkered floor in MuJoCo.">
</p>
<p align="center"><sub>
The same move through three stages: (1) the body pose GVHMR estimates from the video, (2) the G1 joint angles GMR retargets it to,
(3) the trained policy driving the robot to follow it under full physics in MuJoCo.
</sub></p>

## Overview

The goal is to make the Unitree G1 humanoid copy a person recorded with a single webcam. I recorded two clips and ran GVHMR on both (MOVE1 and MOVE2), then took the guard-and-kick move (MOVE2, 11 seconds) through the whole pipeline: estimating the human pose from the images, converting it to the robot's joint angles, and training a policy with reinforcement learning so the robot performs the move without falling.

Playing back the retargeted joint angles directly does not work. A real robot has to keep its balance, stand on one foot during the kick, and tolerate delayed commands, noisy sensors and pushes. The policy therefore has to learn how to drive its joints so it tracks the reference motion as closely as possible while staying upright.

## Results

The final policy (`DEPLOY`) is iteration 7,500 of the MuJoCo Warp training run **MW4**, measured against the MOVE2 reference in CPU MuJoCo:

| Metric | Value |
|---|---|
| Peak right-knee flexion during the kick | **101.2°** (reference 98.9°) |
| Mean joint tracking error | **9.4°** |
| Mean waist pitch error | +5.0° |
| Mean drift across the floor | **22.8 cm** |
| Upright under command delay and sensor noise | **8 / 8** seeds |
| Contact conditions survived ([`sweep.py`](pipeline/mjwarp/sweep.py)) | **7 / 7**, including a command applied two control steps late |

Alternative policies are kept on purpose, because each one is better than `DEPLOY` at exactly one thing:

| Policy | Better at | Cost |
|---|---|---|
| `MW3_4500` | Steadiest under delay and noise (34.0° mean tilt vs. 37.3°) | Drifts 53 cm |
| `MW4_8700` | Least drift (19.4 cm) | Overshoots the kick to 108.3° |
| `PUSH_30k` (Isaac Lab only) | Closest to the reference: 5.8° joint error, 10.7 cm drift | Falls as soon as a command arrives late, because it never trained with latency |

`DEPLOY` trades some accuracy for robustness, which matters more on a real robot. Milestones M1–M4 are complete; testing on the physical G1 (M5) is waiting for access to the robot. See [Status](#status).

## Pipeline

```mermaid
flowchart TB
    subgraph motion["From video to a reference motion"]
        direction LR
        A["Webcam video"] -->|GVHMR| B["SMPL-X pose<br/>world frame, 30 fps"]
        B -->|GMR| C["G1 joint angles<br/>29 DOF, CSV"]
        C -->|foot grounding| D["Reference motion<br/>npz, 50 fps"]
    end
    subgraph policy["From a reference motion to a robot"]
        direction LR
        E["Policy<br/>PPO in Isaac Lab"] -->|warm start| F["Robust policy<br/>PPO in MuJoCo Warp"]
        F -->|ONNX, sim2sim| G["MuJoCo CPU<br/>+ ROS 2 Jazzy"]
        G -.->|M5 pending| H["Real G1"]
    end
    motion --> policy
```

| Stage | Tool | Output |
|---|---|---|
| 1. Estimate human pose from video | GVHMR (WSL Ubuntu) | World-frame SMPL-X poses, 328 frames at 30 fps |
| 2. Retarget to the robot | GMR → Unitree G1 | 29-DOF joint angles, checked by playback in MuJoCo, then converted to CSV |
| 3. Prepare the reference motion | `pipeline/` scripts + BeyondMimic | Motion grounded so the feet stay on the floor, converted to a 50 fps npz, replayed in Isaac Sim |
| 4. Train the policy | Isaac Lab (rsl_rl PPO) → MuJoCo Warp | Policy exported to ONNX |
| 5. Cross-simulator test | MuJoCo (CPU) + ROS 2 Jazzy | Policy tested on a second physics engine, with delayed commands and noise |

GVHMR and GMR are open-source research projects used as is. The code written for this project lives in [`pipeline/`](pipeline) (about 3,300 lines): the scripts that connect the stages, the foot-contact fixer, the motion feasibility checker, the sim2sim test harness, and a complete training environment in MuJoCo Warp. BeyondMimic was patched on a fork to run on Isaac Lab 2.2.1 under Windows (9 commits, see [Third-party code](#third-party-code)).

<p align="center">
  <img src="docs/media/isaac-replay.webp" width="70%"
       alt="A white G1 robot standing with one knee raised on a checkered floor in Isaac Sim, with sky in the background.">
  <br><sub>The retargeted reference motion played back in Isaac Sim before training.</sub>
</p>

## Training in Isaac Lab

<p align="center">
  <img src="docs/media/isaac-training.webp" width="80%"
       alt="Isaac Sim 5.0 showing a white G1 robot raising its leg to kick, with red, green and blue arrows marking the axes of each body part. Another robot behind it shows yellow contact-force lines.">
  <br><sub>Training in Isaac Sim 5.0. The three-colored arrows are the reference pose of each body part that the policy must track.</sub>
</p>

The motion from GVHMR floated up and down as a whole: the lower foot swung over a 9 cm range while the person's feet were flat on the floor, and the policy learned to hop along with it. [`m2_ground_csv.py`](pipeline/m2_ground_csv.py) pins the lower foot to the floor frame by frame, which shrinks that range from 9 cm to 0.2 cm without changing the joint angles. After retraining for 12,000 iterations on the grounded motion:

- **31.96** mean reward (the original floating motion scored 29.00)
- **488 / 500** mean episode length (98% of the full episode without falling)
- **98.4%** of steps with the foot within 2 cm of the floor

## The hardest problem: the policy fell after moving to MuJoCo

The policy trained in Isaac performed well in Isaac but fell in MuJoCo at around 2.4–3.0 seconds, every time. I formed hypotheses and ruled them out one at a time with measurements:

| Hypothesis | Measurement | Result |
|---|---|---|
| Not trained long enough | sim2sim at 7k, 12k and 20.3k iterations | Ruled out: reward rose from 22.6 to 32.7, the fall did not move |
| The ankle has no torque left | [`eval_headroom.py`](pipeline/eval_headroom.py) | True (left ankle pitch at 100% of 50 Nm) but not the cause: retraining with a 40 Nm ankle moved the weak point to the knee |
| The reference is not physically doable | [`check_feasibility.py`](pipeline/check_feasibility.py) | Ruled out: every joint within its limits, friction demand 0.36 against the 0.7 a floor gives, centre of mass 3 cm inside the feet |
| The foot slips, or the ground is wrong | 6 floor friction and contact stiffness variants | Ruled out: all fall between 2.5 and 3.0 s, and a grippier floor is *worse*, the opposite of a slip |

After ruling out every hypothesis I could measure, I concluded that the two engines compute foot forces differently, so I decided to **move training to the same engine used for testing**.

| Simulator (G1) | Environments | Control steps / second |
|---|---:|---:|
| Isaac Lab | 1,024 | 5,851 |
| MJX (JAX) | 8,192 | 2,589 |
| **MuJoCo Warp** | 16,384 | **47,943** |

MuJoCo Warp was about 8 times faster than Isaac and matched CPU MuJoCo to within 0.07° of torso tilt and 1.8 mm of hip position over 4 seconds ([`check_fidelity.py`](pipeline/mjwarp/check_fidelity.py)). I wrote a new training environment from scratch in MuJoCo Warp ([`pipeline/mjwarp/`](pipeline/mjwarp)) with the same 154-value observation as Isaac, so Isaac checkpoints could be loaded and trained further, and added randomized command delay, sensor noise, calibration offsets, friction, mass, PD gains and pushes.

**But the real cause was in the test harness I had written myself.** The reference motion file stores 30 bodies in Isaac Lab order, while the policy metadata stores only the 14 tracked bodies in a different order. The harness took an index from one list and used it to read the other, so it read the torso as a different body. The 6 observation values that tell the policy which way the torso should face were wrong from the start. Once fixed, every policy from Isaac completed the full 11 seconds without falling.

> **Lesson.** I had written a script to verify that the new environment produced the same observations as the test harness, and they matched to within 1e-7, but both sides used the same wrong index. Two pieces of code I wrote agreeing with each other does not mean they are correct. They have to be checked against an external source of truth: here, the reference motion embedded in the exported policy, which is the same data the real controller reads.

The move was still worth it, because policies trained with delay and noise are clearly more robust: in run MW2 the torso tilted at most 15.1°, compared with 41.8–47.4° for the policies from Isaac.

## Other problems solved along the way

- **The computer shut down during multi-hour training runs.** Windows event logs showed Modern Standby during one run and unexplained hard power-offs under GPU load in others. [`keep_awake.ps1`](pipeline/keep_awake.ps1) holds a real power request while Isaac Sim runs, and [`m3_watchdog.ps1`](pipeline/m3_watchdog.ps1) resumes from the newest checkpoint automatically. Checkpoints are saved every 100 iterations, and the environment count was reduced so the GPU load stays survivable.
- **The robot kicked twice during playback.** The motion's start point is randomized on every reset, which is right for training but makes an evaluation replay start mid-motion and repeat. Fixed by forcing the start at frame 0 during evaluation (`--start_frame 0`).
- **The policy used information the real robot does not have.** Switched to the `Tracking-Flat-G1-Wo-State-Estimation-v0` task, so every observation is something the robot's own sensors can provide. [`docs/PREFLIGHT.md`](docs/PREFLIGHT.md) now makes this a mandatory check.
- **The kick was too weak after moving to MuJoCo Warp.** The ported reward was missing the body-position terms, so the knee reached only 45.6° of 98.9°. They were added back in runs MW3 and MW4.
- **ROS 2 Jazzy requires Ubuntu 24.04**, but the main WSL install is a newer release. A second WSL distro runs the ROS stack, and [`m4_install_ros.sh`](pipeline/m4_install_ros.sh) installs it after one sudo prompt, including an apt pin for a package-name collision on packages.ros.org.
- **The sim launched the policy at t = 0**, while the hardware stands in standby first and then hands over. A `start_standby` option on the `motion_tracking_controller` fork reproduces the real bring-up sequence.

## Status

| # | Milestone | Status |
|---|---|---|
| M1 | Retarget MOVE2 with GMR, check it in MuJoCo, export CSV | ✅ Done |
| M2 | Convert to npz and replay in Isaac Sim | ✅ Done |
| M3 | Train the motion-tracking policy | ✅ Done |
| M4 | sim2sim in MuJoCo, with and without ROS 2 | ✅ Done |
| M5 | Deploy on the real G1 | ⏳ Waiting for on-site access to the robot |

A fallback for M5 is ready: [`m5_npz_to_action.py`](pipeline/m5_npz_to_action.py) converts the motion into waist-and-arm commands (17 joints, about 500 Hz) for the motion player that ships with the robot, so Unitree's own balance controller keeps the legs standing.

## Repository layout

```text
.
├── pipeline/          Code written for this project
│   ├── m1_* … m5_*    One group of scripts per milestone
│   ├── check_*.py     Measurements on a reference motion (airtime, physical feasibility)
│   ├── eval_*.py      Measurements on a trained policy in Isaac Sim (foot height, motor headroom)
│   ├── *.bat          Double-click launchers to train, stop and play
│   └── mjwarp/        MuJoCo Warp training environment, export and evaluation tools
├── docs/              Plan and decision log, runbook, pre-flight checklist, setup notes
├── third_party/       Git submodules pinned to forks: GMR, whole_body_tracking, motion_tracking_controller
├── data/              (gitignored) source videos, GVHMR output, retargeted motions
└── experiments/       (gitignored) training logs, checkpoints, exported policies
```

<details>
<summary><b>What each script does</b></summary>

| Stage | Script | Purpose |
|---|---|---|
| M1 | [`m1_retarget.sh`](pipeline/m1_retarget.sh) | Retarget a GVHMR result to the G1 with GMR (WSL) |
| M1 | [`m1_pkl_to_csv.sh`](pipeline/m1_pkl_to_csv.sh) | Convert GMR pickles to the CSV layout BeyondMimic expects |
| M2 | [`m2_csv_to_npz.ps1`](pipeline/m2_csv_to_npz.ps1) | Build the 50 fps npz used for training |
| M2 | [`m2_ground_csv.py`](pipeline/m2_ground_csv.py) | Remove GVHMR's vertical drift by pinning the lower foot to the floor |
| M2 | [`m2_upload.ps1`](pipeline/m2_upload.ps1) | Publish the npz to the W&B registry that BeyondMimic reads |
| M2 | [`check_airtime.py`](pipeline/check_airtime.py) | Measure how far a reference motion leaves the floor |
| M2 | [`check_feasibility.py`](pipeline/check_feasibility.py) | Check joint limits, friction demand and centre-of-mass support of a reference, with no policy involved |
| M3 | [`m3_watchdog.ps1`](pipeline/m3_watchdog.ps1) | Keep a training run alive across power-offs by resuming from the newest checkpoint |
| M3 | [`m3_train.ps1`](pipeline/m3_train.ps1) | Launch training detached from the terminal (via WMI) |
| M3 | [`m3_play.ps1`](pipeline/m3_play.ps1) | Play the newest trained policy in Isaac Sim |
| M3 | [`keep_awake.ps1`](pipeline/keep_awake.ps1) | Hold a Windows power request while Isaac Sim is running |
| M3 | [`Train-Policy.bat`](pipeline/Train-Policy.bat), [`Stop-Training.bat`](pipeline/Stop-Training.bat), [`Play-Policy.bat`](pipeline/Play-Policy.bat) | Double-click launchers for the scripts above |
| M3 | [`eval_footheight.py`](pipeline/eval_footheight.py) | Measure how far the robot's own feet leave the floor |
| M3 | [`eval_headroom.py`](pipeline/eval_headroom.py) | Report how close a policy drives the motors to their torque and velocity limits |
| M3 | [`compare_playback.sh`](pipeline/compare_playback.sh) | Build a side-by-side of the source video and the policy playback |
| M4 | [`m4_install_ros.sh`](pipeline/m4_install_ros.sh) | Install ROS 2 Jazzy, legged_control2 and the Unitree stack in Ubuntu 24.04 (WSL) |
| M4 | [`m4_standalone_sim2sim.py`](pipeline/m4_standalone_sim2sim.py) | Run the ONNX policy in plain MuJoCo, live or to video, with optional delay, noise and floor overrides |
| M4 | [`m4_standalone_stand.py`](pipeline/m4_standalone_stand.py) | Hold a fixed pose with PD only, to separate model problems from policy problems |
| M4 | [`m4_standby_then_policy.sh`](pipeline/m4_standby_then_policy.sh) | Reproduce the hardware bring-up in the ROS sim: standby first, then the policy |
| M4 | [`m4_tilt.sh`](pipeline/m4_tilt.sh), [`m4_trace_start.sh`](pipeline/m4_trace_start.sh), [`m4_capture_start.sh`](pipeline/m4_capture_start.sh) | Measure pelvis tilt, joint traces and the start pose in the ROS sim |
| M4 | [`m4_probe_sim2sim.sh`](pipeline/m4_probe_sim2sim.sh) | sim2sim launcher (its force probe is documented as not usable) |
| MW | [`mjwarp/env.py`](pipeline/mjwarp/env.py) | Motion-tracking environment with MuJoCo Warp as the physics |
| MW | [`mjwarp/config.py`](pipeline/mjwarp/config.py) | Training settings and the ONNX metadata reader shared by every tool |
| MW | [`mjwarp/train.py`](pipeline/mjwarp/train.py) | PPO with Isaac's settings, optionally warm-started from an Isaac actor |
| MW | [`mjwarp/export_onnx.py`](pipeline/mjwarp/export_onnx.py) | Export a checkpoint as the same ONNX format Isaac Lab produces |
| MW | [`mjwarp/check_obs.py`](pipeline/mjwarp/check_obs.py) | Check the environment's observation against the sim2sim harness, block by block |
| MW | [`mjwarp/check_fidelity.py`](pipeline/mjwarp/check_fidelity.py) | Compare MuJoCo Warp and CPU MuJoCo trajectories under the same torque law |
| MW | [`mjwarp/sweep.py`](pipeline/mjwarp/sweep.py) | Run a policy through a set of contact, delay and noise conditions |
| MW | [`mjwarp/pick.py`](pipeline/mjwarp/pick.py) | Compare checkpoints over many seeds instead of a single run |
| MW | [`mjwarp/track_error.py`](pipeline/mjwarp/track_error.py) | Per-joint tracking error and drift against the reference |
| MW | [`mjwarp/kick_and_waist.py`](pipeline/mjwarp/kick_and_waist.py) | Knee and waist angles against the reference through the kick |
| MW | [`mjwarp/watch_and_test.py`](pipeline/mjwarp/watch_and_test.py) | Test every 1,000th checkpoint automatically as training produces it |
| MW | [`mjwarp/watchdog.sh`](pipeline/mjwarp/watchdog.sh), [`start_mw3.sh`](pipeline/mjwarp/start_mw3.sh), [`start_mw4.sh`](pipeline/mjwarp/start_mw4.sh), [`stop.sh`](pipeline/mjwarp/stop.sh) | Start, resume and stop MuJoCo Warp runs |
| M5 | [`m5_npz_to_action.py`](pipeline/m5_npz_to_action.py) | Write an upper-body action file for the robot's built-in motion player |

</details>

## Getting started

```bash
git clone --recursive https://github.com/X-zeed/Teaching-a-Humanoid-Robot-Motions-from-Video.git
```

The project was developed and tested on:

- Windows 11, NVIDIA RTX 3080 Laptop GPU (16 GB), 32 GB RAM, NVIDIA driver **581.42**
- Isaac Sim 5.0.0 + Isaac Lab 2.2.1 on Windows, PyTorch 2.7.0 (CUDA 12.8)
- WSL2 Ubuntu for GVHMR and GMR, and a second WSL2 distro (Ubuntu 24.04) for ROS 2 Jazzy and MuJoCo

| Document | Contents |
|---|---|
| [`docs/RUNBOOK.md`](docs/RUNBOOK.md) | How to run every stage yourself, and what to do when something breaks |
| [`docs/PREFLIGHT.md`](docs/PREFLIGHT.md) | Checklist before a long training run, and before calling a policy deployable |
| [`docs/PLAN.md`](docs/PLAN.md) | Milestones, decision log, patch log, and every investigation in detail |
| [`docs/SETUP_WINDOWS.md`](docs/SETUP_WINDOWS.md) | Isaac Sim and Isaac Lab setup |
| [`docs/SETUP_WSL.md`](docs/SETUP_WSL.md) | GVHMR and GMR setup |

Before you run anything:

- **Paths.** Several scripts assume the repository is at `C:\Bill\Project\g1-video2motion` (`/mnt/c/Bill/Project/g1-video2motion` in WSL) and Isaac Sim at `C:\isaacsim`. Change the path variable at the top of a script if yours differ.
- **Data and models are not included.** `data/` and `experiments/` are gitignored: source videos, GVHMR output, retargeted motions, checkpoints and exported policies stay local.
- **Weights & Biases.** The BeyondMimic scripts pull the reference motion from a W&B registry, so an account and a registry named `Motions` are required.
- **Pinned versions.** Keep the NVIDIA driver at 581.42 (R590/595.x crashes Isaac Sim's RTX renderer). When installing into Isaac Sim's Python, always pin `torch==2.7.0 torchvision==0.22.0`, and keep `h5py==3.12.1`, `gymnasium==1.2.0` and NumPy 1.26.

## Third-party code

| Submodule | Fork | Upstream | Changes |
|---|---|---|---|
| `third_party/GMR` | [X-zeed/GMR](https://github.com/X-zeed/GMR) | [YanjieZe/GMR](https://github.com/YanjieZe/GMR) | None |
| `third_party/whole_body_tracking` | [X-zeed/whole_body_tracking](https://github.com/X-zeed/whole_body_tracking/tree/isaaclab-2.2.1-windows) | [HybridRobotics/whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking) (BeyondMimic) | 9 commits: Windows and Isaac Lab 2.2.1 fixes, local npz workflow without W&B, fixed evaluation start frame, stronger training randomization |
| `third_party/motion_tracking_controller` | [X-zeed/motion_tracking_controller](https://github.com/X-zeed/motion_tracking_controller/tree/isaaclab-2.2.1-windows) | [HybridRobotics/motion_tracking_controller](https://github.com/HybridRobotics/motion_tracking_controller) | `start_standby` option for the MuJoCo launch |

Every patch is listed with its reason in the [patch log](docs/PLAN.md#patch-log-our-changes-to-third_party-forks). The project also builds on [GVHMR](https://github.com/zju3dv/GVHMR), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [rsl_rl](https://github.com/leggedrobotics/rsl_rl), [MuJoCo](https://github.com/google-deepmind/mujoco), [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) and legged_control2. Third-party code keeps its original license.

## Author

Bill ([@X-zeed](https://github.com/X-zeed))
