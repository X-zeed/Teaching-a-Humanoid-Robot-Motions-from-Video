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

### M3 - Train
`Tracking-Flat-G1-v0`, ~2048 envs, headless, expect hours on the RTX 3080 laptop.
**Done when:** tracking reward plateaus and `play.py` shows the motion tracked in sim.

### M4 - sim2sim
Export the policy, run it in MuJoCo (`motion_tracking_controller`), check it survives a different
physics engine before touching hardware.

### M5 - Real robot
Deploy via `HybridRobotics/motion_tracking_controller` onto the real G1. Safety first: hoist/gantry,
start from a slow/scaled motion.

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
_(nothing yet - add one row per patch: repo, file, what, why)_

## Risks / open questions
- SMPL-X body model download requires a registered account (manual step for Bill).
- BeyondMimic on Isaac Lab 2.2.1 / Windows is unproven. Fallback: **mjlab** (BeyondMimic on MuJoCo-Warp).
- W&B registry is mandatory for the BeyondMimic scripts - not optional.
- 16 GB VRAM may cap the env count in M3; tune `--num_envs` down if OOM.
