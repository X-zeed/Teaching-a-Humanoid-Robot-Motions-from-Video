# g1-video2motion

Monocular video -> whole-body motion on a **Unitree G1 (29 dof)**.

```
 video.mp4
    |  (1) data acquisition
    v
 GVHMR          -> SMPL(-X) global pose          hmr4d_results.pt
    |  (2) pose estimation & retargeting
    v
 GMR            -> G1 joint trajectory           *.pkl -> *.csv
    |  (3) reinforcement learning
    v
 BeyondMimic / whole_body_tracking (Isaac Lab)   *.npz -> trained policy
    |  (4) result & analysis
    v
 sim2sim (MuJoCo) -> real G1
```

## Milestones
| # | Stage | Status |
|---|---|---|
| M1 | GMR retarget `MOVE2` -> check in MuJoCo -> csv | done |
| M2 | `csv_to_npz` + replay in Isaac Sim | done |
| M3 | Train `Tracking-Flat-G1-v0` | done |
| M4 | sim2sim in MuJoCo | running, needs a visual check |
| M5 | Deploy on real G1 | deferred - needs the robot on site |

## Layout
| Path | What |
|---|---|
| `docs/` | plan, decision log, setup notes |
| `pipeline/` | our stage scripts (thin wrappers around third_party) |
| `configs/` | robot / retarget / training configs |
| `third_party/` | submodules pinned to our forks |
| `data/` | *(gitignored)* raw video, gvhmr output, retargeted motions |
| `experiments/` | *(gitignored)* run logs, checkpoints (real logs on W&B) |

## Start here
- [docs/PREFLIGHT.md](docs/PREFLIGHT.md) - check this before starting a long training run
- [docs/RUNBOOK.md](docs/RUNBOOK.md) - how to run every stage yourself
- [docs/PLAN.md](docs/PLAN.md) - milestones + decision log
- [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md) - Isaac Sim / Isaac Lab
- [docs/SETUP_WSL.md](docs/SETUP_WSL.md) - GVHMR / GMR

## Hard constraints (do not break)
- NVIDIA driver must stay at **581.42**. R590/595.x crashes Isaac Sim's RTX renderer.
- When pip-installing into Isaac Sim's python, **always pin** `torch==2.7.0 torchvision==0.22.0`.
- `h5py==3.12.1` (3.16 fails to load inside Kit), `gymnasium==1.2.0`, numpy 1.26.
