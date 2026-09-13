# Setup - Windows side (Isaac Sim / Isaac Lab)

**Everything here is already installed and verified. Do not reinstall.**

## Machine
- Windows 11 Pro, RTX 3080 Laptop (16 GB VRAM), 32 GB RAM, ~850 GB free on C:
- NVIDIA driver **581.42** (R580) - **pinned**. R590/595.x crashes Isaac Sim's RTX renderer.
  NVIDIA App auto-download is off; Windows Update driver policy `ExcludeWUDriversInQualityUpdate=1`.
- Git 2.55 at `C:\Program Files\Git\cmd`.

## Installed
| Item | Location / version |
|---|---|
| Isaac Sim 5.0.0 (standalone zip) | `C:\isaacsim` - GUI `isaac-sim.bat`, python `python.bat` |
| Isaac Lab 2.2.1 | `C:\IsaacLab` - junction `_isaac_sim -> C:\isaacsim`, run `isaaclab.bat -p <script>` |
| RL frameworks | rsl_rl 2.3.3, skrl 2.1.0, stable-baselines3 2.9.0, rl_games 1.6.1 (robomimic is Linux-only) |
| torch | 2.7.0+cu128 |
| Pretrained G1 ckpt | `C:\IsaacLab\.pretrained_checkpoints\rsl_rl\Isaac-Velocity-Flat-G1-v0\` |
| Own demos | `C:\isaacsim\my_examples\unitree_g1_walk.py`, `unitree_g1_demo.py` |

## Pinned packages
Installing into Isaac Sim's python **always** re-pins torch, or pip silently swaps in a CPU build:
```
C:\isaacsim\python.bat -m pip install <pkg> torch==2.7.0 torchvision==0.22.0
```
Other pins: `gymnasium==1.2.0`, numpy 1.26, `h5py==3.12.1` (3.16 fails to load inside Kit),
`flatdict` installed with `--no-build-isolation`.

## Smoke tests
```
C:\IsaacLab\isaaclab.bat -p scripts\reinforcement_learning\rsl_rl\play.py --task Isaac-Velocity-Flat-G1-Play-v0 --use_pretrained_checkpoint --num_envs 8
C:\isaacsim\python.bat C:\isaacsim\my_examples\unitree_g1_walk.py
```

## Gotchas
1. **USD props before gains.** Editing USD articulation props (`set_solver_position_iteration_count`,
   `set_enabled_self_collisions`, drive mode) *after* `set_gains()` makes PhysX re-parse the articulation
   and reload gains from USD (G1 USD default stiffness = 100/deg = 5729/rad). Order: USD props first,
   then gains/limits via the physics view.
2. G1 velocity policy config: 37 joints (`g1_minimal.usd`), obs 123 = lin_vel + ang_vel + proj_gravity +
   cmd(3) + (joint_pos - default) + joint_vel + last_action; action = default + 0.5*a;
   physics 200 Hz, decimation 4.
3. Warp 1.7.1 prints `cuDeviceGetUuid` errors on R580 - harmless.
4. First GUI launch takes ~4 min (shader compile); headless standalone ~30 s.
5. `Downloads\Unitree G1 Robot File` is a backup of the real robot's onboard computer
   (unitree_sdk2_python, g1-action-ros, deploy scripts). No `g1.urdf`, incomplete meshes - not a sim model.
