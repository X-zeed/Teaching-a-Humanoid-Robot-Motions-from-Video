# Pre-flight - check before starting a long training run

A training run costs 10-14 hours on this machine. This list exists because one of them was thrown
away: the policy was trained on `Tracking-Flat-G1-v0`, which observes quantities only a simulator
knows, so it fell on its first step in MuJoCo and could not be reused. The task list printed
`Tracking-Flat-G1-Wo-State-Estimation-v0` right next to it hours earlier and nobody asked why that
variant existed.

Run through this before every run.

## 1. Is this policy meant to leave Isaac Sim?

If it will ever run in MuJoCo or on hardware - which is the whole point of M4 and M5 - then:

- [ ] Task is `Tracking-Flat-G1-Wo-State-Estimation-v0`, not `Tracking-Flat-G1-v0`.
      (`m3_watchdog.ps1` defaults to it; only pass `-Task` to deliberately train a sim-only policy.)
- [ ] No observation in the config needs the robot's world pose or a velocity a real estimator cannot
      supply. Check `env_cfg.observations.policy` against what `motion_tracking_controller` can feed.

**The general rule:** every observation must be answerable by the real robot's own sensors. Ground
truth from the simulator is a trap, not a feature.

## 2. Is the reference motion sound?

- [ ] `pipeline/check_airtime.py <npz>` - the lower foot should stay within ~1 cm of contact unless
      the motion really has a jump. MOVE2 drifted 9 cm and the policy learned to bob along with it.
- [ ] Frame count and duration match the source clip.
- [ ] Replayed once with `replay_npz.py` and it looks like the video.

## 3. Does the upstream repo offer a variant for your case?

Before copying a command out of a README, list what else exists and ask why:
```
python -c "import gymnasium as gym, whole_body_tracking.tasks; print([k for k in gym.registry if 'Tracking' in k])"
```
README examples are written for the paper's experiments. They are not automatically the right
configuration for deployment.

Variants that exist today:

| Task | For |
|---|---|
| `Tracking-Flat-G1-v0` | sim-only research; observes `motion_anchor_pos_b` + `base_lin_vel` |
| `Tracking-Flat-G1-Wo-State-Estimation-v0` | **deployment** - both dropped |
| `Tracking-Flat-G1-Low-Freq-v0` | lower control rate; divides decimation and rescales `action_rate_l2` |

## 4. Can the run survive the machine?

- [ ] Started through `m3_watchdog.ps1`, not `train.py` directly - this machine hard-powers-off under
      sustained load and the watchdog resumes from the newest checkpoint.
- [ ] `keep_awake.ps1` is running (the watchdog starts it).
- [ ] Nothing else is holding Isaac Sim - only one instance can run.

## 5. Sanity-check the first 500 iterations

- [ ] Mean episode length is climbing, not flat near zero.
- [ ] A checkpoint appeared (`save_interval` is 100).
- [ ] The ONNX export next to it is non-empty - that export path broke once on Windows.

## 6. Before calling a policy deployable

Tracking well in Isaac Sim is not the same as being usable on hardware. Check all four:

- [ ] **Trained on the Wo-State-Estimation task** - section 1.
- [ ] **Survives a different physics engine** - `mujoco.launch.py` with the exported onnx.
- [ ] **Motor headroom** - `pipeline/eval_headroom.py`. Isaac Lab clamps torque to the real motors'
      limits during training, so saturation never shows up in the reward. A policy that sits at the
      ceiling will lag and overheat on hardware even though the simulation looked perfect.
- [ ] **Robust to the world being different** - already covered by the training config, which
      randomises friction (0.3-1.6), body COM (+/-2.5-5 cm) and joint zero offsets (+/-0.01 rad) at
      startup, and shoves the robot every 1-3 s. This is also why mean episode length never reaches a
      clean 500: the robot is being pushed, not failing.

---

## Known risks still ahead (M5)

| Risk | Why | Check before you need it |
|---|---|---|
| WSL cannot reach the robot | The G1 uses a static `192.168.123.x` ethernet link; WSL networking is NAT by default | Test connectivity early, or plan a native Linux boot |
| A Unitree remote is required | `real.launch.py` hands control over via the joystick: standby `L1+A`, policy `R1+A`, e-stop `B` | Confirm the remote pairs and the e-stop works **before** the robot is powered in a stand |
| Control rate | Trained at 50 Hz (`sim.dt` 0.005, `decimation` 4). If the hardware loop cannot hold that, the `Low-Freq` variant exists and means retraining | Measure the real loop rate first |
| Physical safety | A humanoid falling damages the robot and whatever is near it | Gantry or hoist, slow first, keep the e-stop in hand |
