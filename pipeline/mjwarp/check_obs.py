"""Prove the training environment's observation is the one the deployed policy expects.

The whole premise of training in MuJoCo Warp is that the policy meets the same world here, in the
sim2sim harness, and eventually on the robot. That only holds if the 154 numbers going into the
network are assembled identically, and there is no way to notice a swapped block by watching a
reward curve - four separate observation bugs in the standalone harness each looked exactly like
"the policy is bad".

So: put the environment and the harness in the same state, and compare the observation channel by
channel. Then run the exported policy on both and compare the actions it returns.
"""

from __future__ import annotations

import argparse
import numpy as np
import torch

import mujoco
import onnxruntime as ort

from config import build_cfg, read_metadata
from env import MotionTrackingEnv, quat_conj, quat_mul, sixd_from_quat

BLOCKS = [("command", 58), ("anchor_ori_b", 6), ("base_ang_vel", 3),
          ("joint_pos", 29), ("joint_vel", 29), ("actions", 29)]


def harness_obs(m, d, meta, ref_anchor_quat, motion, t, actions, anchor_bid, qadr, dadr):
    """The observation exactly as pipeline/m4_standalone_sim2sim.py builds it, in numpy.

    The anchor's reference orientation comes in as an argument, read from the policy's embedded
    motion, because that is where the harness now gets it. Both used to index the npz by the
    metadata's position, which is a different link, and this check passed at 1e-7 while both were
    wrong - two implementations agreeing says nothing if they share the mistake.
    """
    def qc(q):
        return np.array([q[0], -q[1], -q[2], -q[3]])

    def qm(a, b):
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return np.array([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ])

    rel = qm(qc(d.xquat[anchor_bid]), ref_anchor_quat)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, rel)
    anchor_ori_b = R.reshape(3, 3)[:, :2].reshape(-1)

    return np.concatenate([
        motion["joint_pos"][t], motion["joint_vel"][t],
        anchor_ori_b,
        d.qvel[3:6],
        d.qpos[qadr] - meta["default_joint_pos"],
        d.qvel[dadr],
        actions,
    ]).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 50, 150, 300])
    args = ap.parse_args()

    meta = read_metadata(args.policy)
    cfg = build_cfg(args.policy, args.motion, args.model, num_envs=len(args.frames))
    # Compare the deterministic path. Sensor noise and a randomized calibration are exactly what
    # makes the trained observation differ from the deployed one on purpose; what has to match is
    # the arithmetic underneath them.
    cfg.random_start = False
    cfg.reset_joint_noise = 0.0
    cfg.obs_noise_ang_vel = 0.0
    cfg.obs_noise_joint_pos = 0.0
    cfg.obs_noise_joint_vel = 0.0
    cfg.joint_zero_offset = 0.0
    cfg.action_delay_steps = 0
    cfg.push_velocity = 0.0
    cfg.friction_range = (1.0, 1.0)
    cfg.mass_scale_range = (1.0, 1.0)
    cfg.gain_scale_range = (1.0, 1.0)
    cfg.gear_friction_range = (0.0, 0.0)
    env = MotionTrackingEnv(cfg)

    motion = np.load(args.motion)
    m = env.mj_model
    qadr = env.qadr.cpu().numpy()
    dadr = env.dadr.cpu().numpy()

    # Put each world at a different motion frame, with a reproducible pose and velocity so the two
    # implementations are compared on something that actually exercises every block.
    rng = np.random.default_rng(0)
    frames = torch.tensor(args.frames, device=env.device)
    env.phase[:] = frames
    qpos = torch.zeros(len(args.frames), m.nq, device=env.device)
    qpos[:, :3] = env.ref_body_pos[frames, 0]
    qpos[:, 3:7] = env.ref_body_quat[frames, 0]
    qpos[:, env.qadr] = env.ref_q[frames]
    noise = torch.as_tensor(rng.normal(0, 0.05, size=(len(args.frames), 29)).astype(np.float32),
                            device=env.device)
    qpos[:, env.qadr] += noise
    env.qpos[:] = qpos
    env.qvel[:] = torch.as_tensor(
        rng.normal(0, 0.3, size=(len(args.frames), m.nv)).astype(np.float32), device=env.device)
    acts = torch.as_tensor(rng.normal(0, 0.4, size=(len(args.frames), 29)).astype(np.float32),
                           device=env.device)
    env.actions[:] = acts

    import mujoco_warp as mjwarp
    mjwarp.forward(env.wm, env.wd)
    env_obs = env._compute_obs().detach().cpu().numpy()

    sess = ort.InferenceSession(args.policy)
    out_names = [o.name for o in sess.get_outputs()]
    quat_out = out_names.index("body_quat_w")
    anchor_slot = meta["body_names"].index(meta["anchor_body_name"])
    ok = True
    for w, t in enumerate(args.frames):
        d = mujoco.MjData(m)
        d.qpos[:] = qpos[w].cpu().numpy()
        d.qvel[:] = env.qvel[w].cpu().numpy()
        mujoco.mj_forward(m, d)
        embedded = sess.run(None, {"obs": np.zeros((1, env.num_obs), np.float32),
                                   "time_step": np.array([[t]], np.float32)})[quat_out][0]
        ref = harness_obs(m, d, meta, embedded[anchor_slot], motion, t, acts[w].cpu().numpy(),
                          env.anchor_bid, qadr, dadr)

        print(f"frame {t}:")
        off = 0
        for name, n in BLOCKS:
            diff = np.abs(env_obs[w, off:off + n] - ref[off:off + n]).max()
            flag = "" if diff < 1e-4 else "   <-- MISMATCH"
            print(f"   {name:14s} max|diff| {diff:.3e}{flag}")
            ok &= diff < 1e-4
            off += n

        a_env = sess.run(None, {"obs": env_obs[w:w + 1], "time_step": np.array([[t]], np.float32)})[0]
        a_ref = sess.run(None, {"obs": ref[None], "time_step": np.array([[t]], np.float32)})[0]
        da = np.abs(a_env - a_ref).max()
        print(f"   {'policy action':14s} max|diff| {da:.3e}")
        ok &= da < 1e-4

    print()
    print("observations match" if ok else "OBSERVATIONS DO NOT MATCH - do not train on this")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
