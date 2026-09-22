"""Measure how closely a policy reproduces the reference, joint by joint and second by second.

"Stays up" and "looks like the video" are different things, and the sim2sim harness only reports the
first. A policy can hold the robot perfectly still and score well on not falling while reproducing
none of the motion, so the tracking error has to be read separately before deciding whether a run
needs a different reward or more of the same.

    python track_error.py --policy ../../experiments/final/DEPLOY/policy.onnx \
        --motion ../../data/npz/MOVE2g/MOVE2g.npz --model ../../experiments/simcheck/mjcf/g1.xml
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np
import mujoco
import onnxruntime as ort


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seconds", type=float, default=11.0)
    args = ap.parse_args()

    sess = ort.InferenceSession(args.policy)
    md = sess.get_modelmeta().custom_metadata_map

    def arr(key):
        return np.array([float(x) for x in md[key].strip().strip("[]").replace(",", " ").split()])

    names = [s.strip() for s in md["joint_names"].strip("[]").split(",")]
    default_q, stiffness, damping = arr("default_joint_pos"), arr("joint_stiffness"), arr("joint_damping")
    action_scale = arr("action_scale")
    anchor = md["anchor_body_name"].strip()
    body_names = [s.strip() for s in md["body_names"].strip("[]").split(",")]

    m = mujoco.MjModel.from_xml_path(args.model)
    m.opt.iterations, m.opt.ls_iterations = 10, 8
    d = mujoco.MjData(m)
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    qadr = np.array([m.jnt_qposadr[j] for j in jid])
    dadr = np.array([m.jnt_dofadr[j] for j in jid])
    tau_limit = np.array([m.jnt_actfrcrange[j][1] if m.jnt_actfrcrange[j][1] > 0 else 1e9 for j in jid])
    anchor_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, anchor)
    # The anchor's reference pose comes from the policy's embedded motion, not from indexing the
    # npz by the metadata's position: the npz is in Isaac Lab's body order and that index reads a
    # different link. Three copies of this logic existed and each had to be fixed separately.
    anchor_slot = body_names.index(anchor)
    out_names = [o.name for o in sess.get_outputs()]
    quat_out = out_names.index("body_quat_w")

    motion = np.load(args.motion)
    ref_q, ref_dq = motion["joint_pos"], motion["joint_vel"]
    ref_bq, ref_bp = motion["body_quat_w"], motion["body_pos_w"]
    fps = int(motion["fps"][0])
    sub = int(round((1 / fps) / m.opt.timestep))

    d.qpos[qadr] = ref_q[0]
    d.qpos[2] = float(ref_bp[0, 0, 2])
    d.qpos[3:7] = ref_bq[0, 0]
    mujoco.mj_forward(m, d)

    prev_action = np.zeros(len(names))
    err_q, err_root, tilts = [], [], []
    for k in range(int(args.seconds * fps)):
        t = min(k, len(ref_q) - 1)
        q, dq = d.qpos[qadr].copy(), d.qvel[dadr].copy()
        embedded = sess.run(None, {"obs": np.zeros((1, len(names) * 3 + 67), np.float32),
                                   "time_step": np.array([[t]], np.float32)})[quat_out][0]
        rel = quat_mul(quat_conj(d.xquat[anchor_bid]), embedded[anchor_slot])
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, rel)
        obs = np.concatenate([ref_q[t], ref_dq[t], R.reshape(3, 3)[:, :2].reshape(-1),
                              d.qvel[3:6], q - default_q, dq, prev_action]).astype(np.float32)[None]
        action = sess.run(None, {"obs": obs, "time_step": np.array([[t]], np.float32)})[0][0]
        prev_action = action
        target = default_q + action_scale * action
        for _ in range(sub):
            tau = stiffness * (target - d.qpos[qadr]) - damping * d.qvel[dadr]
            d.qfrc_applied[dadr] = np.clip(tau, -tau_limit, tau_limit)
            mujoco.mj_step(m, d)

        err_q.append(np.degrees(np.abs(d.qpos[qadr] - ref_q[t])))
        err_root.append(np.linalg.norm(d.qpos[:2] - ref_bp[t, 0, :2]))
        x, y = d.qpos[4], d.qpos[5]
        tilts.append(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))

    err_q = np.array(err_q)
    err_root = np.array(err_root)

    print(f"policy {pathlib.Path(args.policy).parent.name}   {len(err_q)} steps")
    print(f"joint tracking error   mean {err_q.mean():5.1f} deg   median {np.median(err_q):5.1f}"
          f"   worst joint-step {err_q.max():5.1f}")
    print(f"root drift in the plane   mean {err_root.mean()*100:5.1f} cm   max {err_root.max()*100:5.1f} cm")
    print()
    print("worst joints by mean error:")
    order = np.argsort(err_q.mean(axis=0))[::-1][:8]
    for j in order:
        print(f"   {names[j]:28s} mean {err_q[:, j].mean():5.1f} deg   max {err_q[:, j].max():5.1f}")
    print()
    print("error over time (deg):")
    print(f"   {'t':>5} {'mean':>6} {'max':>6} {'drift_cm':>9} {'tilt':>6}")
    for i in range(0, len(err_q), max(1, len(err_q) // 11)):
        print(f"   {i/fps:5.2f} {err_q[i].mean():6.1f} {err_q[i].max():6.1f}"
              f" {err_root[i]*100:9.1f} {tilts[i]:6.1f}")


if __name__ == "__main__":
    main()
