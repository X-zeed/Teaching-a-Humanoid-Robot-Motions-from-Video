"""Run a trained policy in plain MuJoCo, with no ROS in the way, and record a video.

Why this exists: every attempt to judge the policy through `motion_tracking_controller` was blocked by
something else - a Wayland window that looked headless, a state estimator that diverges once the robot
is down, foot wrenches that are not ground contact forces, and a default PD too soft to hold the robot
at all. This runs the exported ONNX against the same MJCF the ROS stack uses, owns every variable, and
writes an mp4.

    python pipeline/m4_standalone_sim2sim.py \
        --policy experiments/final/WSE/policy.onnx \
        --motion data/npz/MOVE2g/MOVE2g.npz \
        --model  experiments/simcheck/mjcf/g1.xml \
        --video  experiments/compare/mujoco_WSE.mp4

The observation layout comes from the ONNX metadata, which the controller prints on load:
    command(58) + motion_anchor_ori_b(6) + base_ang_vel(3) + joint_pos(29) + joint_vel(29) + actions(29)
"""

import argparse
import json
import time
import pathlib

import mujoco
import numpy as np
import onnxruntime as ort


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_conj(q):
    w, x, y, z = q
    return np.array([w, -x, -y, -z])


def quat_rotate_inverse(q, v):
    """Rotate v from world into the frame described by quaternion q (w, x, y, z)."""
    w, x, y, z = q
    qv = np.array([x, y, z])
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(qv, v) * (2.0 * w)
    c = qv * (2.0 * np.dot(qv, v))
    return a - b + c


def sixd_from_quat(q):
    """The 6D orientation Isaac Lab feeds the policy: `matrix_from_quat(q)[..., :2].reshape(-1)`,
    i.e. the first two columns flattened row-major - [m00, m01, m10, m11, m20, m21]."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)[:, :2].reshape(-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--video", default="")
    ap.add_argument("--seconds", type=float, default=11.0)
    ap.add_argument("--report", default="")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="Play the reference this much slower (0.5 = half speed), to separate a pose "
                         "the robot cannot hold from a transition it cannot keep up with.")
    ap.add_argument("--freeze-frame", type=int, default=None,
                    help="Hold the reference at this frame for the whole run: the robot is asked to "
                         "stand still in a pose it already knows, which tests balance alone.")
    ap.add_argument("--action-delay", type=int, default=0,
                    help="Apply each action this many control steps late, as the robot's bus does.")
    ap.add_argument("--obs-noise", type=float, default=0.0,
                    help="Scale of sensor noise: 1.0 is the training level (IMU 0.2 rad/s, joints "
                         "0.01 rad and 0.5 rad/s) plus a fixed per-run calibration offset.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--solver-iterations", type=int, default=None,
                    help="Override the constraint solver's iteration count, to check that a setting "
                         "fast enough for MJX still produces the same physics.")
    ap.add_argument("--ls-iterations", type=int, default=None)
    ap.add_argument("--floor-friction", type=float, default=None,
                    help="Override the foot-floor friction, to test whether the fall is a slip.")
    ap.add_argument("--floor-solref", default="",
                    help="Override the foot-floor solref as \"time damping\", to test contact softness.")
    ap.add_argument("--trace", default="",
                    help="Write a per-step csv of torque use and tracking error, for diagnosing a fall.")
    ap.add_argument("--live", action="store_true",
                    help="Open a MuJoCo window and run at wall-clock speed instead of as fast as possible.")
    args = ap.parse_args()

    sess = ort.InferenceSession(args.policy, providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map

    def arr(key, expect=29):
        # The exporter writes these comma-separated. Parsing them as whitespace-separated silently
        # yields a single value, which then broadcasts and quietly ruins every torque.
        raw = meta[key].strip().strip("[]")
        vals = np.array([float(x) for x in raw.replace(",", " ").split()])
        if len(vals) != expect:
            raise SystemExit(f"{key}: parsed {len(vals)} values, expected {expect}")
        return vals

    joint_names = [s.strip() for s in meta["joint_names"].strip("[]").split(",")]
    stiffness = arr("joint_stiffness")
    damping = arr("joint_damping")
    default_q = arr("default_joint_pos")
    action_scale = arr("action_scale")
    anchor_body = meta["anchor_body_name"].strip()
    body_names = [s.strip() for s in meta["body_names"].strip("[]").split(",")]

    motion = np.load(args.motion)
    ref_q = motion["joint_pos"]          # (T, 29) in the same joint order
    ref_dq = motion["joint_vel"]
    ref_body_quat = motion["body_quat_w"]  # (T, 14, 4) wxyz
    fps = int(motion["fps"][0])

    m = mujoco.MjModel.from_xml_path(args.model)
    if args.solver_iterations is not None:
        m.opt.iterations = args.solver_iterations
        print(f"solver iterations forced to {args.solver_iterations}")
    if args.ls_iterations is not None:
        m.opt.ls_iterations = args.ls_iterations
    if args.floor_friction is not None:
        m.pair_friction[:, :2] = args.floor_friction
        print(f"foot-floor friction forced to {args.floor_friction}")
    if args.floor_solref:
        m.pair_solref[:] = [float(x) for x in args.floor_solref.split()]
        print(f"foot-floor solref forced to {args.floor_solref}")

    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)

    # Map the policy's joint order onto MuJoCo's.
    qadr, dadr = [], []
    for name in joint_names:
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j < 0:
            raise SystemExit(f"joint {name} not in the model")
        qadr.append(m.jnt_qposadr[j])
        dadr.append(m.jnt_dofadr[j])
    qadr, dadr = np.array(qadr), np.array(dadr)

    # Isaac Lab clamps torque to the motors' limits during training, so the policy has never had more
    # than this available. The MJCF carries the same numbers as actuatorfrcrange.
    tau_limit = np.full(len(joint_names), np.inf)
    for i, name in enumerate(joint_names):
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo, hi = m.jnt_actfrcrange[j] if hasattr(m, "jnt_actfrcrange") else (0.0, 0.0)
        if hi > 0:
            tau_limit[i] = hi

    # The npz stores 30 bodies in Isaac Lab's ordering; the metadata lists the 14 that are tracked,
    # in a different one. Indexing the npz with the metadata's position silently reads a different
    # link - torso_link is 7 in the metadata and 9 in the npz - so take the anchor's reference pose
    # from the policy's own embedded motion instead, which is the copy the controller reads too.
    anchor_idx = body_names.index(anchor_body)
    onnx_out_names = [o.name for o in sess.get_outputs()]
    quat_out = onnx_out_names.index("body_quat_w")
    anchor_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, anchor_body)
    if anchor_bid < 0:
        raise SystemExit(f"anchor body {anchor_body} not in the model")

    # Start the robot at the motion's first frame, which is where training always resets it - or at
    # the held frame, so that freezing tests whether a pose can be held rather than whether the robot
    # can snap into it from somewhere else.
    start = args.freeze_frame if args.freeze_frame is not None else 0
    d.qpos[qadr] = ref_q[start]
    d.qpos[2] = float(motion["body_pos_w"][start, 0, 2])
    d.qpos[3:7] = motion["body_quat_w"][start, 0]
    mujoco.mj_forward(m, d)

    ctrl_dt = 1.0 / fps
    sub_steps = max(1, int(round(ctrl_dt / m.opt.timestep)))
    total = int(args.seconds / ctrl_dt)

    viewer_handle = None
    if args.live:
        from mujoco import viewer as mj_viewer
        viewer_handle = mj_viewer.launch_passive(m, d)
        viewer_handle.cam.distance = 3.5
        viewer_handle.cam.elevation = -15
        viewer_handle.cam.azimuth = 135
        print("MuJoCo window is open. If you cannot see it, look for it on the taskbar.")
        print("Starting in 3 seconds; the window stays open after the motion ends.", flush=True)
        time.sleep(3.0)

    renderer = None
    frames = []
    if args.video:
        renderer = mujoco.Renderer(m, height=480, width=640)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.distance, cam.elevation, cam.azimuth = 3.5, -15, 135

    prev_action = np.zeros(29)
    tilts, heights = [], []
    rng = np.random.default_rng(args.seed)
    # A miscalibrated zero is a constant lie for the whole run, not noise that averages out.
    zero_offset = rng.uniform(-0.02, 0.02, 29) * args.obs_noise
    delay_q = [np.zeros(29) for _ in range(args.action_delay + 1)]
    trace_rows = []
    wall_start = time.time()

    if args.freeze_frame is not None:
        # A held pose has no reference velocity; leaving the recorded one in would ask the robot to
        # keep moving while its target never advances.
        ref_q = np.repeat(ref_q[args.freeze_frame:args.freeze_frame + 1], len(ref_q), axis=0)
        ref_dq = np.zeros_like(ref_dq)
        ref_body_quat = np.repeat(
            ref_body_quat[args.freeze_frame:args.freeze_frame + 1], len(ref_body_quat), axis=0)
        print(f"reference frozen at frame {args.freeze_frame} ({args.freeze_frame/fps:.2f}s)")

    for k in range(total):
        # Slowing the reference stretches the index and scales the reference velocities with it: at
        # half speed every joint is asked to move at half the rate, which is what "slower" means.
        t = min(int(k * args.time_scale), len(ref_q) - 1)

        q = d.qpos[qadr].copy()
        dq = d.qvel[dadr].copy()
        base_quat = d.qpos[3:7].copy()

        # The reference anchor's orientation expressed in the ROBOT's anchor frame (torso_link),
        # matching motion_anchor_ori_b's subtract_frame_transforms - not the pelvis.
        robot_anchor_q = d.xquat[anchor_bid].copy()
        embedded = sess.run(None, {"obs": np.zeros((1, 154), np.float32),
                                   "time_step": np.array([[t]], np.float32)})[quat_out][0]
        rel = quat_mul(quat_conj(robot_anchor_q), embedded[anchor_idx])
        anchor_ori_b = sixd_from_quat(rel)

        # MuJoCo already reports a free joint's angular velocity in the body frame, which is what
        # Isaac Lab's base_ang_vel is - rotating it again would double-apply the transform.
        base_ang_vel = d.qvel[3:6].copy()

        if args.obs_noise > 0:
            n = args.obs_noise
            ang_obs = base_ang_vel + rng.uniform(-0.2, 0.2, 3) * n
            q_obs = q + zero_offset + rng.uniform(-0.01, 0.01, 29) * n
            dq_obs = dq + rng.uniform(-0.5, 0.5, 29) * n
        else:
            ang_obs, q_obs, dq_obs = base_ang_vel, q, dq

        obs = np.concatenate([
            ref_q[t], ref_dq[t] * args.time_scale,   # command (58)
            anchor_ori_b,                 # 6
            ang_obs,                      # 3
            q_obs - default_q,            # joint_pos, relative (29)
            dq_obs,                       # joint_vel (29)
            prev_action,                  # actions (29)
        ]).astype(np.float32)[None, :]

        action = sess.run(None, {"obs": obs, "time_step": np.array([[t]], dtype=np.float32)})[0][0]
        prev_action = action

        # What the policy observes is its own last action; what the motors get is an older one.
        delay_q.insert(0, action)
        delay_q.pop()
        target = default_q + action_scale * delay_q[args.action_delay]
        peak_use = np.zeros(29)
        for _ in range(sub_steps):
            raw = stiffness * (target - d.qpos[qadr]) - damping * d.qvel[dadr]
            tau = np.clip(raw, -tau_limit, tau_limit)
            # What the PD asked for, before the clamp - the ratio is how saturated the motor is.
            peak_use = np.maximum(peak_use, np.abs(raw) / tau_limit)
            d.qfrc_applied[dadr] = tau
            mujoco.mj_step(m, d)

        if args.trace:
            trace_rows.append((
                k / fps,
                float(peak_use.max()),
                int((peak_use > 1.0).sum()),
                int(np.argmax(peak_use)),
                float(np.abs(d.qpos[qadr] - ref_q[t]).max()),
                float(np.abs(d.qvel[dadr]).max()),
                joint_names[int(np.argmax(np.abs(d.qvel[dadr])))],
                float(np.abs(dq - ref_dq[t]).max()),
            ))

        w, x, y, z = d.qpos[3:7]
        tilts.append(float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))))
        heights.append(float(d.qpos[2]))

        if viewer_handle is not None:
            if not viewer_handle.is_running():
                break
            viewer_handle.cam.lookat[:] = d.qpos[:3]
            viewer_handle.sync()
            slack = wall_start + (k + 1) * ctrl_dt - time.time()
            if slack > 0:
                time.sleep(slack)

        if renderer is not None and k % 2 == 0:
            cam.lookat[:] = d.qpos[:3]
            renderer.update_scene(d, cam)
            frames.append(renderer.render())

    if viewer_handle is not None:
        # The motion is only 11 s; closing here would make the window flash past. Hold the
        # final pose on screen so the camera can still be moved, until the window is closed.
        print("motion finished - close the MuJoCo window to exit", flush=True)
        while viewer_handle.is_running():
            viewer_handle.sync()
            time.sleep(1.0 / 30.0)
        viewer_handle.close()

    tilts, heights = np.array(tilts), np.array(heights)
    lines = [
        f"policy {pathlib.Path(args.policy).parent.name}   motion {pathlib.Path(args.motion).name}",
        f"steps {len(tilts)} at {fps} Hz",
        f"pelvis height  start {heights[0]:.3f}  min {heights.min():.3f}  end {heights[-1]:.3f} m",
        f"tilt from up   max {tilts.max():5.1f}  end {tilts[-1]:5.1f} deg",
        f"verdict: {'STAYS UP' if tilts[-1] < 30 and heights[-1] > 0.5 else 'FALLS'}",
        "",
        "tilt over time:",
    ]
    for i in range(0, len(tilts), max(1, len(tilts) // 10)):
        lines.append(f"  {i/fps:5.2f}s  tilt {tilts[i]:5.1f} deg  z {heights[i]:.3f}")
    report = "\n".join(lines)
    print(report)
    if args.trace:
        import csv
        pathlib.Path(args.trace).parent.mkdir(parents=True, exist_ok=True)
        with open(args.trace, "w", newline="", encoding="utf-8") as fh:
            w_ = csv.writer(fh)
            w_.writerow(["t", "peak_torque_frac", "n_saturated", "worst_joint", "max_pos_err", "max_joint_vel", "fastest_joint", "max_vel_err"])
            w_.writerows(trace_rows)
        print(f"wrote {args.trace}")

    if args.report:
        pathlib.Path(args.report).write_text(report + "\n", encoding="utf-8")

    if frames:
        import imageio.v2 as imageio
        pathlib.Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.video, frames, fps=fps // 2)
        print(f"wrote {args.video}")


if __name__ == "__main__":
    main()
