"""Ask whether a reference motion is something the G1 could physically do at all.

The policy falls in MuJoCo between 2.2 s and 3.0 s no matter how it is trained: more iterations did
not help, and neither did giving the ankle 20% of its motor back - the weak point just moved to the
knee. That pattern says the reference itself may be asking for something the robot cannot do, so
measure the reference alone, with no policy involved.

Two quantities decide it, both read off the G1's own mass distribution by driving the MJCF to each
reference frame:

  support margin - how far the center of mass sits inside the feet. Negative means the robot is
      already falling at that instant and only momentum could save it.
  required friction - the horizontal force the motion needs, divided by the vertical force available.
      A real floor gives roughly 0.7; above that the foot slides whatever the controller does.

    python pipeline/check_feasibility.py --motion data/npz/MOVE2g/MOVE2g.npz \
        --model experiments/simcheck/mjcf/g1.xml --window 2.0 3.2
"""

import argparse
import pathlib

import mujoco
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--policy", required=True,
                    help="An exported policy; its metadata carries the joint order the npz is in.")
    ap.add_argument("--window", nargs=2, type=float, default=None,
                    help="Print every frame between these two times, in seconds.")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(args.model)
    d = mujoco.MjData(m)
    motion = np.load(args.motion)
    fps = int(motion["fps"][0])
    ref_q = motion["joint_pos"]
    body_pos = motion["body_pos_w"]
    body_quat = motion["body_quat_w"]
    n = len(ref_q)

    # The npz stores joints in the training order, which shares only 2 of 29 positions with the
    # MJCF's own order - reading it positionally silently scrambles every joint. The exported policy
    # carries that order in its metadata, so take it from there rather than assuming.
    import onnxruntime as ort
    meta = ort.InferenceSession(args.policy).get_modelmeta().custom_metadata_map
    names = [x.strip() for x in meta["joint_names"].strip("[]").split(",")]
    if len(names) != ref_q.shape[1]:
        raise SystemExit(f"policy lists {len(names)} joints, motion has {ref_q.shape[1]}")
    qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in names]

    foot_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
                for nm in ("left_ankle_roll_link", "right_ankle_roll_link")]

    com = np.zeros((n, 3))
    feet = np.zeros((n, 2, 3))
    for t in range(n):
        d.qpos[0:3] = body_pos[t, 0]
        d.qpos[3:7] = body_quat[t, 0]
        d.qpos[qadr] = ref_q[t]
        mujoco.mj_forward(m, d)
        com[t] = d.subtree_com[0]
        for i, b in enumerate(foot_ids):
            feet[t, i] = d.xpos[b]

    dt = 1.0 / fps
    # Central differences; the ends repeat their neighbour rather than inventing an acceleration.
    acc = np.zeros_like(com)
    acc[1:-1] = (com[2:] - 2 * com[1:-1] + com[:-2]) / dt**2
    acc[0], acc[-1] = acc[1], acc[-2]
    # A second difference of a 50 Hz capture amplifies single-frame jitter into accelerations that
    # read as thousands of g. Average over 100 ms - a real balance demand lasts longer than that.
    kernel = np.ones(5) / 5
    for i in range(3):
        acc[:, i] = np.convolve(acc[:, i], kernel, mode="same")

    g = 9.81
    vertical = g + acc[:, 2]
    # Below a third of bodyweight there is barely a contact force to divide by, and the ratio stops
    # meaning anything: that is a robot in the air, not one asking for grip it cannot have.
    loaded = vertical > 0.3 * g
    mu_req = np.full(n, np.nan)
    mu_req[loaded] = np.linalg.norm(acc[loaded][:, :2], axis=1) / vertical[loaded]

    # Distance from the CoM's ground projection to the line between the feet, positive when the CoM
    # is between them. A foot is 22 cm long, so treat the stance area as that segment plus 8 cm.
    a, b = feet[:, 0, :2], feet[:, 1, :2]
    ab = b - a
    L = np.linalg.norm(ab, axis=1, keepdims=True)
    u = ab / np.maximum(L, 1e-6)
    rel = com[:, :2] - a
    along = (rel * u).sum(axis=1)
    perp = np.abs(rel[:, 0] * u[:, 1] - rel[:, 1] * u[:, 0])
    outside = np.maximum(0.0, np.maximum(-along, along - L[:, 0]))
    margin = 0.08 - np.hypot(perp, outside)

    airborne = feet[:, :, 2].min(axis=1) - feet[:, :, 2].min()

    lines = [
        f"motion {pathlib.Path(args.motion).name}   {n} frames @ {fps} fps  ({n/fps:.1f} s)",
        "",
        f"required friction   peak {np.nanmax(mu_req):.2f}   frames over 0.7:"
        f" {int(np.nansum(mu_req > 0.7))}  ({np.nanmean(mu_req > 0.7)*100:.1f}% of loaded frames)",
        f"airborne-ish        frames under 30% bodyweight: {int((~loaded).sum())}"
        f"  ({(~loaded).mean()*100:.1f}%)",
        f"support margin      min {margin.min()*100:+5.1f} cm   frames negative: {(margin < 0).sum()}"
        f"  ({(margin < 0).mean()*100:.1f}%)",
        f"lower foot above floor  max {airborne.max()*100:.1f} cm",
        "",
        "worst moments:",
    ]
    for t in np.argsort(np.nan_to_num(mu_req))[::-1][:5]:
        lines.append(f"  t={t/fps:5.2f}s  friction {mu_req[t]:.2f}  margin {margin[t]*100:+5.1f} cm")

    if args.window:
        t0, t1 = (int(x * fps) for x in args.window)
        lines += ["", f"frame by frame, {args.window[0]:.1f}-{args.window[1]:.1f} s:",
                  f"  {'t':>6} {'friction':>9} {'margin_cm':>10} {'foot_up_cm':>11}"]
        for t in range(max(0, t0), min(n, t1), max(1, fps // 10)):
            lines.append(f"  {t/fps:6.2f} {mu_req[t]:9.2f} {margin[t]*100:10.1f} {airborne[t]*100:11.1f}")

    report = "\n".join(lines)
    print(report)
    if args.report:
        pathlib.Path(args.report).write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
