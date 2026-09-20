"""Turn a retargeted motion into an action file the real G1 already knows how to play.

The robot carries a motion system that has been working all along: `flyos_motion.service` runs
`action_publisher_two`, which reads `action_file/npy/*.npy` and publishes unitree_hg LowCmd over
DDS. Every one of its 53 files has shape (N, 17) - waist and arms, G1 joint indices 12-28. The
twelve leg joints are never written, so Unitree's own balance controller keeps the robot standing.

That is the whole point of this script. Our RL policy drives all 29 joints and falls in MuJoCo at
3.5 s; this path drives the 17 the robot is happy to take orders on and leaves balance to the
controller that already works on hardware. It reproduces the upper body of the motion and none of
the footwork.

    python pipeline/m5_npz_to_action.py --motion data/npz/MOVE2g/MOVE2g.npz \
        --policy experiments/final/PUSH_30k/policy.onnx \
        --model experiments/simcheck/mjcf/g1.xml --out experiments/action/MOVE2.npy

Two facts measured from the robot's own files, both of which this script has to match:

  Rate. The files run at ~500 Hz, not the 50 Hz of our npz. presentation_5s.npy is 2626 frames,
  presentation_15s.npy is 7876 - 525 Hz and 525 Hz. A 50 Hz motion written out as-is would play
  ten times too fast.

  Smoothness. Across all 53 files no joint ever moves more than 1.52 deg in one frame, median 0.39.
  Our motion at 50 Hz steps up to 20 deg between frames; at 500 Hz that becomes 2 deg, which is the
  same neighbourhood. The check at the end of this script is what confirms it for a given motion.
"""

import argparse
import pathlib

import numpy as np

# The two poses every one of the robot's own files starts from. Ramping out of one of these means
# the robot is never asked to jump to the motion's first frame from wherever it happens to be.
HOME_NEUTRAL = np.array([0, 0, 0, 0, 0.14, 0, 1.361, 0, 0, 0, 0, -0.14, 0, 1.361, 0, 0, 0], float)
HOME_GUARD = np.array([0, 0, 0, 0.298, 0.25, 0, 0.969, 0.15, 0, 0,
                       0.298, -0.25, 0, 0.969, -0.15, 0, 0], float)

# What the robot's own files never exceed, in degrees per 500 Hz frame.
OBSERVED_MAX_STEP_DEG = 1.52


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--policy", required=True,
                    help="Exported policy; its metadata carries the joint order the npz is in.")
    ap.add_argument("--model", required=True, help="The G1 MJCF, which defines the 0-28 joint order.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rate", type=float, default=500.0, help="Playback rate of the action file.")
    ap.add_argument("--ramp", type=float, default=2.0,
                    help="Seconds spent easing from the home pose into the motion, and back.")
    ap.add_argument("--home", choices=("guard", "neutral"), default="guard")
    ap.add_argument("--smooth", type=float, default=1.0,
                    help="Widen the moving average by this factor. 1.0 is one source frame wide; "
                         "raising it trades a little fidelity for a slower peak joint step.")
    args = ap.parse_args()

    import mujoco
    import onnxruntime as ort

    m = mujoco.MjModel.from_xml_path(args.model)
    canonical = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
    upper = canonical[12:29]
    if len(upper) != 17:
        raise SystemExit(f"expected 17 waist+arm joints, the model gives {len(upper)}")

    meta = ort.InferenceSession(args.policy).get_modelmeta().custom_metadata_map
    train_order = [x.strip() for x in meta["joint_names"].strip("[]").split(",")]

    motion = np.load(args.motion)
    q = motion["joint_pos"].astype(np.float64)
    fps = int(motion["fps"][0])
    if q.shape[1] != len(train_order):
        raise SystemExit(f"motion has {q.shape[1]} joints, policy lists {len(train_order)}")

    # The npz is in training order; pull the 17 by name so the mapping cannot silently scramble.
    idx = [train_order.index(n) for n in upper]
    upper_q = q[:, idx]

    # Resample onto the playback rate. Linear between frames, then a short moving average so the
    # joins between segments do not read as velocity steps to the motor controller.
    n_out = int(round(len(upper_q) / fps * args.rate))
    src_t = np.arange(len(upper_q)) / fps
    dst_t = np.arange(n_out) / args.rate
    body = np.stack([np.interp(dst_t, src_t, upper_q[:, j]) for j in range(17)], axis=1)
    win = max(1, int(round(args.rate / fps * args.smooth)) | 1)
    if win > 1:
        pad = win // 2
        kernel = np.ones(win) / win
        for j in range(17):
            padded = np.pad(body[:, j], pad, mode="edge")
            body[:, j] = np.convolve(padded, kernel, mode="valid")

    home = HOME_GUARD if args.home == "guard" else HOME_NEUTRAL
    n_ramp = int(round(args.ramp * args.rate))
    # Cosine ease, so the ramp starts and ends at zero velocity instead of stepping into one.
    s = (1 - np.cos(np.linspace(0, np.pi, n_ramp))) / 2
    lead = home + (body[0] - home) * s[:, None]
    tail = body[-1] + (home - body[-1]) * s[:, None]
    out = np.concatenate([lead, body, tail]).astype(np.float32)

    # Checks. Anything this reports is about to be sent to a real robot's motors.
    lo = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)][0] for n in upper])
    hi = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)][1] for n in upper])
    over = np.maximum(out.max(axis=0) - hi, lo - out.min(axis=0))
    step = np.degrees(np.abs(np.diff(out.astype(np.float64), axis=0)).max())

    print(f"{pathlib.Path(args.motion).name}  {len(q)} frames @ {fps} Hz"
          f"  ->  {len(out)} frames @ {args.rate:.0f} Hz  ({len(out)/args.rate:.2f} s)")
    print(f"  ramp {args.ramp:.1f}s in and out from the '{args.home}' home pose")
    fidelity = np.degrees(np.abs(body - np.stack(
        [np.interp(dst_t, src_t, upper_q[:, j]) for j in range(17)], axis=1)).max())
    print(f"  smoothing window {win} frames, worst deviation from the source {fidelity:.2f} deg")
    print(f"  largest step {step:.2f} deg/frame"
          f"   (the robot's own files never exceed {OBSERVED_MAX_STEP_DEG:.2f})")
    bad = [(upper[j], np.degrees(over[j])) for j in range(17) if over[j] > 1e-9]
    if bad:
        print("  OUTSIDE JOINT LIMITS:")
        for n, d in bad:
            print(f"    {n:28s} by {d:.1f} deg")
    else:
        print("  every joint inside its limit")
    if step > OBSERVED_MAX_STEP_DEG:
        print(f"  WARNING: faster than anything the robot has been asked to play")

    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, out)
    print(f"wrote {args.out}  shape {out.shape} {out.dtype}")


if __name__ == "__main__":
    main()
