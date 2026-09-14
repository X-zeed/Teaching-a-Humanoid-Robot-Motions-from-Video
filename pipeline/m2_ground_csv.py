"""Remove vertical drift from a retargeted motion by pinning the lower foot to the floor.

GVHMR recovers global translation from a single camera, and its vertical component drifts.
On MOVE2 the lower foot wanders over a 9 cm range (0.054-0.144 m) while the person's feet are
flat on the floor the whole time, so the robot learns to bob along with a target that floats.

This computes, from a first-pass npz, how far the lower foot sits above its contact height in each
frame, and subtracts that from the csv's root height. Re-running csv_to_npz on the result gives a
motion whose velocities are consistent with the corrected positions.

Assumption: at least one foot is on the floor at all times. True for MOVE2 (standing, boxing, one
kick with the support foot planted) and for most non-jumping motions. Do NOT use it on a motion with
a real airborne phase - it would flatten the jump.

    python pipeline/m2_ground_csv.py --clip MOVE2
"""

import argparse
import pathlib

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", default="MOVE2")
    parser.add_argument("--robot", default="unitree_g1")
    parser.add_argument("--csv_fps", type=int, default=30)
    parser.add_argument(
        "--contact_height",
        type=float,
        default=None,
        help="Ankle-link height that counts as floor contact. Defaults to the clip's minimum.",
    )
    args = parser.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    csv_path = root / "data" / "retargeted" / args.clip / "csv" / f"{args.robot}_{args.clip}.csv"
    npz_path = root / "data" / "npz" / args.clip / f"{args.clip}.npz"
    out_path = csv_path.with_name(f"{args.robot}_{args.clip}_grounded.csv")

    for p in (csv_path, npz_path):
        if not p.exists():
            raise SystemExit(f"missing {p}")

    motion = np.load(npz_path)
    pos = motion["body_pos_w"]  # (T, bodies, 3)
    npz_fps = int(motion["fps"][0])

    # The two lowest bodies over the clip are the ankle links.
    feet = np.argsort(pos[:, :, 2].mean(axis=0))[:2]
    lower = np.minimum(pos[:, feet[0], 2], pos[:, feet[1], 2])

    contact = args.contact_height if args.contact_height is not None else float(lower.min())
    offset = lower - contact  # how far the motion floats above the floor, per npz frame

    # Map the offset onto the csv timeline (the npz is resampled to a higher rate).
    csv = np.loadtxt(csv_path, delimiter=",")
    t_csv = np.arange(len(csv)) / args.csv_fps
    t_npz = np.arange(len(offset)) / npz_fps
    offset_csv = np.interp(t_csv, t_npz, offset)

    grounded = csv.copy()
    grounded[:, 2] -= offset_csv  # column 2 is root_pos z

    np.savetxt(out_path, grounded, delimiter=",", fmt="%.18e")

    print(f"contact height      : {contact:.3f} m")
    print(f"drift removed       : {offset.min():.3f} - {offset.max():.3f} m (range {offset.ptp():.3f})")
    print(f"root z before       : {csv[:, 2].min():.3f} - {csv[:, 2].max():.3f} m")
    print(f"root z after        : {grounded[:, 2].min():.3f} - {grounded[:, 2].max():.3f} m")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
