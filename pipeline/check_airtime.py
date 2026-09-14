"""Measure how much a reference motion leaves the floor.

Reports, per clip, how far the lower foot rises above its contact height - the signal that showed
MOVE2's reference was drifting by 9 cm while the person's feet were planted.

    python pipeline/check_airtime.py data/npz/MOVE2/MOVE2.npz data/npz/MOVE2g/MOVE2g.npz
"""

import argparse
import pathlib

import numpy as np


def summarise(path: pathlib.Path) -> str:
    d = np.load(path)
    fps = int(d["fps"][0])
    pos = d["body_pos_w"]
    feet = np.argsort(pos[:, :, 2].mean(axis=0))[:2]
    lower = np.minimum(pos[:, feet[0], 2], pos[:, feet[1], 2])
    contact = float(lower.min())
    clear = lower - contact
    lines = [
        f"{path.name}",
        f"  frames {len(lower)} @ {fps} fps   contact height {contact:.3f} m",
        f"  lower foot above contact: max {clear.max()*100:5.1f} cm   mean {clear.mean()*100:5.1f} cm",
    ]
    for thr in (0.02, 0.04, 0.06):
        lines.append(f"    frames >{thr*100:.0f} cm up: {(clear > thr).mean()*100:5.1f}%")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", nargs="+", type=pathlib.Path)
    args = parser.parse_args()
    print("\n\n".join(summarise(p) for p in args.npz))


if __name__ == "__main__":
    main()
