"""Choose between checkpoints by running the hardware-like case many times, not once.

The single-run sweep separated these by 3 degrees of tilt, which is well inside what one draw of
sensor noise can produce. Pick on the distribution instead: same conditions, different seeds.
"""
import re, statistics, subprocess, pathlib, sys

REPO = pathlib.Path("/mnt/c/Bill/Project/g1-video2motion")
SIM = REPO / "pipeline" / "m4_standalone_sim2sim.py"
PY = pathlib.Path.home() / "mjsim" / "bin" / "python"
SEEDS = range(8)

print(f"{'policy':14s} {'runs up':>8s} {'mean':>7s} {'median':>7s} {'worst':>7s}")
for name in sys.argv[1:]:
    onnx = REPO / "experiments" / "final" / name / "policy.onnx"
    tilts, up = [], 0
    for s in SEEDS:
        out = subprocess.run(
            [str(PY), str(SIM), "--policy", str(onnx),
             "--motion", str(REPO / "data/npz/MOVE2g/MOVE2g.npz"),
             "--model", str(REPO / "experiments/simcheck/mjcf/g1.xml"),
             "--action-delay", "2", "--obs-noise", "1.0", "--seed", str(s)],
            capture_output=True, text=True).stdout
        m = re.search(r"max\s+([\d.]+)", out)
        if "STAYS UP" in out and m:
            up += 1
            tilts.append(float(m.group(1)))
    if tilts:
        print(f"{name:14s} {up:3d}/{len(SEEDS):<4d} {statistics.mean(tilts):7.1f} "
              f"{statistics.median(tilts):7.1f} {max(tilts):7.1f}")
    else:
        print(f"{name:14s} {up:3d}/{len(SEEDS):<4d} {'-':>7s} {'-':>7s} {'-':>7s}")
