"""Run a policy through the contact conditions it might meet, and report the worst tilt in each.

Shell quoting has produced two wrong answers here already: --floor-solref "0.02 1" split into two
arguments across a nested bash -lc and every run reported FALL, and a positional argument arrived
empty for the same reason. subprocess with a list has no such surface.
"""
import argparse, pathlib, re, subprocess, sys

REPO = pathlib.Path("/mnt/c/Bill/Project/g1-video2motion")
SIM = REPO / "pipeline" / "m4_standalone_sim2sim.py"
PY = pathlib.Path.home() / "mjsim" / "bin" / "python"

# The clean cases say whether a policy works; the last three say whether it works on a machine that
# answers late and measures badly, which is the only kind we get to deploy on.
CASES = [
    ("baseline", []),
    ("grip 0.4", ["--floor-friction", "0.4"]),
    ("grip 1.4", ["--floor-friction", "1.4"]),
    ("soft",     ["--floor-solref", "0.02 1"]),
    ("delay 2",  ["--action-delay", "2"]),
    ("noise",    ["--obs-noise", "1.0"]),
    ("both",     ["--action-delay", "2", "--obs-noise", "1.0"]),
]

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("policies", nargs="+")
ap.add_argument("--motion", default=str(REPO / "data/npz/MOVE2g/MOVE2g.npz"))
ap.add_argument("--model", default=str(REPO / "experiments/simcheck/mjcf/g1.xml"))
args = ap.parse_args()

print(f"{'policy':14s} " + " ".join(f"{n:>9s}" for n, _ in CASES) + f" {'worst':>7s}")
for name in args.policies:
    onnx = REPO / "experiments" / "final" / name / "policy.onnx"
    cells, worst, failed = [], 0.0, False
    for label, extra in CASES:
        out = subprocess.run(
            [str(PY), str(SIM), "--policy", str(onnx), "--motion", args.motion,
             "--model", args.model, *extra],
            capture_output=True, text=True).stdout
        m = re.search(r"max\s+([\d.]+)", out)
        if "STAYS UP" in out and m:
            tilt = float(m.group(1))
            cells.append(f"{tilt:9.1f}")
            worst = max(worst, tilt)
        else:
            cells.append(f"{'FALL':>9s}")
            failed = True
    print(f"{name:14s} " + " ".join(cells) + (f" {'FALL':>7s}" if failed else f" {worst:7.1f}"))
