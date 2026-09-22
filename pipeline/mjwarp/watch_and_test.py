"""Test every thousandth checkpoint as training produces it, and keep the results in one file.

Testing by hand means testing when someone remembers to ask, which is how the last run reached
24,000 iterations before anyone noticed the fall had stopped moving at 12,000. This watches the run
directory instead: each time a model_N000.pt appears it exports the policy, runs it in CPU MuJoCo,
and appends a line to the report. It uses no GPU worth mentioning, so training is unaffected.

    python watch_and_test.py --run-dir ../../experiments/mjwarp/<run> \
        --source-policy ../../experiments/final/PUSH_30k/policy.onnx \
        --motion ../../data/npz/MOVE2g/MOVE2g.npz \
        --model ../../experiments/simcheck/mjcf/g1.xml \
        --report ../../experiments/compare/MW2_progress.txt
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
SIM2SIM = HERE.parent / "m4_standalone_sim2sim.py"
MJSIM = pathlib.Path.home() / "mjsim" / "bin" / "python"


def run(cmd: list[str]) -> str:
    done = subprocess.run(cmd, capture_output=True, text=True)
    return done.stdout + done.stderr


def test_checkpoint(ckpt: pathlib.Path, args) -> str:
    tag = f"{args.name}_{ckpt.stem.split('_')[-1]}"
    out = pathlib.Path(args.out_root) / tag / "policy.onnx"

    export = run([sys.executable, str(HERE / "export_onnx.py"),
                  "--checkpoint", str(ckpt),
                  "--source-policy", args.source_policy,
                  "--motion", args.motion,
                  "--out", str(out)])
    if not out.exists():
        return f"{tag}: export failed\n{export[-600:]}"

    sim = run([str(MJSIM), str(SIM2SIM),
               "--policy", str(out),
               "--motion", args.motion,
               "--model", args.model,
               "--video", str(pathlib.Path(args.video_root) / f"mujoco_{tag}.mp4")])

    verdict = next((l for l in sim.splitlines() if l.startswith("verdict")), "verdict: unknown")
    tilt = next((l for l in sim.splitlines() if "tilt from up" in l), "")
    worst = re.search(r"max\s+([\d.]+)", tilt)
    return (f"{tag}: {verdict.split(':', 1)[1].strip():9s}"
            f"  worst tilt {worst.group(1) if worst else '?':>6} deg")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--source-policy", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--name", default="MW2")
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--out-root", default="../../experiments/final")
    ap.add_argument("--video-root", default="../../experiments/compare")
    ap.add_argument("--poll-seconds", type=int, default=120)
    ap.add_argument("--until", type=int, default=6000)
    args = ap.parse_args()

    run_dir = pathlib.Path(args.run_dir)
    report = pathlib.Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    seen: set[int] = set()

    while True:
        found = sorted(int(p.stem.split("_")[-1]) for p in run_dir.glob("model_*.pt"))
        due = [n for n in found if n % args.every == 0 and n > 0 and n not in seen]
        for n in due:
            seen.add(n)
            line = test_checkpoint(run_dir / f"model_{n}.pt", args)
            stamp = time.strftime("%H:%M:%S")
            with report.open("a", encoding="utf-8") as fh:
                fh.write(f"[{stamp}] {line}\n")
            print(f"[{stamp}] {line}", flush=True)
        if found and max(found) >= args.until:
            print("reached the end of the run", flush=True)
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
