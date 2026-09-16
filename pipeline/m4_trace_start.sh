#!/usr/bin/env bash
# Record the first seconds of a MuJoCo run so "it falls" can be timed instead of eyeballed.
#
#   wsl -d Ubuntu-24.04 -- bash pipeline/m4_trace_start.sh <policy.onnx> [seconds]
#
# Prints hip pitch and knee angle over time. A standing G1 holds hip ~ -0.3 rad and knee ~ +0.7;
# hip swinging past 1 rad means it has folded.
source /opt/ros/jazzy/setup.bash
source "$HOME/colcon_ws/install/setup.bash"

POLICY="${1:?pass the absolute path to policy.onnx}"
SECS="${2:-12}"

pkill -f mujoco_sim >/dev/null 2>&1; pkill -f "ros2 launch" >/dev/null 2>&1; sleep 3
cd "$HOME"
nohup ros2 launch motion_tracking_controller mujoco.launch.py "policy_path:=$POLICY" \
      > /tmp/m4_trace_launch.log 2>&1 &

for _ in $(seq 1 90); do ros2 topic list 2>/dev/null | grep -q '^/joint_states$' && break; sleep 1; done

timeout "$SECS" ros2 topic echo /joint_states --full-length 2>/dev/null > /tmp/m4_js_stream.txt
pkill -f mujoco_sim >/dev/null 2>&1; pkill -f "ros2 launch" >/dev/null 2>&1

python3 - <<'PY'
import re
txt = open("/tmp/m4_js_stream.txt").read()
msgs = txt.split("---")
names = None
rows = []
for m in msgs:
    nm = re.search(r"name:\n((?:- .*\n)+)", m)
    ps = re.search(r"position:\n((?:- .*\n)+)", m)
    if not ps:
        continue
    if nm:
        names = [x.strip("- \n") for x in nm.group(1).strip().split("\n")]
    if not names:
        continue
    try:
        pos = [float(x.strip("- \n")) for x in ps.group(1).strip().split("\n")]
    except ValueError:
        continue
    rows.append(dict(zip(names, pos)))

if not rows:
    raise SystemExit("no joint_states captured")

print(f"messages: {len(rows)}")
print("  sample   hip_pitch_L  knee_L   (standing: hip ~ -0.31, knee ~ +0.67)")
step = max(1, len(rows) // 20)
for i in range(0, len(rows), step):
    r = rows[i]
    print(f"  {i:6d}   {r.get('left_hip_pitch_joint', float('nan')):+8.3f}  {r.get('left_knee_joint', float('nan')):+7.3f}")
PY
