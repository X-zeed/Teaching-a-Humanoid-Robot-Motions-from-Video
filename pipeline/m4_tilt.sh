#!/usr/bin/env bash
# Measure whether the robot is upright, by pelvis tilt from vertical.
#
#   wsl -d Ubuntu-24.04 -- bash pipeline/m4_tilt.sh <policy.onnx> [seconds]
#
# Joint angles cannot answer this - a robot lying on the floor can hold a perfectly normal pose.
# The IMU's orientation can: tilt is the angle between the pelvis's own z axis and world up.
# Upright is a few degrees; past ~45 deg it is going down; ~90 deg is flat.
source /opt/ros/jazzy/setup.bash
source "$HOME/colcon_ws/install/setup.bash"

POLICY="${1:?pass the absolute path to policy.onnx}"
SECS="${2:-20}"

pkill -f mujoco_sim >/dev/null 2>&1; pkill -f "ros2 launch" >/dev/null 2>&1; sleep 3
cd "$HOME"
nohup ros2 launch motion_tracking_controller mujoco.launch.py \
      "policy_path:=$POLICY" start_standby:=true > /tmp/m4_tilt_launch.log 2>&1 &

for _ in $(seq 1 90); do ros2 topic list 2>/dev/null | grep -q '^/imu_in_pelvis$' && break; sleep 1; done

timeout "$SECS" ros2 topic echo /imu_in_pelvis --full-length 2>/dev/null > /tmp/m4_imu.txt
pkill -f mujoco_sim >/dev/null 2>&1; pkill -f "ros2 launch" >/dev/null 2>&1

python3 - <<'PY'
import math, re
txt = open("/tmp/m4_imu.txt").read()
quats = []
for m in re.finditer(r"orientation:\s*\n\s*x:\s*([-\d.e]+)\s*\n\s*y:\s*([-\d.e]+)\s*\n\s*z:\s*([-\d.e]+)\s*\n\s*w:\s*([-\d.e]+)", txt):
    quats.append(tuple(float(g) for g in m.groups()))
if not quats:
    raise SystemExit("no IMU orientation captured")

def tilt_deg(q):
    x, y, z, w = q
    # world-z component of the body's own z axis
    cz = 1 - 2 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, cz))))

t = [tilt_deg(q) for q in quats]
print(f"samples {len(t)}   tilt from vertical:")
step = max(1, len(t) // 12)
for i in range(0, len(t), step):
    bar = "#" * int(t[i] / 5)
    print(f"  {i:6d}  {t[i]:6.1f} deg  {bar}")
print(f"  final {t[-1]:.1f} deg   max {max(t):.1f} deg")
print("  verdict:", "UPRIGHT" if t[-1] < 30 else "DOWN")
PY
