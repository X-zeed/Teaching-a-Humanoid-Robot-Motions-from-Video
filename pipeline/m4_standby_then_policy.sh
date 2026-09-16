#!/usr/bin/env bash
# Reproduce the hardware bring-up sequence in MuJoCo: stand in standby first, then hand over to
# the policy - instead of starting the policy at t=0 as mujoco.launch.py does by default.
#
#   wsl -d Ubuntu-24.04 -- bash pipeline/m4_standby_then_policy.sh <policy.onnx>
#
# Prints the hip and knee angles at three moments, so "does it stand" is a number, not a glance:
#   after standby settles / just after the handover / a few seconds later.
# A standing G1 sits near hip -0.3 rad, knee +0.7. A hip past ~1.5 rad has folded.
source /opt/ros/jazzy/setup.bash
source "$HOME/colcon_ws/install/setup.bash"

POLICY="${1:?pass the absolute path to policy.onnx}"

report() {  # report <label>
  timeout 8 ros2 topic echo /joint_states --once --full-length 2>/dev/null > /tmp/m4_js_now.txt
  python3 - "$1" <<'PY'
import re, sys
t = open("/tmp/m4_js_now.txt").read()
n = re.search(r"name:\n((?:- .*\n)+)", t)
p = re.search(r"position:\n((?:- .*\n)+)", t)
if not (n and p):
    print(f"  {sys.argv[1]:22s} (no joint_states)"); raise SystemExit
names = [x.strip("- \n") for x in n.group(1).strip().split("\n")]
pos   = [float(x.strip("- \n")) for x in p.group(1).strip().split("\n")]
d = dict(zip(names, pos))
h, k = d.get("left_hip_pitch_joint", 0.0), d.get("left_knee_joint", 0.0)
state = "standing-ish" if abs(h) < 1.0 else "FOLDED"
print(f"  {sys.argv[1]:22s} hip {h:+6.3f}  knee {k:+6.3f}   {state}")
PY
}

pkill -f mujoco_sim >/dev/null 2>&1; pkill -f "ros2 launch" >/dev/null 2>&1; sleep 3
cd "$HOME"
nohup ros2 launch motion_tracking_controller mujoco.launch.py \
      "policy_path:=$POLICY" start_standby:=true > /tmp/m4_seq.log 2>&1 &

for _ in $(seq 1 90); do ros2 topic list 2>/dev/null | grep -q '^/joint_states$' && break; sleep 1; done
sleep 10
report "standby settled"

ros2 control switch_controllers --deactivate standby_controller --activate walking_controller 2>&1 | tail -1
sleep 2;  report "1s after handover"
sleep 5;  report "6s after handover"

pkill -f mujoco_sim >/dev/null 2>&1; pkill -f "ros2 launch" >/dev/null 2>&1
