#!/usr/bin/env bash
# Capture the robot's joint positions in the first moments of a MuJoCo run.
# The policy is trained to start from the motion's first frame (resets place it there, with only
# +/-0.1 rad of noise). If MuJoCo spawns it somewhere else, the policy is out of distribution from
# step one - which looks identical to "the policy is bad".
source /opt/ros/jazzy/setup.bash
source "$HOME/colcon_ws/install/setup.bash"

pkill -f mujoco_sim >/dev/null 2>&1; pkill -f "ros2 launch" >/dev/null 2>&1; sleep 3
cd "$HOME"
nohup ros2 launch motion_tracking_controller mujoco.launch.py \
      "policy_path:=${1:?pass policy.onnx}" > /tmp/m4_start.log 2>&1 &

for _ in $(seq 1 90); do ros2 topic list 2>/dev/null | grep -q '^/joint_states$' && break; sleep 1; done
timeout 6 ros2 topic echo /joint_states --once --full-length 2>/dev/null > /tmp/m4_js.txt
echo "captured $(wc -l < /tmp/m4_js.txt) lines"
