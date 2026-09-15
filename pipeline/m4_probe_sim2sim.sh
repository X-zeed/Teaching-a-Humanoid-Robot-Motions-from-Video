#!/usr/bin/env bash
# M4 - launch the MuJoCo sim2sim and measure whether the robot is actually standing.
#
#   wsl -d Ubuntu-24.04 -- bash /mnt/c/.../pipeline/m4_probe_sim2sim.sh <policy.onnx>
#
# STATUS: this does NOT work as a standing/falling test - keep it only as a launcher.
#
# The idea was that the feet carry the robot's weight (33.4 kg -> ~328 N) when it stands and almost
# nothing once it is down. In practice /wrench_L*_FOOT swings between +41,554 N and large negative
# values, so it is not a ground-contact force in the frame this assumed. Do not read the percentages
# below as "how much weight is on the feet".
#
# Until there is a ground-truth pose topic from mujoco_sim, judging whether the robot stands means
# watching the window. /odom is the state estimator's output and diverges once the robot is down
# (it reached x=175 m, z=-624 m here), so it cannot referee either.
# ROS setup scripts reference unset variables, so no `set -u` here.

POLICY="${1:?pass the absolute path to policy.onnx}"
SECS="${2:-30}"

source /opt/ros/jazzy/setup.bash
source "$HOME/colcon_ws/install/setup.bash"

pkill -f mujoco_sim >/dev/null 2>&1 || true
pkill -f "ros2 launch" >/dev/null 2>&1 || true
sleep 3

cd "$HOME"
nohup ros2 launch motion_tracking_controller mujoco.launch.py "policy_path:=$POLICY" \
      > /tmp/m4_probe_launch.log 2>&1 &

# Sample from the moment the sensors exist, so the first seconds are captured.
for _ in $(seq 1 90); do
  ros2 topic list 2>/dev/null | grep -q wrench_LL_FOOT && break
  sleep 1
done

timeout "$SECS" ros2 topic echo /wrench_LL_FOOT --field wrench.force 2>/dev/null \
  | awk '/^z:/{print $2}' > /tmp/m4_fl.txt &
timeout "$SECS" ros2 topic echo /wrench_LR_FOOT --field wrench.force 2>/dev/null \
  | awk '/^z:/{print $2}' > /tmp/m4_fr.txt
wait

paste /tmp/m4_fl.txt /tmp/m4_fr.txt | awk '
  BEGIN { w = 328.0 }   # 33.4 kg
  { t = $1 + $2; n++; sum += t; if (t > mx) mx = t
    bucket = int((n-1)/500); bs[bucket] += t; bn[bucket]++ }
  END {
    printf "samples %d   mean %.0f N (%.0f%% of weight)   peak %.0f N (%.0f%%)\n",
           n, sum/n, 100*sum/n/w, mx, 100*mx/w
    print  "over time (each row ~ half a second):"
    for (i = 0; i <= bucket; i++)
      if (bn[i] > 0) printf "  %5.1fs  %6.0f N  %3.0f%%\n", i*0.5, bs[i]/bn[i], 100*bs[i]/bn[i]/w
  }'

pkill -f mujoco_sim >/dev/null 2>&1 || true
pkill -f "ros2 launch" >/dev/null 2>&1 || true
