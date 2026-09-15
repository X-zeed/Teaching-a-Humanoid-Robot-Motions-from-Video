#!/usr/bin/env bash
# M4/M5 - install the ROS 2 Jazzy deployment stack in the Ubuntu 24.04 WSL distro.
#
#   wsl -d Ubuntu-24.04 -- bash /mnt/c/Bill/Project/g1-video2motion/pipeline/m4_install_ros.sh
#
# Asks for the sudo password once at the start, then runs unattended (~30-60 min).
# Only for Ubuntu 24.04: ROS 2 Jazzy and the legged_control2 / Unitree apt sources are published for
# noble-jazzy-amd64 only. Ubuntu 26.04 gets ros-lyrical, which those buildfarms do not target.
set -eu

. /etc/os-release
[ "${VERSION_CODENAME:-}" = "noble" ] || { echo "This needs Ubuntu 24.04 (noble); found ${VERSION_CODENAME:-unknown}" >&2; exit 1; }

echo "== sudo =="
sudo -v
# Refresh the sudo timestamp in the background so a long apt run does not stop to ask again.
while true; do sudo -n true; sleep 60; kill -0 "$$" 2>/dev/null || exit; done 2>/dev/null &
SUDO_KEEPALIVE=$!
trap 'kill $SUDO_KEEPALIVE 2>/dev/null || true' EXIT

echo "== locale =="
sudo apt-get update
sudo apt-get install -y locales curl gnupg lsb-release software-properties-common git
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8

echo "== ROS 2 apt source =="
sudo add-apt-repository -y universe
ROS_APT_DEB=$(mktemp --suffix=.deb)
ROS_APT_VER=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
              | grep -oP '"tag_name":\s*"\K[^"]+')
curl -sL -o "$ROS_APT_DEB" \
  "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_VER}/ros2-apt-source_${ROS_APT_VER}.$(. /etc/os-release && echo "$VERSION_CODENAME")_all.deb"
sudo apt-get install -y "$ROS_APT_DEB"
rm -f "$ROS_APT_DEB"

echo "== ROS 2 Jazzy =="
sudo apt-get update
sudo apt-get install -y ros-jazzy-desktop ros-dev-tools python3-colcon-common-extensions

echo "== legged_control2 + simulation + unitree apt sources =="
sudo mkdir -p /etc/ros/rosdep/sources.list.d
add_source() {  # name, repo
  echo "deb [trusted=yes] https://github.com/qiayuanl/$2/raw/noble-jazzy-amd64/ ./" \
    | sudo tee "/etc/apt/sources.list.d/qiayuanl_$1.list" >/dev/null
  echo "yaml https://github.com/qiayuanl/$2/raw/noble-jazzy-amd64/local.yaml jazzy" \
    | sudo tee "/etc/ros/rosdep/sources.list.d/1-qiayuanl_$1.list" >/dev/null
}
add_source legged_buildfarm     legged_buildfarm
add_source simulation_buildfarm simulation_buildfarm
add_source unitree_buildfarm    unitree_buildfarm
sudo apt-get update

echo "== legged_control2, MuJoCo, Unitree packages =="
sudo apt-get install -y ros-jazzy-legged-control-base
# mujoco-ros2-control is the ros2_control plugin; mujoco-sim-ros2 is the simulator app that
# mujoco.launch.py actually launches. Installing only the first fails at launch with
# "package 'mujoco_sim_ros2' not found".
#
# Both names also exist on packages.ros.org as a *different* upstream project, and its version
# string sorts higher, so plain apt installs the wrong mujoco-ros2-control. The plugin then fails to
# register against mujoco_sim_ros2's base class and the sim starts with no controllers. Pin the
# simulation buildfarm as the source for these.
sudo tee /etc/apt/preferences.d/qiayuanl-mujoco.pref >/dev/null <<'PREF'
Package: ros-jazzy-mujoco-ros2-control ros-jazzy-mujoco-ros2-control-dbgsym ros-jazzy-mujoco-ros2-control-demos ros-jazzy-mujoco-sim-ros2 ros-jazzy-mujoco-ament
Pin: origin github.com
Pin-Priority: 1001
PREF
sudo apt-get update
sudo apt-get install -y --allow-downgrades ros-jazzy-mujoco-ros2-control ros-jazzy-mujoco-sim-ros2
sudo apt-get install -y ros-jazzy-unitree-description ros-jazzy-unitree-systems

echo "== align all ros-jazzy versions =="
# The three buildfarms publish on their own schedules, so a fresh install can mix a Sept-5
# mujoco_ros2_control with a Sept-13 mujoco_sim_ros2 and the physics plugin then fails to register
# ("class ... with base class type mujoco_sim_ros2::MujocoPhysicsPlugin does not exist").
# legged_control2's docs are explicit that these must move together.
sudo apt-get install -y --only-upgrade 'ros-jazzy-*'

echo "== workspace =="
mkdir -p ~/colcon_ws/src
cd ~/colcon_ws/src
[ -d unitree_bringup ] || git clone https://github.com/qiayuanl/unitree_bringup.git
[ -d motion_tracking_controller ] || git clone https://github.com/X-zeed/motion_tracking_controller.git
cd ~/colcon_ws

echo "== rosdep =="
sudo rosdep init 2>/dev/null || true
rosdep update
# shellcheck disable=SC1091
. /opt/ros/jazzy/setup.sh
rosdep install --from-paths src --ignore-src -r -y

echo "== build =="
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo --packages-up-to unitree_bringup
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo --packages-up-to motion_tracking_controller

grep -q "colcon_ws/install/setup.bash" ~/.bashrc || {
  echo "source /opt/ros/jazzy/setup.bash"        >> ~/.bashrc
  echo "source ~/colcon_ws/install/setup.bash"   >> ~/.bashrc
}

echo
echo "== done =="
echo "Open a new shell, then run sim2sim with:"
echo "  ros2 launch motion_tracking_controller mujoco.launch.py policy_path:=<abs path to policy.onnx>"
