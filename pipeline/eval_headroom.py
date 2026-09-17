"""Run a trained policy and report how close it drives the motors to their limits.

A policy can track a motion perfectly in simulation and still be unusable on hardware if it sits at
the torque or velocity ceiling: real motors saturate, heat up, and lag. Isaac Lab clamps to the same
limits during training, so saturation is invisible in the reward - it has to be measured.

    C:\isaacsim\python.bat pipeline\eval_headroom.py \
        --load_run <run> --checkpoint model_12000.pt \
        --motion_file data\npz\MOVE2g\MOVE2g.npz --steps 500 --headless --report headroom.txt
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Tracking-Flat-G1-Wo-State-Estimation-v0")
parser.add_argument("--load_run", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--motion_file", required=True)
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--report", default="headroom_report.txt")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os

import gymnasium as gym
import numpy as np
import torch

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg

import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg
from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyRunner


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.commands.motion.motion_file = args_cli.motion_file
    env_cfg.commands.motion.fixed_start_step = 0
    # Measure the policy itself, not its reaction to random shoves.
    env_cfg.events.push_robot = None
    env_cfg.observations.policy.enable_corruption = False

    agent_cfg = G1FlatPPORunnerCfg()
    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    resume_path = get_checkpoint_path(log_root, args_cli.load_run, args_cli.checkpoint)

    env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg, render_mode=None))
    runner = MotionOnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    robot = env.unwrapped.scene["robot"]
    names = robot.data.body_names  # noqa: F841 - kept for debugging
    joint_names = robot.data.joint_names

    torques, vels = [], []
    obs, _ = env.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            obs, _, _, _ = env.step(policy(obs))
            torques.append(robot.data.applied_torque[0].cpu().numpy().copy())
            vels.append(robot.data.joint_vel[0].cpu().numpy().copy())

    tau = np.abs(np.asarray(torques))   # (T, 29)
    vel = np.abs(np.asarray(vels))

    # Limits the actuators were configured with - the same numbers the real motors carry.
    tau_lim = robot.actuators_effort_limit() if hasattr(robot, "actuators_effort_limit") else None
    if tau_lim is None:
        lim_t = robot.data.joint_effort_limits[0].cpu().numpy()
        lim_v = robot.data.joint_velocity_limits[0].cpu().numpy()
    else:
        lim_t, lim_v = tau_lim, None

    use_t = tau / np.maximum(lim_t, 1e-6)
    use_v = vel / np.maximum(lim_v, 1e-6)

    out = [
        "===== motor headroom =====",
        f"checkpoint {args_cli.load_run}/{args_cli.checkpoint}",
        f"steps {len(tau)}",
        "",
        f"torque   peak {use_t.max()*100:5.1f}% of limit   mean {use_t.mean()*100:5.1f}%",
        f"velocity peak {use_v.max()*100:5.1f}% of limit   mean {use_v.mean()*100:5.1f}%",
        f"  steps with any joint >80% torque: {(use_t.max(axis=1) > 0.8).mean()*100:5.1f}%",
        f"  steps with any joint >95% torque: {(use_t.max(axis=1) > 0.95).mean()*100:5.1f}%",
        "",
        "worst joints by peak torque use:",
    ]
    order = np.argsort(use_t.max(axis=0))[::-1][:6]
    for j in order:
        out.append(f"  {joint_names[j]:28s} {use_t[:, j].max()*100:5.1f}%  (limit {lim_t[j]:.0f} Nm)")

    # The MuJoCo fall starts as a joint velocity spike, not a torque one, so report velocity the
    # same way: the comparison only means something if both sides measure the same quantity.
    out += ["", "worst joints by peak velocity:"]
    for j in np.argsort(vel.max(axis=0))[::-1][:6]:
        out.append(f"  {joint_names[j]:28s} {vel[:, j].max():6.2f} rad/s  ({use_v[:, j].max()*100:5.1f}% of limit)")

    out += ["", "peak joint velocity over time (rad/s, every 10 steps):"]
    for k in range(0, len(vel), 10):
        j = int(np.argmax(vel[k]))
        out.append(f"  {k/50:5.2f}s  {vel[k].max():6.2f}  {joint_names[j]}")

    with open(args_cli.report, "w", encoding="utf-8") as f:
        f.write(chr(10).join(out) + chr(10))

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
