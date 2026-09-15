"""Run a trained policy and record how far its feet leave the floor.

check_airtime.py measures the *reference* motion. This measures what the robot actually does, which
is the only way to answer "is the hop gone" without squinting at a video.

    C:\isaacsim\python.bat pipeline\eval_footheight.py \
        --load_run <run> --checkpoint model_7000.pt \
        --motion_file data\npz\MOVE2g\MOVE2g.npz --steps 500 --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Tracking-Flat-G1-v0")
parser.add_argument("--load_run", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--motion_file", required=True)
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--report", default="foot_height_report.txt")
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
from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyRunner


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.commands.motion.motion_file = args_cli.motion_file
    env_cfg.commands.motion.fixed_start_step = 0
    # Deterministic evaluation: no pushes, no observation noise.
    env_cfg.events.push_robot = None
    env_cfg.observations.policy.enable_corruption = False

    from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg

    agent_cfg = G1FlatPPORunnerCfg()
    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    resume_path = get_checkpoint_path(log_root, args_cli.load_run, args_cli.checkpoint)
    print(f"[INFO]: checkpoint {resume_path}")

    env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg, render_mode=None))
    runner = MotionOnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    robot = env.unwrapped.scene["robot"]
    names = robot.data.body_names
    feet_ids = [names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]

    heights = []
    obs, _ = env.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            obs, _, _, _ = env.step(policy(obs))
            z = robot.data.body_pos_w[0, feet_ids, 2]
            heights.append(torch.min(z).item())

    h = np.asarray(heights)
    contact = float(np.percentile(h, 5))  # robust floor estimate
    clear = h - contact
    out = ["===== measured on the robot, not the reference =====",
           f"checkpoint {args_cli.load_run}/{args_cli.checkpoint}",
           f"steps {len(h)}   contact height {contact:.3f} m",
           f"lower foot above contact: max {clear.max()*100:5.1f} cm   mean {clear.mean()*100:5.1f} cm"]
    for thr in (0.02, 0.04, 0.06):
        out.append(f"  steps >{thr*100:.0f} cm up: {(clear > thr).mean()*100:5.1f}%")
    kick = slice(int(7.0 * 50), int(8.4 * 50))
    out.append(f"during the kick (7.0-8.4 s): max {clear[kick].max()*100:5.1f} cm")
    # Kit owns stdout in a standalone app, so write the report where it can be read.
    with open(args_cli.report, "w", encoding="utf-8") as f:
        f.write(chr(10).join(out) + chr(10))

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
