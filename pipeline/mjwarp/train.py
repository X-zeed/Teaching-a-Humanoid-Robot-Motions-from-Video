"""Train the G1 to track a motion, with MuJoCo Warp as the physics.

The PPO settings are Isaac's, unchanged, so that a difference in the result is a difference in the
physics rather than in the optimiser. --resume-from takes a checkpoint trained in Isaac Lab and
carries it over, which is possible only because the observation is byte-for-byte the same one -
check_obs.py is what establishes that, and it should pass before any run started this way.

    python train.py --policy ../../experiments/final/PUSH_30k/policy.onnx \
        --motion ../../data/npz/MOVE2g/MOVE2g.npz \
        --model ../../experiments/simcheck/mjcf/g1.xml \
        --run-name W1 --max-iterations 20000
"""

from __future__ import annotations

import argparse
import os
import pathlib
import statistics
import time
from collections import deque

import torch

from config import build_cfg
from env import MotionTrackingEnv

TRAIN_CFG = {
    "num_steps_per_env": 24,
    "save_interval": 100,
    "empirical_normalization": True,
    "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
    "policy": {
        "class_name": "ActorCritic",
        "init_noise_std": 1.0,
        "actor_hidden_dims": [512, 256, 128],
        "critic_hidden_dims": [512, 256, 128],
        "activation": "elu",
    },
    "algorithm": {
        "class_name": "PPO",
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "clip_param": 0.2,
        "entropy_coef": 0.005,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "learning_rate": 1.0e-3,
        "schedule": "adaptive",
        "gamma": 0.99,
        "lam": 0.95,
        "desired_kl": 0.01,
        "max_grad_norm": 1.0,
    },
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", required=True, help="Exported ONNX, read for joint order and gains.")
    ap.add_argument("--motion", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--max-iterations", type=int, default=20000)
    ap.add_argument("--resume-from", default="",
                    help="An Isaac Lab model_N.pt to start from instead of random weights.")
    ap.add_argument("--log-root", default="../../experiments/mjwarp")
    args = ap.parse_args()

    cfg = build_cfg(args.policy, args.motion, args.model, num_envs=args.num_envs)
    env = MotionTrackingEnv(cfg)
    print(f"envs {env.num_envs}  obs {env.num_obs}  actions {env.num_actions}"
          f"  episode {env.max_episode_length} steps")

    log_dir = pathlib.Path(args.log_root) / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{args.run_name}"
    log_dir.mkdir(parents=True, exist_ok=True)

    from rsl_rl.runners import OnPolicyRunner

    runner = OnPolicyRunner(env, TRAIN_CFG, log_dir=str(log_dir), device=str(env.device))

    if args.resume_from:
        # A checkpoint from one of our own runs restores whole - critic and optimiser included -
        # which matters because this machine cuts out under load and every resume that drops the
        # critic costs far more than the hundred iterations since the last save: after one, the mean
        # episode length fell from 462 back to 31 while the value function relearned.
        ckpt = torch.load(args.resume_from, map_location=env.device, weights_only=False)
        critic_in = ckpt["model_state_dict"].get("critic.0.weight")
        if critic_in is not None and critic_in.shape[1] == env.num_obs:
            runner.load(args.resume_from)
            print(f"resumed the full run from {args.resume_from} at iteration {ckpt.get('iter')}")
            args.resume_from = ""

    if args.resume_from:
        # Isaac's critic reads 286 numbers - the privileged state a simulator can see and a robot
        # cannot - while its actor reads the same 154 we do. That makes the actor the transferable
        # half and the critic not.
        actor_only = {k: v for k, v in ckpt["model_state_dict"].items()
                      if k.startswith("actor.") or k == "std"}
        # rsl_rl's ActorCritic.load_state_dict returns a bool, not torch's (missing, unexpected),
        # so check the shapes ourselves rather than trusting a silent strict=False.
        own = runner.alg.policy.state_dict()
        for k, v in actor_only.items():
            if k not in own:
                raise SystemExit(f"checkpoint tensor {k} is not in this model")
            if own[k].shape != v.shape:
                raise SystemExit(f"{k}: checkpoint {tuple(v.shape)} vs model {tuple(own[k].shape)}")
        if not any(k.startswith("actor.") for k in actor_only):
            raise SystemExit("no actor weights found in the checkpoint")
        runner.alg.policy.load_state_dict(actor_only, strict=False)
        print(f"resumed the actor from {args.resume_from}: {len(actor_only)} tensors")

    print(f"logging to {log_dir}")
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=False)


if __name__ == "__main__":
    main()
