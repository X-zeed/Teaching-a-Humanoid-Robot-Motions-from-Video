"""Motion tracking for the G1, with MuJoCo itself as the training physics.

Four training runs in Isaac Lab produced policies that track MOVE2 well there and fall in MuJoCo
between 2.4 s and 3.5 s. Every explanation that could be measured was ruled out - the motor limits,
the reference, the contact model, the length of training - leaving the one thing a parameter cannot
reach: the two engines resolve a loaded foot differently, and the policy only ever saw one of them.

So train in the engine we deploy against. MuJoCo Warp runs this model at 48,000 control steps per
second against Isaac's 5,900, and agrees with CPU MuJoCo to 1.8 mm of pelvis position over four
seconds, so the sim2sim check in `m4_standalone_sim2sim.py` becomes a check of the same physics
rather than a translation between two.

The observation layout is Isaac's, deliberately, so a checkpoint trained there can be loaded here:

    command(58) + motion_anchor_ori_b(6) + base_ang_vel(3) + joint_pos(29) + joint_vel(29) + actions(29)
"""

from __future__ import annotations

import numpy as np
import torch

import mujoco
import warp as wp
import mujoco_warp as mjwarp


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dim=-1)


def sixd_from_quat(q: torch.Tensor) -> torch.Tensor:
    """The rotation matrix's first two columns, in the order Isaac Lab's 6D encoding uses.

    Getting this wrong is invisible: the numbers stay in range and the policy simply behaves as if
    the torso were somewhere else. The order is [m00, m01, m10, m11, m20, m21].
    """
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
        2 * (x * z - w * y), 2 * (y * z + w * x),
    ], dim=-1)


class MotionTrackingEnv:
    """An rsl_rl VecEnv whose physics is MuJoCo Warp."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device("cuda:0")
        self.num_envs = cfg.num_envs

        meta = cfg.metadata
        self.joint_names = meta["joint_names"]
        self.n_joints = len(self.joint_names)

        m = mujoco.MjModel.from_xml_path(cfg.model_path)
        m.opt.iterations, m.opt.ls_iterations = cfg.solver_iterations, cfg.ls_iterations
        self.mj_model = m
        self.dt = cfg.control_dt
        self.substeps = int(round(self.dt / m.opt.timestep))

        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        if min(jid) < 0:
            missing = [n for n, j in zip(self.joint_names, jid) if j < 0]
            raise SystemExit(f"joints not in the model: {missing}")
        self.qadr = torch.tensor([m.jnt_qposadr[j] for j in jid], device=self.device)
        self.dadr = torch.tensor([m.jnt_dofadr[j] for j in jid], device=self.device)
        self.anchor_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cfg.anchor_body)

        def t(a):
            return torch.as_tensor(np.asarray(a, dtype=np.float32), device=self.device)

        self.default_q = t(meta["default_joint_pos"])
        self.stiffness = t(meta["joint_stiffness"])
        self.damping = t(meta["joint_damping"])
        self.action_scale = t(meta["action_scale"])
        self.tau_limit = t([m.jnt_actfrcrange[j][1] if m.jnt_actfrcrange[j][1] > 0 else 1e9
                            for j in jid])

        motion = np.load(cfg.motion_path)
        self.ref_q = t(motion["joint_pos"])
        self.ref_dq = t(motion["joint_vel"])
        self.ref_body_quat = t(motion["body_quat_w"])
        self.ref_body_pos = t(motion["body_pos_w"])
        self.motion_len = int(self.ref_q.shape[0])
        self.anchor_idx = cfg.anchor_index

        self.num_actions = self.n_joints
        self.num_obs = 2 * self.n_joints + 6 + 3 + 3 * self.n_joints
        self.max_episode_length = int(round(cfg.episode_length_s / self.dt))

        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.wm = mjwarp.put_model(m)
        self.wm.opt.warn_overflow = 0
        self.wd = mjwarp.put_data(m, d, nworld=self.num_envs,
                                  njmax=cfg.njmax, nconmax=cfg.njmax * 4)

        # Zero-copy views: writing these writes the simulator's own memory, so nothing crosses the
        # PCIe bus between the physics and the policy.
        self.qpos = wp.to_torch(self.wd.qpos)
        self.qvel = wp.to_torch(self.wd.qvel)
        self.xquat = wp.to_torch(self.wd.xquat)
        self.qfrc = wp.to_torch(self.wd.qfrc_applied)

        self.actions = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        self._prev_actions = torch.zeros_like(self.actions)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.extras: dict = {"observations": {}}

        self.reset()

    # ------------------------------------------------------------- observations and rewards

    def _compute_obs(self) -> torch.Tensor:
        t = self.phase.clamp(max=self.motion_len - 1)
        q = self.qpos[:, self.qadr]
        dq = self.qvel[:, self.dadr]

        # The reference anchor's orientation in the robot's anchor frame - torso_link, not pelvis.
        rel = quat_mul(quat_conj(self.xquat[:, self.anchor_bid]),
                       self.ref_body_quat[t, self.anchor_idx])
        anchor_ori_b = sixd_from_quat(rel)

        # MuJoCo already reports a free joint's angular velocity in the body frame, which is what
        # Isaac Lab's base_ang_vel is; rotating it again would double-apply the transform.
        base_ang_vel = self.qvel[:, 3:6]

        return torch.cat([
            self.ref_q[t], self.ref_dq[t],
            anchor_ori_b,
            base_ang_vel,
            q - self.default_q,
            dq,
            self.actions,
        ], dim=-1)

    def _rewards(self):
        t = self.phase.clamp(max=self.motion_len - 1)
        c = self.cfg
        q_err = (self.qpos[:, self.qadr] - self.ref_q[t]).square().mean(dim=-1)
        dq_err = (self.qvel[:, self.dadr] - self.ref_dq[t]).square().mean(dim=-1)
        ori_err = 1.0 - (self.xquat[:, self.anchor_bid]
                         * self.ref_body_quat[t, self.anchor_idx]).sum(-1).abs().clamp(max=1.0)
        height_err = (self.qpos[:, 2] - self.ref_body_pos[t, 0, 2]).abs()
        action_rate = (self.actions - self._prev_actions).square().mean(dim=-1)

        terms = {
            "joint_pos": c.w_joint_pos * torch.exp(-q_err / c.s_joint_pos),
            "joint_vel": c.w_joint_vel * torch.exp(-dq_err / c.s_joint_vel),
            "anchor_ori": c.w_anchor_ori * torch.exp(-ori_err / c.s_anchor_ori),
            "height": c.w_height * torch.exp(-height_err / c.s_height),
            "action_rate": c.w_action_rate * action_rate,
        }
        total = torch.zeros(self.num_envs, device=self.device)
        for v in terms.values():
            total = total + v
        return total, terms

    def _terminated(self) -> torch.Tensor:
        x, y = self.qpos[:, 4], self.qpos[:, 5]
        upright = 1 - 2 * (x * x + y * y)
        fell = (self.qpos[:, 2] < self.cfg.min_height) | (upright < self.cfg.min_upright)
        t = self.phase.clamp(max=self.motion_len - 1)
        lost = ((self.qpos[:, self.qadr] - self.ref_q[t]).abs().max(dim=-1).values
                > self.cfg.max_joint_error)
        return fell | lost

    # ---------------------------------------------------------------------------- VecEnv API

    def get_observations(self):
        return self.obs, self.extras

    def reset(self):
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        self._prev_actions = torch.zeros_like(self.actions)
        self.obs = self._compute_obs()
        return self.obs, self.extras

    def _reset_idx(self, idx: torch.Tensor) -> None:
        if idx.numel() == 0:
            return
        c = self.cfg
        if c.random_start:
            start = torch.randint(0, self.motion_len, (idx.numel(),), device=self.device)
        else:
            start = torch.zeros(idx.numel(), dtype=torch.long, device=self.device)
        self.phase[idx] = start

        qpos = torch.zeros(idx.numel(), self.mj_model.nq, device=self.device)
        qpos[:, :3] = self.ref_body_pos[start, 0]
        qpos[:, 3:7] = self.ref_body_quat[start, 0]
        joints = self.ref_q[start]
        if c.reset_joint_noise > 0:
            # Start slightly off the reference, so getting back onto it is part of the policy.
            joints = joints + torch.empty_like(joints).uniform_(-c.reset_joint_noise,
                                                                c.reset_joint_noise)
        qpos[:, self.qadr] = joints
        self.qpos[idx] = qpos
        self.qvel[idx] = 0.0
        self.actions[idx] = 0.0
        self.episode_length_buf[idx] = 0

    def step(self, actions: torch.Tensor):
        self._prev_actions = self.actions
        self.actions = actions.clamp(-self.cfg.action_clip, self.cfg.action_clip)
        target = self.default_q + self.action_scale * self.actions

        for _ in range(self.substeps):
            tau = (self.stiffness * (target - self.qpos[:, self.qadr])
                   - self.damping * self.qvel[:, self.dadr])
            self.qfrc[:, self.dadr] = tau.clamp(-self.tau_limit, self.tau_limit)
            mjwarp.step(self.wm, self.wd)

        self.episode_length_buf += 1
        self.phase += 1

        rew, terms = self._rewards()
        died = self._terminated()
        timed_out = self.episode_length_buf >= self.max_episode_length
        dones = died | timed_out

        self.extras["time_outs"] = timed_out
        self.extras["log"] = {f"/reward/{k}": v.mean() for k, v in terms.items()}

        self._reset_idx(dones.nonzero(as_tuple=False).flatten())
        self.obs = self._compute_obs()
        return self.obs, rew, dones, self.extras
