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


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Express v, given in world coordinates, in the frame q describes."""
    w = q[..., :1]
    xyz = q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v - w * t + torch.cross(xyz, t, dim=-1)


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

        # Two different orderings meet here. body_ids indexes this MuJoCo model; npz_rows indexes
        # the motion file, which is written in Isaac Lab's order. Config derives npz_rows by
        # matching the policy's embedded poses against the file rather than assuming they line up.
        body_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in meta["body_names"]]
        if min(body_ids) < 0:
            absent = [n for n, b in zip(meta["body_names"], body_ids) if b < 0]
            raise SystemExit(f"tracked bodies not in the model: {absent}")
        if len(body_ids) != len(cfg.npz_body_indices):
            raise SystemExit(f"{len(body_ids)} tracked bodies, {len(cfg.npz_body_indices)} npz rows")
        self.body_ids = torch.tensor(body_ids, device=self.device)
        self.npz_rows = torch.tensor(list(cfg.npz_body_indices), device=self.device)
        self.n_bodies = len(body_ids)
        # Keep only the tracked rows, so every later index means the same thing in both arrays.
        self.ref_body_pos = self.ref_body_pos[:, self.npz_rows]
        self.ref_body_quat = self.ref_body_quat[:, self.npz_rows]
        self.anchor_slot = meta["body_names"].index(cfg.anchor_body)

        self.jnt_lo = t([m.jnt_range[j][0] for j in jid])
        self.jnt_hi = t([m.jnt_range[j][1] for j in jid])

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
        self.xpos = wp.to_torch(self.wd.xpos)
        self.qfrc = wp.to_torch(self.wd.qfrc_applied)

        self.actions = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        self._prev_actions = torch.zeros_like(self.actions)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.extras: dict = {"observations": {}}

        # A command reaches the G1's motors a control step or two after the policy decides on it.
        # Without this the policy is free to learn a reaction faster than the robot can execute,
        # which on hardware turns into oscillation rather than balance.
        self.delay_buf = torch.zeros(cfg.action_delay_steps + 1, self.num_envs,
                                     self.num_actions, device=self.device)
        self.delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.joint_offset = torch.zeros(self.num_envs, self.n_joints, device=self.device)
        self.push_countdown = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self._randomize_model()
        self.reset()

    def _randomize_model(self) -> None:
        """Spread the model's physical constants across the worlds, once, at startup.

        These are startup-mode events in the Isaac config for the same reason: a robot's mass and
        friction do not change mid-episode, and re-drawing them every reset would teach the policy
        that the ground can change underfoot.
        """
        c = self.cfg
        n = self.num_envs
        rng = np.random.default_rng(0)

        def widen(field, low, high):
            base = np.repeat(getattr(self.wm, field).numpy(), n, axis=0)
            scale = rng.uniform(low, high, size=(n, 1)).astype(np.float32)
            setattr(self.wm, field, wp.array(base * scale, dtype=getattr(self.wm, field).dtype))

        # A contact pair carries five friction coefficients; only the first two are the sliding
        # friction the foot needs. Scaling all five would also be scaling torsional and rolling
        # friction, which is not what a different floor means.
        fr = np.repeat(self.wm.pair_friction.numpy(), n, axis=0)
        fr[:, :, :2] *= rng.uniform(*c.friction_range, size=(n, 1, 1)).astype(np.float32)
        self.wm.pair_friction = wp.array(fr, dtype=self.wm.pair_friction.dtype)

        widen("body_mass", *c.mass_scale_range)

        gear = np.repeat(self.wm.dof_frictionloss.numpy(), n, axis=0)
        gear[:] = gear + rng.uniform(*c.gear_friction_range, size=(n, 1)).astype(np.float32)
        self.wm.dof_frictionloss = wp.array(gear, dtype=self.wm.dof_frictionloss.dtype)

        # The PD gains live on our side of the loop, not in the model, so scale them here.
        self.gain_scale = torch.as_tensor(
            rng.uniform(*c.gain_scale_range, size=(n, 1)).astype(np.float32), device=self.device)

    # ------------------------------------------------------------- observations and rewards

    def _compute_obs(self) -> torch.Tensor:
        t = self.phase.clamp(max=self.motion_len - 1)
        q = self.qpos[:, self.qadr]
        dq = self.qvel[:, self.dadr]

        # The reference anchor's orientation in the robot's anchor frame - torso_link, not pelvis.
        rel = quat_mul(quat_conj(self.xquat[:, self.anchor_bid]),
                       self.ref_body_quat[t, self.anchor_slot])
        anchor_ori_b = sixd_from_quat(rel)

        # MuJoCo already reports a free joint's angular velocity in the body frame, which is what
        # Isaac Lab's base_ang_vel is; rotating it again would double-apply the transform.
        base_ang_vel = self.qvel[:, 3:6]

        c = self.cfg
        if c.obs_noise_ang_vel > 0:
            # The robot reads its own state through an IMU and encoders, never exactly. The joint
            # offset is per-episode rather than per-step: a miscalibrated zero is a constant lie,
            # not noise, and a policy that leans on its joint angles has to survive one.
            base_ang_vel = base_ang_vel + torch.empty_like(base_ang_vel).uniform_(
                -c.obs_noise_ang_vel, c.obs_noise_ang_vel)
            q = q + self.joint_offset + torch.empty_like(q).uniform_(
                -c.obs_noise_joint_pos, c.obs_noise_joint_pos)
            dq = dq + torch.empty_like(dq).uniform_(-c.obs_noise_joint_vel, c.obs_noise_joint_vel)

        return torch.cat([
            self.ref_q[t], self.ref_dq[t],
            anchor_ori_b,
            base_ang_vel,
            q - self.default_q,
            dq,
            self.actions,
        ], dim=-1)

    def _rewards(self):
        """BeyondMimic's terms, because a shorter list produced a robot that stayed up and wandered.

        The first version of this rewarded joint angles and height and nothing else, which leaves the
        robot free to drift: it ended the clip up to 112 cm from where the reference stood, with the
        waist 22.7 deg off, while scoring well. What it was never asked for was where its body parts
        are. These are the terms and weights the Isaac runs used, which tracked the motion closely -
        their problem was never fidelity.
        """
        t = self.phase.clamp(max=self.motion_len - 1)
        c = self.cfg

        rob_anchor_p = self.xpos[:, self.anchor_bid]
        rob_anchor_q = self.xquat[:, self.anchor_bid]
        ref_anchor_p = self.ref_body_pos[t, self.anchor_slot]
        ref_anchor_q = self.ref_body_quat[t, self.anchor_slot]

        anchor_pos_err = (rob_anchor_p - ref_anchor_p).square().sum(dim=-1)
        anchor_ori_err = 1.0 - (rob_anchor_q * ref_anchor_q).sum(-1).abs().clamp(max=1.0)

        # Every tracked body, expressed in its own anchor's frame, so the comparison is about the
        # shape of the pose rather than where the robot happens to be standing.
        rob_rel = quat_rotate_inverse(rob_anchor_q.unsqueeze(1).expand(-1, self.n_bodies, -1),
                                      self.xpos[:, self.body_ids] - rob_anchor_p.unsqueeze(1))
        ref_rel = quat_rotate_inverse(ref_anchor_q.unsqueeze(1).expand(-1, self.n_bodies, -1),
                                      self.ref_body_pos[t] - ref_anchor_p.unsqueeze(1))
        body_pos_err = (rob_rel - ref_rel).square().sum(dim=-1).mean(dim=-1)

        body_ori_err = (1.0 - (self.xquat[:, self.body_ids]
                               * self.ref_body_quat[t]).sum(-1).abs().clamp(max=1.0)).mean(dim=-1)

        q_err = (self.qpos[:, self.qadr] - self.ref_q[t]).square().mean(dim=-1)
        dq_err = (self.qvel[:, self.dadr] - self.ref_dq[t]).square().mean(dim=-1)
        action_rate = (self.actions - self._prev_actions).square().mean(dim=-1)

        # A joint driven into its stop is a joint the hardware will grind against.
        over = (self.qpos[:, self.qadr] - self.jnt_hi).clamp(min=0) + \
               (self.jnt_lo - self.qpos[:, self.qadr]).clamp(min=0)
        limit = over.sum(dim=-1)

        terms = {
            "anchor_pos": c.w_anchor_pos * torch.exp(-anchor_pos_err / c.s_anchor_pos**2),
            "anchor_ori": c.w_anchor_ori * torch.exp(-anchor_ori_err / c.s_anchor_ori),
            "body_pos": c.w_body_pos * torch.exp(-body_pos_err / c.s_body_pos**2),
            "body_ori": c.w_body_ori * torch.exp(-body_ori_err / c.s_body_ori),
            "joint_pos": c.w_joint_pos * torch.exp(-q_err / c.s_joint_pos),
            "joint_vel": c.w_joint_vel * torch.exp(-dq_err / c.s_joint_vel),
            "action_rate": c.w_action_rate * action_rate,
            "joint_limit": c.w_joint_limit * limit,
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
        self.delay_buf[:, idx] = 0.0
        if c.action_delay_steps > 0:
            self.delay_steps[idx] = torch.randint(0, c.action_delay_steps + 1, (idx.numel(),),
                                                  device=self.device)
        if c.joint_zero_offset > 0:
            self.joint_offset[idx] = torch.empty(idx.numel(), self.n_joints,
                                                 device=self.device).uniform_(
                -c.joint_zero_offset, c.joint_zero_offset)
        self._arm_push(idx)

    def _arm_push(self, idx: torch.Tensor) -> None:
        lo, hi = self.cfg.push_interval_s
        self.push_countdown[idx] = torch.randint(int(lo / self.dt), int(hi / self.dt) + 1,
                                                 (idx.numel(),), device=self.device)

    def step(self, actions: torch.Tensor):
        c = self.cfg
        self._prev_actions = self.actions
        self.actions = actions.clamp(-c.action_clip, c.action_clip)

        # The policy's own last action stays in the observation; what reaches the motors is the one
        # from a step or two ago, per environment.
        if c.action_delay_steps > 0:
            self.delay_buf = torch.roll(self.delay_buf, 1, dims=0)
            self.delay_buf[0] = self.actions
            applied = self.delay_buf.gather(
                0, self.delay_steps.view(1, -1, 1).expand(1, self.num_envs, self.num_actions)
            ).squeeze(0)
        else:
            applied = self.actions

        target = self.default_q + self.action_scale * applied
        kp = self.stiffness * self.gain_scale
        kd = self.damping * self.gain_scale

        # A shove every second or two, so that staying upright is a skill and not a by-product of
        # nothing ever going wrong.
        self.push_countdown -= 1
        pushed = (self.push_countdown <= 0).nonzero(as_tuple=False).flatten()
        if pushed.numel() and c.push_velocity > 0:
            kick = torch.empty(pushed.numel(), 3, device=self.device).uniform_(
                -c.push_velocity, c.push_velocity)
            self.qvel[pushed, 0:3] += kick
            self._arm_push(pushed)

        for _ in range(self.substeps):
            tau = kp * (target - self.qpos[:, self.qadr]) - kd * self.qvel[:, self.dadr]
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
