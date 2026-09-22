"""Settings for MuJoCo Warp training, and the metadata reader the environment and checks share.

Everything the policy needs to agree with the robot - joint order, PD gains, action scale, the
anchor body - lives in the exported ONNX rather than in this file, because that is the copy the
sim2sim harness and the deployed controller already read. Reading it from anywhere else is how the
two drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import onnxruntime as ort


def read_metadata(policy_path: str) -> dict:
    raw = ort.InferenceSession(policy_path).get_modelmeta().custom_metadata_map

    def arr(key: str) -> np.ndarray:
        # The exporter writes these comma-separated. Parsing them as whitespace-separated silently
        # yields one value, which then broadcasts and quietly ruins every torque.
        text = raw[key].strip().strip("[]")
        return np.array([float(x) for x in text.replace(",", " ").split()], dtype=np.float32)

    names = [s.strip() for s in raw["joint_names"].strip("[]").split(",")]
    meta = {
        "joint_names": names,
        "default_joint_pos": arr("default_joint_pos"),
        "joint_stiffness": arr("joint_stiffness"),
        "joint_damping": arr("joint_damping"),
        "action_scale": arr("action_scale"),
        "anchor_body_name": raw["anchor_body_name"].strip(),
        "body_names": [s.strip() for s in raw["body_names"].strip("[]").split(",")],
    }
    for key in ("default_joint_pos", "joint_stiffness", "joint_damping", "action_scale"):
        if len(meta[key]) != len(names):
            raise SystemExit(f"{key}: {len(meta[key])} values for {len(names)} joints")
    return meta


@dataclass
class EnvCfg:
    model_path: str
    motion_path: str
    metadata: dict
    anchor_body: str
    anchor_index: int
    npz_body_indices: tuple = ()

    num_envs: int = 4096
    control_dt: float = 0.02          # 50 Hz, as Isaac ran it
    episode_length_s: float = 10.0
    njmax: int = 256

    # 10 and 8 reproduce the authored 100/50 to within 0.2 deg of tilt over the fall, at more than
    # twice the throughput; 4 and 4 does not.
    solver_iterations: int = 10
    ls_iterations: int = 8

    action_clip: float = 100.0
    random_start: bool = True
    reset_joint_noise: float = 0.05

    # Termination. A policy that has already lost the motion is spending samples on nothing.
    min_height: float = 0.5
    min_upright: float = 0.6
    max_joint_error: float = 1.5

    # Hardware realism. MuJoCo resolves contact much as the robot does, but it answers instantly,
    # reads its sensors exactly, and knows every joint's true zero - none of which the G1 does. These
    # are the differences that remain between this simulator and the machine, and unlike the gap
    # between two engines they really are parameters, so randomizing them is the right tool.
    action_delay_steps: int = 2       # command latency, resampled per episode, 0 to this many
    obs_noise_ang_vel: float = 0.2    # rad/s on the IMU's angular velocity
    obs_noise_joint_pos: float = 0.01
    obs_noise_joint_vel: float = 0.5
    joint_zero_offset: float = 0.02   # a joint's calibrated zero is not its true zero
    friction_range: tuple = (0.4, 1.4)
    mass_scale_range: tuple = (0.9, 1.1)
    gain_scale_range: tuple = (0.8, 1.2)
    gear_friction_range: tuple = (0.0, 0.3)
    push_interval_s: tuple = (0.6, 2.0)
    push_velocity: float = 1.0

    # Weights and widths from BeyondMimic's RewardsCfg, which tracked the motion closely in Isaac.
    # The first pass here used five terms of my own and none of them said where the body should be,
    # so the robot drifted up to 112 cm while scoring well.
    # Tripled and tightened from BeyondMimic's 0.5 at 0.3. Isaac reached 10.7 cm of drift with
    # those values; this environment shoves the robot every 0.6 to 2.0 s, which teaches it that
    # being displaced is survivable, and it ends the clip 53 cm from where the motion stands. The
    # position term has to outweigh that lesson.
    w_anchor_pos: float = 1.5
    s_anchor_pos: float = 0.2
    w_anchor_ori: float = 0.5
    s_anchor_ori: float = 0.4
    w_body_pos: float = 1.0
    s_body_pos: float = 0.3
    w_body_ori: float = 1.0
    s_body_ori: float = 0.4
    # Joint terms are not in BeyondMimic's list; kept small, they steady a policy that is otherwise
    # shaped only by where its links end up.
    w_joint_pos: float = 0.3
    s_joint_pos: float = 0.25
    w_joint_vel: float = 0.2
    s_joint_vel: float = 50.0
    w_action_rate: float = -0.1
    w_joint_limit: float = -10.0


def npz_body_indices(policy: str, motion_path: str) -> list[int]:
    """Where each tracked body lives in the npz's 30-body arrays.

    The npz is written in Isaac Lab's body order and the metadata lists the tracked bodies in its
    own, and the two share almost no positions: torso_link is 7 in the metadata and 9 in the npz.
    Using one index on the other array reads a different link entirely, which is what the sim2sim
    harness did for five days - it told three working policies that their torso should be facing
    somewhere it should not, and they were judged to have failed.

    So do not guess. The exported policy embeds the reference poses of exactly the tracked bodies;
    match them against the npz's rows and let the data say which index is which.
    """
    import numpy as np

    npz = np.load(motion_path)
    ref = npz["body_quat_w"]
    sess = ort.InferenceSession(policy)
    out_names = [o.name for o in sess.get_outputs()]
    if "body_quat_w" not in out_names:
        raise SystemExit("this policy does not embed the motion, so the mapping cannot be checked")
    n_obs = sess.get_inputs()[0].shape[1]

    indices: list[int] = []
    frames = [0, 137, 271, 405]
    embedded = [sess.run(None, {"obs": np.zeros((1, n_obs), np.float32),
                                "time_step": np.array([[f]], np.float32)})[out_names.index("body_quat_w")][0]
                for f in frames]
    n_tracked = embedded[0].shape[0]
    for k in range(n_tracked):
        hits = [i for i in range(ref.shape[1])
                if all(np.abs(ref[f, i] - e[k]).max() < 1e-5 for f, e in zip(frames, embedded))]
        if len(hits) != 1:
            raise SystemExit(f"tracked body {k} matches npz rows {hits}, expected exactly one")
        indices.append(hits[0])
    return indices


def build_cfg(policy: str, motion: str, model: str, num_envs: int = 4096) -> EnvCfg:
    meta = read_metadata(policy)
    anchor = meta["anchor_body_name"]
    try:
        anchor_slot = meta["body_names"].index(anchor)
    except ValueError:
        raise SystemExit(f"anchor body {anchor} is not in the policy's body_names")
    npz_idx = npz_body_indices(policy, motion)
    anchor_index = npz_idx[anchor_slot]
    return EnvCfg(
        model_path=model,
        motion_path=motion,
        metadata=meta,
        anchor_body=anchor,
        anchor_index=anchor_index,
        npz_body_indices=tuple(npz_idx),
        num_envs=num_envs,
    )
