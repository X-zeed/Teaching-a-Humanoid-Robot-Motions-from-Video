"""Export a MuJoCo-Warp-trained checkpoint as the same kind of ONNX Isaac produced.

The sim2sim harness and the deployed controller both read one file: an ONNX that answers with an
action, carries the joint order, gains and action scale as metadata, and embeds the reference motion
so a controller can ask what the robot should be doing at a given step. Writing the same shape of
file here means everything downstream keeps working unchanged - including the harness's own check
that the motion inside the policy matches the npz it is being run against.

    python export_onnx.py --checkpoint ../../experiments/mjwarp/<run>/model_1900.pt \
        --source-policy ../../experiments/final/PUSH_30k/policy.onnx \
        --motion ../../data/npz/MOVE2g/MOVE2g.npz \
        --out ../../experiments/final/MW1_1900/policy.onnx
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np
import onnx
import onnxruntime as ort
import torch

from config import npz_body_indices, read_metadata


class PolicyWithMotion(torch.nn.Module):
    """The actor, its observation normaliser folded in, and the reference motion it was trained on."""

    def __init__(self, actor, mean, std, motion, rows):
        super().__init__()
        self.actor = actor
        self.register_buffer("obs_mean", mean)
        self.register_buffer("obs_std", std)
        for k in ("joint_pos", "joint_vel"):
            self.register_buffer(k, torch.as_tensor(np.asarray(motion[k], dtype=np.float32)))
        # Only the tracked bodies, in the metadata's order. The npz holds all 30 in Isaac Lab's
        # order; embedding those makes the file disagree with its own body_names, and everything
        # downstream indexes it by that list - the harness read row 7 of 30 and drove the policy
        # against a different link, so a run that tracked the motion in training fell in every test.
        for k in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
            full = np.asarray(motion[k], dtype=np.float32)
            self.register_buffer(k, torch.as_tensor(full[:, rows]))
        self.n_frames = int(self.joint_pos.shape[0])

    def forward(self, obs: torch.Tensor, time_step: torch.Tensor):
        actions = self.actor((obs - self.obs_mean) / self.obs_std)
        t = time_step.reshape(-1).long().clamp(0, self.n_frames - 1)
        return (actions, self.joint_pos[t], self.joint_vel[t], self.body_pos_w[t],
                self.body_quat_w[t], self.body_lin_vel_w[t], self.body_ang_vel_w[t])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--source-policy", required=True,
                    help="The Isaac export whose metadata describes this robot.")
    ap.add_argument("--motion", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    meta = read_metadata(args.source_policy)
    n = len(meta["joint_names"])
    num_obs = 2 * n + 6 + 3 + 3 * n

    from rsl_rl.modules import ActorCritic

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    policy = ActorCritic(num_actor_obs=num_obs, num_critic_obs=num_obs, num_actions=n,
                         actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128],
                         activation="elu")
    policy.load_state_dict(ckpt["model_state_dict"], strict=False)
    policy.eval()

    # Empirical normalisation happens outside the network during training, so it has to be folded in
    # here or the exported policy sees raw observations and behaves like a different policy.
    # rsl_rl's EmpiricalNormalization stores _mean and _std, not the running_mean/running_var a
    # BatchNorm would. Guessing at the names and falling back to identity is silent and total: the
    # policy would see raw observations and behave like a different network for no visible reason.
    norm = ckpt.get("obs_norm_state_dict")
    if not isinstance(norm, dict):
        raise SystemExit("checkpoint has no obs_norm_state_dict, but training normalised "
                         "observations - refusing to export an identity normaliser")
    if "_mean" not in norm or "_std" not in norm:
        raise SystemExit(f"normaliser keys are {sorted(norm)}, expected _mean and _std")
    mean = norm["_mean"].reshape(-1).float().clone()
    std = norm["_std"].reshape(-1).float().clamp_min(1e-6).clone()
    if mean.numel() != num_obs or std.numel() != num_obs:
        raise SystemExit(f"normaliser is {mean.numel()} wide, the observation is {num_obs}")
    if float(mean.abs().max()) == 0.0 and float((std - 1).abs().max()) == 0.0:
        raise SystemExit("the normaliser is still identity - it never saw any data")
    print(f"observation normaliser: mean |max| {mean.abs().max():.3f}, std range "
          f"{std.min():.3f}..{std.max():.3f}")

    motion = np.load(args.motion)
    rows = npz_body_indices(args.source_policy, args.motion)
    if len(rows) != len(meta["body_names"]):
        raise SystemExit(f"{len(rows)} npz rows for {len(meta['body_names'])} tracked bodies")
    model = PolicyWithMotion(policy.actor, mean, std, motion, rows).eval()

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (torch.zeros(1, num_obs), torch.zeros(1, 1)),
        str(out),
        input_names=["obs", "time_step"],
        output_names=["actions", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
                      "body_lin_vel_w", "body_ang_vel_w"],
        opset_version=17,
        dynamo=False,
    )

    # Carry the robot description over verbatim. These are properties of the hardware, not of the
    # run, and the harness reads them to build its torques.
    src = {p.key: p.value for p in onnx.load(args.source_policy).metadata_props}
    m = onnx.load(str(out))
    for k, v in src.items():
        entry = m.metadata_props.add()
        entry.key, entry.value = k, v
    onnx.save(m, str(out))

    # The exported file must agree with the checkpoint it came from, and carry the right motion.
    sess = ort.InferenceSession(str(out))
    obs = np.random.default_rng(0).normal(size=(1, num_obs)).astype(np.float32)
    got = sess.run(None, {"obs": obs, "time_step": np.array([[100.0]], np.float32)})
    with torch.no_grad():
        want = policy.actor((torch.from_numpy(obs) - mean) / std).numpy()
    print(f"exported action matches the checkpoint to {np.abs(got[0] - want).max():.2e}")
    ref_err = np.abs(got[1] - motion["joint_pos"][100]).max()
    print(f"embedded motion matches the npz to {ref_err:.2e}")
    anchor_slot = meta["body_names"].index(meta["anchor_body_name"])
    quat = got[[o.name for o in sess.get_outputs()].index("body_quat_w")][0]
    anchor_err = np.abs(quat[anchor_slot] - motion["body_quat_w"][100, rows[anchor_slot]]).max()
    print(f"embedded anchor is {meta['anchor_body_name']} (npz row {rows[anchor_slot]}), "
          f"matches to {anchor_err:.2e}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
