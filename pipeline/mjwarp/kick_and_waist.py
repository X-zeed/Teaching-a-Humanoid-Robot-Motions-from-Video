"""Measure the two fidelity faults reported by eye: a kick that does not reach, and a torso held back.

The sim2sim harness says whether the robot stays up and track_error gives an average; neither
answers "does the kick look like the video". This runs the policy and prints the right knee and the
waist pitch against the reference, second by second through the kick.

    python kick_and_waist.py ../../experiments/final/DEPLOY/policy.onnx
"""
import pathlib
import numpy as np, mujoco, onnxruntime as ort

import sys
# Paths resolve against the repository, not the working directory: this script moved into
# pipeline/mjwarp and its hardcoded relative paths stopped resolving from anywhere.
REPO = pathlib.Path(__file__).resolve().parents[2]
POL = sys.argv[1]
MOTION = sys.argv[2] if len(sys.argv) > 2 else str(REPO / "data/npz/MOVE2g/MOVE2g.npz")
MODEL = sys.argv[3] if len(sys.argv) > 3 else str(REPO / "experiments/simcheck/mjcf/g1.xml")
npz = np.load(MOTION)
s = ort.InferenceSession(POL)
md = s.get_modelmeta().custom_metadata_map
out_names = [o.name for o in s.get_outputs()]
def arr(k): return np.array([float(x) for x in md[k].strip().strip("[]").replace(","," ").split()])
names = [x.strip() for x in md["joint_names"].strip("[]").split(",")]
bnames = [x.strip() for x in md["body_names"].strip("[]").split(",")]
anchor_slot = bnames.index(md["anchor_body_name"].strip())
default_q, stiff, damp, ascale = arr("default_joint_pos"), arr("joint_stiffness"), arr("joint_damping"), arr("action_scale")

m = mujoco.MjModel.from_xml_path(MODEL)
m.opt.iterations, m.opt.ls_iterations = 10, 8
d = mujoco.MjData(m)
jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
qadr = np.array([m.jnt_qposadr[j] for j in jid]); dadr = np.array([m.jnt_dofadr[j] for j in jid])
tau_lim = np.array([m.jnt_actfrcrange[j][1] if m.jnt_actfrcrange[j][1] > 0 else 1e9 for j in jid])
abid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, md["anchor_body_name"].strip())
i = {n: k for k, n in enumerate(names)}
ref_q, ref_dq, fps = npz["joint_pos"], npz["joint_vel"], int(npz["fps"][0])
sub = int(round((1/fps)/m.opt.timestep))

d.qpos[qadr] = ref_q[0]; d.qpos[2] = float(npz["body_pos_w"][0,0,2]); d.qpos[3:7] = npz["body_quat_w"][0,0]
mujoco.mj_forward(m, d)
def qc(q): return np.array([q[0],-q[1],-q[2],-q[3]])
def qm(a,b):
    w1,x1,y1,z1=a; w2,x2,y2,z2=b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])

prev = np.zeros(29); rows = []
for k in range(len(ref_q)):
    t = k
    emb = s.run(None, {"obs": np.zeros((1,154),np.float32), "time_step": np.array([[t]],np.float32)})[out_names.index("body_quat_w")][0]
    rel = qm(qc(d.xquat[abid]), emb[anchor_slot]); R = np.zeros(9); mujoco.mju_quat2Mat(R, rel)
    obs = np.concatenate([ref_q[t], ref_dq[t], R.reshape(3,3)[:, :2].reshape(-1), d.qvel[3:6],
                          d.qpos[qadr]-default_q, d.qvel[dadr], prev]).astype(np.float32)[None]
    a = s.run(None, {"obs": obs, "time_step": np.array([[t]],np.float32)})[0][0]
    prev = a
    tgt = default_q + ascale*a
    for _ in range(sub):
        d.qfrc_applied[dadr] = np.clip(stiff*(tgt-d.qpos[qadr]) - damp*d.qvel[dadr], -tau_lim, tau_lim)
        mujoco.mj_step(m, d)
    rows.append((d.qpos[qadr].copy(), d.qvel[dadr].copy()))

rq = np.array([r[0] for r in rows]); rv = np.array([r[1] for r in rows])
print("            ---- right knee (deg) ----   -- knee speed (deg/s) --   -- waist pitch (deg) --")
print(f"  {'t':>5} {'ref':>8} {'robot':>8} {'gap':>6} {'ref':>8} {'robot':>8} {'ref':>8} {'robot':>8} {'gap':>6}")
for k in range(int(6.8*fps), min(len(rq), int(8.8*fps)), 5):
    kn, wp = i['right_knee_joint'], i['waist_pitch_joint']
    print(f"  {k/fps:5.2f} {np.degrees(ref_q[k,kn]):8.1f} {np.degrees(rq[k,kn]):8.1f}"
          f" {np.degrees(rq[k,kn]-ref_q[k,kn]):6.1f}"
          f" {np.degrees(ref_dq[k,kn]):8.0f} {np.degrees(rv[k,kn]):8.0f}"
          f" {np.degrees(ref_q[k,wp]):8.1f} {np.degrees(rq[k,wp]):8.1f}"
          f" {np.degrees(rq[k,wp]-ref_q[k,wp]):6.1f}")
kn, wp = i['right_knee_joint'], i['waist_pitch_joint']
print()
print(f"peak right-knee flexion   reference {np.degrees(ref_q[:,kn].max()):6.1f} deg   robot {np.degrees(rq[:,kn].max()):6.1f} deg")
print(f"peak right-knee speed     reference {np.degrees(np.abs(ref_dq[:,kn]).max()):6.0f} deg/s robot {np.degrees(np.abs(rv[:,kn]).max()):6.0f} deg/s")
print(f"waist pitch range         reference {np.degrees(ref_q[:,wp].min()):6.1f} .. {np.degrees(ref_q[:,wp].max()):5.1f}"
      f"   robot {np.degrees(rq[:,wp].min()):6.1f} .. {np.degrees(rq[:,wp].max()):5.1f}")
print(f"waist pitch mean error    {np.degrees(np.mean(rq[:,wp]-ref_q[:,wp])):+6.1f} deg (positive = robot further back)")
