"""Drive CPU MuJoCo and MuJoCo Warp with an identical torque law and compare the trajectories.

Warp is 8x faster than Isaac on this model, which only helps if it is the same physics the sim2sim
check runs. No policy here: both engines get the same PD targets from the same start, so any
divergence is the engines disagreeing.
"""
import numpy as np, mujoco, onnxruntime as ort
import warp as wp, mujoco_warp as mjwarp

MODEL = "experiments/simcheck/mjcf/g1.xml"
STEPS, ITERS, LS = 200, 10, 8

m = mujoco.MjModel.from_xml_path(MODEL)
m.opt.iterations, m.opt.ls_iterations = ITERS, LS

md = ort.InferenceSession("experiments/final/PUSH_30k/policy.onnx").get_modelmeta().custom_metadata_map
names = [x.strip() for x in md["joint_names"].strip("[]").split(",")]
def arr(k):
    return np.array([float(x) for x in md[k].strip().strip("[]").replace(",", " ").split()])
stiffness, damping = arr("joint_stiffness"), arr("joint_damping")
jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
qadr = [m.jnt_qposadr[j] for j in jid]
dadr = [m.jnt_dofadr[j] for j in jid]

motion = np.load("data/npz/MOVE2g/MOVE2g.npz")
ref_q = motion["joint_pos"]
sub = int(round(0.02 / m.opt.timestep))

def targets_at(k):
    t = min(k, len(ref_q) - 1)
    return ref_q[t] + 0.05 * np.sin(2 * np.pi * k / 50.0 + np.arange(29))

def init(data):
    data.qpos[:] = 0
    data.qpos[qadr] = ref_q[0]
    data.qpos[2] = float(motion["body_pos_w"][0, 0, 2])
    data.qpos[3:7] = motion["body_quat_w"][0, 0]
    data.qvel[:] = 0

# CPU
d = mujoco.MjData(m); init(d); mujoco.mj_forward(m, d)
cpu = []
for k in range(STEPS):
    tgt = targets_at(k)
    for _ in range(sub):
        d.qfrc_applied[dadr] = stiffness * (tgt - d.qpos[qadr]) - damping * d.qvel[dadr]
        mujoco.mj_step(m, d)
    cpu.append(d.qpos.copy())
cpu = np.array(cpu)

# Warp, one world
d2 = mujoco.MjData(m); init(d2); mujoco.mj_forward(m, d2)
wm = mjwarp.put_model(m); wm.opt.warn_overflow = 0
wd = mjwarp.put_data(m, d2, nworld=1, njmax=256, nconmax=1024)
gpu = []
for k in range(STEPS):
    tgt = targets_at(k)
    for _ in range(sub):
        qpos = wd.qpos.numpy()[0]; qvel = wd.qvel.numpy()[0]
        tau = stiffness * (tgt - qpos[qadr]) - damping * qvel[dadr]
        f = np.zeros((1, m.nv), dtype=np.float32); f[0, dadr] = tau
        wd.qfrc_applied = wp.array(f, dtype=wp.float32)
        mjwarp.step(wm, wd)
    gpu.append(wd.qpos.numpy()[0].copy())
gpu = np.array(gpu)

def tilt(q):
    x, y = q[4], q[5]
    return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))

print(f"{'t':>6} {'cpu tilt':>9} {'warp tilt':>10} {'cpu z':>7} {'warp z':>7} {'max |dq| deg':>13}")
for k in range(0, STEPS, 20):
    dq = np.degrees(np.abs(cpu[k][qadr] - gpu[k][qadr]).max())
    print(f"{k/50:6.2f} {tilt(cpu[k]):9.2f} {tilt(gpu[k]):10.2f} {cpu[k][2]:7.3f} {gpu[k][2]:7.3f} {dq:13.3f}")
print()
print(f"final pelvis position differs by {np.linalg.norm(cpu[-1][:3]-gpu[-1][:3])*1000:.1f} mm")
print(f"worst joint difference over the run: {np.degrees(np.abs(cpu[:, qadr]-gpu[:, qadr]).max()):.3f} deg")
