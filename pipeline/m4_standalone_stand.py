"""Hold the G1 at a fixed pose in plain MuJoCo and see whether it stands.

This isolates the model from the ROS stack. If the robot cannot stand here - with nothing but a PD
holding the same pose the ros2_control hardware interface starts from - then the problem is the
model or its contacts, not the policy, the controller, or the bring-up sequence.

    python pipeline/m4_standalone_stand.py --model experiments/simcheck/mjcf/g1.xml
"""

import argparse

import mujoco
import numpy as np

# The pose the ros2_control hardware interface spawns with (urdf/g1/ros2_control.xacro).
INITIAL_POS = {
    "left_hip_pitch_joint": -0.1, "right_hip_pitch_joint": -0.1,
    "left_knee_joint": 0.3, "right_knee_joint": 0.3,
    "left_ankle_pitch_joint": -0.2, "right_ankle_pitch_joint": -0.2,
}


def tilt_deg(quat_wxyz: np.ndarray) -> float:
    w, x, y, z = quat_wxyz
    cz = 1 - 2 * (x * x + y * y)
    return float(np.degrees(np.arccos(np.clip(cz, -1.0, 1.0))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--kp", type=float, default=80.0)
    ap.add_argument("--kd", type=float, default=3.0)
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(args.model)
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)

    # Joint ids for the 29 actuated joints (everything but the free base).
    jids, qadr, dadr = [], [], []
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        jids.append(j)
        qadr.append(m.jnt_qposadr[j])
        dadr.append(m.jnt_dofadr[j])

    target = np.zeros(len(jids))
    for i, j in enumerate(jids):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        target[i] = INITIAL_POS.get(name, 0.0)
        d.qpos[qadr[i]] = target[i]
    mujoco.mj_forward(m, d)

    steps = int(args.seconds / m.opt.timestep)
    print(f"model {args.model}")
    print(f"timestep {m.opt.timestep}s   gravity {m.opt.gravity}   kp {args.kp} kd {args.kd}")
    print(f"pelvis z start {d.qpos[2]:.3f} m   tilt {tilt_deg(d.qpos[3:7]):.1f} deg")

    every = max(1, steps // 8)
    for s in range(steps):
        q = np.array([d.qpos[a] for a in qadr])
        v = np.array([d.qvel[a] for a in dadr])
        tau = args.kp * (target - q) - args.kd * v
        for i, a in enumerate(dadr):
            d.qfrc_applied[a] = tau[i]
        mujoco.mj_step(m, d)
        if s % every == 0 or s == steps - 1:
            print(f"  t {s*m.opt.timestep:5.2f}s   pelvis z {d.qpos[2]:6.3f}   tilt {tilt_deg(d.qpos[3:7]):6.1f} deg")

    final = tilt_deg(d.qpos[3:7])
    print("verdict:", "STANDS" if final < 30 and d.qpos[2] > 0.5 else "FALLS")


if __name__ == "__main__":
    main()
