"""Joint and Cartesian controller demos for the passive xArm7 MuJoCo model."""

import argparse
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from impedance_playground.cartesian import (
    MODES,
    CartesianImpedance,
    Reference,
    applied_wrench,
    contact_wrench,
)
from util.ik import solve_position_ik
from util.torque_viz import TorqueIndicator
from util.traj_viz import TrajectoryTrail

MODEL_DIR = Path(__file__).resolve().parents[1] / "mujoco_menagerie/ufactory_xarm7"
MODEL_XML = MODEL_DIR / "scene_passive.xml"

# Keyframe pose from the MJCF is a convenient home configuration.
HOME_QPOS = np.array([0.0, -0.247, 0.0, 0.909, 0.0, 1.15644, 0.0])
HOME_QVEL = np.zeros_like(HOME_QPOS)

# Joint-space gains (Nm/rad and Nms/rad).
# Tuned for a stiff, well-damped feel.
KP = np.array([50, 50, 50, 50, 10, 10, 10])
# KD = np.array([40, 40, 35, 25, 18, 14, 10])
KD = np.zeros_like(KP)

# Small joint-space sine sweep around home pose.
SINE_AMPLITUDE = np.array([0.00, 0.0, 0.05, 0.05, 0.1, 0.1, 0.1])
SINE_FREQUENCY_HZ = 0.1

# End-effector sweep definition (world-Y translation).
EE_SITE = "attachment_site"
EE_AXIS = np.array([0.0, 1.0, 0.0])
EE_SWEEP_AMPLITUDE = 0.05  # meters
EE_SWEEP_FREQUENCY_HZ = 0.05

# Figure-eight (infinite) trajectory parameters for the YZ plane.
FIG8_Y_AMPLITUDE = 0.2
FIG8_Z_AMPLITUDE = 0.2
FIG8_FREQUENCY_HZ = 0.05


def impedance_torque(
    q: np.ndarray,
    qd: np.ndarray,
    q_des: np.ndarray,
    qd_des: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    bias: np.ndarray,
) -> np.ndarray:
    """Joint-space impedance law with gravity/bias compensation."""
    return -kp * (q - q_des) - kd * (qd - qd_des) + bias


def joint_sine_reference(t: float) -> tuple[np.ndarray, np.ndarray]:
    """Simple joint-space sine sweep around the home pose."""
    omega = 2.0 * np.pi * SINE_FREQUENCY_HZ
    q_des = HOME_QPOS + SINE_AMPLITUDE * np.sin(omega * t)
    qd_des = SINE_AMPLITUDE * omega * np.cos(omega * t)
    return q_des, qd_des


def ee_line_reference(t: float, home_pos: np.ndarray) -> tuple[np.ndarray, ...]:
    """Desired EE trajectory: sinusoid along the specified axis."""
    omega = 2.0 * np.pi * EE_SWEEP_FREQUENCY_HZ
    x_des = home_pos + EE_AXIS * EE_SWEEP_AMPLITUDE * np.sin(omega * t)
    xd_des = EE_AXIS * EE_SWEEP_AMPLITUDE * omega * np.cos(omega * t)
    return x_des, xd_des, -(omega**2) * (x_des - home_pos)


def ee_figure8_reference(t: float, home_pos: np.ndarray) -> tuple[np.ndarray, ...]:
    """Figure-eight (∞) trajectory in YZ plane."""
    omega = 2.0 * np.pi * FIG8_FREQUENCY_HZ
    theta = omega * t
    y_offset = FIG8_Y_AMPLITUDE * np.cos(theta)
    z_component = np.cos(theta) * np.sin(theta)
    z_offset = FIG8_Z_AMPLITUDE * z_component
    x_des = home_pos.copy()
    x_des[1] = home_pos[1] + y_offset
    x_des[2] = home_pos[2] + z_offset
    ydot = -FIG8_Y_AMPLITUDE * omega * np.sin(theta)
    zdot = FIG8_Z_AMPLITUDE * np.cos(2.0 * theta) * omega
    xd_des = np.zeros(3)
    xd_des[1] = ydot
    xd_des[2] = zdot
    xdd_des = -(omega**2) * np.array([0.0, y_offset, 4.0 * z_offset])
    return x_des, xd_des, xdd_des


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="xArm7 controller demos")
    parser.add_argument(
        "--mode",
        choices=("gravity", "joint_sine", "ee_sine", "ee_traj"),
        default="ee_traj",
        help="Controller mode to run",
    )
    parser.add_argument(
        "--space",
        choices=("joint", "task"),
        default="joint",
        help="Impedance space for EE modes",
    )
    parser.add_argument(
        "--trail-length",
        type=int,
        default=200,
        help="Number of samples to retain for the EE trajectory trail (0 disables)",
    )
    parser.add_argument("--controller", choices=MODES, default="baseline")
    parser.add_argument("--mass", type=float, default=4.0, help="Shaped translational mass (kg)")
    parser.add_argument("--inertia", type=float, default=0.16, help="Shaped rotational inertia (kg m²)")
    args = parser.parse_args()
    if args.controller != "baseline" and (
        args.space != "task" or args.mode not in {"ee_sine", "ee_traj"}
    ):
        parser.error("natural and shaped require --space task with --mode ee_sine or ee_traj")
    return args


def main():
    args = parse_args()

    if not MODEL_XML.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_XML}")

    model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    data = mujoco.MjData(model)

    # Start from the home posture to avoid large initial errors.
    data.qpos[: model.nq] = HOME_QPOS
    data.qvel[: model.nv] = 0.0
    mujoco.mj_forward(model, data)

    ee_mode = args.mode in {"ee_sine", "ee_traj"}
    ee_site_id = None
    ee_home_pos = None
    ik_workspace = None
    prev_q_des = None
    prev_t = None
    trail = (
        TrajectoryTrail(maxlen=args.trail_length, stride=50)
        if (args.trail_length > 0 and ee_mode)
        else None
    )
    torque_indicator = TorqueIndicator()
    controller = None
    contact = np.zeros(6)
    if ee_mode:
        ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE)
        if ee_site_id < 0:
            raise ValueError(f"Site '{EE_SITE}' not found in model.")
        ee_home_pos = data.site_xpos[ee_site_id].copy()
        ee_home_rot = data.site_xmat[ee_site_id].reshape(3, 3).copy()
        if args.space == "joint":
            ik_workspace = mujoco.MjData(model)
            prev_q_des = HOME_QPOS.copy()
            prev_t = data.time
        else:
            controller = CartesianImpedance(model, ee_site_id, args.controller, args.mass, args.inertia)
            print(f"  controller: {args.controller}")

    print("Launching xArm7 controller demo...")
    print(f"  model: {MODEL_XML}")
    print(f"  joints: {model.njnt}, actuators: {model.nu}")
    print(f"  mode: {args.mode}")
    if ee_mode:
        print(f"  space: {args.space}")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            # Refresh kinematics and dynamics at the current integrated state.
            mujoco.mj_step1(model, data)
            q = data.qpos[: model.nq].copy()
            qd = data.qvel[: model.nv].copy()
            bias = data.qfrc_bias
            if ee_mode and trail is not None:
                trail.update(data.site_xpos[ee_site_id])
            if args.mode == "gravity":
                tau = bias
            elif args.mode == "joint_sine":
                q_des, qd_des = joint_sine_reference(data.time)
                tau = impedance_torque(q, qd, q_des, qd_des, KP, KD, bias)
            elif args.mode in {"ee_sine", "ee_traj"}:
                if args.mode == "ee_sine":
                    x_des, xd_des, xdd_des = ee_line_reference(data.time, ee_home_pos)
                else:
                    x_des, xd_des, xdd_des = ee_figure8_reference(data.time, ee_home_pos)
                if args.space == "task":
                    ref = Reference(
                        x_des, ee_home_rot, np.r_[xd_des, np.zeros(3)], np.r_[xdd_des, np.zeros(3)]
                    )
                    external = contact + applied_wrench(model, data, ee_site_id)
                    tau = controller.torque(data, ref, external)
                elif args.space == "joint":
                    if ik_workspace is None:
                        raise RuntimeError("IK workspace not initialized.")
                    q_guess = prev_q_des if prev_q_des is not None else q
                    q_des = solve_position_ik(model, ik_workspace, ee_site_id, x_des, q_guess)
                    last_t = prev_t if prev_t is not None else data.time
                    dt = max(data.time - last_t, 1e-6)
                    qd_des = np.zeros_like(q_des) if prev_q_des is None else (q_des - prev_q_des) / dt
                    tau = impedance_torque(q, qd, q_des, qd_des, KP, KD, bias)
                    prev_q_des = q_des
                    prev_t = data.time
                else:
                    raise ValueError(f"Unsupported space '{args.space}'")
            else:
                raise ValueError(f"Unknown mode '{args.mode}'")
            data.ctrl[:] = tau
            mujoco.mj_step2(model, data)
            if controller is not None and controller.mode == "shaped":
                contact = contact_wrench(model, data, ee_site_id)
            ngeom = 0
            ngeom = torque_indicator.draw(viewer, model, data, base_index=ngeom)
            if trail is not None:
                ngeom = trail.draw(viewer, base_index=ngeom)
            else:
                viewer.user_scn.ngeom = ngeom
            viewer.sync()


if __name__ == "__main__":
    main()
