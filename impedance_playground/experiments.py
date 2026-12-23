"""Repeatable xArm7 examples. All references start and finish at rest."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from impedance_playground.cartesian import STIFFNESS, Reference
from impedance_playground.xarm_control import EE_SITE, HOME_QPOS, MODEL_XML

SURFACES = ("glide", "wipe")
DURATIONS = {"tracking": 6.0, "push": 3.0, "push_extended": 3.0, "glide": 6.0, "wipe": 6.0}
PUSH_START, RELEASE = 0.5, 0.8
WIPE_START, WIPE_END = 1.0, 5.0
NORMAL_LOAD = 10.0  # Nominal newtons from 10 mm overtravel at 1000 N/m
TILT = np.deg2rad(12)
NORMAL = np.array([0.0, -np.sin(TILT), np.cos(TILT)])
TANGENT = np.array([0.0, np.cos(TILT), np.sin(TILT)])
GAP, TIP_RADIUS = 0.018, 0.018


@dataclass
class Experiment:
    task: str
    model: mj.MjModel
    site: int
    q0: np.ndarray
    origin: np.ndarray
    rotation: np.ndarray


def make_experiment(task, ideal=False):
    if task not in DURATIONS:
        raise ValueError(f"Unknown task: {task}")
    spec = mj.MjSpec.from_file(str(MODEL_XML))
    model = spec.compile()
    q0 = HOME_QPOS.copy()
    if task == "push_extended":
        # Keep the same tool orientation while straightening the elbow.
        q0[[1, 3, 5]] = [0.32, 1.52, 1.20]
    data = mj.MjData(model)
    data.qpos[:] = q0
    mj.mj_forward(model, data)
    origin = data.site(EE_SITE).xpos.copy()
    rotation = data.site(EE_SITE).xmat.copy().reshape(3, 3)

    if task in SURFACES:
        # A separate collision mask keeps the plate in contact with the probe
        # alone. The massless tip is centered on the original attachment site.
        pair = {
            "contype": 2,
            "conaffinity": 2,
            "condim": 1 if task == "glide" else 3,
            "friction": [0.25, 0.005, 0.0001],
        }
        spec.body("link7").add_geom(
            name="probe",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            size=[TIP_RADIUS, 0, 0],
            mass=0,
            rgba=[0.92, 0.44, 0.08, 1.0],
            **pair,
        )
        spec.worldbody.add_geom(
            name="plate",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[0.12, 0.16, 0.01],
            pos=origin - NORMAL * (GAP + TIP_RADIUS + 0.01),
            quat=[np.cos(TILT / 2), np.sin(TILT / 2), 0.0, 0.0],
            rgba=[0.16, 0.44, 0.49, 1.0],
            **pair,
        )
        model = spec.compile()
    if ideal:
        model.dof_damping[:] = 0.0
        model.dof_frictionloss[:] = 0.0
    return Experiment(task, model, model.site(EE_SITE).id, q0, origin, rotation)


def smooth_step(t, duration):
    """Quintic progress, rate and acceleration with stationary endpoints."""
    u = np.clip(t / duration, 0.0, 1.0)
    return np.array(
        [
            u**3 * (10 - 15 * u + 6 * u**2),
            30 * u**2 * (1 - u) ** 2 / duration,
            60 * u * (1 - u) * (1 - 2 * u) / duration**2,
        ]
    )


def harmonic(phase, multiple=1, offset=0.0):
    """sin(phase), its velocity and its acceleration under a time scaling."""
    a, v, acc = phase * multiple
    s, c = np.sin(a + offset), np.cos(a + offset)
    return np.array([s, c * v, c * acc - s * v * v])


def command(exp, t):
    """Prescribed trajectory and physical disturbance, independent of controller."""
    translation = np.zeros((3, 3))  # rows = displacement, velocity, acceleration
    yaw = np.zeros(3)
    load = np.zeros(6)
    if exp.task == "tracking":
        phase = 4 * np.pi * smooth_step(t, DURATIONS["tracking"])
        translation[:, 0] = 0.025 * (harmonic(phase, offset=-np.pi / 2) + [1.0, 0.0, 0.0])
        translation[:, 1] = 0.085 * harmonic(phase)
        translation[:, 2] = 0.035 * harmonic(phase, 2)
        yaw = 0.28 * harmonic(phase)
    elif exp.task in SURFACES:
        press = smooth_step(t, WIPE_START) - smooth_step(t - WIPE_END, DURATIONS[exp.task] - WIPE_END)
        translation -= np.outer(press * (GAP + NORMAL_LOAD / STIFFNESS[0]), NORMAL)
        phase = 2 * np.pi * smooth_step(t - WIPE_START, WIPE_END - WIPE_START)
        translation += np.outer(0.09 * harmonic(phase), TANGENT)
        translation[:, 0] += 0.035 * harmonic(phase, 2)
    elif PUSH_START <= t < RELEASE:
        load[0] = 20.0

    c, s = np.cos(yaw[0]), np.sin(yaw[0])
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ exp.rotation
    return Reference(
        exp.origin + translation[0],
        R,
        np.array([*translation[1], 0.0, 0.0, yaw[1]]),
        np.array([*translation[2], 0.0, 0.0, yaw[2]]),
    ), load
