"""World-frame Cartesian impedance at a MuJoCo site. Vectors are linear, then angular."""

from dataclasses import dataclass

import mujoco
import numpy as np

MODES = ("baseline", "natural", "shaped")
STIFFNESS = (1000.0, 1000.0, 1000.0, 500.0, 500.0, 500.0)
DAMPING = (50.0, 50.0, 50.0, 2.0, 2.0, 2.0)


@dataclass
class Reference:
    position: np.ndarray
    rotation: np.ndarray
    twist: np.ndarray
    acceleration: np.ndarray  # derivative of world twist, not Euler-angle acceleration


def rotation_error(R: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """Original xArm spring error, expressed in the world frame."""
    delta = R_des.T @ R
    return (
        0.5
        * R_des
        @ np.array(
            [
                delta[2, 1] - delta[1, 2],
                delta[0, 2] - delta[2, 0],
                delta[1, 0] - delta[0, 1],
            ]
        )
    )


class CartesianImpedance:
    """Call after mj_step1 or mj_forward. Output is generalized joint torque."""

    def __init__(self, model, site, mode="baseline", mass=4.0, inertia=0.16):
        if mode not in MODES:
            raise ValueError(f"Unknown controller: {mode}")
        if not 0 <= site < model.nsite:
            raise ValueError("Invalid site")
        self.mode = mode
        self.model = model
        self.site = site
        self.body = model.site_bodyid[site]
        # Original xArm gains shared by all three formulations.
        self.stiffness = np.array(STIFFNESS)
        self.damping = np.array(DAMPING)
        self.desired_inertia = np.array([mass] * 3 + [inertia] * 3, dtype=float)
        if not np.all(np.isfinite(self.desired_inertia) & (self.desired_inertia > 0)):
            raise ValueError("Desired mass and rotational inertia must be finite and positive")
        self.J = np.empty((6, model.nv))
        self.Jdot = np.empty_like(self.J)
        self.JMinv = np.empty_like(self.J)

    def torque(self, data, ref: Reference, external=None):
        """External wrench acts ON the robot at the site. Only shaped mode needs it."""
        m, s, J = self.model, self.site, self.J
        mujoco.mj_jacSite(m, data, J[:3], J[3:], s)
        pos = data.site_xpos[s]
        error = np.concatenate(
            (
                pos - ref.position,
                rotation_error(data.site_xmat[s].reshape(3, 3), ref.rotation),
            )
        )
        spring = -self.stiffness * error - self.damping * (J @ data.qvel - ref.twist)
        if self.mode == "baseline":
            return data.qfrc_bias + J.T @ spring

        mujoco.mj_jacDot(m, data, self.Jdot[:3], self.Jdot[3:], pos, self.body)
        feedforward = ref.acceleration - self.Jdot @ data.qvel
        # Use MuJoCo's existing factorization. Solve (J M^-1 J^T) F = a
        # with a relative singular-value cutoff to drop unachievable directions.
        mujoco.mj_solveM(m, data, self.JMinv, J)
        inverse_lambda = J @ self.JMinv.T
        if self.mode == "natural":
            acceleration, direct = feedforward, spring
        else:
            if external is None:
                raise ValueError("Shaped mode requires a site wrench estimate")
            acceleration = feedforward + (spring + external) / self.desired_inertia
            # The physical load also enters the plant through J.T @ external.
            direct = -external
        dynamic = np.linalg.lstsq(inverse_lambda, acceleration, rcond=1e-5)[0]
        return data.qfrc_bias + J.T @ (dynamic + direct)


def contact_wrench(model, data, site):
    """Net contact load on the site body, evaluated after the constraint solve.

    Cache this before the next mj_step1 replaces contact geometry. Only contacts
    on this rigid body are observable here, not joint friction or link impacts.
    """
    body = model.site_bodyid[site]
    result = np.zeros(6)
    local = np.empty(6)
    for i, contact in enumerate(data.contact):
        b1, b2 = model.geom_bodyid[contact.geom]
        if contact.efc_address < 0 or body not in (b1, b2):
            continue
        mujoco.mj_contactForce(model, data, i, local)
        # MuJoCo reports the wrench on geom 2, expressed in contact axes.
        frame = contact.frame.reshape(3, 3).T
        force, moment = (frame @ local.reshape(2, 3).T).T
        sign = 1 if body == b2 else -1
        result[:3] += sign * force
        result[3:] += sign * (moment + np.cross(contact.pos - data.site_xpos[site], force))
    return result


def applied_wrench(model, data, site):
    """Shift a viewer-applied body COM wrench to the controlled site."""
    body = model.site_bodyid[site]
    wrench = data.xfrc_applied[body].copy()
    wrench[3:] += np.cross(data.xipos[body] - data.site_xpos[site], wrench[:3])
    return wrench
