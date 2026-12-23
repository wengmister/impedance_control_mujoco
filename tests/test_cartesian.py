"""Check actual MuJoCo accelerations against the three impedance equations."""

import unittest

import mujoco as mj
import numpy as np

from impedance_playground.cartesian import MODES, CartesianImpedance, Reference
from impedance_playground.xarm_control import (
    EE_SITE,
    HOME_QPOS,
    MODEL_XML,
    ee_figure8_reference,
    ee_line_reference,
)


class ControlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mj.MjModel.from_xml_path(str(MODEL_XML))
        cls.site = cls.model.site(EE_SITE).id
        # Isolate the equations. The benchmark retains both of these.
        cls.model.dof_damping[:] = 0
        cls.model.dof_frictionloss[:] = 0

    def setUp(self):
        m = self.model
        self.data = d = mj.MjData(m)
        d.qpos[:] = HOME_QPOS
        d.qvel[:] = [0.24, -0.31, 0.19, 0.26, -0.34, 0.27, 0.45]
        mj.mj_forward(m, d)
        self.J = self.jacobian(d.qpos)
        self.ref = Reference(
            d.site_xpos[self.site] + [0.001, -0.002, 0.001],
            d.site_xmat[self.site].reshape(3, 3).copy(),
            self.J @ d.qvel + [0.01, 0.02, -0.01, 0.04, -0.05, 0.02],
            np.array([0.3, -0.4, 0.2, 0.1, 0.5, -0.3]),
        )
        self.spring = np.array([1.5, -1.0, 0.5, 0.08, -0.10, 0.04])

    def jacobian(self, q):
        m = self.model
        d = mj.MjData(m)
        d.qpos[:] = q
        mj.mj_forward(m, d)
        J = np.empty((6, m.nv))
        mj.mj_jacSite(m, d, J[:3], J[3:], self.site)
        return J

    def test_baseline_matches_original_law_including_rotation(self):
        d, ref = self.data, self.ref
        a = 0.01
        ref.rotation = (
            np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ ref.rotation
        )
        self.spring[5] += 500 * np.sin(a)
        bias = np.empty(self.model.nv)
        mj.mj_rne(self.model, d, 0, bias)
        tau = CartesianImpedance(self.model, self.site).torque(d, ref)
        np.testing.assert_allclose(tau, bias + self.J.T @ self.spring, atol=1e-10)

    def test_closed_loop_with_physical_wrench(self):
        m, d, J = self.model, self.data, self.J
        load = np.array([2.0, -1.0, 3.0, 0.2, -0.15, 0.1])
        d.qfrc_applied[:] = J.T @ load
        eps = 1e-6
        step = eps * d.qvel
        Jdot = (self.jacobian(d.qpos + step) - self.jacobian(d.qpos - step)) / (2 * eps)
        M = np.empty((m.nv, m.nv))
        mj.mj_fullM(m, M, d.qM)
        inv_lambda = J @ np.linalg.solve(M, J.T)
        for mode in MODES:
            with self.subTest(mode=mode):
                controller = CartesianImpedance(m, self.site, mode, mass=3.0, inertia=0.18)
                d.ctrl[:] = controller.torque(d, self.ref, load)
                mj.mj_forward(m, d)
                actual = J @ d.qacc + Jdot @ d.qvel
                expected = inv_lambda @ (self.spring + load)
                if mode == "shaped":
                    expected = (self.spring + load) / controller.desired_inertia
                expected += Jdot @ d.qvel if mode == "baseline" else self.ref.acceleration
                np.testing.assert_allclose(actual, expected, atol=1e-8)

    def test_invalid_inertia_and_missing_wrench(self):
        with self.assertRaises(ValueError):
            CartesianImpedance(self.model, self.site, "shaped", mass=0)
        with self.assertRaises(ValueError):
            CartesianImpedance(self.model, self.site, "shaped").torque(self.data, self.ref)

    def test_reference_derivatives(self):
        for trajectory in (ee_line_reference, ee_figure8_reference):
            pos = np.ones(3)
            eps = 1e-4
            _, v, a = trajectory(1.0, pos)
            for i, derivative in enumerate((v, a)):
                difference = trajectory(1.0 + eps, pos)[i] - trajectory(1.0 - eps, pos)[i]
                np.testing.assert_allclose(derivative, difference / (2 * eps), atol=1e-9)
