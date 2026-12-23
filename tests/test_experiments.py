import unittest

import mujoco as mj
import numpy as np

from impedance_playground.benchmark import simulate, summarize
from impedance_playground.cartesian import MODES, applied_wrench, contact_wrench
from impedance_playground.experiments import DURATIONS, NORMAL, command, make_experiment


class ExperimentTest(unittest.TestCase):
    def test_smooth_references(self):
        for task in ("tracking", "wipe"):
            exp = make_experiment(task)
            for t in (0.0, DURATIONS[task]):
                ref, _ = command(exp, t)
                np.testing.assert_allclose(ref.position, exp.origin, atol=1e-12)
                np.testing.assert_allclose(ref.twist, 0.0, atol=1e-12)
                np.testing.assert_allclose(ref.acceleration, 0.0, atol=1e-12)
            for t in (0.45, 2.27, 5.34):
                h = 1e-5
                left, _ = command(exp, t - h)
                right, _ = command(exp, t + h)
                ref, _ = command(exp, t)
                velocity = (right.position - left.position) / (2 * h)
                np.testing.assert_allclose(velocity, ref.twist[:3], atol=1e-8)
                np.testing.assert_allclose(
                    (right.twist - left.twist) / (2 * h), ref.acceleration, atol=1e-8
                )

    def test_wrench_at_tool_matches_generalized_contact_force(self):
        exp = make_experiment("wipe", ideal=True)
        m, s = exp.model, exp.site
        d = mj.MjData(m)
        d.qpos[:] = exp.q0
        d.qpos[1] += 0.05
        d.qvel[0] = 0.1
        mj.mj_forward(m, d)
        J = np.empty((6, m.nv))
        mj.mj_jacSite(m, d, J[:3], J[3:], s)
        wrench = contact_wrench(m, d, s)
        self.assertGreater(wrench[:3] @ NORMAL, 0)
        self.assertGreater(np.linalg.norm(wrench[3:]), 0)
        np.testing.assert_allclose(J.T @ wrench, d.qfrc_constraint, atol=1e-8)

    def test_viewer_wrench_shift(self):
        exp = make_experiment("push")
        m, s = exp.model, exp.site
        d = mj.MjData(m)
        d.qpos[:] = exp.q0
        mj.mj_forward(m, d)
        body = m.site_bodyid[s]
        d.xfrc_applied[body] = [2.0, -5.0, 3.0, 0.1, 0.2, -0.3]
        expected = np.zeros(m.nv)
        mj.mj_applyFT(
            m, d, d.xfrc_applied[body, :3], d.xfrc_applied[body, 3:], d.xipos[body], body, expected
        )
        J = np.empty((6, m.nv))
        mj.mj_jacSite(m, d, J[:3], J[3:], s)
        np.testing.assert_allclose(J.T @ applied_wrench(m, d, s), expected, atol=1e-10)

    def test_push_load_and_repeatability(self):
        exp = make_experiment("push", ideal=True)
        traces = [simulate(exp, mode) for mode in MODES]
        for mode, tr in zip(MODES, traces):
            np.testing.assert_array_equal(tr["ref_x_m"], traces[0]["ref_x_m"])
            np.testing.assert_array_equal(tr["push_N"], traces[0]["push_N"])
            self.assertAlmostEqual(tr["push_N"].sum() * exp.model.opt.timestep, 6.0)
            self.assertTrue(np.isfinite(tr["error_mm"]).all())
            self.assertEqual(summarize("push", mode, tr)["saturation_pct"], 0.0)
        repeat = simulate(exp, "shaped")
        np.testing.assert_allclose(repeat["error_mm"], traces[-1]["error_mm"], atol=1e-10)
