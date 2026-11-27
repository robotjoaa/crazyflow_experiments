"""Coupled physics checks, independent of RL rewards or learned policies."""

import unittest

import mujoco
import numpy as np

from crazyflow_experiments.cooperative_transport.controller import hover_controller
from crazyflow_experiments.cooperative_transport.model import (
    box_inertia, build_model, cable_tensions, load_config, sample_episode,
)


class TransportPhysicsTests(unittest.TestCase):
    def test_free_bodies_and_consistent_initial_geometry(self):
        for mass in (0.006, 0.010, 0.015):
            for length in (0.3, 0.35, 0.4):
                with self.subTest(mass=mass, length=length):
                    scene = build_model(payload_mass=mass, cable_length=length)
                    data = scene.reset()
                    self.assertEqual(scene.model.nmocap, 0)
                    self.assertEqual(scene.model.nv, 18)
                    self.assertEqual(scene.model.nu, 8)
                    self.assertEqual(data.ncon, 0)
                    np.testing.assert_allclose(data.ten_length, [length, length], atol=1e-10)
                    np.testing.assert_allclose(scene.model.body_inertia[scene.payload_id],
                                               box_inertia(mass, [0.1, 0.06, 0.04]))
                    self.assertTrue(np.all(scene.hover_ctrl < 0.2))

    def test_slack_has_no_tension_or_passive_spring_force(self):
        scene = build_model()
        data = scene.reset()
        data.qpos[scene.qpos_adrs[2]+2] += 0.08
        # Moving endpoints must also not activate a hidden bilateral damper.
        data.qvel[scene.dof_adrs[2]+2] = 0.1
        mujoco.mj_forward(scene.model, data)
        self.assertTrue(np.all(data.ten_length < scene.cable_length))
        np.testing.assert_allclose(cable_tensions(scene.model, data), 0, atol=1e-12)
        np.testing.assert_allclose(data.qfrc_constraint, 0, atol=1e-12)
        np.testing.assert_allclose(data.qfrc_passive, 0, atol=1e-12)

    def test_taut_cables_transmit_equal_opposite_forces_and_hook_torque(self):
        scene = build_model()
        data = scene.reset()
        data.qpos[scene.qpos_adrs[2]+2] -= 0.002
        mujoco.mj_forward(scene.model, data)
        forces = np.array([data.qfrc_constraint[a:a+3] for a in scene.dof_adrs])
        self.assertTrue(np.all(cable_tensions(scene.model, data) > 0))
        self.assertTrue(np.all(forces[:2, 2] < 0))
        self.assertGreater(forces[2, 2], 0)
        np.testing.assert_allclose(forces.sum(0), 0, atol=1e-10)
        a = scene.dof_adrs[0]
        self.assertGreater(abs(data.qfrc_constraint[a+4]), 1e-6)

    def test_one_drone_displacement_affects_payload(self):
        scene = build_model()
        data = scene.reset()
        data.qpos[scene.qpos_adrs[0]+2] += 0.005
        mujoco.mj_forward(scene.model, data)
        self.assertGreater(cable_tensions(scene.model, data)[0], 0)
        self.assertGreater(np.linalg.norm(data.qfrc_constraint[scene.dof_adrs[2]:]), 0.001)

    def test_hover_across_mass_and_length_range(self):
        for mass, length in ((.006, .3), (.006, .4), (.01, .35), (.015, .3), (.015, .4)):
            with self.subTest(mass=mass, length=length):
                scene = build_model(payload_mass=mass, cable_length=length)
                data = scene.reset()
                max_extension = 0.
                for step in range(1500):
                    if step % 10 == 0:
                        data.ctrl[:] = hover_controller(scene, data)
                    mujoco.mj_step(scene.model, data)
                    max_extension = max(max_extension, np.max(data.ten_length-length))
                mujoco.mj_forward(scene.model, data)
                self.assertTrue(np.isfinite(data.qpos).all())
                self.assertLess(np.linalg.norm(data.xpos[scene.payload_id]-[0, 0, 1]), .005)
                self.assertLess(max_extension, .001)
                tension = cable_tensions(scene.model, data)
                h = np.sqrt(length**2 - .11**2)
                self.assertAlmostEqual(float(tension.sum()*h/length), mass*9.81, delta=.002)

    def test_randomization_is_seeded_and_cables_share_one_length(self):
        cfg = load_config()
        first, again = sample_episode(cfg, 42), sample_episode(cfg, 42)
        self.assertEqual(first.payload_mass, again.payload_mass)
        self.assertEqual(first.cable_length, again.cable_length)
        self.assertNotEqual(first.payload_mass, sample_episode(cfg, 43).payload_mass)
        np.testing.assert_allclose(first.model.tendon_range[:, 1], first.cable_length)
        self.assertGreaterEqual(first.payload_mass, .006)
        self.assertLessEqual(first.payload_mass, .015)


if __name__ == "__main__":
    unittest.main()
