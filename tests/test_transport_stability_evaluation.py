"""Reward-independent diagnostic geometry and first-episode masking checks."""
from collections import namedtuple
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.cooperative_transport.evaluate_stability import (
    METRICS, make_stability_evaluator, stability_report, trajectory_sample,
)

CFG = {"physics": {"control_hz": 50, "drone_hook_z": -.025,
       "attachment_spacing": .08, "payload_size": [.1, .06, .04]},
       "task": {"episode_seconds": 1.}}


def poses():
    pose = np.zeros((1, 3, 7), np.float32)
    pose[..., 3] = 1.
    pose[0, 0, :3] = [-.15, 0, 1.35]
    pose[0, 1, :3] = [.15, 0, 1.35]
    pose[0, 2, :3] = [0, 0, 1.]
    return jnp.asarray(pose.reshape(1, 21))


class StabilityGeometryTests(unittest.TestCase):
    def sample(self, qpos, qvel, old=None, old_vel=None, length=.35):
        return trajectory_sample(qpos, qvel, qpos if old is None else old,
            qvel if old_vel is None else old_vel, jnp.array([length]), CFG)

    def test_rigid_translation_has_no_rotation_or_acceleration(self):
        qpos = poses()
        velocity = jnp.zeros((1, 3, 6)).at[:, :, :3].set(jnp.array([.2, -.1, .05])).reshape(1, 18)
        values, delta, valid = self.sample(qpos, velocity)
        actual = dict(zip(METRICS, np.asarray(values[0])))
        self.assertAlmostEqual(actual["pair_angular_speed_rad_s"], 0.)
        self.assertAlmostEqual(actual["payload_acceleration_mps2"], 0.)
        self.assertAlmostEqual(actual["drone_separation_m"], .3, places=6)
        self.assertAlmostEqual(actual["payload_abs_vertical_speed_mps"], .05, places=6)
        self.assertEqual(float(delta[0]), 0.)
        self.assertTrue(valid[0])

    def test_known_pair_rotation_and_payload_impulse(self):
        qpos = poses()
        velocity = jnp.zeros((1, 3, 6)).at[0, 0, 1].set(-.3).at[0, 1, 1].set(.3)
        velocity = velocity.at[0, 2, 2].set(.2).at[0, 2, 5].set(3.)
        values, _, _ = self.sample(qpos, velocity.reshape(1, 18), old_vel=jnp.zeros((1, 18)))
        actual = dict(zip(METRICS, np.asarray(values[0])))
        self.assertAlmostEqual(actual["pair_angular_speed_rad_s"], 2., places=5)
        self.assertAlmostEqual(actual["payload_acceleration_mps2"], 10., places=5)
        self.assertAlmostEqual(actual["payload_angular_speed_rad_s"], 3., places=5)

    def test_wrapped_yaw_delta_and_rotated_hook_geometry(self):
        old, now = np.asarray(poses()).copy().reshape(1, 3, 7), np.asarray(poses()).copy().reshape(1, 3, 7)
        for pose, angle in ((old, np.deg2rad(179)), (now, np.deg2rad(-179))):
            pair = .3*np.array([np.cos(angle), np.sin(angle), 0])
            pose[0, 0, :2], pose[0, 1, :2] = -pair[:2]/2, pair[:2]/2
        _, delta, valid = self.sample(jnp.array(now.reshape(1, 21)), jnp.zeros((1, 18)), old=jnp.array(old.reshape(1, 21)))
        self.assertAlmostEqual(float(np.rad2deg(delta[0])), 2., places=4)
        self.assertTrue(valid[0])
        # All three bodies coincident and unrotated: hook distance is sqrt(.04²+.045²).
        pose = np.zeros((1, 3, 7), np.float32)
        pose[..., 3] = 1.
        values, _, _ = self.sample(jnp.array(pose.reshape(1, 21)), jnp.zeros((1, 18)), length=.01)
        self.assertAlmostEqual(float(values[0, METRICS.index("cable_overlength_m")]), np.hypot(.04, .045)-.01, places=6)

    def test_terminal_state_included_and_autoreset_masked(self):
        Data = namedtuple("Data", "qpos qvel")
        State = namedtuple("State", "data goal mass length count")
        class FakeEnv:
            def reset_training(self, keys, fraction):
                return State(Data(jnp.repeat(poses(), 2, axis=0), jnp.zeros((2, 18))),
                             jnp.zeros((2, 3)), jnp.array([.006, .015]), jnp.array([.35, .35]), jnp.zeros(2))
            def actor_obs(self, state):
                return jnp.zeros((2, 2, 18))
            def step(self, state, action):
                count = state.count+1
                done = count >= jnp.array([1, 2])
                qpos = state.data.qpos.at[:, 7].add(.1)
                info = dict(qpos=qpos, qvel=state.data.qvel, length=state.length, done=done,
                    success=done, crash=jnp.zeros(2, bool), timeout=jnp.zeros(2, bool), invalid=jnp.zeros(2, bool),
                    distance=jnp.ones(2)*.1, speed=jnp.zeros(2), tilt=jnp.zeros(2), angular_speed=jnp.zeros(2),
                    steps=count, episode_return=count, failure_flags=jnp.zeros((2, 4), bool))
                # A very different reset state must never enter completed episode diagnostics.
                reset_pos = qpos.at[:, 7].set(100.)
                state = state._replace(data=Data(jnp.where(done[:, None], reset_pos, qpos), state.data.qvel),
                                       mass=jnp.where(done, .5, state.mass),
                                       length=jnp.where(done, 2., state.length), count=jnp.where(done, 0., count))
                return state, info
        with patch("crazyflow_experiments.cooperative_transport.mappo.mean_action", lambda agent, obs: jnp.zeros((2, 2, 3))):
            evaluator = make_stability_evaluator(FakeEnv(), CFG, 2)
            result = evaluator(None, jax.random.PRNGKey(1))
        report = stability_report(result, CFG, 1)
        a, b = report["episodes_detail"]
        self.assertAlmostEqual(a["max_drone_separation_m"], .4, places=5)
        self.assertAlmostEqual(b["max_drone_separation_m"], .5, places=5)
        self.assertAlmostEqual(a["seconds"], .02, places=5)
        self.assertAlmostEqual(b["seconds"], .04, places=5)
        self.assertAlmostEqual(a["mass_g"], 6., places=5)
        self.assertAlmostEqual(b["mass_g"], 15., places=5)
        self.assertAlmostEqual(a["cable_length_m"], .35, places=5)
        self.assertAlmostEqual(b["cable_length_m"], .35, places=5)
        self.assertEqual(report["success_rate"], 1.)


if __name__ == "__main__":
    unittest.main()
