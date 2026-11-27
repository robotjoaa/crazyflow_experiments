"""Position/tilt holding and historical settled-checkpoint contracts."""
from copy import deepcopy
from pathlib import Path
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.cooperative_transport.model import load_config
from crazyflow_experiments.cooperative_transport.task import (
    critic_observation, required_hold_seconds, reward_and_done, validate_config,
)


class ArrivalContracts(unittest.TestCase):
    def setUp(self):
        folder = Path(__file__).resolve().parents[1]/'crazyflow_experiments/cooperative_transport'
        self.cfg = load_config(folder/'config_actor18_layernorm.toml')
        self.old = load_config(folder/'config_simple.toml')
        self.pose = jnp.array([[-.15, 0, 1.35, 1, 0, 0, 0],
                               [.15, 0, 1.35, 1, 0, 0, 0],
                               [0, 0, 1., 1, 0, 0, 0]]).reshape(-1)
        self.action = jnp.zeros((2, 3))

    def outcome(self, distance=.05, tilt=0., **overrides):
        a = np.deg2rad(tilt)/2
        pose = self.pose.at[17:21].set(jnp.array([np.cos(a), np.sin(a), 0., 0.]))
        args = dict(previous_qpos=pose, qpos=pose, qvel=jnp.zeros(18),
                    goal=pose[14:17]+jnp.array([distance, 0., 0.]),
                    action=self.action, last_action=self.action, held=0, steps=0,
                    crash=False, invalid=False, cfg=self.cfg)
        args.update(overrides)
        return reward_and_done(**args)

    def test_one_second_hold_ignores_all_velocities(self):
        validate_config(self.cfg)
        velocity = jnp.full(18, 3.)
        self.assertFalse(bool(self.outcome(qvel=velocity)[1]['success']))
        self.assertFalse(bool(self.outcome(qvel=velocity, held=48)[1]['success']))
        reward, info = self.outcome(qvel=velocity, held=49)
        self.assertTrue(bool(info['success']))
        self.assertEqual(float(reward), self.cfg['reward']['success'])
        self.assertEqual(int(info['steps']), 1)
        self.assertEqual(int(info['held']), 50)
        self.assertEqual(float(required_hold_seconds(self.cfg, 0.)), 1.)

    def test_either_geometric_violation_resets_hold(self):
        for distance, tilt in ((.1001, 0.), (.05, 10.1), (.2, 20.)):
            info = self.outcome(distance=distance, tilt=tilt, held=49)[1]
            self.assertFalse(bool(info['success']))
            self.assertEqual(int(info['held']), 0)
        self.assertTrue(bool(self.outcome(distance=.0999, tilt=9.9, held=49)[1]['success']))

    def test_failure_precedence_and_timeout(self):
        for flag in ('crash', 'invalid'):
            reward, info = self.outcome(held=49, **{flag: True})
            self.assertFalse(bool(info['success']))
            self.assertTrue(bool(info['done']))
            self.assertEqual(float(reward), -5.)
        self.assertTrue(bool(self.outcome(distance=.2, steps=999)[1]['timeout']))
        self.assertTrue(bool(self.outcome(steps=999, held=49)[1]['success']))

    def test_missing_mode_preserves_historical_hold_and_speed_conditions(self):
        validate_config(self.old)
        self.assertFalse(bool(self.outcome(cfg=self.old, held=48)[1]['success']))
        self.assertTrue(bool(self.outcome(cfg=self.old, held=49)[1]['success']))
        self.assertFalse(bool(self.outcome(cfg=self.old, held=49, qvel=jnp.full(18, 3.))[1]['success']))

    def test_compiled_batched_outcomes_and_finite_critic(self):
        evaluate = jax.jit(jax.vmap(lambda d: self.outcome(distance=d, held=49)[1]['success']))
        np.testing.assert_array_equal(evaluate(jnp.array([.05, .2])), [True, False])
        for version in ('raw_id_v3', 'legacy_v1'):
            cfg = deepcopy(self.cfg)
            cfg['observation']['version'] = version
            obs = critic_observation(self.pose, jnp.zeros(18), self.pose[14:17],
                                     self.action, .01, .35, 0., 0., cfg)
            self.assertTrue(np.isfinite(obs).all())
        cfg = deepcopy(self.cfg)
        cfg['task']['success_hold_seconds'] = -1.
        with self.assertRaises(ValueError):
            validate_config(cfg)


if __name__ == '__main__':
    unittest.main()
