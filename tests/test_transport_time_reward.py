"""Time costs, terminal precedence and incentives to keep flying until success."""

from copy import deepcopy
import unittest

import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.cooperative_transport.model import build_model, load_config
from crazyflow_experiments.cooperative_transport.task import reward_and_done, validate_config
from crazyflow_experiments.cooperative_transport.train import TRAIN_CONFIG


class TimeRewardContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(TRAIN_CONFIG.with_name('config_simple_v3.toml'))
        cls.pose = jnp.asarray(build_model(cls.cfg).initial_qpos, dtype=jnp.float32)

    def reward(self, cfg=None, **overrides):
        args = dict(previous_qpos=self.pose, qpos=self.pose, qvel=jnp.zeros(18),
                    goal=self.pose[14:17], action=jnp.zeros((2, 3)), last_action=jnp.zeros((2, 3)),
                    held=0, steps=0, crash=False, invalid=False, cfg=cfg or self.cfg)
        args.update(overrides)
        return reward_and_done(**args)

    def test_time_cost_is_per_second_and_logged_separately(self):
        for hz in (25, 50, 100):
            cfg = deepcopy(self.cfg)
            cfg['physics']['control_hz'] = hz
            without = deepcopy(cfg)
            del without['reward']['time_penalty_per_second']
            for distance in (0., .15, 1., 3.):
                goal = self.pose[14:17]+jnp.array([distance, 0., 0.])
                reward, info = self.reward(cfg, goal=goal)
                original, old_info = self.reward(without, goal=goal)
                self.assertAlmostEqual(float(reward-original), -1/hz, places=6)
                self.assertAlmostEqual(float(info['reward_components'][4])*hz, -1., places=6)
                np.testing.assert_array_equal(info['reward_components'][:4], old_info['reward_components'])
                self.assertAlmostEqual(float(info['reward_components'].sum()), float(reward))

    def test_terminal_outcomes_replace_all_dense_and_time_terms(self):
        for overrides, expected in [(dict(held=49), 80.), (dict(held=49, crash=True), -20.),
                                    (dict(invalid=True), -20.), (dict(steps=999), 0.)]:
            reward, info = self.reward(**overrides)
            self.assertTrue(bool(info['done']))
            self.assertEqual(float(reward), expected)
            np.testing.assert_array_equal(info['reward_components'], [0., 0., 0., expected, 0.])

    def test_time_cost_alone_does_not_reward_earlier_failure(self):
        r = self.cfg['reward']
        gamma = self.cfg['mappo']['gamma']
        cost = r['time_penalty_per_second']/self.cfg['physics']['control_hz']
        # Compare immediate failure with continuing under the worst possible
        # dense reward, followed by failure or timeout. Both returns are >= it.
        for delay in (1, 50, 500, 999):
            worst = -cost*(1-gamma**delay)/(1-gamma)
            self.assertGreaterEqual(worst+gamma**delay*r['failure'], r['failure']-1e-9)
            self.assertGreater(worst+gamma**delay*r['timeout'], r['failure'])
            maximum = (r['position']+r['velocity']+r['stability'])/50-cost
            delayed_success = maximum*(1-gamma**delay)/(1-gamma)+gamma**delay*r['success']
            self.assertLess(delayed_success, r['success'])

    def test_invalid_time_cost_and_weak_failure_penalty_are_rejected(self):
        validate_config(self.cfg)
        for key, value in [('time_penalty_per_second', -1.), ('time_penalty_per_second', float('nan')),
                           ('failure', -5.), ('timeout', -21.)]:
            cfg = deepcopy(self.cfg)
            cfg['reward'][key] = value
            with self.assertRaises(ValueError):
                validate_config(cfg)
        cfg = deepcopy(self.cfg)
        cfg['mappo']['gamma'] = .9995
        cfg['reward']['success'] = 100.
        with self.assertRaisesRegex(ValueError, 'reward.failure'):
            validate_config(cfg)

    def test_original_position_scale_and_zero_time_backward_compatibility(self):
        self.assertNotIn('near_position_fraction', self.cfg['reward'])
        self.assertNotIn('near_distance_scale', self.cfg['reward'])
        old = load_config(TRAIN_CONFIG.with_name('config_simple.toml'))
        for distance in (.15, .6, 1.):
            goal = self.pose[14:17]+jnp.array([distance, 0., 0.])
            actual = self.reward(goal=goal)[1]['reward_components'][0]
            expected = self.reward(old, goal=goal)[1]['reward_components'][0]
            self.assertEqual(float(actual), float(expected))
        zero = deepcopy(old)
        zero['reward']['time_penalty_per_second'] = 0.
        for kwargs in ({}, dict(held=49), dict(crash=True), dict(steps=999)):
            reward, info = self.reward(zero, **kwargs)
            old_reward, old_info = self.reward(old, **kwargs)
            self.assertEqual(float(reward), float(old_reward))
            np.testing.assert_array_equal(info['reward_components'][:4], old_info['reward_components'])
            self.assertEqual(float(info['reward_components'][4]), 0.)


if __name__ == '__main__':
    unittest.main()
