"""Reward ordering, outcome precedence, terminal incentives and full-range reset."""

from copy import deepcopy
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.cooperative_transport.model import build_model, load_config
from crazyflow_experiments.cooperative_transport.rl_env import MAPPOEnv
from crazyflow_experiments.cooperative_transport.task import goal_fraction, reward_and_done, validate_config
from crazyflow_experiments.cooperative_transport.train import TRAIN_CONFIG

# These are regression contracts for the historical +80 / 25D simple baseline.
SIMPLE_CONFIG = TRAIN_CONFIG.with_name('config_simple.toml')


class SimpleRewardContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(SIMPLE_CONFIG)
        cls.pose = jnp.asarray(build_model(cls.cfg).initial_qpos, dtype=jnp.float32)
        cls.zero = jnp.zeros((2, 3))

    def reward(self, distance=1., speed=0., **overrides):
        args = dict(previous_qpos=self.pose, qpos=self.pose, qvel=jnp.zeros(18).at[12].set(speed),
                    goal=self.pose[14:17]+jnp.array([distance, 0., 0.]),
                    action=self.zero, last_action=self.zero, held=0, steps=0,
                    crash=False, invalid=False, cfg=self.cfg)
        args.update(overrides)
        return reward_and_done(**args)

    def test_position_reward_improves_without_far_distance_plateau(self):
        rewards = [float(self.reward(distance=d)[1]['reward_components'][0]) for d in (.1, .5, 2., 4.)]
        self.assertTrue(all(a > b for a, b in zip(rewards, rewards[1:])))

    def test_velocity_tracks_goal_direction_and_brakes_near_goal(self):
        component = lambda d, v: float(self.reward(distance=d, speed=v)[1]['reward_components'][1])
        self.assertGreater(component(1., .6), component(1., 0.))
        self.assertGreater(component(1., 0.), component(1., -.6))
        self.assertGreater(component(.1, .1), component(.1, .6))
        self.assertGreater(component(0., 0.), component(0., .3))
        self.assertGreater(component(0., 0.), component(0., -.3))

    def test_swing_and_payload_tilt_reduce_stability_reward(self):
        stable = float(self.reward()[1]['reward_components'][2])
        spinning = self.reward(qvel=jnp.zeros(18).at[17].set(2.))[1]
        angle = np.deg2rad(30.)
        tilted = self.pose.at[17:21].set(jnp.array([np.cos(angle/2),np.sin(angle/2),0.,0.]))
        self.assertLess(float(spinning['reward_components'][2]), stable)
        self.assertLess(float(self.reward(qpos=tilted)[1]['reward_components'][2]), stable)

    def test_outcomes_replace_dense_reward_and_failure_has_precedence(self):
        for kwargs, expected in ((dict(distance=0., held=49), 80.),
                                 (dict(distance=0., held=49, crash=True), -5.),
                                 (dict(invalid=True), -5.), (dict(steps=999), 0.)):
            reward, info = self.reward(**kwargs)
            self.assertEqual(float(reward), expected)
            self.assertEqual(float(info['reward_components'][:3].sum()), 0.)
            self.assertEqual(float(info['reward_components'].sum()), float(reward))
        reward, info = self.reward(distance=0., held=48)
        self.assertFalse(bool(info['success']))
        self.assertGreater(float(reward), 0.)

    def test_bounded_dense_rewards_cannot_outpay_delayed_success(self):
        r = self.cfg['reward']
        maximum = (r['position']+r['velocity']+r['stability'])/self.cfg['physics']['control_hz']
        gamma = self.cfg['mappo']['gamma']
        for delay in (1, 50, 500, 1000):
            delayed = maximum*(1-gamma**delay)/(1-gamma)+gamma**delay*r['success']
            self.assertLess(delayed, r['success'])
        for d in (0., .2, 1., 5.):
            for v in (-2., 0., .6, 3.):
                reward, info = self.reward(distance=d, speed=v)
                self.assertTrue(0. <= float(reward) <= maximum+1e-7)
                self.assertAlmostEqual(float(info['reward_components'].sum()), float(reward))
        invalid = deepcopy(self.cfg)
        invalid['reward']['success'] = 5.
        with self.assertRaisesRegex(ValueError, 'delaying success'):
            validate_config(invalid)

    def test_full_random_goals_from_first_reset_and_original_success_hold(self):
        self.assertNotIn('curriculum', self.cfg)
        for steps in (0, 1_000_000, 10_000_000):
            self.assertEqual(goal_fraction(self.cfg, steps), 1.)
        self.assertEqual(self.cfg['task']['success_hold_seconds'], 1.)
        env = MAPPOEnv(self.cfg)
        keys = jax.random.split(jax.random.PRNGKey(7), 8)
        training = env.reset_training(keys, goal_fraction(self.cfg, 0))
        evaluation = env.reset(keys)
        np.testing.assert_array_equal(training.goal, evaluation.goal)
        self.assertTrue(np.all(np.linalg.norm(training.goal-training.data.qpos[:,14:17], axis=-1) > 0))
        self.assertEqual(env.actor_obs(training).shape, (8, 2, 25))


class SimpleRewardV2Contracts(SimpleRewardContracts):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(TRAIN_CONFIG.with_name('config_simple_v2.toml'))
        cls.pose = jnp.asarray(build_model(cls.cfg).initial_qpos, dtype=jnp.float32)
        cls.zero = jnp.zeros((2, 3))

    def test_near_goal_position_discrimination_is_stronger(self):
        old = load_config(SIMPLE_CONFIG)
        component = lambda d, cfg: float(self.reward(distance=d, cfg=cfg)[1]['reward_components'][0])
        # Distinguish stopping at 0.6 m from entering the 0.15 m success radius.
        self.assertGreater(component(.15, self.cfg)-component(.6, self.cfg),
                           component(.15, old)-component(.6, old))
        self.assertAlmostEqual(component(0., self.cfg), component(0., old))

    def test_opposing_drone_velocities_no_longer_receive_maximum_reward(self):
        resting, resting_info = self.reward(distance=0.)
        opposite = jnp.zeros(18).at[1].set(1.).at[7].set(-1.)
        moving, moving_info = self.reward(distance=0., qvel=opposite)
        self.assertEqual(int(resting_info['held']), 1)
        self.assertEqual(int(moving_info['held']), 0)
        self.assertLess(float(moving), float(resting))
        old = load_config(SIMPLE_CONFIG)
        # Document the old counterexample so checkpoint reward compatibility is covered.
        self.assertEqual(float(self.reward(distance=0., cfg=old)[0]),
                         float(self.reward(distance=0., qvel=opposite, cfg=old)[0]))

    def test_joint_velocity_prefers_correct_direction_and_is_symmetric(self):
        component = lambda vel: float(self.reward(qvel=vel)[1]['reward_components'][1])
        forward = jnp.zeros((3, 6)).at[:, 0].set(.6)
        self.assertGreater(component(forward.reshape(-1)), component(jnp.zeros(18)))
        self.assertGreater(component(jnp.zeros(18)), component(-forward.reshape(-1)))
        mixed = forward.at[0, 1].set(.3).at[1, 2].set(-.2)
        self.assertAlmostEqual(component(mixed.reshape(-1)), component(mixed[jnp.array([1,0,2])].reshape(-1)))

    def test_new_parameters_validate_and_zero_options_restore_old_reward(self):
        for key, value in [('near_position_fraction', 1.1), ('near_distance_scale', 0.),
                           ('drone_velocity_weight', -1.), ('drone_velocity_weight', float('nan'))]:
            cfg = deepcopy(self.cfg)
            cfg['reward'][key] = value
            with self.assertRaises(ValueError):
                validate_config(cfg)
        cfg = deepcopy(self.cfg)
        del cfg['reward']['near_distance_scale']
        with self.assertRaises(ValueError):
            validate_config(cfg)
        cfg['reward'].update(near_position_fraction=0., drone_velocity_weight=0.)
        validate_config(cfg)
        old = load_config(SIMPLE_CONFIG)
        for d in (0., .15, .6, 2.):
            for v in (-.5, 0., .6):
                np.testing.assert_array_equal(self.reward(distance=d, speed=v, cfg=cfg)[1]['reward_components'],
                                              self.reward(distance=d, speed=v, cfg=old)[1]['reward_components'])


if __name__ == '__main__':
    unittest.main()
