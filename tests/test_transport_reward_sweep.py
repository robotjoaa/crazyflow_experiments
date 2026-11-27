"""Reward sweep contracts without simulator stepping or GPU allocation."""

from copy import deepcopy
import math
from pathlib import Path
import tomllib
import unittest

import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.cooperative_transport.task import (
    formation_rotation_speed, maximum_stability_reward, reward_and_done,
    transport_stability_reward, validate_config, velocity_tracking_error,
)


class RewardSweepContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = Path(__file__).parents[1]/'crazyflow_experiments/cooperative_transport/config_actor18_layernorm.toml'
        cls.cfg = tomllib.loads(config.read_text())
        cls.cfg['reward']['success'] = 120.
        cls.pos = jnp.array([[-.15, 0., 1.35], [.15, 0., 1.35], [0., 0., 1.]])
        cls.vel = jnp.array([[.6, .2, 0.], [.6, -.2, 0.], [.6, 0., 0.]])

    def test_default_velocity_exactly_preserves_old_formula(self):
        ref = jnp.array([.6, 0., 0.])
        for weight in (0., .3, 1., 2.):
            old = jnp.sum((self.vel[2]-ref)**2)
            if weight:
                old = (old+weight*jnp.sum((self.vel[:2]-ref)**2))/(1+2*weight)
            np.testing.assert_array_equal(velocity_tracking_error(self.vel, ref, weight), old)

    def test_sync_changes_disagreement_not_shared_translation(self):
        ref = jnp.array([.6, 0., 0.])
        shared = jnp.broadcast_to(jnp.array([.3, .1, .2]), (3, 3))
        self.assertAlmostEqual(float(velocity_tracking_error(shared, ref, 1., 1.)),
                               float(velocity_tracking_error(shared, ref, 1., 4.)), places=6)
        self.assertGreater(float(velocity_tracking_error(self.vel, ref, 1., 4.)),
                           float(velocity_tracking_error(self.vel, ref, 1., 1.)))
        np.testing.assert_allclose(velocity_tracking_error(self.vel+2., ref+2., 1., 4.),
                                   velocity_tracking_error(self.vel, ref, 1., 4.), rtol=1e-5)
        np.testing.assert_allclose(velocity_tracking_error(self.vel[jnp.array([1,0,2])], ref, .3, 4.),
                                   velocity_tracking_error(self.vel, ref, .3, 4.), rtol=1e-5)

    def test_formation_rotation_ignores_radial_motion_and_shared_translation(self):
        radial = jnp.array([[-.2, 0., 0.], [.2, 0., 0.], [0., 0., 0.]])
        self.assertEqual(float(formation_rotation_speed(self.pos, radial)), 0.)
        angular = float(formation_rotation_speed(self.pos, self.vel))
        self.assertAlmostEqual(angular, .4/.3, places=5)
        self.assertAlmostEqual(float(formation_rotation_speed(self.pos+2., self.vel+3.)), angular, places=5)
        swap = jnp.array([1, 0, 2])
        self.assertAlmostEqual(float(formation_rotation_speed(self.pos[swap], self.vel[swap])), angular)
        self.assertTrue(np.isfinite(float(formation_rotation_speed(jnp.zeros((3,3)), self.vel))))

    def test_optional_stability_is_bounded_and_gap_has_deadband(self):
        reward = dict(self.cfg['reward'], separation_stability=.4,
                      separation_limit=.4, separation_scale=.15,
                      formation_rotation_stability=.4, formation_rotation_scale=.5)
        zero = jnp.zeros_like(self.vel)
        stable = transport_stability_reward(self.pos, zero, 0., 0., reward)
        self.assertAlmostEqual(float(stable), maximum_stability_reward(reward), places=6)
        close = self.pos.at[0,0].set(-.18).at[1,0].set(.18)
        wide = self.pos.at[0,0].set(-.35).at[1,0].set(.35)
        self.assertAlmostEqual(float(transport_stability_reward(close, zero, 0., 0., reward)), float(stable))
        self.assertLess(float(transport_stability_reward(wide, zero, 0., 0., reward)), float(stable))
        self.assertLess(float(transport_stability_reward(self.pos, self.vel, 0., 0., reward)), float(stable))
        for tilt, omega in ((0., 0.), (.2, 1.), (1., 5.)):
            value = float(transport_stability_reward(wide, self.vel, tilt, omega, reward))
            self.assertGreaterEqual(value, 0.)
            self.assertLessEqual(value, maximum_stability_reward(reward))

    def test_payload_split_has_independent_tilt_and_rotation_terms(self):
        reward = dict(self.cfg['reward'], payload_tilt_weight=.2, payload_rotation_weight=.4)
        zero = jnp.zeros_like(self.vel)
        value = transport_stability_reward(self.pos, zero, math.radians(reward['tilt_scale_degrees']),
                                            reward['angular_speed_scale'], reward)
        self.assertAlmostEqual(float(value), .3, places=6)
        self.assertAlmostEqual(maximum_stability_reward(reward), .6)
        original = self.cfg['reward']
        old = original['stability']/(1+(.1/math.radians(original['tilt_scale_degrees']))**2
                                      +(.2/original['angular_speed_scale'])**2)
        self.assertAlmostEqual(float(transport_stability_reward(self.pos, zero, .1, .2, original)), old)

    def test_new_bonus_ceiling_and_scale_validation(self):
        cfg = deepcopy(self.cfg)
        cfg['reward'].update(separation_stability=.4, separation_limit=.4, separation_scale=.15,
                             formation_rotation_stability=.4, formation_rotation_scale=.5,
                             velocity_sync_weight=2.)
        validate_config(cfg)
        maximum = (cfg['reward']['position']+cfg['reward']['velocity']+
                   maximum_stability_reward(cfg['reward']))/cfg['physics']['control_hz']
        self.assertLess(maximum/(1-cfg['mappo']['gamma']), 120.)
        cfg['reward']['success'] = 80.
        with self.assertRaisesRegex(ValueError, 'delaying success'):
            validate_config(cfg)
        for key, value in [('separation_scale', 0.), ('separation_limit', .1),
                           ('formation_rotation_scale', 0.), ('velocity_sync_weight', -1.)]:
            invalid = deepcopy(self.cfg)
            invalid['reward'].update(separation_stability=.1, separation_limit=.4, separation_scale=.15,
                                      formation_rotation_stability=.1, formation_rotation_scale=.5)
            invalid['reward'][key] = value
            with self.assertRaises(ValueError):
                validate_config(invalid)
        split = deepcopy(self.cfg)
        split['reward'].update(payload_tilt_weight=2., payload_rotation_weight=2.)
        with self.assertRaisesRegex(ValueError, 'delaying success'):
            validate_config(split)

    def test_integration_components_and_terminal_precedence_unchanged(self):
        cfg = deepcopy(self.cfg)
        cfg['reward'].update(velocity_sync_weight=2., separation_stability=.4,
                             separation_limit=.4, separation_scale=.15)
        pose = jnp.concatenate((self.pos, jnp.tile(jnp.array([1.,0.,0.,0.]), (3,1))), axis=-1).reshape(-1)
        qvel = jnp.concatenate((self.vel, jnp.zeros((3,3))), axis=-1).reshape(-1)
        kwargs = dict(previous_qpos=pose, qpos=pose, qvel=qvel, goal=self.pos[2],
                      action=jnp.zeros((2,3)), last_action=jnp.zeros((2,3)), held=0,
                      steps=0, crash=False, invalid=False, cfg=cfg)
        reward, info = reward_and_done(**kwargs)
        self.assertEqual(info['reward_components'].shape, (4,))
        self.assertAlmostEqual(float(info['reward_components'].sum()), float(reward))
        kwargs['held'] = 49
        reward, info = reward_and_done(**kwargs)
        self.assertEqual(float(reward), 120.)
        np.testing.assert_array_equal(info['reward_components'], [0.,0.,0.,120.])
        kwargs['crash'] = True
        self.assertEqual(float(reward_and_done(**kwargs)[0]), cfg['reward']['failure'])

    def test_default_full_reward_is_bitwise_historical(self):
        cfg = deepcopy(self.cfg)
        r = cfg['reward']
        pose = jnp.concatenate((self.pos, jnp.tile(jnp.array([1.,0.,0.,0.]), (3,1))), axis=-1).reshape(-1)
        qvel = jnp.concatenate((self.vel, jnp.zeros((3,3))), axis=-1).reshape(-1)
        for distance in (.2, 1., 3.):
            goal = self.pos[2]+jnp.array([distance, 0., 0.])
            reward, info = reward_and_done(pose, pose, qvel, goal, jnp.zeros((2,3)),
                                           jnp.zeros((2,3)), 0, 0, False, False, cfg)
            error = goal-self.pos[2]
            ref = error*jnp.minimum(r['reference_gain'], r['reference_speed']/jnp.maximum(info['distance'], 1e-6))
            velocity_error = jnp.sum((self.vel[2]-ref)**2)
            weight = r.get('drone_velocity_weight', 0.)
            if weight:
                velocity_error = (velocity_error+weight*jnp.sum((self.vel[:2]-ref)**2))/(1+2*weight)
            original = jnp.stack((r['position']/(1+(info['distance']/r['distance_scale'])**2),
                                  r['velocity']/(1+velocity_error/r['speed_scale']**2),
                                  r['stability']/(1+(info['tilt']/math.radians(r['tilt_scale_degrees']))**2
                                                  +(info['angular_speed']/r['angular_speed_scale'])**2)))/cfg['physics']['control_hz']
            np.testing.assert_array_equal(info['reward_components'][:3], original)
            np.testing.assert_array_equal(reward, original.sum())


if __name__ == '__main__':
    unittest.main()
