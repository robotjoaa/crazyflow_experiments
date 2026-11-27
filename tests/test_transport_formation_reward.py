"""Formation incentives and braking without extra actor observations."""

from copy import deepcopy
import unittest

import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.cooperative_transport.model import build_model, load_config
from crazyflow_experiments.cooperative_transport.task import reward_and_done, validate_config
from crazyflow_experiments.cooperative_transport.train import TRAIN_CONFIG


class FormationRewardContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(TRAIN_CONFIG.with_name('config_simple_v4.toml'))
        cls.pose = jnp.asarray(build_model(cls.cfg).initial_qpos, dtype=jnp.float32)

    def reward(self, pose=None, cfg=None, **overrides):
        pose = self.pose if pose is None else pose
        args = dict(previous_qpos=pose, qpos=pose, qvel=jnp.zeros(18), goal=pose[14:17],
                    action=jnp.zeros((2,3)), last_action=jnp.zeros((2,3)), held=0, steps=0,
                    crash=False, invalid=False, cfg=cfg or self.cfg)
        args.update(overrides)
        return reward_and_done(**args)

    def pose_with_spacing(self, spacing, angle=0.):
        pose = self.pose.reshape(3,7)
        centre = pose[:2,:3].mean(0)
        delta = jnp.array([jnp.cos(angle),jnp.sin(angle),0.])*spacing/2
        return pose.at[0,:3].set(centre-delta).at[1,:3].set(centre+delta).reshape(21)

    def test_resting_wide_formation_is_less_rewarding_even_with_stable_payload(self):
        good, info = self.reward(self.pose_with_spacing(.3))
        for spacing in (.18, .45, .7):
            reward, changed = self.reward(self.pose_with_spacing(spacing))
            self.assertLess(float(reward), float(good))
            np.testing.assert_array_equal(changed['reward_components'][:5], info['reward_components'][:5])
            self.assertLess(float(changed['reward_components'][5]), 0.)
        self.assertGreater(float(self.reward(self.pose_with_spacing(.45))[0]),
                           float(self.reward(self.pose_with_spacing(.7))[0]))

    def test_formation_is_symmetric_direction_free_and_prefers_same_height(self):
        pose = self.pose_with_spacing(.4).reshape(3,7)
        reward, _ = self.reward(pose.reshape(21))
        swapped = pose[jnp.array([1,0,2])].reshape(21)
        self.assertAlmostEqual(float(self.reward(swapped)[0]), float(reward), places=6)
        rotated = self.pose_with_spacing(.4, .7)
        self.assertAlmostEqual(float(self.reward(rotated)[0]), float(reward), places=6)
        tilted_pair = pose.at[0,2].add(.1).at[1,2].add(-.1).reshape(21)
        self.assertLess(float(self.reward(tilted_pair)[0]), float(reward))

    def test_reference_motion_at_success_boundary_has_speed_margin(self):
        goal = self.pose[14:17]+jnp.array([.15,0.,0.])
        component = lambda speed: float(self.reward(goal=goal,
            qvel=jnp.zeros((3,6)).at[:,0].set(speed).reshape(18))[1]['reward_components'][1])
        self.assertGreater(component(.075), component(.15))
        self.assertGreater(component(0.), component(.22))
        _, info = self.reward(goal=goal, qvel=jnp.zeros((3,6)).at[:,0].set(.075).reshape(18))
        self.assertLess(float(info['speed']), self.cfg['task']['success_speed'])
        self.assertLess(float(info['drone_speed']), self.cfg['task']['success_drone_speed'])

    def test_terminal_rewards_and_component_sum(self):
        for args, expected in [(dict(held=49),80.), (dict(held=49,crash=True),-30.),
                               (dict(invalid=True),-30.), (dict(steps=999),0.)]:
            reward, info = self.reward(**args)
            self.assertEqual(float(reward),expected)
            np.testing.assert_array_equal(info['reward_components'], [0.,0.,0.,expected,0.,0.])
        for spacing in (.18,.3,.7,1.):
            reward, info = self.reward(self.pose_with_spacing(spacing))
            self.assertAlmostEqual(float(info['reward_components'].sum()),float(reward))
            self.assertGreaterEqual(float(reward),-.03-1e-7)
            self.assertLessEqual(float(reward),.045+1e-7)

    def test_cost_bounds_validate_and_do_not_reward_early_failure(self):
        validate_config(self.cfg)
        for changes in [dict(formation_scale=0.),dict(formation_scale=float('nan')),
                        dict(formation_cost=-1.),dict(failure=-20.)]:
            cfg=deepcopy(self.cfg);cfg['reward'].update(changes)
            with self.assertRaises(ValueError):validate_config(cfg)
        cfg=deepcopy(self.cfg);del cfg['reward']['formation_scale']
        with self.assertRaises(ValueError):validate_config(cfg)
        gamma=self.cfg['mappo']['gamma']
        for n in (1,50,500,999):
            worst=-.03*(1-gamma**n)/(1-gamma)+gamma**n*(-30.)
            self.assertGreaterEqual(worst,-30.-1e-9)
            self.assertLess(.045*(1-gamma**n)/(1-gamma)+gamma**n*80.,80.)

    def test_disabled_formation_preserves_previous_reward(self):
        old=load_config(TRAIN_CONFIG.with_name('config_simple_v3.toml'))
        cfg=deepcopy(old);cfg['reward']['formation_cost']=0.
        validate_config(cfg)
        for pose in (self.pose,self.pose_with_spacing(.7)):
            reward, info=self.reward(pose,cfg=cfg)
            before, original=self.reward(pose,cfg=old)
            self.assertEqual(float(reward),float(before))
            np.testing.assert_array_equal(info['reward_components'][:5],original['reward_components'])
            self.assertEqual(float(info['reward_components'][5]),0.)


if __name__=='__main__':
    unittest.main()
