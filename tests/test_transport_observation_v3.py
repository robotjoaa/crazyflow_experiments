"""Acceleration-free actor contract, checkpoint separation and an actual PPO update."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.cooperative_transport.mappo import (
    make_agent, make_iteration, mean_action, validate_policy_transfer)
from crazyflow_experiments.cooperative_transport.model import load_config
from crazyflow_experiments.cooperative_transport.rl_env import MAPPOEnv
from crazyflow_experiments.cooperative_transport.task import actor_dim, actor_observation
from crazyflow_experiments.cooperative_transport.train import TRAIN_CONFIG, save_checkpoint, load_checkpoint


class ObservationV3Contracts(unittest.TestCase):
    def test_default_input_order_and_independence_from_excluded_signals(self):
        cfg = load_config(TRAIN_CONFIG)
        self.assertEqual(actor_dim(cfg), 18)
        qpos = jnp.array([[1., 2., 3., 1., 0., 0., 0.],
                         [-2., 4., 5., 1., 0., 0., 0.],
                         [0., 0., 1., 1., 0., 0., 0.]]).reshape(21)
        qvel = jnp.arange(18, dtype=jnp.float32)
        goal = jnp.array([4., 5., 6.])
        obs = actor_observation(qpos, qvel, goal, jnp.zeros((2, 3)), cfg=cfg)
        np.testing.assert_array_equal(obs[0], [3.,3.,3.,0.,1.,2.,0.,0.,0.,1.,3.,4.,5.,-3.,2.,2.,1.,0.])
        np.testing.assert_array_equal(obs[:, -2:], np.eye(2))
        changed = actor_observation(qpos, qvel, goal, jnp.ones((2, 3)), cfg=cfg,
                                    acceleration=jnp.full((2, 3), jnp.nan))
        np.testing.assert_array_equal(obs, changed)
        shift = jnp.array([40., -20., 30.])
        moved = qpos.reshape(3, 7).at[:, :3].add(shift).reshape(21)
        np.testing.assert_array_equal(obs, actor_observation(moved, qvel, goal+shift,
                                                           jnp.zeros((2, 3)), cfg=cfg))

    def test_real_ppo_update_never_computes_acceleration_and_checkpoint_roundtrips(self):
        cfg = load_config(TRAIN_CONFIG)
        cfg['mappo'].update(num_envs=2, num_steps=4, num_minibatches=2,
                            update_epochs=1, total_timesteps=8)
        env = MAPPOEnv(cfg)
        state = env.reset(jax.random.split(jax.random.PRNGKey(20), 2))
        self.assertIsNone(state.acceleration)
        self.assertEqual(env.actor_obs(state).shape, (2, 2, 18))
        agent = make_agent(cfg, jax.random.PRNGKey(21))
        self.assertEqual(agent.actor.params['params']['input_norm']['scale'].shape, (18,))
        self.assertEqual(agent.critic.params['params']['input_norm']['scale'].shape, (52,))
        with patch('crazyflow_experiments.cooperative_transport.rl_env.body_linear_acceleration',
                   side_effect=AssertionError('V3 must not compute acceleration')):
            (next_state, trained, _), stats = make_iteration(env, cfg)(state, agent, jax.random.PRNGKey(22))
            jax.block_until_ready(stats)
            terminal = next_state.replace(steps=jnp.full((2,), 999, dtype=jnp.int32))
            reset, info = env.step(terminal, mean_action(trained, env.actor_obs(terminal)))
            self.assertTrue(np.all(info['done']))
        self.assertIsNone(next_state.acceleration)
        self.assertIsNone(reset.acceleration)
        self.assertTrue(np.isfinite(stats).all())
        self.assertEqual(int(trained.actor.step), 2)
        self.assertEqual(int(trained.critic.step), 2)
        self.assertFalse(np.array_equal(agent.actor.params['params']['Dense_2']['kernel'],
                                         trained.actor.params['params']['Dense_2']['kernel']))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'policy.ckpt'
            save_checkpoint(path, cfg, trained, 8)
            restored_cfg, restored = load_checkpoint(path)
            self.assertEqual(actor_dim(restored_cfg), 18)
            obs = env.actor_obs(next_state)
            np.testing.assert_array_equal(mean_action(trained, obs), mean_action(restored, obs))

    def test_other_observation_checkpoints_cannot_be_initialized_as_v3(self):
        cfg = load_config(TRAIN_CONFIG)
        for name in ['config_actor21_layernorm.toml', 'config_simple_success120_256relu.toml']:
            old = load_config(TRAIN_CONFIG.with_name(name))
            with self.assertRaisesRegex(ValueError, 'observation version'):
                validate_policy_transfer(old, cfg)


if __name__ == '__main__':
    unittest.main()
