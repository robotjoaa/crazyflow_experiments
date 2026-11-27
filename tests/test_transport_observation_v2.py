"""Physical-unit observations, omitted signals, normalization and checkpoint contracts."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.cooperative_transport.mappo import (
    make_agent, mean_action, validate_policy_transfer)
from crazyflow_experiments.cooperative_transport.model import CONFIG, load_config
from crazyflow_experiments.cooperative_transport.rl_env import MAPPOEnv
from crazyflow_experiments.cooperative_transport.task import (
    actor_dim, actor_observation, body_linear_acceleration, critic_observation, validate_config)
from crazyflow_experiments.cooperative_transport.train import load_checkpoint, save_checkpoint


class ObservationV2Contracts(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(CONFIG.with_name('config_actor21_layernorm.toml'))
        self.pose = jnp.array([[1., 2., 3., 1., 0., 0., 0.],
                               [-2., 4., 5., 1., 0., 0., 0.],
                               [0., 0., 1., 1., 0., 0., 0.]]).reshape(21)
        self.vel = jnp.array([[20., 2., 3., 4., 5., 6.],
                              [7., 8., 9., 10., 11., 12.], [0.]*6]).reshape(18)
        self.goal = jnp.array([4., 5., 6.])
        self.acc = jnp.array([[101., 102., 103.], [104., 105., 106.]])
        self.action = jnp.zeros((2, 3))

    def obs(self, **changes):
        args = dict(qpos=self.pose, qvel=self.vel, goal=self.goal,
                    last_action=self.action, cfg=self.cfg, acceleration=self.acc)
        args.update(changes)
        return actor_observation(**args)

    def test_exact_order_physical_units_and_id(self):
        expected = [[3., 3., 3., 20., 2., 3., 0., 0., 0., 1., 4., 5., 6.,
                     101., 102., 103., -3., 2., 2., 1., 0.],
                    [6., 1., 1., 7., 8., 9., 0., 0., 0., 1., 10., 11., 12.,
                     104., 105., 106., 3., -2., -2., 0., 1.]]
        np.testing.assert_array_equal(self.obs(), expected)
        self.assertEqual(actor_dim(self.cfg), 21)
        batched = self.obs(qpos=jnp.stack([self.pose]*3), qvel=jnp.stack([self.vel]*3),
                           goal=jnp.stack([self.goal]*3), acceleration=jnp.stack([self.acc]*3))
        np.testing.assert_array_equal(batched, np.broadcast_to(expected, (3, 2, 21)))

    def test_absolute_origin_payload_actions_and_teammate_velocity_are_hidden(self):
        shift = jnp.array([30., -12., 8.])
        translated = self.pose.reshape(3, 7).at[:, :3].add(shift).reshape(21)
        np.testing.assert_array_equal(self.obs(), self.obs(qpos=translated, goal=self.goal+shift))
        payload = self.pose.at[14:17].set(jnp.array([80., 90., 100.]))
        np.testing.assert_array_equal(self.obs(), self.obs(qpos=payload, qvel=self.vel.at[12:].set(50.)))
        np.testing.assert_array_equal(self.obs(), self.obs(last_action=jnp.ones((2, 3))))
        np.testing.assert_array_equal(self.obs()[0], self.obs(qvel=self.vel.at[6:9].set(999.))[0])

    def test_acceleration_is_velocity_difference_in_current_body_axes(self):
        # Heading +90 degrees: a world +x acceleration points along body -y.
        q = jnp.array([np.sqrt(.5), 0., 0., np.sqrt(.5)], dtype=jnp.float32)
        pose = self.pose.reshape(3, 7).at[:2, 3:].set(q).reshape(21)
        previous = jnp.zeros(18)
        current = previous.at[0].set(.04).at[6].set(.02)
        result = body_linear_acceleration(previous, current, pose, .02)
        np.testing.assert_allclose(result, [[0., -2., 0.], [0., -1., 0.]], atol=5e-7)
        np.testing.assert_allclose(body_linear_acceleration(current, current, pose, .02), 0.)

    def test_critic_uses_raw_units_and_legacy_observations_still_work(self):
        obs = critic_observation(self.pose, self.vel, self.goal, self.action,
                                 jnp.array(.012), jnp.array(.35), 100, 25, self.cfg)
        np.testing.assert_allclose(obs[-4:], [.012, .35, 18., .5])
        np.testing.assert_array_equal(obs[:3], [1., 2., 3.])
        np.testing.assert_array_equal(obs[7:10], [20., 2., 3.])
        legacy = actor_observation(self.pose, self.vel, self.goal, self.action)
        self.assertEqual(legacy.shape, (2, 25))
        np.testing.assert_allclose(legacy[0, :6], [.2, .4, .6, 10., 1., 1.5])

    def test_layernorm_gradients_checkpoint_and_incompatible_transfer(self):
        validate_config(self.cfg)
        agent = make_agent(self.cfg, jax.random.PRNGKey(9))
        self.assertEqual(agent.actor.params['params']['input_norm']['scale'].shape, (21,))
        self.assertEqual(agent.critic.params['params']['input_norm']['scale'].shape, (52,))
        for state in (agent.actor, agent.critic):
            self.assertEqual(state.params['params']['LayerNorm_0']['scale'].shape, (256,))
            self.assertEqual(state.params['params']['LayerNorm_1']['scale'].shape, (256,))
        obs = self.obs()
        def loss(params):
            mean, _ = agent.actor.apply_fn(params, obs)
            return jnp.square(mean-jnp.array([.2, -.1, .3])).mean()
        gradients = jax.grad(loss)(agent.actor.params)
        self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(gradients)))
        self.assertGreater(float(jnp.linalg.norm(gradients['params']['input_norm']['scale'])), 0.)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'policy.ckpt'
            save_checkpoint(path, self.cfg, agent, 0)
            cfg, restored = load_checkpoint(path)
            self.assertEqual(actor_dim(cfg), 21)
            np.testing.assert_array_equal(mean_action(agent, obs), mean_action(restored, obs))
        old = load_config(CONFIG.with_name('config_simple_success120_256relu.toml'))
        with self.assertRaisesRegex(ValueError, 'observation version'):
            validate_policy_transfer(old, self.cfg)
        validate_policy_transfer(self.cfg, deepcopy(self.cfg))
        invalid = deepcopy(self.cfg)
        invalid['mappo']['layer_norm'] = False
        with self.assertRaisesRegex(ValueError, 'LayerNorm|layer_norm'):
            validate_config(invalid)

    def test_mjx_step_acceleration_and_autoreset_do_not_leak_previous_episode(self):
        env = MAPPOEnv(self.cfg)
        state = env.reset(jax.random.split(jax.random.PRNGKey(17), 2))
        self.assertEqual(env.actor_obs(state).shape, (2, 2, 21))
        np.testing.assert_array_equal(state.acceleration, 0.)
        actions = jnp.tile(jnp.array([.01, -.02, .16]), (2, 2, 1))
        updated, info = env.step(state, actions)
        self.assertFalse(np.any(info['done']))
        expected = body_linear_acceleration(state.data.qvel, info['qvel'], info['qpos'], .02)
        np.testing.assert_allclose(updated.acceleration, expected, atol=1e-5)
        np.testing.assert_allclose(env.actor_obs(updated)[..., 13:16], expected, atol=1e-5)
        terminal = updated.replace(steps=jnp.full((2,), 999, dtype=jnp.int32))
        reset, info = env.step(terminal, actions)
        self.assertTrue(np.all(info['timeout']))
        np.testing.assert_array_equal(reset.acceleration, 0.)
        np.testing.assert_array_equal(env.actor_obs(reset)[..., 13:16], 0.)


if __name__ == '__main__':
    unittest.main()
