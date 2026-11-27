"""Promotion safeguards, checkpoint continuation and stable-hold shaping."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.cooperative_transport.curriculum import Progress
from crazyflow_experiments.cooperative_transport.mappo import make_agent, mean_action
from crazyflow_experiments.cooperative_transport.model import load_config, build_model
from crazyflow_experiments.cooperative_transport.task import reward_and_done, validate_config
from crazyflow_experiments.cooperative_transport.train import (TRAIN_CONFIG, read_checkpoint,
                                                              load_checkpoint, save_checkpoint)


class TrainingContracts(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(TRAIN_CONFIG.with_name('config_curriculum.toml'))

    def report(self, fraction=0., success=1., crash=0., invalid=0.):
        return dict(evaluation_goal_fraction=fraction, episodes=64, success_rate=success,
                    crash_rate=crash, invalid_rate=invalid)

    def test_gate_requires_minimum_training_and_consecutive_passes(self):
        progress = Progress()
        self.assertFalse(progress.observe(self.cfg, self.report(), 25))
        self.assertFalse(progress.observe(self.cfg, self.report(), 50))
        self.assertFalse(progress.observe(self.cfg, self.report(success=.5), 75))
        self.assertEqual(progress.consecutive_passes, 0)
        self.assertFalse(progress.observe(self.cfg, self.report(), 100))
        self.assertTrue(progress.observe(self.cfg, self.report(), 125))
        self.assertEqual(progress.fraction(self.cfg), .1)
        self.assertEqual(progress.stage_start_update, 125)

    def test_no_promotion_for_crashes_invalids_or_wrong_evaluation_range(self):
        for report in (self.report(success=.7), self.report(crash=.1), self.report(invalid=.01),
                       self.report(success=float('nan'))):
            p = Progress()
            for update in (100, 125, 150):
                self.assertFalse(p.observe(self.cfg, report, update))
            self.assertEqual(p.stage, 0)
        with self.assertRaisesRegex(ValueError, 'different goal range'):
            Progress().observe(self.cfg, self.report(fraction=1.), 100)

    def test_final_stage_completion_has_no_out_of_range_promotion(self):
        p = Progress(stage=5)
        self.assertFalse(p.observe(self.cfg, self.report(fraction=1.), 100))
        self.assertFalse(p.observe(self.cfg, self.report(fraction=1.), 125))
        self.assertTrue(p.completed)
        self.assertEqual(p.fraction(self.cfg), 1.)

    def test_invalid_curriculum_configuration_is_rejected(self):
        for key, val in [('goal_fractions', [0., .5, .4, 1.]), ('required_passes', 0),
                         ('hover_hold_seconds', 30.), ('success_threshold', 1.1)]:
            cfg = deepcopy(self.cfg)
            cfg['curriculum'][key] = val
            with self.assertRaises(ValueError):
                validate_config(cfg)

    def test_checkpoint_restores_optimizer_and_produces_same_next_update(self):
        agent = make_agent(self.cfg, jax.random.PRNGKey(1))
        gradients = jax.tree.map(lambda x: jnp.ones_like(x)*.1, agent.actor.params)
        agent = agent.replace(actor=agent.actor.apply_gradients(grads=gradients))
        progress = Progress(stage=2, consecutive_passes=1, evaluations=8)
        with TemporaryDirectory() as temp:
            path = Path(temp)/'policy.ckpt'
            save_checkpoint(path, self.cfg, agent, 16384, dict(curriculum=progress.state_dict(), key=np.array([1, 2])))
            saved = read_checkpoint(path)
            restored = serialization.from_state_dict(make_agent(self.cfg, jax.random.PRNGKey(2)), saved['training']['agent'])
            self.assertEqual(saved['training']['curriculum'], progress.state_dict())
            np.testing.assert_array_equal(saved['training']['key'], [1, 2])
            expected = agent.actor.apply_gradients(grads=gradients)
            actual = restored.actor.apply_gradients(grads=gradients)
            for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual)):
                np.testing.assert_array_equal(a, b)
            # Evaluation/video API remains compatible with old weights-only files.
            save_checkpoint(path, self.cfg, agent, 16384)
            _, loaded = load_checkpoint(path)
            np.testing.assert_array_equal(mean_action(agent, jnp.zeros((2, 25))),
                                          mean_action(loaded, jnp.zeros((2, 25))))

    def test_relu_network_checkpoint_preserves_actor_and_critic_predictions(self):
        cfg = load_config(TRAIN_CONFIG.with_name('config_simple_success120_256relu.toml'))
        validate_config(cfg)
        agent = make_agent(cfg, jax.random.PRNGKey(3))
        obs = jax.random.normal(jax.random.PRNGKey(4), (4, 2, 25))
        central = jax.random.normal(jax.random.PRNGKey(5), (4, 52))
        self.assertEqual(agent.actor.params['params']['Dense_1']['kernel'].shape, (256, 256))
        self.assertEqual(agent.critic.params['params']['Dense_1']['kernel'].shape, (256, 256))
        # Check that the selected activation affects both networks, even with
        # identical weights, rather than merely being saved as unused metadata.
        tanh_cfg = deepcopy(cfg)
        tanh_cfg['mappo']['activation'] = 'tanh'
        tanh_agent = make_agent(tanh_cfg, jax.random.PRNGKey(3))
        self.assertFalse(np.allclose(mean_action(agent, obs), mean_action(tanh_agent, obs)))
        value = agent.critic.apply_fn(agent.critic.params, central)
        self.assertFalse(np.allclose(value, tanh_agent.critic.apply_fn(tanh_agent.critic.params, central)))
        with TemporaryDirectory() as temp:
            path = Path(temp)/'relu.ckpt'
            save_checkpoint(path, cfg, agent, 0)
            loaded_cfg, loaded = load_checkpoint(path)
            self.assertEqual(loaded_cfg['mappo']['activation'], 'relu')
            np.testing.assert_array_equal(mean_action(agent, obs), mean_action(loaded, obs))
            np.testing.assert_array_equal(value, loaded.critic.apply_fn(loaded.critic.params, central))

    def test_legacy_activation_defaults_to_tanh_and_rejects_unknown(self):
        cfg = deepcopy(self.cfg)
        cfg['mappo'].pop('activation', None)
        legacy = make_agent(cfg, jax.random.PRNGKey(6))
        cfg['mappo']['activation'] = 'tanh'
        explicit = make_agent(cfg, jax.random.PRNGKey(6))
        obs = jax.random.normal(jax.random.PRNGKey(7), (2, 25))
        central = jax.random.normal(jax.random.PRNGKey(8), (52,))
        np.testing.assert_array_equal(mean_action(legacy, obs), mean_action(explicit, obs))
        np.testing.assert_array_equal(legacy.critic.apply_fn(legacy.critic.params, central),
                                      explicit.critic.apply_fn(explicit.critic.params, central))
        cfg['mappo']['activation'] = 'relU'
        with self.assertRaisesRegex(ValueError, 'activation'):
            validate_config(cfg)

    def test_hover_hold_and_shaping_terminal_cancellation(self):
        cfg = self.cfg
        pose = jnp.asarray(build_model(cfg).initial_qpos, dtype=jnp.float32)
        action = jnp.zeros((2, 3))
        args = dict(previous_qpos=pose, qpos=pose, qvel=jnp.zeros(18), goal=pose[14:17],
                    action=action, last_action=action, steps=0, crash=False, invalid=False,
                    cfg=cfg, hold_seconds=3.)
        _, info = reward_and_done(held=49, **args)
        self.assertFalse(bool(info['success']))
        self.assertGreater(float(info['hold_shaping']), 0.)
        _, info = reward_and_done(held=149, **args)
        self.assertTrue(bool(info['success']))
        # Discounted shaping is zero over a complete stable trajectory starting
        # from held=0, including the terminal correction. No extra objective bonus.
        discounted = 0.
        for i in range(150):
            _, info = reward_and_done(held=i, **args)
            discounted += cfg['mappo']['gamma']**i*float(info['hold_shaping'])
        self.assertAlmostEqual(discounted, 0., places=4)
        # Losing stability erases the accumulated hold potential.
        args['qvel'] = jnp.zeros(18).at[12].set(1.)
        _, info = reward_and_done(held=100, **args)
        self.assertEqual(int(info['held']), 0)
        self.assertLess(float(info['hold_shaping']), -13.)


if __name__ == '__main__':
    unittest.main()
