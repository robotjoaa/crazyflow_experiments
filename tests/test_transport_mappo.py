"""Task contracts, hidden-state isolation, domain constants and PPO boundaries."""

import unittest

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np

from crazyflow_experiments.cooperative_transport.mappo import generalized_advantage
from crazyflow_experiments.cooperative_transport.model import build_model, load_config
from crazyflow_experiments.cooperative_transport.rl_env import (AttitudeControl, DomainModels,
                                                               MAPPOEnv, native_randomized_model)
from crazyflow_experiments.cooperative_transport.task import (actor_observation, contact_or_outside,
    critic_observation, failure_flags, goal_fraction, reward_and_done)


class MAPPOContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.scene = build_model(cls.cfg)
        cls.qpos = jnp.asarray(cls.scene.initial_qpos, dtype=jnp.float32)
        cls.qvel = jnp.zeros(18)
        cls.goal = jnp.array([.5, .2, 1.])
        cls.action = jnp.zeros((2, 3))

    def test_actor_cannot_see_payload_and_is_permutation_equivariant(self):
        obs = actor_observation(self.qpos, self.qvel, self.goal, self.action)
        self.assertEqual(obs.shape, (2, 25))
        changed_qpos = self.qpos.at[14:].set(jnp.array([2., -1., .7, .5, .5, .5, .5]))
        changed_qvel = self.qvel.at[12:].set(jnp.arange(6)*.2)
        np.testing.assert_array_equal(obs, actor_observation(changed_qpos, changed_qvel, self.goal, self.action))
        swapped_qpos = self.qpos.reshape(3, 7)[jnp.array([1, 0, 2])].reshape(21)
        swapped_qvel = self.qvel.reshape(3, 6)[jnp.array([1, 0, 2])].reshape(18)
        np.testing.assert_allclose(obs[::-1], actor_observation(swapped_qpos, swapped_qvel, self.goal, self.action[::-1]))
        central = critic_observation(self.qpos, self.qvel, self.goal, self.action,
                                    jnp.array(.01), jnp.array(.35), 0, 0, self.cfg)
        changed = critic_observation(changed_qpos, changed_qvel, self.goal, self.action,
                                    jnp.array(.015), jnp.array(.4), 0, 0, self.cfg)
        self.assertEqual(central.shape, (52,))
        self.assertFalse(np.array_equal(central, changed))

    def test_dynamic_model_matches_all_native_constants(self):
        domains = DomainModels(self.scene)
        for mass, length in ((.006, .3), (.015, .4), (.01137, .3274)):
            actual = domains.model(mass, length)
            expected = mjx.put_model(native_randomized_model(self.scene, mass, length))
            for (pa, a), (pb, b) in zip(jax.tree_util.tree_flatten_with_path(actual)[0],
                                      jax.tree_util.tree_flatten_with_path(expected)[0]):
                with self.subTest(mass=mass, length=length, field=jax.tree_util.keystr(pa)):
                    np.testing.assert_allclose(a, b, atol=2e-5, rtol=3e-6)

    def test_reset_continuous_randomization_and_geometry(self):
        env = MAPPOEnv(self.cfg)
        state = env.reset(jax.random.split(jax.random.PRNGKey(7), 8))
        self.assertEqual(env.actor_obs(state).shape, (8, 2, 25))
        self.assertEqual(env.critic_obs(state).shape, (8, 52))
        self.assertTrue(np.all((state.mass >= .006) & (state.mass <= .015)))
        self.assertTrue(np.all((state.length >= .3) & (state.length <= .4)))
        self.assertEqual(len(np.unique(state.mass)), 8)
        for qpos, mass, length in zip(state.data.qpos, state.mass, state.length):
            m = native_randomized_model(self.scene, mass, length)
            d = mujoco.MjData(m)
            d.qpos[:] = qpos
            mujoco.mj_forward(m, d)
            np.testing.assert_allclose(d.ten_length, [length, length], atol=2e-7)
            self.assertFalse(bool(contact_or_outside(qpos, self.cfg)))
        next_reset = jax.vmap(env.reset_one)(state.key)
        self.assertFalse(np.array_equal(next_reset.mass, state.mass))
        np.testing.assert_array_equal(state.mass, env.reset(jax.random.split(jax.random.PRNGKey(7), 8)).mass)

    def test_controller_is_load_blind_and_zero_means_unloaded_hover(self):
        control = AttitudeControl(self.cfg, self.scene)
        desired, thrust = control.command(self.action)
        np.testing.assert_allclose(thrust, 2*[.0434*9.81], rtol=1e-6)
        motors = control.motors(self.qpos, self.qvel, desired, thrust)
        altered = self.qpos.at[14:].set(jnp.arange(7, dtype=jnp.float32))
        np.testing.assert_array_equal(motors, control.motors(altered, self.qvel.at[12:].set(100.), desired, thrust))

    def outcome(self, **overrides):
        args = dict(previous_qpos=self.qpos, qpos=self.qpos, qvel=self.qvel,
                    goal=self.qpos[14:17], action=self.action, last_action=self.action,
                    held=0, steps=0, crash=False, invalid=False, cfg=self.cfg)
        args.update(overrides)
        return reward_and_done(**args)

    def test_success_hold_speed_and_failure_precedence(self):
        _, before = self.outcome(held=48)
        reward, reached = self.outcome(held=49)
        self.assertFalse(bool(before["success"]))
        self.assertTrue(bool(reached["success"]))
        self.assertGreater(float(reward), 99.)
        _, moving = self.outcome(held=49, qvel=self.qvel.at[0].set(.3))
        self.assertFalse(bool(moving["success"]))
        self.assertEqual(int(moving["held"]), 0)
        reward, crashed = self.outcome(held=49, crash=True)
        self.assertFalse(bool(crashed["success"]))
        self.assertTrue(bool(crashed["done"]))
        self.assertLess(float(reward), -199.)
        _, timed = self.outcome(goal=self.goal, steps=999)
        self.assertTrue(bool(timed["timeout"]))

    def test_contact_checks_match_native_collision_cases(self):
        for name, pose in (
            ("airborne", self.qpos),
            ("floor", self.qpos.at[16].set(.015)),
            ("drone_pair", self.qpos.at[7:10].set(self.qpos[:3])),
            ("drone_box", self.qpos.at[:3].set(self.qpos[14:17])),
        ):
            d = self.scene.reset()
            d.qpos[:] = pose
            mujoco.mj_forward(self.scene.model, d)
            active_contact = any(c.dist <= 0 for c in d.contact[:d.ncon])
            with self.subTest(case=name):
                self.assertEqual(bool(contact_or_outside(pose, self.cfg)), active_contact)

    def test_failure_reasons_distinguish_drone_collision_and_bounds(self):
        collided = self.qpos.at[7:10].set(self.qpos[:3])
        flags = np.asarray(failure_flags(collided, self.cfg))
        np.testing.assert_array_equal(flags, [False, True, False, False])
        outside = self.qpos.at[0].set(4.)
        np.testing.assert_array_equal(failure_flags(outside, self.cfg), [False, False, False, True])

    def test_curriculum_affects_training_goals_only(self):
        from copy import deepcopy
        cfg = deepcopy(self.cfg)
        cfg["curriculum"] = {"hover_steps":100, "ramp_steps":200}
        self.assertEqual(goal_fraction(cfg, 0), 0.)
        self.assertEqual(goal_fraction(cfg, 200), .5)
        self.assertEqual(goal_fraction(cfg, 400), 1.)
        env = MAPPOEnv(cfg)
        keys = jax.random.split(jax.random.PRNGKey(11), 2)
        full = env.reset(keys)
        hover = env.reset_training(keys, 0.)
        np.testing.assert_allclose(hover.goal, hover.data.qpos.reshape(2,3,7)[:,2,:3], atol=1e-7)
        self.assertTrue(np.any(np.abs(full.goal-hover.goal)>.1))
        np.testing.assert_array_equal(full.mass, hover.mass)
        np.testing.assert_array_equal(full.length, hover.length)
        np.testing.assert_array_equal(full.goal_fraction, np.ones(2))

    def test_optional_formation_reward_penalizes_closing_gap(self):
        from copy import deepcopy
        cfg = deepcopy(self.cfg)
        cfg["reward"]["formation"] = 1.
        original, _ = self.outcome(cfg=cfg)
        close = self.qpos.at[0].add(.04).at[7].add(-.04)
        penalized, _ = self.outcome(cfg=cfg, qpos=close)
        self.assertLess(float(penalized), float(original))

    def test_command_filter_state_is_observed_and_reset_is_load_independent(self):
        from copy import deepcopy
        cfg = deepcopy(self.cfg)
        cfg["control"].update(action_filter_alpha=.2, initial_thrust_action=.14)
        env = MAPPOEnv(cfg)
        state = env.reset(jax.random.split(jax.random.PRNGKey(31), 2))
        expected_initial = np.tile([0.,0.,.14], (2,2,1))
        np.testing.assert_allclose(state.last_action, expected_initial, atol=1e-7)
        self.assertNotEqual(float(state.mass[0]), float(state.mass[1]))
        proposed = jnp.tile(jnp.array([.1,-.1,.2]), (2,2,1))
        updated, info = env.step(state, proposed)
        self.assertFalse(np.any(info["done"]))
        expected = expected_initial+.2*(np.asarray(proposed)-expected_initial)
        np.testing.assert_allclose(updated.last_action, expected, atol=1e-7)
        np.testing.assert_allclose(env.actor_obs(updated)[...,22:25], expected, atol=1e-7)

    def test_loaded_attitude_control_rejects_hook_torque_without_privileged_trim(self):
        from crazyflow_experiments.cooperative_transport.validate_control import response
        result = response(self.cfg, .02, .0014)
        self.assertGreater(result["final_payload_height_m"], .9)
        self.assertLess(result["drone_separation_m"], .6)

    def test_potential_telescopes_through_terminal(self):
        gamma, discounted = self.cfg["mappo"]["gamma"], 0.
        previous = self.qpos.at[14].set(-1.)
        for i, x in enumerate((-.6, -.2, 0.)):
            qpos = self.qpos.at[14].set(x)
            _, info = self.outcome(previous_qpos=previous, qpos=qpos, held=49 if i == 2 else 0)
            discounted += gamma**i*float(info["shaping"])
            previous = qpos
        self.assertAlmostEqual(discounted, self.cfg["reward"]["potential_scale"], places=5)

    def test_gae_terminal_blocks_reset_value_and_rollout_cutoff_bootstraps(self):
        r = jnp.array([[1.], [2.], [3.]])
        v = jnp.array([[.1], [.2], [100.]])
        done = jnp.array([[False], [True], [False]])
        _, returns = generalized_advantage(r, v, done, jnp.array([10.]), .9, 1.)
        np.testing.assert_allclose(returns[:, 0], [2.8, 2., 12.], atol=1e-6)

    def test_native_mjx_attitude_step_and_terminal_autoreset(self):
        env = MAPPOEnv(self.cfg)
        state = env.reset(jax.random.split(jax.random.PRNGKey(19), 2))
        # Force the finite-horizon deadline after this step, while preserving the
        # full physical integration and checking the pre-reset terminal snapshot.
        state = state.replace(steps=jnp.full((2,), 999, dtype=jnp.int32))
        actions = jnp.array([[[.02, -.02, .15], [-.02, .02, .15]]]*2)
        updated, info = env.step(state, actions)
        native_control = jax.jit(env.controller.motors)
        for i in range(2):
            model = native_randomized_model(env.scene, state.mass[i], state.length[i])
            data = mujoco.MjData(model)
            data.qpos[:] = state.data.qpos[i]
            desired, thrust = env.controller.command(actions[i])
            for _ in range(env.substeps):
                data.ctrl[:] = native_control(jnp.asarray(data.qpos, dtype=jnp.float32),
                                               jnp.asarray(data.qvel, dtype=jnp.float32), desired, thrust)
                mujoco.mj_step(model, data)
            np.testing.assert_allclose(info["qpos"][i], data.qpos, atol=2e-5, rtol=2e-5)
        self.assertTrue(np.all(info["timeout"]))
        self.assertTrue(np.all(info["done"]))
        self.assertTrue(np.all(info["steps"] == 1000))
        self.assertTrue(np.all(updated.steps == 0))
        self.assertTrue(np.all(updated.last_action == 0))
        self.assertFalse(np.array_equal(updated.mass, state.mass))
        self.assertFalse(np.array_equal(info["qpos"], updated.data.qpos))


if __name__ == "__main__":
    unittest.main()
