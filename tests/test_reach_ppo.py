"""Local task regression tests; run with python -m unittest tests.test_reach_ppo."""

import copy
import unittest

import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.reach_ppo.env import make_env, observation
from crazyflow_experiments.reach_ppo.train import load_config


class ReachTests(unittest.TestCase):
    def setUp(self):
        self.cfg = copy.deepcopy(load_config()["task"])
        self.cfg.update(success_hold_seconds=0.04, initial_speed=0.0)
        self.env = make_env(self.cfg, 4, device="cpu")
        self.env, self.obs = self.env.reset(self.env, seed=123)

    def tearDown(self):
        self.env.close()

    def test_random_goals_are_seeded_and_goal_is_observed(self):
        other, obs = self.env.reset(self.env, seed=123)
        np.testing.assert_array_equal(other.goal, self.env.goal)
        np.testing.assert_array_equal(obs, self.obs)
        self.assertGreater(np.ptp(np.asarray(self.env.goal[:, 2])), 0.01)
        self.assertTrue(np.all(np.asarray(self.env.goal) >= self.cfg["goal_min"]))
        self.assertTrue(np.all(np.asarray(self.env.goal) <= self.cfg["goal_max"]))
        np.testing.assert_allclose(self.obs[:, :3], self.env.goal - self.env.data.states.pos[:, 0])
        changed, _ = self.env.reset(self.env, seed=124)
        self.assertFalse(np.array_equal(changed.goal, other.goal))

    def test_success_requires_holding_and_reports_state_before_reset(self):
        env = self.env.replace(goal=self.env.data.states.pos[:, 0])
        old_goal = np.asarray(env.goal).copy()
        env, (_, _, term, _, info) = env.step(env, jnp.zeros((4, 3)))
        self.assertFalse(np.asarray(term).any())
        env, (obs, _, term, trunc, info) = env.step(env, jnp.zeros((4, 3)))
        self.assertTrue(np.asarray(info["success"]).all())
        self.assertTrue(np.asarray(term).all())
        self.assertFalse(np.asarray(trunc).any())
        np.testing.assert_allclose(info["goal"], old_goal)
        self.assertTrue(np.all(np.asarray(info["distance"]) < self.cfg["success_distance"]))
        self.assertTrue(np.all(np.asarray(env.steps) == 0))
        self.assertFalse(np.array_equal(env.goal, old_goal))
        np.testing.assert_allclose(info["final_obs"][:, :3], info["goal"] - info["position"])
        np.testing.assert_array_equal(obs, observation(env))

    def test_timeout_is_not_a_crash_or_success(self):
        limit = int(self.cfg["episode_seconds"] * self.cfg["policy_hz"])
        env = self.env.replace(steps=jnp.full((4,), limit - 1))
        env, (_, _, term, trunc, info) = env.step(env, jnp.zeros((4, 3)))
        self.assertTrue(np.asarray(trunc).all())
        self.assertFalse(np.asarray(term).any())
        self.assertFalse(np.asarray(info["success"]).any())
        self.assertFalse(np.asarray(info["crash"]).any())
        self.assertTrue(np.all(np.asarray(info["episode_steps"]) == limit))

    def test_crash_only_resets_affected_world(self):
        pos = self.env.data.states.pos.at[0, 0, 0].set(self.cfg["flight_min"][0] - 1.0)
        env = self.env.replace(data=self.env.data.replace(states=self.env.data.states.replace(pos=pos)))
        goals = np.asarray(env.goal).copy()
        env, (_, reward, term, _, info) = env.step(env, jnp.zeros((4, 3)))
        self.assertTrue(bool(term[0]))
        self.assertTrue(bool(info["crash"][0]))
        self.assertEqual(float(reward[0]), -5.0)
        self.assertFalse(np.asarray(term[1:]).any())
        np.testing.assert_array_equal(goals[1:], env.goal[1:])


if __name__ == "__main__":
    unittest.main()
