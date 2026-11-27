"""Steps of several game ticks: one decision held for `ticks_per_step` ticks of the 30 Hz game."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import module_requires_env

module_requires_env("combat")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from crazyflow_experiments.combat.env import CombatEnv  # noqa: E402
from tests.test_combat_env import ATTACK_FIRST_ENEMY, POS, STOP, YAW, actions, scene  # noqa: E402

NORTH = 2
TICKS = 3


def test_one_step_of_ticks_is_ticks_steps_of_one():
    """A step of three ticks moves the drones as three steps of one tick with the same actions.

    Passive enemies decide nothing, and the allies only move, so the decisions add nothing.
    """
    one = CombatEnv("test_2vs3", enemy_policy_mode="passive")
    three = CombatEnv("test_2vs3", enemy_policy_mode="passive", ticks_per_step=TICKS)
    state = scene(one, POS, YAW, step=jnp.int32(1))  # The kd-tree is built
    acts = actions(one, NORTH, NORTH)
    after_one = state
    for k in range(TICKS):
        _, after_one, _, _, _ = one.step_env(jax.random.key(k), after_one, acts)
    _, after_three, _, _, _ = three.step_env(jax.random.key(0), state, acts)
    np.testing.assert_allclose(
        np.asarray(after_three.sim.states.pos), np.asarray(after_one.sim.states.pos), atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(after_three.unit_pos), np.asarray(after_one.unit_pos), atol=1e-5
    )
    assert int(after_three.step) == 2  # One decision
    assert float(after_three.unit_pos[0, 1] - state.unit_pos[0, 1]) > 0.0  # Flew north


def test_episode_limit_counts_decisions():
    """An episode of five decisions ends after five steps, whatever the ticks per step."""
    env = CombatEnv("test_2vs3", episode_limit=5, ticks_per_step=6, enemy_policy_mode="passive")
    _, state = env.reset(jax.random.key(0))
    step = jax.jit(env.step_env)
    for k in range(5):
        _, state, _, done, _ = step(jax.random.key(k), state, actions(env, STOP, STOP))
        assert bool(done["__all__"]) == (k == 4)


def test_a_target_dead_within_the_step_is_dropped():
    """An ally whose target dies in the first tick stops attacking it in the later ticks."""
    env = CombatEnv("test_2vs3", enemy_policy_mode="passive", ticks_per_step=TICKS)
    hp = jnp.asarray(env.map.hp, jnp.float32).at[2].set(1.0)  # Enemy 0 dies of one hit
    state = scene(env, POS, YAW, hp=hp)
    _, after, reward, _, _ = env.step_env(
        jax.random.key(0), state, actions(env, ATTACK_FIRST_ENEMY, STOP)
    )
    assert not bool(after.alive[2])
    assert int(after.target[0]) == -1
    assert float(reward[env.agents[0]]) > 0.0
    np.testing.assert_allclose(np.asarray(after.unit_pos[0]), POS[0], atol=0.02)  # Held still


def test_ticks_after_the_fight_leave_the_state():
    """Once the last enemy is gone, the remaining ticks of the step change nothing."""
    hp = jnp.asarray(CombatEnv("test_2vs3").map.hp, jnp.float32).at[2:].set(0.0)
    alive = jnp.asarray([True, True, False, False, False])
    one = CombatEnv("test_2vs3", enemy_policy_mode="passive")
    five = CombatEnv("test_2vs3", enemy_policy_mode="passive", ticks_per_step=5)
    state = scene(one, POS, YAW, hp=hp, alive=alive)
    acts = actions(one, NORTH, NORTH)
    _, after_one, r_one, d_one, _ = one.step_env(jax.random.key(0), state, acts)
    _, after_five, r_five, d_five, _ = five.step_env(jax.random.key(0), state, acts)
    np.testing.assert_array_equal(
        np.asarray(after_five.sim.states.pos), np.asarray(after_one.sim.states.pos)
    )
    assert bool(d_five["__all__"]) and bool(d_one["__all__"])
    assert float(r_five[five.agents[0]]) == float(r_one[one.agents[0]])


@pytest.mark.parametrize("mode", ["heuristic", "smax"])
def test_vmapped_episodes_of_ticks_run(mode: str):
    """Batched level2 fights at 5 Hz decisions stay finite and step their decision counter."""
    env = CombatEnv("level2_2vs3", enemy_policy_mode=mode, ticks_per_step=6)
    keys = jax.random.split(jax.random.key(0), 4)
    obs, state = jax.vmap(env.reset)(keys)
    step = jax.jit(jax.vmap(env.step))
    for k in range(20):
        acts = jax.vmap(
            lambda key, avail: jax.random.categorical(key, jnp.where(avail, 0.0, -1e9))
        )(jax.random.split(jax.random.key(k), 4), state.avail)
        obs, state, _, _, _ = step(
            jax.random.split(jax.random.key(100 + k), 4), state, dict(zip(env.agents, acts.T))
        )
    assert all(np.all(np.isfinite(np.asarray(v))) for v in obs.values())
    assert np.all(np.asarray(state.step) == 20)


def test_rejects_steps_without_ticks():
    """A step needs a tick."""
    with pytest.raises(ValueError, match="tick"):
        CombatEnv("test_2vs3", ticks_per_step=0)


def test_tick_states_end_where_the_step_ends():
    """`step_ticks` returns the step of `step_env` and one state per tick, the last the step's."""
    env = CombatEnv("level2_2vs3", enemy_policy_mode="smax", ticks_per_step=TICKS)
    _, state = env.reset(jax.random.key(0))
    acts = actions(env, NORTH, NORTH)
    _, plain, _, _, _ = env.step_env(jax.random.key(1), state, acts)
    _, after, _, _, _, ticks = env.step_ticks(jax.random.key(1), state, acts)
    assert ticks.unit_pos.shape == (TICKS, env.n_units, 3)
    np.testing.assert_array_equal(np.asarray(after.unit_pos), np.asarray(plain.unit_pos))
    np.testing.assert_array_equal(np.asarray(ticks.unit_pos[-1]), np.asarray(after.unit_pos))
    moved = np.linalg.norm(np.diff(np.asarray(ticks.unit_pos[:, 0]), axis=0), axis=-1)
    assert np.all(moved > 0)  # Every tick moves the ally
