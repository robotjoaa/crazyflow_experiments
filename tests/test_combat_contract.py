"""The actor contract of `combat/game/contract.py` describes what CombatEnv actually does."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from tests.conftest import module_requires_env

module_requires_env("combat")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from crazyflow_experiments.combat import drone, geometry, maps  # noqa: E402
from crazyflow_experiments.combat.env import CombatEnv  # noqa: E402
from crazyflow_experiments.combat.game import contract  # noqa: E402
from tests.test_combat_env import POS, actions, scene  # noqa: E402

MAPS = ("test_2vs3", "level2_2vs2", "level2_2vs3")


def test_contract_needs_numpy_only():
    """The contract imports without JAX, Crazyflow or PyTorch."""
    code = (
        "import sys; import crazyflow_experiments.combat.game.contract; "
        "heavy = {'jax', 'crazyflow', 'torch', 'jaxmarl'} & set(sys.modules); "
        "assert not heavy, heavy"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_game_modules_take_the_contract_constants():
    """There is one definition of each constant, the contract's."""
    assert geometry.DIRECTIONS is contract.DIRECTIONS
    assert geometry.N_BASE_ACTIONS == contract.N_BASE_ACTIONS == len(contract.ACTION_NAMES)
    assert geometry.SIGHT_RANGE == maps.SIGHT_RANGE == contract.SIGHT_RANGE
    assert drone.CTRL_FREQ == contract.GAME_FREQ


@pytest.mark.parametrize("name", MAPS)
def test_sizes_follow_the_formulas(name: str):
    """Observation, action and state sizes of the env are the contract's formulas."""
    env = CombatEnv(name)
    a, e = env.num_allies, env.num_enemies
    assert env.obs_size == contract.obs_size(a, e)
    assert env.n_actions == contract.n_actions(e)
    assert env.state_size == contract.state_size(a, e)
    layout = contract.obs_layout(a, e)
    covered = np.zeros(env.obs_size, int)
    for block in layout.values():
        covered[block] += 1
    assert (covered == 1).all()  # The blocks tile the observation exactly once


def test_observation_blocks_hold_what_the_contract_says():
    """Moves block is the mask of actions 2-9, enemy blocks start with the attack mask, health last."""
    env = CombatEnv("test_2vs3", enemy_policy_mode="passive")
    state = scene(env, POS, np.zeros(5), step=jnp.int32(1))
    hp = jnp.asarray(env.map.hp, jnp.float32).at[0].multiply(0.5)
    _, state, _, _, _ = env.step_env(jax.random.key(0), state.replace(hp=hp), actions(env, 1, 1))
    obs, avail = env.get_obs(state), np.asarray(state.avail)
    layout = contract.obs_layout(env.num_allies, env.num_enemies)
    for i, agent in enumerate(env.agents):
        o = np.asarray(obs[agent])
        np.testing.assert_array_equal(o[layout["moves"]], avail[i, 2:10])
        for k in range(env.num_enemies):
            seen = o[layout[f"enemy_{k}"]][contract.UNIT_FEATURE_NAMES.index("seen")]
            assert seen == avail[i, contract.N_BASE_ACTIONS + k]
        expected = float(state.hp[i]) / env.map.hp[i]
        np.testing.assert_allclose(o[layout["health"]], expected, rtol=1e-6)
    assert np.asarray(obs[env.agents[0]])[layout["health"]][0] == pytest.approx(0.5)
    assert avail[:, contract.NOOP].sum() == 0  # Noop only for the dead
    assert avail[:, contract.STOP].all()


@pytest.mark.parametrize(
    "yaw, action, axis, sign",
    [
        (0.0, contract.MOVE_EAST, 0, 1.0),  # East is the heading
        (np.pi / 2, contract.MOVE_EAST, 1, 1.0),  # Heading +y: east flies +y
        (np.pi / 2, contract.MOVE_NORTH, 0, -1.0),  # North is left of the heading
        (0.0, contract.MOVE_UP, 2, 1.0),
    ],
)
def test_moves_fly_in_the_heading_frame(yaw: float, action: int, axis: int, sign: float):
    """A move flies along its direction rotated by the unit's yaw, not in the world frame."""
    env = CombatEnv("test_2vs3", enemy_policy_mode="passive")
    pos = POS.copy()
    pos[0] = [0.0, 0.0, 2.0]
    pos[2] = [1.2, 1.2, 3.0]  # Enemy 0 out of the way of every move, so ORCA leaves it alone
    state = scene(env, pos, np.array([yaw, 0, 0, 0, 0]), step=jnp.int32(1))
    after = state
    for k in range(10):
        _, after, _, _, _ = env.step_env(jax.random.key(k), after, actions(env, action, 1))
    moved = np.asarray(after.sim.states.pos[0, 0] - state.sim.states.pos[0, 0])
    assert sign * moved[axis] > 0.05
    assert np.abs(np.delete(moved, axis)).max() < 0.5 * abs(moved[axis])


@pytest.mark.parametrize("action, sign", [(contract.TURN_LEFT, 1.0), (contract.TURN_RIGHT, -1.0)])
def test_turn_left_is_positive_yaw(action: int, sign: float):
    """Turn left is counter-clockwise viewed from above, increasing yaw."""
    env = CombatEnv("test_2vs3", enemy_policy_mode="passive")
    state = scene(env, POS, np.zeros(5), step=jnp.int32(1))
    after = state
    for k in range(10):
        _, after, _, _, _ = env.step_env(jax.random.key(k), after, actions(env, action, 1))
    assert sign * float(after.unit_heading[0, 0]) > 0.05
