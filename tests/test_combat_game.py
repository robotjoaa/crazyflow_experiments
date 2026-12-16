"""The game core of `combat/game/core.py` plays without a simulator, on measured poses alone."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from tests.conftest import module_requires_env

module_requires_env("combat")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from crazyflow_experiments.combat.game import contract  # noqa: E402
from crazyflow_experiments.combat.game.core import CombatGame, GameState, state_setpoint  # noqa: E402

LEVEL = np.array([0.0, 0.0, 0.0, 1.0])  # Scalar-last quaternion of a level drone facing +x


def test_core_imports_no_simulator():
    """The core needs neither Crazyflow, JaxMARL, MuJoCo nor PyTorch."""
    code = (
        "import sys; import crazyflow_experiments.combat.game.core; "
        "heavy = {'crazyflow', 'jaxmarl', 'mujoco', 'torch'} & set(sys.modules); "
        "assert not heavy, heavy"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.fixture(scope="module")
def game() -> CombatGame:
    """Passive enemies, so only the allies' commands move anything."""
    return CombatGame("test_2vs3", enemy_policy_mode="passive")


def started(game: CombatGame, pos: np.ndarray, **fields: jax.Array) -> GameState:
    """A game in its second decision, units at pos facing +x, the kd-tree built."""
    pos = jnp.asarray(pos, jnp.float32)
    heading = jnp.zeros((game.n_units, 2), jnp.float32)
    attack_point = jnp.asarray(game.map.attack_point, jnp.float32)
    state = game.initial_state(pos, heading, attack_point).replace(step=jnp.int32(1))
    return state.replace(**fields)


def measured(pos: np.ndarray) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Measurements of hovering drones at pos: no velocity, level."""
    n = len(pos)
    quat = jnp.asarray(np.tile(LEVEL, (n, 1)), jnp.float32)
    return jnp.asarray(pos, jnp.float32), jnp.zeros((n, 3), jnp.float32), quat


POS = np.array(
    [[-0.5, 0.0, 2.0], [0.0, 0.0, 3.5], [1.5, 1.5, 2.0], [-1.5, 1.5, 0.8], [-1.5, -1.5, 0.8]]
)


def one_tick(
    game: CombatGame,
    state: GameState,
    ally_act: list[int],
    avoid: jax.Array | None = None,
    vel: np.ndarray | None = None,
) -> tuple[GameState, object]:
    """Decide and run the first tick on measurements of the state's poses, at rest or at vel."""
    pos, rest, quat = measured(np.asarray(state.unit_pos))
    vel = rest if vel is None else jnp.asarray(vel, jnp.float32)
    act = jnp.asarray(ally_act, jnp.int32)
    decision = game.decide(jax.random.key(0), state, act, quat)
    return game.tick(
        jax.random.key(1),
        state,
        decision.unit_act,
        decision.target,
        decision.collision,
        pos,
        vel,
        quat,
        avoid=avoid,
    )


def test_a_tick_commands_setpoints_from_measurements(game: CombatGame):
    """The setpoint flies the ORCA velocity from the measured pose, as `state_setpoint` builds it."""
    state = started(game, POS)
    after, out = one_tick(game, state, [contract.MOVE_EAST, contract.STOP])
    assert out.setpoint.shape == (game.n_units, 16)
    assert float(out.pref_vel[0, 0]) > 0.5  # East is the heading, +x
    np.testing.assert_allclose(np.asarray(out.pref_vel[1]), 0.0)  # Stop
    pos, _, _ = measured(POS)
    expected = state_setpoint(pos, jnp.zeros(game.n_units), out.orca_vel, out.pref_yaw_rate)
    np.testing.assert_allclose(np.asarray(out.setpoint), np.asarray(expected), atol=1e-6)
    np.testing.assert_allclose(  # The observation pose leads by one tick of the ORCA velocity
        np.asarray(after.obs_pos), np.asarray(pos + out.orca_vel * game.dt), atol=1e-6
    )
    np.testing.assert_array_equal(np.asarray(after.unit_pos), np.asarray(state.unit_pos))


def test_commit_moves_only_the_live_units(game: CombatGame):
    """The live units take the poses after the tick, the dead keep theirs."""
    alive = jnp.ones(game.n_units, bool).at[2].set(False)
    state = started(game, POS, alive=alive, hp=jnp.asarray(game.map.hp).at[2].set(0.0))
    after, _ = one_tick(game, state, [contract.STOP, contract.STOP])
    pos_next = jnp.asarray(POS + 0.1, jnp.float32)
    _, _, quat = measured(POS)
    committed = game.commit(after, pos_next, quat)
    live = [0, 1, 3, 4]
    np.testing.assert_allclose(np.asarray(committed.unit_pos)[live], POS[live] + 0.1, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(committed.unit_pos)[2], POS[2], rtol=1e-6)


def test_avoid_keeps_a_dead_drone_an_obstacle(game: CombatGame):
    """A dead drone left out of ORCA is flown through, one still in `avoid` is flown around.

    Ally 0 flies east at full speed toward the dead enemy 0, 0.8 m ahead and slightly off its line.
    """
    pos = POS.copy()
    pos[2] = [0.3, 0.02, 2.0]
    alive = jnp.ones(game.n_units, bool).at[2].set(False)
    hp = jnp.asarray(game.map.hp, jnp.float32).at[2].set(0.0)
    state = started(game, pos, alive=alive, hp=hp)
    vel = np.zeros((game.n_units, 3))
    vel[0] = [0.8, 0.0, 0.0]
    acts = [contract.MOVE_EAST, contract.STOP]
    _, ignored = one_tick(game, state, acts, vel=vel)
    _, avoided = one_tick(game, state, acts, avoid=jnp.ones(game.n_units, bool), vel=vel)
    np.testing.assert_allclose(  # Without it the ally flies straight on (ORCA truncates to 1e-5)
        np.asarray(ignored.orca_vel[0]), np.asarray(ignored.pref_vel[0]), atol=1e-4
    )
    deviation = np.linalg.norm(np.asarray(avoided.orca_vel[0] - avoided.pref_vel[0]))
    assert deviation > 0.1
    np.testing.assert_allclose(np.asarray(avoided.setpoint[2, 3:6]), 0.0)  # The dead hold still


def test_observe_has_the_contract_shapes(game: CombatGame):
    """Observations, world state and masks of a state have the contract's sizes."""
    _, _, quat = measured(POS)
    obs, world_state, avail = game.observe(started(game, POS), quat)
    a, e = game.num_allies, game.num_enemies
    assert obs.shape == (a, contract.obs_size(a, e))
    assert world_state.shape == (contract.state_size(a, e),)
    assert avail.shape == (a, contract.n_actions(e))


@pytest.fixture(scope="module")
def anchored() -> CombatGame:
    """The game with the reference-anchored setpoint."""
    return CombatGame("test_2vs3", enemy_policy_mode="passive", setpoint_anchor="reference")


def test_the_reference_anchor_flies_from_the_reference(anchored: CombatGame):
    """The setpoint starts at the reference, which then advances by the commanded velocity."""
    lagging = jnp.asarray(POS, jnp.float32).at[0, 2].add(0.05)  # 5 cm above the measured drone
    state = started(anchored, POS).replace(ref_pos=lagging)
    after, out = one_tick(anchored, state, [contract.MOVE_EAST, contract.STOP])
    pos, _, _ = measured(POS)
    expected = state_setpoint(lagging, jnp.zeros(anchored.n_units), out.orca_vel, out.pref_yaw_rate)
    np.testing.assert_allclose(np.asarray(out.setpoint), np.asarray(expected), atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(after.ref_pos), np.asarray(lagging + out.orca_vel * anchored.dt), atol=1e-6
    )


def test_the_reference_jumps_back_beyond_the_bound_and_for_the_dead(anchored: CombatGame):
    """A reference farther than `anchor_bound` from the drone, or of a dead drone, re-anchors."""
    far = jnp.asarray(POS, jnp.float32).at[0, 0].add(anchored.anchor_bound + 0.05)
    alive = jnp.ones(anchored.n_units, bool).at[2].set(False)
    hp = jnp.asarray(anchored.map.hp, jnp.float32).at[2].set(0.0)
    state = started(anchored, POS, alive=alive, hp=hp).replace(ref_pos=far.at[2, 1].add(0.1))
    _, out = one_tick(anchored, state, [contract.STOP, contract.STOP])
    np.testing.assert_allclose(np.asarray(out.setpoint[[0, 2], :3]), POS[[0, 2]], atol=1e-6)


def test_the_measured_anchor_ignores_the_reference(game: CombatGame):
    """The default game builds the setpoint from the measured position, whatever the reference."""
    state = started(game, POS).replace(ref_pos=jnp.asarray(POS + 0.05, jnp.float32))
    after, out = one_tick(game, state, [contract.STOP, contract.STOP])
    np.testing.assert_allclose(np.asarray(out.setpoint[:, :3]), POS, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(after.ref_pos), np.asarray(state.ref_pos))


@pytest.fixture(scope="module")
def limited() -> CombatGame:
    """The game whose setpoints ask for at most 3 m/s^2."""
    return CombatGame("test_2vs3", enemy_policy_mode="passive", accel_limit=3.0)


def test_the_acceleration_limit_ramps_the_commanded_velocity(limited: CombatGame):
    """The commanded velocity moves toward ORCA's by at most `accel_limit / GAME_FREQ` a tick."""
    state = started(limited, POS)
    after, out = one_tick(limited, state, [contract.MOVE_EAST, contract.STOP])
    cmd = np.asarray(out.setpoint[:, 3:6])
    step = limited.accel_limit * limited.dt
    assert np.linalg.norm(np.asarray(out.orca_vel[0])) > step  # The limit binds for the mover
    np.testing.assert_allclose(np.linalg.norm(cmd[0]), step, rtol=1e-5)
    np.testing.assert_allclose(
        cmd[0] / step, np.asarray(out.orca_vel[0]) / np.linalg.norm(out.orca_vel[0]), atol=1e-5
    )
    np.testing.assert_allclose(np.asarray(after.ref_vel), cmd, atol=1e-7)
    np.testing.assert_allclose(np.asarray(out.setpoint[:, :3]), POS + cmd * limited.dt, atol=1e-6)


def test_the_acceleration_limit_reaches_small_changes_and_stops_the_dead(limited: CombatGame):
    """A change within the limit is taken whole, and a dead drone's command drops to zero at once."""
    alive = jnp.ones(limited.n_units, bool).at[2].set(False)
    hp = jnp.asarray(limited.map.hp, jnp.float32).at[2].set(0.0)
    state = started(limited, POS, alive=alive, hp=hp)
    _, out = one_tick(limited, state, [contract.STOP, contract.STOP])
    near = out.orca_vel + 0.01  # Within one tick's change of ORCA's velocity
    state = state.replace(ref_vel=jnp.asarray(near).at[2].set(0.5))
    _, out = one_tick(limited, state, [contract.STOP, contract.STOP])
    cmd = np.asarray(out.setpoint[:, 3:6])
    np.testing.assert_allclose(cmd[[0, 1]], np.asarray(out.orca_vel)[[0, 1]], atol=1e-6)
    np.testing.assert_array_equal(cmd[2], 0.0)


def test_the_acceleration_limit_must_be_positive():
    """A limit of zero would never move."""
    with pytest.raises(ValueError, match="Acceleration limit"):
        CombatGame("test_2vs3", accel_limit=0.0)


def test_the_orca_acceleration_mode_commands_ORCAs_reachable_choice():
    """With `accel_mode="orca"` ORCA's velocity is the command, within reach of the last one."""
    game = CombatGame("test_2vs3", enemy_policy_mode="passive", accel_limit=3.0, accel_mode="orca")
    state = started(game, POS)
    after, out = one_tick(game, state, [contract.MOVE_EAST, contract.STOP])
    cmd = np.asarray(out.setpoint[:, 3:6])
    np.testing.assert_allclose(cmd, np.asarray(out.orca_vel), atol=1e-6)
    assert np.linalg.norm(cmd, axis=-1).max() <= game.accel_limit * game.dt + 1e-4
    np.testing.assert_allclose(np.asarray(after.ref_vel), cmd, atol=1e-7)


def test_unknown_acceleration_modes_are_refused():
    """Only `clip` and `orca` exist."""
    with pytest.raises(ValueError, match="acceleration mode"):
        CombatGame("test_2vs3", accel_limit=3.0, accel_mode="smooth")
