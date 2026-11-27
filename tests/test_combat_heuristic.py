"""The SMAX heuristic picks attacks and moves as SMAX does, under the combat action masks."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import module_requires_env

module_requires_env("combat")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from crazyflow_experiments.combat import heuristic  # noqa: E402
from crazyflow_experiments.combat.geometry import N_BASE_ACTIONS  # noqa: E402
from crazyflow_experiments.combat.maps import SIGHT_RANGE  # noqa: E402

NORTH, SOUTH, EAST, WEST, UP = 2, 3, 4, 5, 6  # The moves in the heading frame


def foe(delta: list[float] | None = None, shootable: bool = False) -> list[float]:
    """Observed features of one foe, at delta in metres, all zero when out of sight."""
    if delta is None:
        return [0.0] * 7
    d = np.asarray(delta) / SIGHT_RANGE
    return [float(shootable), float(np.linalg.norm(d)), *d, 0.0, 1.0]


def act(
    foes: list[list[float]],
    last_attacked: int = -1,
    default_target: tuple[float, float, float] = (0.0, 0.0, 2.0),
    yaw: float = 0.0,
    moves: list[bool] | None = None,
    alive: bool = True,
    key: int = 0,
    **kwargs: object,
) -> tuple[int, int]:
    """Action and next `last_attacked` of a single unit at (0, 0, 2) with the given foes."""
    feats = jnp.asarray([foes], jnp.float32)
    moves = [True] * 6 if moves is None else moves
    avail = [not alive, alive, *(m and alive for m in moves), alive, alive]
    avail += [bool(f[0]) and alive for f in foes]
    state = heuristic.HeuristicState(
        jnp.asarray([default_target], jnp.float32), jnp.asarray([last_attacked], jnp.int32)
    )
    actions, state = heuristic.actions(
        jax.random.key(key),
        state,
        feats,
        jnp.asarray([avail]),
        jnp.asarray([[0.0, 0.0, 2.0]]),
        jnp.asarray([yaw]),
        **kwargs,
    )
    return int(actions[0]), int(state.last_attacked[0])


def test_attacks_the_closest_shootable_foe():
    """A new attack goes to the closest foe in range, and is remembered."""
    foes = [foe([0.6, 0.0, 0.0], True), foe([0.3, 0.0, 0.0], True), foe([0.1, 0.0, 0.0])]
    assert act(foes) == (N_BASE_ACTIONS + 1, 1)


def test_keeps_attacking_the_last_foe_while_it_is_shootable():
    """The last foe attacked stays the target while shootable, even when another is closer."""
    foes = [foe([0.6, 0.0, 0.0], True), foe([0.3, 0.0, 0.0], True)]
    assert act(foes, last_attacked=0) == (N_BASE_ACTIONS, 0)
    foes[0] = foe([0.6, 0.0, 0.0], False)  # Out of range now
    assert act(foes, last_attacked=0) == (N_BASE_ACTIONS + 1, 1)


def test_random_attacks_pick_only_shootable_foes():
    """In random mode every shootable foe gets picked, and no other."""
    foes = [foe([0.6, 0.0, 0.0], True), foe([0.3, 0.0, 0.0]), foe([0.2, 0.0, 0.0], True)]
    picked = {act(foes, key=k, attack_mode="random")[0] for k in range(40)}
    assert picked == {N_BASE_ACTIONS, N_BASE_ACTIONS + 2}


def test_moves_toward_a_visible_foe_in_the_heading_frame():
    """A foe in sight but out of range is followed along the move closest to its direction."""
    foes = [foe([1.5, 0.2, 0.0])]
    assert act(foes)[0] == EAST
    assert act(foes, yaw=np.pi / 2)[0] == SOUTH  # Heading +y, world +x is the heading's -y


def test_heads_for_the_default_target_without_foes_in_sight():
    """Seeing no foe, the unit flies toward its default target."""
    assert act([foe(), foe()], default_target=(0.0, 0.0, 3.0))[0] == UP
    assert act([foe(), foe()], default_target=(-2.0, 0.1, 2.0))[0] == WEST


def test_skips_unavailable_moves_and_stops_without_any():
    """The best available move is taken, and a unit that cannot move stops."""
    blocked_east = [True, True, False, True, True, True]
    assert act([foe([1.5, 0.7, 0.0])], moves=blocked_east)[0] == NORTH
    assert act([foe([1.5, 0.7, 0.0])], moves=[False] * 6)[0] == 1


def test_without_shooting_units_only_move():
    """With `shoot=False` a shootable foe is followed, not attacked."""
    assert act([foe([0.3, 0.0, 0.0], True)], shoot=False)[0] == EAST


def test_dead_units_noop():
    """A dead unit, whose only action is noop, takes it."""
    assert act([foe([0.3, 0.0, 0.0], True)], alive=False)[0] == 0


def test_default_targets_mirror_the_start_through_the_centre():
    """The default target is the start mirrored horizontally through the centre, at its height."""
    state = heuristic.initial_state(
        jnp.asarray([[1.0, -0.5, 2.5], [0.2, 0.3, 1.0]]), jnp.asarray([0.0, 0.0, 2.0])
    )
    np.testing.assert_allclose(
        np.asarray(state.default_target), [[-1.0, 0.5, 2.5], [-0.2, -0.3, 1.0]]
    )
    np.testing.assert_array_equal(np.asarray(state.last_attacked), [-1, -1])


def test_rejects_unknown_attack_modes():
    """Only the attack modes of SMAX exist."""
    with pytest.raises(ValueError, match="attack mode"):
        act([foe()], attack_mode="weakest")
