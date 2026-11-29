"""The heuristic micromanagement policy of SMAX (`jaxmarl.environments.smax.heuristic_enemy`) in 3D.

Each unit decides from its own observation, as in SMAX:

    - If it can shoot a foe, it keeps attacking the foe it attacked last while that one stays
      shootable, and otherwise attacks the closest shootable foe, or a random one with
      `attack_mode="random"`.
    - Otherwise it moves toward a random visible foe, or, seeing none, toward its default target:
      its start position mirrored through the centre of the map, so that every unit crosses the
      middle and runs into the fight. SMAX rotates the 2D position by 180 degrees, here the
      horizontal position is mirrored and the height kept.
    - The move is the available move whose direction points most along the vector to the target.

With a scan range beyond the sight range, `follow`, a unit moves toward a random foe within that
range rather than only a visible one, as smaclike's scripted enemies scan four times their sight for
targets. It still only shoots foes in sight.

Differences that the combat rules ask for:
    - Moves are the six directions of the unit's heading frame, and unavailable ones are skipped. A
      unit without any available move stops.
    - Attacking a foe makes the unit turn and close in until the foe is in its attack cone, which
      the environment's attack command does, so the policy never turns by itself.
    - Shootable is the attack action mask, so a visible foe within the attack range. SMAX tests the
      range on the distance, the combat mask on the squared distance, as SimpleCAAviary does.
    - Dead units, whose only available action is noop, take it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from crazyflow_experiments.combat.game import pytree
from crazyflow_experiments.combat.geometry import DIRECTIONS, N_BASE_ACTIONS
from crazyflow_experiments.combat.maps import SIGHT_RANGE

if TYPE_CHECKING:
    from jax import Array

NOOP, STOP, FIRST_MOVE = 0, 1, 2
# Features of every foe in an observation: attackable, distance, dx, dy, dz, dyaw, health
SHOOTABLE, DIST, DELTA, HEALTH = 0, 1, slice(2, 5), 6


@pytree.dataclass
class HeuristicState:
    """Memory of the policy for every unit it controls.

    Attributes:
        default_target: Where each unit heads while it sees no foe, shape (k, 3).
        last_attacked: Foe each unit attacked last, -1 for none, shape (k,).
    """

    default_target: Array
    last_attacked: Array


def initial_state(start_pos: Array, center: Array) -> HeuristicState:
    """The state at the start of an episode, from the start positions of the units.

    Args:
        start_pos: Positions of the units at the start, shape (k, 3).
        center: Centre of the map, shape (3,).

    Returns:
        The state with the mirrored start positions as default targets and no attacks.
    """
    mirrored = start_pos.at[:, :2].set(2 * center[:2] - start_pos[:, :2])
    return HeuristicState(mirrored, jnp.full(start_pos.shape[0], -1, jnp.int32))


def actions(
    key: Array,
    state: HeuristicState,
    foe_feats: Array,
    avail: Array,
    own_pos: Array,
    own_yaw: Array,
    attack_mode: str = "closest",
    shoot: bool = True,
    follow: tuple[Array, Array] | None = None,
) -> tuple[Array, HeuristicState]:
    """Actions of every unit the policy controls.

    Args:
        key: Random key, for the random target and the foe to follow.
        state: The policy state.
        foe_feats: Observed features of the foes, zero for foes out of sight, shape (k, f, 7).
        avail: Action masks, shape (k, 10 + f).
        own_pos: Positions the observations are measured from, shape (k, 3).
        own_yaw: Yaws of the heading frames the moves fly in, shape (k,).
        attack_mode: `closest` or `random`, how a unit picks a new foe to attack.
        shoot: Whether the units attack at all.
        follow: Foes each unit may move toward and the offsets to them, shapes (k, f) and
            (k, f, 3), for a scan beyond the sight. None follows the visible foes, as SMAX.

    Returns:
        The actions, shape (k,), and the new policy state.
    """
    if attack_mode not in ("closest", "random"):
        raise ValueError(f"Unknown attack mode {attack_mode}")
    keys = jax.random.split(key, foe_feats.shape[0])
    if follow is None:  # The visible foes: out of sight and dead foes have all features zero
        follow = (foe_feats[..., HEALTH] > 0, foe_feats[..., DELTA] * SIGHT_RANGE)
    act, last = jax.vmap(_unit_action, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, None, None))(
        keys,
        state.default_target,
        state.last_attacked,
        foe_feats,
        avail,
        own_pos,
        own_yaw,
        *follow,
        attack_mode,
        shoot,
    )
    return act, state.replace(last_attacked=last)


def _unit_action(
    key: Array,
    default_target: Array,
    last_attacked: Array,
    foe_feats: Array,
    avail: Array,
    own_pos: Array,
    own_yaw: Array,
    visible: Array,
    offset: Array,
    attack_mode: str,
    shoot: bool,
) -> tuple[Array, Array]:
    """`get_heuristic_action` of one unit: its action and the foe it attacks, -1 for none."""
    attack_key, follow_key = jax.random.split(key)
    shootable = avail[N_BASE_ACTIONS:]
    can_shoot = jnp.any(shootable)

    # Attack: the last foe while it stays shootable, else the closest or a random shootable one
    if attack_mode == "random":
        p = jnp.where(can_shoot, shootable / jnp.maximum(jnp.sum(shootable), 1), 1.0)
        new_target = jax.random.choice(attack_key, shootable.shape[0], p=p / jnp.sum(p))
    else:
        new_target = jnp.argmin(jnp.where(shootable, foe_feats[:, DIST], jnp.inf))
    keep = (last_attacked >= 0) & shootable[jnp.maximum(last_attacked, 0)]
    target = jnp.where(keep, last_attacked, new_target)
    last_attacked = jnp.where(shootable[target], target, -1)

    # Move: toward a random foe to follow, else toward the default target
    can_see = jnp.any(visible)
    p = jnp.where(can_see, visible / jnp.maximum(jnp.sum(visible), 1), 1.0)
    followed = jax.random.choice(follow_key, visible.shape[0], p=p / jnp.sum(p))
    goal = jnp.where(can_see, own_pos + offset[followed], default_target)
    to_goal = goal - own_pos
    d = jnp.asarray(DIRECTIONS, own_pos.dtype)
    cos, sin = jnp.cos(own_yaw), jnp.sin(own_yaw)
    world = jnp.stack([d[:, 0] * cos - d[:, 1] * sin, d[:, 0] * sin + d[:, 1] * cos, d[:, 2]], -1)
    move_avail = avail[FIRST_MOVE : FIRST_MOVE + len(DIRECTIONS)]
    score = jnp.where(move_avail, world @ to_goal, -jnp.inf)
    move = jnp.where(jnp.any(move_avail), FIRST_MOVE + jnp.argmax(score), STOP)

    act = jnp.where(can_shoot & shoot, N_BASE_ACTIONS + target, move)
    act = jnp.where(avail[STOP], act, NOOP)  # Dead units may only noop
    return act.astype(jnp.int32), last_attacked.astype(jnp.int32)
