"""The contract between the combat game and a trained actor: rates, actions and feature layouts.

Every constant a deployment has to reproduce to feed a checkpoint correctly lives here, and the game
modules (`env.py`, `geometry.py`, `maps.py`, `drone.py`) import them from here. The module depends
on numpy alone.

Rates. One game tick is one control step of SimpleCAAviary at `GAME_FREQ = 30` Hz. A decision of
the allies and enemies holds for `ticks_per_step` ticks, which the checkpoint stores in its
`ENV_KWARGS` (1 by default, 6 for 5 Hz decisions).

Actions, `10 + n_enemies` per ally:

    0 noop        only available to a dead ally
    1 stop
    2-7 move      0.2 m toward north, south, east, west, up, down of the unit's HEADING frame:
                  east is the heading (body +x), north is 90 deg to its left (body +y), up is
                  world +z. SimpleCAAviary rotates the directions by the unit's yaw. CrazySim's
                  `smac_discrete_v1` contract moves in the world frame instead, a different
                  contract.
    8 turn left   counter-clockwise viewed from above, +yaw
    9 turn right  clockwise, -yaw
    10+k attack   enemy k

Ally observation, `8 + 7 * n_enemies + 7 * (n_allies - 1) + 1` values:

    [moves 2-7 and turns 8-9 available]  8 flags, the action mask of those actions
    [per enemy]   attackable, distance, dx, dy, dz, dyaw, health
    [per other ally, in unit order without self]  visible, distance, dx, dy, dz, dyaw, health
    [own health]

Distances and offsets are divided by `SIGHT_RANGE`, dyaw (the bearing of the other unit relative
to the observer's heading) by pi, health by the unit type's maximum. Units out of sight, dead or
hidden by a collision flag are all zeros. The observer's position and heading are those smaclike's
agent holds after the ORCA step, see `env.py`: they depend on ORCA's velocity, not only on the
measured pose.

The actor never sees the last action. GPAE appends a one-hot ally ID when trained with
`OBS_WITH_AGENT_ID`, and MAPPO's actor never does (`torch_actor.py`). The mask of available
actions is applied to the logits, not concatenated to the input.

World state (critic only, not needed to deploy an actor), `6 * n_allies + 5 * n_enemies +
n_allies * n_actions` values: per ally health, cooldown, offset from the arena centre over the half
extents (3) and dyaw. Per enemy the same without cooldown. Then the one-hot last actions of the
allies.
"""

from __future__ import annotations

import numpy as np

GAME_FREQ = 30  # SimpleCAAviary's ctrl_freq: game ticks, ORCA3D and setpoints in Hz
SIGHT_RANGE = 2.0  # AGENT_SIGHT_RANGE, also the normalization of distances and offsets
MOVE_AMOUNT = 0.2  # Distance of the move goals in m

NOOP, STOP = 0, 1
MOVE_NORTH, MOVE_SOUTH, MOVE_EAST, MOVE_WEST, MOVE_UP, MOVE_DOWN = range(2, 8)
TURN_LEFT, TURN_RIGHT = 8, 9
N_BASE_ACTIONS = 10  # Noop, stop, six moves and two turns precede the attack actions
ACTION_NAMES = (
    "noop",
    "stop",
    "move_north",
    "move_south",
    "move_east",
    "move_west",
    "move_up",
    "move_down",
    "turn_left",
    "turn_right",
)
MOVE_FRAME = "heading"  # Moves rotate with the unit's yaw, see the module docstring
# Directions of the moves 2-7 in the heading frame: x along the heading, y to its left, z up
DIRECTIONS = np.array(
    [[0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64
)

MOVE_FEATS = 8  # The observation starts with the masks of the six moves and two turns
ENEMY_FEATS = ALLY_FEATS = 7  # Attackable or visible, distance, dx, dy, dz, dyaw, health
UNIT_FEATURE_NAMES = ("seen", "distance", "dx", "dy", "dz", "dyaw", "health")
ALLY_STATE_FEATS, ENEMY_STATE_FEATS = 6, 5  # Health, (cooldown,) dx, dy, dz, dyaw


def n_actions(n_enemies: int) -> int:
    """Actions of one ally: the base actions and one attack per enemy."""
    return N_BASE_ACTIONS + n_enemies


def obs_size(n_allies: int, n_enemies: int) -> int:
    """Length of one ally's observation."""
    return MOVE_FEATS + n_enemies * ENEMY_FEATS + (n_allies - 1) * ALLY_FEATS + 1


def state_size(n_allies: int, n_enemies: int) -> int:
    """Length of the world state of the critic."""
    return (
        n_allies * ALLY_STATE_FEATS
        + n_enemies * ENEMY_STATE_FEATS
        + n_allies * n_actions(n_enemies)
    )


def obs_layout(n_allies: int, n_enemies: int) -> dict[str, slice]:
    """Where each block of an ally's observation sits.

    Returns:
        `moves` (the 8 mask flags), `enemy_<k>` for every enemy, `ally_<j>` for every other ally in
        unit order without the observer, and `health`.
    """
    layout = {"moves": slice(0, MOVE_FEATS)}
    start = MOVE_FEATS
    for k in range(n_enemies):
        layout[f"enemy_{k}"] = slice(start, start + ENEMY_FEATS)
        start += ENEMY_FEATS
    for j in range(n_allies - 1):
        layout[f"ally_{j}"] = slice(start, start + ALLY_FEATS)
        start += ALLY_FEATS
    layout["health"] = slice(start, start + 1)
    return layout
