"""Dense replacement of smaclike's kd-tree neighbour queries.

`KDTree.computeAgentNeighbors` and `computeObstacleNeighbors` feed every agent and obstacle in range
to `Agent.insertAgentNeighbor` and `insertObstacleNeighbor`. These keep the `max_neighbors` nearest,
but once one neighbour overlaps the querying agent they flag it `is_collision`, clear the list and
from then on only insert overlapping neighbours. An agent flagged before the query therefore only
finds overlapping neighbours. The resulting set does not depend on the insertion order, so one
masked top-k over all agents and obstacles reproduces it.

Agents rank by their rounded squared distance, obstacles by the squared distance to their surface.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from crazyflow_experiments.combat.numerics import dot, norm, round5

if TYPE_CHECKING:
    import numpy as np
    from jax import Array
    from numpy.typing import NDArray


def select_neighbors(
    query_pos: Array,
    query_radius: NDArray[np.floating],
    query_collision: Array,
    agent_pos: Array,
    agent_radius: NDArray[np.floating],
    candidate: Array,
    obstacle_pos: NDArray[np.floating],
    obstacle_radius: NDArray[np.floating],
    range_sq: float | NDArray[np.floating],
    max_neighbors: int,
) -> tuple[Array, Array, Array, Array]:
    """Neighbours of every query agent among the agents and obstacles.

    Args:
        query_pos: Positions of the querying agents, shape (q, 3).
        query_radius: Radii of the querying agents, shape (q,).
        query_collision: `is_collision` of the querying agents before the query, shape (q,).
        agent_pos: Positions of the agents in the tree, shape (n, 3).
        agent_radius: Radii of the agents in the tree, shape (n,).
        candidate: Which agents each query may insert, shape (q, n). Excludes the querying agent
            itself, agents outside the tree and, for faction queries, the other faction.
        obstacle_pos: Centres of the obstacle spheres, shape (m, 3). Pass m = 0 for agent queries.
        obstacle_radius: Radii of the obstacle spheres, shape (m,).
        range_sq: The squared range `rangeSq`, one for all queries or one per query (q,).
        max_neighbors: `maxNeighbors` of the querying agents.

    Returns:
        Indices into the agents followed by the obstacles, shape (q, k), a mask of the slots that
        hold a neighbour, the ranking distance of each slot and `is_collision` after the query.
    """
    n_agents, n_obstacles = agent_pos.shape[0], len(obstacle_radius)
    rel = query_pos[:, None] - agent_pos[None]
    agent_dist_sq = round5(dot(rel, rel))
    agent_overlap = agent_dist_sq < (query_radius[:, None] + agent_radius[None]) ** 2
    obs_rel = query_pos[:, None] - obstacle_pos[None]
    obs_overlap = (
        round5(dot(obs_rel, obs_rel)) < (query_radius[:, None] + obstacle_radius[None]) ** 2
    )
    obs_metric = (round5(norm(obs_rel)) - obstacle_radius[None]) ** 2
    metric = jnp.concatenate([agent_dist_sq, obs_metric], axis=1)
    overlap = jnp.concatenate([agent_overlap, obs_overlap], axis=1)
    in_obstacles = jnp.ones((query_pos.shape[0], n_obstacles), dtype=bool)
    in_range = metric < jnp.reshape(jnp.asarray(range_sq, dtype=metric.dtype), (-1, 1))
    valid = jnp.concatenate([candidate, in_obstacles], axis=1) & in_range
    collision = query_collision | jnp.any(valid & overlap, axis=1)
    eligible = valid & (overlap | ~collision[:, None])
    k = min(max_neighbors, n_agents + n_obstacles)
    _, idx = jax.lax.top_k(jnp.where(eligible, -metric, -jnp.inf), k)
    selected = jnp.take_along_axis(eligible, idx, axis=1)
    return idx, selected, jnp.take_along_axis(metric, idx, axis=1), collision
