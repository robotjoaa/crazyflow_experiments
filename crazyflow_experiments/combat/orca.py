"""JAX port of smaclike's ORCA3D, the collision avoidance of every drone in SimpleCAAviary.

The port follows the original, `smaclike/mamp/policies/orca3dPolicy.py` driven by `MACAEnv.step`
in `smaclike/mamp/envs/mampenv.py`, quirks included. ORCA3D there never solves the RVO2 linear
programs, `linearProgram1-4` are dead code. `find_next_action` builds one ORCA plane per neighbour
and samples candidate velocities on two speed shells. It keeps the admissible candidate closest to
the preferred velocity, or, when none is admissible, the candidate that trades the distance to the
preferred velocity against the time to collision. `MACAEnv._take_action` decides every agent from
the same snapshot before it moves any, so the whole step is one batched evaluation here.

The original rounds distances to five decimals and truncates velocities to five decimals in several
places, and the port does the same at the same places.

Deviations from the original:
    - The kd-trees are replaced by a dense neighbour search. Both keep the `max_neighbors` nearest
      within `neighbor_dist`. The obstacle tree prunes its leaves by obstacle centres but ranks by
      obstacle surfaces, so an obstacle whose centre lies beyond `neighbor_dist` and whose surface
      lies within it can only be found here. Maps smaller than `neighbor_dist` never differ.
    - Arguments to arccos are clipped to [-1, 1] and the time to collision discriminant is floored
      at zero, where the original raises a math domain error.
    - The goal check after the step moves the agent by `vel * dt`, where `update_velocitie` moves it
      by the rounded speed along the rounded heading. The two agree to about 1e-6 m.
    - With `tie_to_velocity`, of the candidates equally close to the preferred velocity, or equally
      costly in the fallback, the one closest to the current velocity wins. The original keeps the
      first in its order, which starts at the bottom of the candidate sphere. Ties are common: at a
      zero preferred velocity every candidate of a shell is equally far from it. A drone whose ORCA
      planes exclude the zero velocity then takes the most downward candidate allowed, almost
      straight down at the inner shell speed, and its planes, anchored at that velocity, keep it
      sinking. On inputs mirrored about the middle of a symmetric arena the original's vertical
      velocities average -0.04 m/s, those with the tie to the current velocity 0.0 m/s.
    - In float32, the JAX default, candidates on the edge of a plane or of a rounding step can flip.
      Under `jax.enable_x64(True)` the port reproduces the float64 original.

Options beyond the original, off by default (the track maps turn on least violation):
    - `fallback="least_violation"` replaces the fallback cost when no candidate is admissible. The
      original trades `0.2 / tc` against the distance to the preferred velocity, but an agent that
      already overlaps an obstacle has a time to collision of zero for every candidate, so the
      distance alone decides and the agent keeps flying toward its goal, into the obstacle. Least
      violation takes, as RVO2's `linearProgram3` does in spirit, the candidate whose deepest
      violation of the ORCA planes is smallest, so an overlapping agent backs out along the plane
      that resolves the overlap. Ties go to the candidate closest to the preferred velocity.
    - `walls` adds the faces of an arena box as half-space obstacles, in place of the spheres the
      presets cut their walls into. A wall at distance d bounds the velocity toward it by
      `(d - R) / wall_time_horizon`, and by `(d - R) / dt` once the agent is within R, with R the
      agent radius and both pads as for an obstacle sphere of radius zero. The shorter time horizon
      of the walls keeps them from slowing agents in the open, which a whole half-space at the time
      horizon of the agents would.
    - `accel_step` picks among the velocities a drone can reach in one step instead of the two
      speed shells, see `build_orca3d`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable

import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.combat.neighbors import select_neighbors
from crazyflow_experiments.combat.numerics import dot, norm, round5, safe, trunc5

if TYPE_CHECKING:
    from jax import Array
    from numpy.typing import NDArray

RADIUS_PAD = 0.05  # ORCA3D pads both radii of every pair
TIME_TO_COLLISION_WEIGHT = 0.2  # WT of the fallback cost in intersect
FIRST_STEP_GAIN = 0.3  # A standing agent starts with 0.3 * v_pref, without avoidance
REACHED_BOUND = 0.2  # compute_v_pref stops within this distance of the goal
NEAR_GOAL_THRESHOLD = 0.01  # MACAEnv.is_done marks an agent at its goal within this distance
WALL_TIME_HORIZON = 2.0  # Time horizon of the wall planes, see the module docstring
FALLBACKS = ("rvo", "least_violation")

ORCAStep = Callable[..., tuple["Array", ...]]
REACH_SHELLS = (1.0, 0.5)  # Radii of the reachable candidate shells, as shares of `accel_step`


def candidate_directions(n: int) -> NDArray[np.float64]:
    """Unit directions of the ORCA3D candidate sphere, in the order `intersect` visits them.

    Computed with `math` like the original, so the float64 candidates match it bit for bit.

    Args:
        n: Number of directions, `num_N` of the original.

    Returns:
        The (n, 3) array of directions on the Fibonacci sphere.
    """
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    directions = []
    for k in range(1, n + 1):
        z = (2 * k - 1) / n - 1
        directions.append(
            [
                math.sqrt(1 - z**2) * math.cos(2 * math.pi * k * phi),
                math.sqrt(1 - z**2) * math.sin(2 * math.pi * k * phi),
                z,
            ]
        )
    return np.array(directions)


def candidate_velocities(
    pref_speed: NDArray[np.floating], n_directions: int, min_speed: float
) -> NDArray[np.float64]:
    """Sampled candidate velocities of every agent, without the preferred velocity.

    The speed shells are `np.arange(min_speed, pref_speed + 0.03, pref_speed - min_speed)` as in
    the original, two shells for every preferred speed above 0.53.

    Args:
        pref_speed: Preferred speed of every agent, shape (n_agents,).
        n_directions: Number of directions per shell.
        min_speed: Speed of the inner shell.

    Returns:
        The (n_agents, n_shells * n_directions, 3) candidates, shell by shell.
    """
    if np.any(pref_speed <= min_speed):
        raise ValueError(f"Preferred speeds {pref_speed} must exceed the min speed {min_speed}")
    shells = [np.arange(min_speed, speed + 0.03, speed - min_speed) for speed in pref_speed]
    if len({len(s) for s in shells}) != 1:
        raise ValueError(f"Preferred speeds {pref_speed} give different numbers of speed shells")
    directions = candidate_directions(n_directions)
    candidates = np.array(shells)[:, :, None, None] * directions[None, None]
    return candidates.reshape(len(pref_speed), -1, 3)


def preferred_velocity(pos: Array, goal: Array, pref_speed: Array) -> Array:
    """Preferred velocity towards the goal, as `compute_v_pref` computes it.

    Args:
        pos: Agent positions, shape (n_agents, 3).
        goal: Agent goals, shape (n_agents, 3).
        pref_speed: Preferred speed of every agent, shape (n_agents,).

    Returns:
        The (n_agents, 3) preferred velocities, zero within `REACHED_BOUND` of the goal.
    """
    dif = goal - pos
    length = trunc5(round5(norm(dif) + 1e-5))
    v_pref = dif * pref_speed[:, None] / length[:, None]
    reached = round5(norm(goal - pos)) < REACHED_BOUND
    return trunc5(jnp.where(reached[:, None], 0.0, v_pref))


def _satisfied(pos: Array, vel: Array, cand: Array, dt: float, max_heading_change: float) -> Array:
    """`satisfied_constraint`: stay above the ground and turn by at most max_heading_change."""
    vel_norm = norm(vel)[:, None]
    cand_norm = norm(cand)
    above_ground = pos[:, None, 2] + dt * cand[..., 2] >= 0.0
    standing = (vel_norm < 1e-5) | (cand_norm < 1e-5)
    cos = dot(vel[:, None], cand) / safe(vel_norm * cand_norm, ~standing)
    turn_ok = jnp.arccos(jnp.clip(cos, -1.0, 1.0)) <= max_heading_change
    return jnp.where(standing, above_ground, turn_ok & above_ground)


def wall_planes(low: NDArray[np.floating], high: NDArray[np.floating]) -> tuple[NDArray, NDArray]:
    """Inward normals (6, 3) and offsets (6,) of the faces of a box, inside is `n . x >= c`."""
    normals = np.concatenate([np.eye(3), -np.eye(3)])
    offsets = np.concatenate([np.asarray(low, np.float64), -np.asarray(high, np.float64)])
    return normals, offsets


def build_orca3d(
    radius: NDArray[np.floating],
    pref_speed: NDArray[np.floating],
    obstacle_pos: NDArray[np.floating],
    obstacle_radius: NDArray[np.floating],
    dt: float,
    *,
    time_horizon: float = 10.0,
    neighbor_dist: float = 10.0,
    max_neighbors: int = 16,
    max_heading_change: float = math.pi / 4,
    n_directions: int = 256,
    min_speed: float = 0.5,
    tie_to_velocity: bool = False,
    fallback: str = "rvo",
    walls: tuple[NDArray[np.floating], NDArray[np.floating]] | None = None,
    wall_time_horizon: float = WALL_TIME_HORIZON,
    accel_step: float | None = None,
) -> ORCAStep:
    """Build one `MACAEnv.step` of ORCA3D for a fixed set of agent slots and static obstacles.

    The defaults are the constants of smaclike's `Agent` and `ORCA3DPolicy`. The returned function
    handles one world, `jax.vmap` it over worlds.

    Args:
        radius: Radius of every agent slot, `unit_type.radius`, shape (n_agents,).
        pref_speed: Preferred speed of every agent slot, `unit_type.stats.speed`.
        obstacle_pos: Centres of the obstacle spheres, the `maca_obs` of the map, shape (m, 3).
        obstacle_radius: Radii of the obstacle spheres, shape (m,).
        dt: Agent time step, `1 / ctrl_freq` in SimpleCAAviary.
        time_horizon: ORCA time horizon of agents and obstacles.
        neighbor_dist: Range of the neighbour search.
        max_neighbors: Number of neighbours ORCA3D considers.
        max_heading_change: Largest angle between the current and the new velocity.
        n_directions: Number of candidate directions per speed shell.
        min_speed: Speed of the inner candidate shell.
        tie_to_velocity: Break ties between equally good candidates toward the current velocity,
            where the original takes the first candidate in its order.
        fallback: `rvo`, the original's fallback cost, or `least_violation`, see the module
            docstring.
        walls: Corners `(low, high)` of an arena box whose faces are half-space obstacles.
        wall_time_horizon: Time horizon of the wall planes.
        accel_step: Largest change of the velocity in one step, `accel_limit * dt`, None for the
            original. With it, the step takes the agents' last commanded velocities `last_cmd`, and
            the candidates are the velocities within `accel_step` of them: the last command, two
            shells of `n_directions` directions around it at `REACH_SHELLS` of the step, and the
            step toward the preferred velocity, all capped at the preferred speed. The candidate
            with the least violation of the ORCA and wall planes wins, zero if any satisfies all,
            then the one closest to the preferred velocity, ties toward the current velocity. The
            heading limit and the fallbacks do not apply, the reach replaces them, and agents that
            MACAEnv skips slow toward zero by at most the step.

    Returns:
        A function `(pos, vel, goal, active, at_goal, collision, last_cmd=None) -> (vel, at_goal,
        collision)`.
        Inputs are per slot: positions, velocities and goals of shape (n_agents, 3), and the flags
        `active` (the unit is alive and part of the MACA env), `at_goal` and `collision` (the
        `is_at_goal` and `is_collision` of the agent) of shape (n_agents,). It returns the new
        velocity, zero for agents MACAEnv skips, and the updated flags.
    """
    radius = np.asarray(radius, dtype=np.float64)
    pref_speed = np.asarray(pref_speed, dtype=np.float64)
    obstacle_pos = np.asarray(obstacle_pos, dtype=np.float64).reshape(-1, 3)
    obstacle_radius = np.asarray(obstacle_radius, dtype=np.float64).reshape(-1)
    n_agents, n_obstacles = len(radius), len(obstacle_radius)
    if pref_speed.shape != (n_agents,) or len(obstacle_pos) != n_obstacles:
        raise ValueError("Agent and obstacle arrays must have matching lengths")
    if fallback not in FALLBACKS:
        raise ValueError(f"Unknown ORCA fallback {fallback}")
    samples = candidate_velocities(pref_speed, n_directions, min_speed)
    if accel_step is not None and accel_step <= 0:
        raise ValueError(f"Acceleration step {accel_step} must be positive")
    if accel_step is not None:
        directions = candidate_directions(n_directions)
        ball = np.concatenate(
            [np.zeros((1, 3))] + [r * accel_step * directions for r in REACH_SHELLS]
        )
    wall_normal, wall_offset = wall_planes(*walls) if walls is not None else (None, None)
    wall_reach = radius + 2 * RADIUS_PAD  # The pads of an agent and of a sphere of radius zero
    range_sq = neighbor_dist**2
    others = ~np.eye(n_agents, dtype=bool)

    def neighbors(pos: Array, active: Array) -> tuple[Array, Array, Array]:
        """`computeNeighbors` of every agent, which runs before any flag is set."""
        no_flag = jnp.zeros(n_agents, dtype=bool)
        idx, selected, _, colliding = select_neighbors(
            pos,
            radius,
            no_flag,
            pos,
            radius,
            active[None, :] & others,
            obstacle_pos,
            obstacle_radius,
            range_sq,
            max_neighbors,
        )
        return idx, selected, colliding

    def planes(
        pos: Array, vel: Array, nb_pos: Array, nb_vel: Array, nb_radius: Array, nb_obstacle: Array
    ) -> tuple[Array, Array, Array, Array]:
        """ORCA plane of every agent and neighbour, as in `find_next_action`."""
        rel_p = nb_pos - pos[:, None]
        rel_v = vel[:, None] - nb_vel
        dist_sq = dot(rel_p, rel_p)
        r = (radius[:, None] + RADIUS_PAD) + (nb_radius + RADIUS_PAD)
        r_sq = r**2
        # Project on the cut-off circle
        w = rel_v - (1.0 / time_horizon) * rel_p
        w_len_sq = dot(w, w)
        w_dot = dot(w, rel_p)
        on_cutoff = (w_dot < 0.0) & (w_dot**2 > r_sq * w_len_sq)
        w_len = jnp.sqrt(w_len_sq)
        unit_w = w / safe(w_len, w_len > 0)[..., None]
        u_cutoff = ((r * (1.0 / time_horizon) - w_len)[..., None]) * unit_w
        # Project on the cone
        dif_sq = safe(dist_sq - r_sq, dist_sq > r_sq)
        ww_sq = dot(jnp.cross(rel_p, rel_v), jnp.cross(rel_p, rel_v)) / dif_sq
        p_len = safe(jnp.sqrt(dist_sq), dist_sq > 0)
        t = (dot(rel_p, rel_v) / p_len + jnp.sqrt(ww_sq) * (r / p_len)) / p_len
        ww = rel_v - t[..., None] * rel_p
        ww_len = norm(ww)
        unit_ww = ww / (ww_len + 1e-5)[..., None]
        u_cone = ((r * t - ww_len)[..., None]) * unit_ww
        # Already in collision
        w_col = rel_v - (1.0 / dt) * rel_p
        w_col_len = norm(w_col)
        unit_col = w_col / safe(w_col_len, w_col_len > 0)[..., None]
        u_col = ((r * (1.0 / dt) - w_col_len)[..., None]) * unit_col

        in_collision = ~(dist_sq > r_sq)[..., None]
        cutoff = on_cutoff[..., None]
        normal = jnp.where(in_collision, unit_col, jnp.where(cutoff, unit_w, unit_ww))
        u = jnp.where(in_collision, u_col, jnp.where(cutoff, u_cutoff, u_cone))
        share = jnp.where(nb_obstacle, 1.0, 0.5)  # Static obstacles take no share of the avoidance
        point = vel[:, None] + share[..., None] * u
        return normal, point, rel_p, r

    def time_to_collision(
        vel: Array, cand: Array, nb_vel: Array, rel_p: Array, r: Array, use: Array
    ) -> Array:
        """Smallest time to collision of every candidate, as in `compute_without_suitV`.

        Inf where a candidate collides with no neighbour, which the fallback cost counts as zero.
        """
        moving = (norm(nb_vel) > 1e-5)[:, None, :, None]
        v_dif = jnp.where(
            moving, cand[:, :, None] - 0.5 * (vel[:, None] + nb_vel)[:, None], cand[:, :, None]
        )
        v_dif_norm = norm(v_dif)
        p = rel_p[:, None]
        p_len = norm(rel_p)
        dist = jnp.where(p_len <= r, r, p_len)[:, None]
        bound = jnp.arcsin(r / jnp.where(p_len <= r, r, p_len))[:, None]
        valid_v = v_dif_norm >= 1e-5
        cos = dot(p, v_dif) / (dist * safe(v_dif_norm, valid_v))
        intersects = valid_v & ~(bound <= jnp.arccos(jnp.clip(cos, -1.0, 1.0)))
        use = use & intersects
        p_dot = dot(v_dif, p)
        discr = p_dot**2 - dot(v_dif, v_dif) * (dot(rel_p, rel_p) - r**2)[:, None]
        tc = (p_dot - jnp.sqrt(jnp.maximum(discr, 0.0))) / safe(dot(v_dif, v_dif), use)
        tc = jnp.where(tc < 0.0, 0.0, tc)
        return jnp.min(jnp.where(use, tc, jnp.inf), axis=-1)

    def wall_constraints(pos: Array, cand: Array) -> tuple[Array, Array, Array]:
        """Slack of every candidate on every wall plane and the candidates' times to the walls.

        Returns:
            The slack (n, c, 6), negative where a candidate violates the plane, the time to reach
            each wall (n, c, 6), inf moving away from it, and which agents overlap a wall (n,).
        """
        normal = jnp.asarray(wall_normal, dtype=pos.dtype)
        offset = jnp.asarray(wall_offset, dtype=pos.dtype)
        gap = pos @ normal.T - offset - jnp.asarray(wall_reach, dtype=pos.dtype)[:, None]
        horizon = jnp.where(gap < 0.0, dt, wall_time_horizon)
        speed = cand @ normal.T  # Speed away from each wall
        slack = speed + (gap / horizon)[:, None]
        approach = -speed
        reach = jnp.where(
            approach > 0.0, jnp.maximum(gap, 0.0)[:, None] / safe(approach, approach > 0.0), jnp.inf
        )
        return slack, reach, jnp.any(gap < 0.0, axis=-1)

    def pick(cost: Array, cand: Array, vel: Array) -> Array:
        """Index of the cheapest candidate of every agent, ties broken as `tie_to_velocity` says."""
        if not tie_to_velocity:
            return jnp.argmin(cost, axis=1)
        tied = cost == jnp.min(cost, axis=1, keepdims=True)
        return jnp.argmin(jnp.where(tied, norm(cand - vel[:, None]), jnp.inf), axis=1)

    def toward(start: Array, target: Array) -> Array:
        """`start` moved toward `target` by at most `accel_step`."""
        change = target - start
        length = norm(change)[..., None]
        return start + change * jnp.minimum(1.0, accel_step / jnp.maximum(length, 1e-9))

    def reachable(
        pos: Array,
        vel: Array,
        v_pref: Array,
        last_cmd: Array,
        normal: Array,
        point: Array,
        selected: Array,
    ) -> Array:
        """The reachable candidate of least violation, then closest to the preferred velocity."""
        cand = jnp.concatenate(
            [
                last_cmd[:, None] + jnp.asarray(ball, dtype=pos.dtype)[None],
                toward(last_cmd, v_pref)[:, None],
            ],
            axis=1,
        )
        speed = norm(cand)[..., None]  # Radial projection onto the speed ball keeps the reach
        cap = jnp.asarray(pref_speed, dtype=pos.dtype)[:, None, None]
        cand = cand * jnp.minimum(1.0, cap / jnp.maximum(speed, 1e-9))
        slack = dot(cand[:, :, None] - point[:, None], normal[:, None])
        depth = jnp.max(jnp.where(selected[:, None], jnp.maximum(-slack, 0.0), 0.0), axis=-1)
        if walls is not None:
            wall_slack, _, _ = wall_constraints(pos, cand)
            depth = jnp.maximum(depth, jnp.max(jnp.maximum(-wall_slack, 0.0), axis=-1))
        above = pos[:, None, 2] + dt * cand[..., 2] >= 0.0
        depth = jnp.where(above | ~jnp.any(above, axis=1, keepdims=True), round5(depth), jnp.inf)
        least = depth <= jnp.min(depth, axis=1, keepdims=True)
        cost = jnp.where(least, round5(norm(cand - v_pref[:, None])), jnp.inf)
        return jnp.take_along_axis(cand, pick(cost, cand, vel)[:, None, None], axis=1)[:, 0]

    def step(
        pos: Array,
        vel: Array,
        goal: Array,
        active: Array,
        at_goal: Array,
        collision: Array,
        last_cmd: Array | None = None,
    ) -> tuple[Array, Array, Array]:
        if (last_cmd is None) != (accel_step is None):
            raise ValueError("last_cmd is required with accel_step and only then")
        idx, selected, colliding = neighbors(pos, active)
        all_pos = jnp.concatenate([pos, jnp.asarray(obstacle_pos, dtype=pos.dtype)])
        all_vel = jnp.concatenate([vel, jnp.zeros((n_obstacles, 3), dtype=vel.dtype)])
        all_radius = jnp.asarray(np.concatenate([radius, obstacle_radius]), dtype=pos.dtype)
        is_obstacle = jnp.asarray(np.arange(n_agents + n_obstacles) >= n_agents)
        nb_vel = all_vel[idx]
        normal, point, rel_p, r = planes(
            pos, vel, all_pos[idx], nb_vel, all_radius[idx], is_obstacle[idx]
        )

        v_pref = preferred_velocity(pos, goal, jnp.asarray(pref_speed, dtype=pos.dtype))
        cand = jnp.concatenate([jnp.asarray(samples, dtype=pos.dtype), v_pref[:, None]], axis=1)
        slack = dot(cand[:, :, None] - point[:, None], normal[:, None])
        in_orca = jnp.all((slack >= 0.0) | ~selected[:, None], axis=-1)
        if walls is not None:
            wall_slack, wall_reach_time, on_wall = wall_constraints(pos, cand)
            in_orca = in_orca & jnp.all(wall_slack >= 0.0, axis=-1)
            colliding = colliding | (active & on_wall)
        satisfied = _satisfied(pos, vel, cand, dt, max_heading_change)
        suitable = in_orca & satisfied
        dist_pref = round5(norm(cand - v_pref[:, None]))

        best_suitable = pick(jnp.where(suitable, dist_pref, jnp.inf), cand, vel)
        if fallback == "rvo":
            tc = time_to_collision(
                vel, cand, nb_vel, rel_p, r, satisfied[..., None] & selected[:, None]
            )
            if walls is not None:  # Walls count as neighbours, zero time from within one
                tc = jnp.minimum(tc, jnp.min(wall_reach_time, axis=-1))
            tc = jnp.where(jnp.isinf(tc), 0.0, tc)  # The original counts no collision as zero
            fallback_cost = TIME_TO_COLLISION_WEIGHT / (tc + 1e-5) + dist_pref
        else:
            depth = jnp.max(jnp.where(selected[:, None], jnp.maximum(-slack, 0.0), 0.0), axis=-1)
            if walls is not None:
                depth = jnp.maximum(depth, jnp.max(jnp.maximum(-wall_slack, 0.0), axis=-1))
            any_satisfied = jnp.any(satisfied, axis=1, keepdims=True)
            depth = jnp.where(satisfied | ~any_satisfied, round5(depth), jnp.inf)
            least = depth <= jnp.min(depth, axis=1, keepdims=True)
            fallback_cost = jnp.where(least, dist_pref, jnp.inf)
        best = jnp.where(jnp.any(suitable, axis=1), best_suitable, pick(fallback_cost, cand, vel))
        new_vel = trunc5(jnp.take_along_axis(cand, best[:, None, None], axis=1)[:, 0])

        standing = round5(norm(vel) + 1e-5) <= 1e-5
        new_vel = jnp.where(standing[:, None], FIRST_STEP_GAIN * v_pref, new_vel)
        moves = active & ~(at_goal | collision)  # MACAEnv skips agents at goal or in collision
        if accel_step is None:
            new_vel = jnp.where(moves[:, None], new_vel, 0.0)
        else:  # Within reach of the last command, and the skipped agents slow down
            new_vel = reachable(pos, vel, v_pref, last_cmd, normal, point, selected)
            new_vel = jnp.where(moves[:, None], new_vel, toward(last_cmd, jnp.zeros_like(new_vel)))
            new_vel = jnp.where(active[:, None], trunc5(new_vel), 0.0)
        collision = jnp.where(moves, colliding, collision)
        near_goal = round5(norm(pos + new_vel * dt - goal)) <= NEAR_GOAL_THRESHOLD
        at_goal = at_goal | (active & near_goal)
        return new_vel, at_goal, collision

    return step
