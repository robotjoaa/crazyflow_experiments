"""Random start poses of the units, after SMACv2 in SMAX and the drone randomization of racing.

Every mode draws the nominal start pose of every unit, to which `CombatEnv.reset` still adds the
small offsets of SimpleCAAviary's `random_init`:

    - `map`: the start poses of the map, as SimpleCAAviary starts.
    - `uniform`: the start poses of the map shifted by uniform offsets of up to `noise`, as
      lsy_drone_racing randomizes `drone_pos` and `drone_rpy` around the nominal poses.
    - `reflect`: SMAX's `ReflectPositionDistribution`. The allies start anywhere in the -x half of
      the arena, the enemies at their mirror images through the x = 0 plane, and enemies beyond the
      number of allies anywhere in the +x half. The factions face each other.
    - `surround`: SMAX's `SurroundPositionDistribution`. One faction, either with equal chance,
      starts around the centre, the other in four groups, each somewhere on the line from the
      centre to a corner of the arena, every unit with a uniform offset. Everyone faces the centre.
    - `surround_and_reflect`: either of the two with equal chance, SMAX's default for SMACv2.

SMAX offsets the units of `surround` by up to 2 m, about five radii of its marines, which keeps
room between them. The offsets here are as many radii of the largest unit, at most half the start
box. The heights lie in the flight band of `spawn_height`.

The enemies' attack points follow the spawn. Under `reflect` each enemy attack-moves to its mirror
image on the ally side, where SMAX's heuristic heads as well, and under `surround` to the centre.
The other modes keep the attack points of the map.

`CombatEnv.reset` draws several layouts at once and keeps the first in which every unit lies
inside the arena by its wall margin, clear of every obstacle and clear of every other unit, see
`valid_layouts`. When none is, the episode starts from the map's own poses.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.combat import geometry
from crazyflow_experiments.combat.geometry import N_ARENA_WALLS
from crazyflow_experiments.combat.maps import CUBE_SIZE, cube_spheres
from crazyflow_experiments.combat.orca import RADIUS_PAD

if TYPE_CHECKING:
    from jax import Array
    from numpy.typing import NDArray

    from crazyflow_experiments.combat.maps import CombatMap

SPAWN_MODES = ("map", "uniform", "reflect", "surround", "surround_and_reflect")
SURROUND_SPREAD = 2.0 / 0.375  # SMAX's offsets of 2 m in radii of its marines
N_SURROUND_GROUPS = 4  # The corners of the arena
BOX_TEST_BATCH = 8  # Layouts the box test checks at once


def flight_band(
    combat_map: CombatMap, margin: NDArray[np.floating], height: tuple[float, float] | None
) -> tuple[NDArray, NDArray]:
    """Corners of the box the units start in: the arena less the margin, in the height band.

    Without a band of its own, a unit starts at least 1 m above the floor and below the ceiling,
    so it needs no lift into the air, or within the arena where it is lower than 2 m.
    """
    low, high = combat_map.arena_box
    m = float(np.max(margin))
    low = low + m
    high = high - m
    if height is None:
        z_low, z_high = max(low[2], 1.0), min(high[2], combat_map.map_size[2] - 1.0)
        height = (z_low, z_high) if z_high > z_low else (low[2], high[2])
    low[2], high[2] = height
    if np.any(low >= high):
        raise ValueError(f"No room to start in between {low} and {high}")
    return low, high


def build_spawn(
    mode: str,
    combat_map: CombatMap,
    start_pos: NDArray[np.floating],
    margin: NDArray[np.floating],
    *,
    noise: tuple[float, float, float, float],
    height: tuple[float, float] | None,
    tries: int,
) -> Callable[[Array], tuple[Array, Array, Array]]:
    """Build the draw of `tries` candidate layouts of a mode.

    Args:
        mode: A mode of `SPAWN_MODES` other than `map`.
        combat_map: The map.
        start_pos: Nominal start positions of the map in the air, shape (n, 3).
        margin: Distance every unit keeps from the walls, shape (n,).
        noise: Largest offsets in x, y, z and yaw of `uniform`.
        height: Flight band `(low, high)` of the start heights, None for the default.
        tries: Number of candidate layouts per draw.

    Returns:
        A function `key -> (pos, yaw, attack_point)` of shapes (tries, n, 3), (tries, n) and
        (tries, e, 3).
    """
    if mode not in SPAWN_MODES or mode == "map":
        raise ValueError(f"Unknown spawn mode {mode}")
    if tries < 1:
        raise ValueError(f"Spawn tries {tries} must be positive")
    a, e = combat_map.n_allies, combat_map.n_enemies
    low, high = flight_band(combat_map, margin, height)
    center = (low + high) / 2
    start_pos = np.asarray(start_pos, dtype=np.float64)
    start_yaw = combat_map.start_rpy[:, 2]
    noise = np.asarray(noise, dtype=np.float64)

    def uniform(key: Array) -> tuple[Array, Array, Array]:
        u = jax.random.uniform(key, (combat_map.n_units, 4), minval=-1.0, maxval=1.0) * noise
        attack = jnp.asarray(combat_map.attack_point)
        return start_pos + u[:, :3], start_yaw + u[:, 3], attack

    def reflect(key: Array) -> tuple[Array, Array, Array]:
        ally_key, extra_key = jax.random.split(key)
        half_low, half_high = low.copy(), high.copy()
        half_high[0] = min(high[0], 0.0)
        allies = jax.random.uniform(ally_key, (a, 3), minval=half_low, maxval=half_high)
        mirror = jnp.array([-1.0, 1.0, 1.0])
        extra_low, extra_high = low.copy(), high.copy()
        extra_low[0] = max(low[0], 0.0)
        extra = jax.random.uniform(
            extra_key, (max(e - a, 0), 3), minval=extra_low, maxval=extra_high
        )
        enemies = jnp.concatenate([allies[:e] * mirror, extra])
        pos = jnp.concatenate([allies, enemies])
        yaw = jnp.concatenate([jnp.zeros(a), jnp.full(e, jnp.pi)])
        return pos, yaw, enemies * mirror

    def surround(key: Array) -> tuple[Array, Array, Array]:
        side_key, ally_key, enemy_key = jax.random.split(key, 3)
        spread = np.minimum(SURROUND_SPREAD * combat_map.radius.max(), (high - low) / 2)
        corners = np.array(
            [[x, y, center[2]] for x in (low[0], high[0]) for y in (low[1], high[1])]
        )

        def draw(key: Array, n_inside: int, n_outside: int) -> tuple[Array, Array]:
            noise_key, group_key, t_key, outside_key = jax.random.split(key, 4)
            inside = (
                center + jax.random.uniform(noise_key, (n_inside, 3), minval=-1, maxval=1) * spread
            )
            group = jax.random.randint(group_key, (n_outside,), 0, N_SURROUND_GROUPS)
            t = jax.random.uniform(t_key, (N_SURROUND_GROUPS, 1))
            groups = t * center + (1 - t) * corners
            offset = jax.random.uniform(outside_key, (n_outside, 3), minval=-1, maxval=1) * spread
            return inside, groups[group] + offset

        ally_inside, enemy_outside = draw(ally_key, a, e)
        enemy_inside, ally_outside = draw(enemy_key, e, a)
        allies_in = jax.random.bernoulli(side_key)
        pos = jnp.where(
            allies_in,
            jnp.concatenate([ally_inside, enemy_outside]),
            jnp.concatenate([ally_outside, enemy_inside]),
        )
        to_center = center - pos
        yaw = jnp.arctan2(to_center[:, 1], to_center[:, 0])
        return pos, yaw, jnp.broadcast_to(jnp.asarray(center), (e, 3))

    def surround_and_reflect(key: Array) -> tuple[Array, Array, Array]:
        pick_key, surround_key, reflect_key = jax.random.split(key, 3)
        use_surround = jax.random.bernoulli(pick_key)
        return jax.tree.map(
            lambda s, r: jnp.where(use_surround, s, r), surround(surround_key), reflect(reflect_key)
        )

    draw_one = {
        "uniform": uniform,
        "reflect": reflect,
        "surround": surround,
        "surround_and_reflect": surround_and_reflect,
    }[mode]

    def draw(key: Array) -> tuple[Array, Array, Array]:
        pos, yaw, attack = jax.vmap(draw_one)(jax.random.split(key, tries))
        return pos.astype(jnp.float32), yaw.astype(jnp.float32), attack.astype(jnp.float32)

    return draw


def boxes_covered(combat_map: CombatMap) -> bool:
    """Whether the obstacle spheres cover every obstacle box, so clearing them clears the boxes.

    The track spheres cover their boxes by construction. The presets cut their boxes into whole
    cubes, which cover a box only where its sizes are whole multiples of the cube.
    """
    if combat_map.wall_planes:
        return True
    boxes = combat_map.render_obs[N_ARENA_WALLS:]
    sizes = np.array([b["size"] for b in boxes], dtype=np.float64).reshape(-1, 3) / CUBE_SIZE
    return bool(np.allclose(sizes, np.round(sizes)) and np.all(sizes >= 1))


def obstacle_spheres(combat_map: CombatMap) -> tuple[NDArray, NDArray, float]:
    """The obstacle spheres a spawn must clear, and how far the walls reach into the arena.

    The walls of a preset are spheres around 0.4 m cubes that reach into the arena, which the wall
    margin covers instead of their many spheres. Track walls are planes and reach nowhere.

    Returns:
        The centres (m, 3) and radii (m,) of the spheres of the obstacles inside the arena, and the
        reach of the walls past the arena box.
    """
    if combat_map.wall_planes or len(combat_map.render_obs) < N_ARENA_WALLS:
        return combat_map.obstacle_pos, combat_map.obstacle_radius, 0.0
    n_wall = sum(len(cube_spheres(w)) for w in combat_map.render_obs[:N_ARENA_WALLS])
    reach = float(np.sqrt(3 * CUBE_SIZE**2) / 2 - CUBE_SIZE / 2)  # Of a cube's sphere past its face
    return combat_map.obstacle_pos[n_wall:], combat_map.obstacle_radius[n_wall:], reach


def valid_layouts(
    pos: Array,
    quat: Array,
    radius: NDArray[np.floating],
    margin: NDArray[np.floating],
    arena: tuple[NDArray, NDArray],
    spheres: tuple[NDArray, NDArray],
    obstacles: dict[str, NDArray] | None,
) -> Array:
    """Which candidate layouts may start an episode.

    Every unit must lie inside the arena by its wall margin and above the lowest flight height,
    must not overlap any obstacle sphere or other unit as ORCA3D counts overlaps, with the radii
    and both pads, and must touch no obstacle box. Where the spheres cover every box, see
    `boxes_covered`, clearing them clears the boxes, and the box test is skipped.

    Args:
        pos: Start positions of the layouts, shape (k, n, 3).
        quat: Start attitudes, shape (k, n, 4).
        radius: ORCA radius of every unit, shape (n,).
        margin: Wall margin of every unit, shape (n,).
        arena: Corners `(low, high)` of the arena box.
        spheres: Centres (m, 3) and radii (m,) of the obstacle spheres to clear.
        obstacles: The laser and contact boxes of `geometry.laser_obstacles`, None to skip the
            box test.

    Returns:
        A mask of the valid layouts, shape (k,).
    """
    low, high = arena
    m = jnp.asarray(margin, pos.dtype)[:, None]
    inside = jnp.all((pos >= low + m) & (pos <= high - m), axis=(-1, -2))
    inside &= jnp.all(pos[..., 2] > geometry.MIN_FLIGHT_HEIGHT, axis=-1)
    r = jnp.asarray(radius, pos.dtype) + RADIUS_PAD
    centers, sphere_radius = spheres
    if len(sphere_radius):
        c = jnp.asarray(centers, pos.dtype)
        # Squared distances as |p|^2 + |c|^2 - 2 p.c, without the (k, n, m, 3) differences
        dist_sq = (pos**2).sum(-1)[..., None] + (c**2).sum(-1) - 2 * pos @ c.T
        reach = r[:, None] + jnp.asarray(sphere_radius, pos.dtype) + RADIUS_PAD
        clear = jnp.all(dist_sq > reach**2, axis=(-1, -2))
    else:
        clear = jnp.ones(pos.shape[0], bool)
    apart = jnp.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1) > r[:, None] + r[None, :]
    apart = jnp.all(apart | np.eye(pos.shape[1], dtype=bool), axis=(-1, -2))
    if obstacles is None:
        return inside & clear & apart
    # In batches over the layouts, which bounds the memory of the box test for any number of them
    touching = jax.lax.map(
        lambda pq: jnp.any(geometry.contact_pairs(pq[0], pq[1], obstacles)[1][:, 1:]),
        (pos, quat),
        batch_size=BOX_TEST_BATCH,
    )
    return inside & clear & apart & ~touching
