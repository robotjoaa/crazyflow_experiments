"""Geometry of SimpleCAAviary: attitude, targeting, the laser ray test, contacts and the action mask.

Faithful JAX ports of the pybullet original (`gym_pybullet_drones/envs/SimpleCAAviary.py` of the
maddpg_drone `dr` branch), smaclike and pybullet:

- `quat_to_matrix`, `quat_to_rpy`: pybullet's `getMatrixFromQuaternion`, `getEulerFromQuaternion`.
- `maca_heading`: `SimpleCAAviary.rpy_to_global`, the heading smaclike aims with.
- `point_inside_sphere`, `point_inside_cone`: `smaclike.util`.
- `laser_segment`, `laser_hit`: `_calc_laser` and the `p.rayTest` of `do_laser_action`.
- `contact_pairs`, `collided`: the `p.getContactPoints` of `BaseRLAviary._check_collision`.
- `build_can_move`, `can_turn`, `visible_units`, `ally_avail_actions`: the action mask that
  `_computeObs` stores and the learner reads through `get_avail_actions(load=True)`.

The laser hits what `p.rayTest` hits, so the shapes are pybullet's collision shapes. The ground is
the 30 x 30 x 10 box of `plane.urdf` below z = 0, the obstacles are the boxes of `render_obs[6:]`
(the six arena walls only exist as ORCA spheres) and every drone is the convex hull pybullet builds
from the cylinder of `cf2_cs.urdf`: a 32-sided prism around the radius 0.06 cylinder of half height
0.0125, grown by the collision margin of 0.001. A shape that contains the ray start never reports a
hit, but a laser aimed backwards or steeply down can pass through the shooter's own body and hit it.

Bullet's convex ray cast stops within a small distance of the surface, so it also reports rays that
pass a drone hull up to about 0.3 mm outside. The drone hulls here are grown by that tolerance,
which halves the disagreements with pybullet. Bullet's tolerance depends on the direction of the
ray and Bullet rounds the hull edges by the margin, which the prisms here keep sharp, so about 0.2 %
of lasers in random scenes still disagree. All of them graze the rim or a face of a hull within a
millimetre. Boxes report rays parallel to a face up to about 1 mm outside it, but growing them only
adds disagreements.

`p.getContactPoints` reports a pair while pybullet's distance between the shapes, the drone margins
included, stays below 1.78 mm. `contact_pairs` measures that distance with the separating axis
test on the hulls grown by the margin, in closed form per axis since both prism and box have one, which is exact where a face meets a face, an edge or a
vertex and falls short of the true distance where two edges or vertices meet at a corner. It may
therefore report contacts up to about 1 mm beyond Bullet's, but never misses one. Bullet reports
the ground from as low as 1.2 mm on, depending on the attitude, which the test does not model.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.combat.neighbors import select_neighbors
from crazyflow_experiments.combat.numerics import dot, norm, round5

if TYPE_CHECKING:
    from jax import Array
    from numpy.typing import NDArray

LASER_OFFSET = np.array([0.1, 0.0, 0.0])  # Laser muzzle in the body frame
COLLISION_MARGIN = 0.001  # pybullet's margin of convex hulls and boxes
RAY_GRAZE_TOLERANCE = 0.0003  # Bullet's ray cast reports rays passing this close to a drone hull
DRONE_HULL_SIDES = 32  # pybullet approximates URDF cylinders by a hull of 32 sides
DRONE_RADIUS = 0.06  # Collision cylinder of cf2_cs.urdf
DRONE_HALF_HEIGHT = 0.0125
GROUND_CENTER = np.array([0.0, 0.0, -5.0])  # Collision box of plane.urdf
GROUND_HALF_EXTENTS = np.array([15.0, 15.0, 5.0])
N_ARENA_WALLS = 6  # render_obs starts with the arena walls, which pybullet does not create
CONTACT_DISTANCE = 0.00178  # p.getContactPoints reports shapes closer than this, margins included

SIGHT_RANGE = 2.0  # AGENT_SIGHT_RANGE
MOVE_CHECK_HORIZON = 0.5  # __can_move probes 0.5 * pref_speed ahead
MIN_FLIGHT_HEIGHT = 0.3  # __can_move keeps the probe above this height
TURN_TILT_LIMIT = 0.2  # __can_turn allows turning below this roll and pitch
N_BASE_ACTIONS = 10  # Noop, stop, six moves and two turns precede the attack actions
# smaclike Direction: north, south, east, west, up, down in the heading frame
DIRECTIONS = np.array(
    [[0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64
)


def quat_to_matrix(quat: Array) -> Array:
    """Rotation matrix of xyzw quaternions, as pybullet's `getMatrixFromQuaternion`."""
    x, y, z, w = (quat[..., i] for i in range(4))
    s = 2.0 / (x * x + y * y + z * z + w * w)
    xs, ys, zs = x * s, y * s, z * s
    wx, wy, wz = w * xs, w * ys, w * zs
    xx, xy, xz = x * xs, x * ys, x * zs
    yy, yz, zz = y * ys, y * zs, z * zs
    rows = [
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ]
    return jnp.stack([jnp.stack(row, axis=-1) for row in rows], axis=-2)


def quat_to_rpy(quat: Array) -> Array:
    """Roll, pitch and yaw of xyzw quaternions, as pybullet's `getEulerFromQuaternion`."""
    x, y, z, w = (quat[..., i] for i in range(4))
    sqx, sqy, sqz, squ = x * x, y * y, z * z, w * w
    sarg = -2.0 * (x * z - w * y)
    roll = jnp.arctan2(2.0 * (y * z + w * x), squ - sqx - sqy + sqz)
    pitch = jnp.arcsin(jnp.clip(sarg, -1.0, 1.0))
    yaw = jnp.arctan2(2.0 * (x * y + w * z), squ + sqx - sqy - sqz)
    # At pitch +-pi/2 only roll + yaw is defined, pybullet sets roll to zero
    down, up = sarg <= -0.99999, sarg >= 0.99999
    roll = jnp.where(down | up, 0.0, roll)
    pitch = jnp.where(down, -0.5 * math.pi, jnp.where(up, 0.5 * math.pi, pitch))
    yaw = jnp.where(down, 2.0 * jnp.arctan2(x, -y), jnp.where(up, 2.0 * jnp.arctan2(-x, y), yaw))
    return jnp.stack([roll, pitch, yaw], axis=-1)


def maca_heading(rpy: Array) -> Array:
    """Heading `[yaw, elevation, 0]` that smaclike aims with, `SimpleCAAviary.rpy_to_global`."""
    roll, pitch, yaw = rpy[..., 0], rpy[..., 1], rpy[..., 2]
    horizontal = jnp.sqrt(
        (jnp.cos(pitch) * jnp.cos(yaw)) ** 2 + (jnp.cos(pitch) * jnp.sin(yaw)) ** 2
    )
    elevation = jnp.arctan2(jnp.sin(pitch), horizontal)
    return jnp.stack([yaw, elevation, jnp.zeros_like(roll)], axis=-1)


def point_inside_sphere(point: Array, center: Array, radius: Array | float) -> Array:
    """Port of smaclike's `point_inside_sphere`, with its early outs on box and diamond."""
    dpos = jnp.abs(point - center)
    in_box = jnp.all(dpos <= jnp.expand_dims(jnp.asarray(radius), -1), axis=-1)
    in_diamond = jnp.sum(dpos, axis=-1) <= radius
    return in_box & (in_diamond | (dot(dpos, dpos) <= radius**2))


def point_inside_cone(
    center: Array,
    point: Array,
    heading: Array,
    fov_range: Array,
    min_range: Array | float,
    max_range: Array | float,
) -> tuple[Array, Array, Array, Array]:
    """Port of smaclike's `point_inside_cone`, the field of view test of the attacks.

    Args:
        center: Position of the viewer, shape (..., 3).
        point: Position of the target, shape (..., 3).
        heading: smaclike heading `[yaw, elevation, _]` of the viewer, shape (..., 3).
        fov_range: Full azimuth and elevation opening of the cone, shape (..., 2).
        min_range: Closest distance, the target radius in smaclike.
        max_range: Farthest distance, the attack range.

    Returns:
        Whether the point is inside the cone, the sign of the azimuth error (zero inside the
        azimuth opening), the sign of the elevation error (zero inside the elevation opening) and
        whether the point lies within [min_range, max_range]. Outside that band the original returns
        None for the elevation sign, and the azimuth sign is 1 when too far and -1 when too close.
    """
    rel = point - center
    distance = round5(norm(rel))
    too_far, too_close = distance > max_range, distance < min_range
    azimuth = jnp.arctan2(rel[..., 1], rel[..., 0])
    elevation = jnp.arctan2(rel[..., 2], jnp.sqrt(rel[..., 0] ** 2 + rel[..., 1] ** 2))
    azimuth_error = jnp.mod(azimuth - heading[..., 0] + jnp.pi, 2 * jnp.pi) - jnp.pi
    elevation_error = elevation - heading[..., 1]
    azimuth_ok = jnp.abs(azimuth_error) < fov_range[..., 0] / 2
    elevation_ok = jnp.abs(elevation_error) < fov_range[..., 1] / 2
    azimuth_sign = jnp.where(azimuth_ok, 0, jnp.sign(azimuth_error)).astype(jnp.int32)
    elevation_sign = jnp.where(elevation_ok, 0, jnp.sign(elevation_error)).astype(jnp.int32)
    in_band = ~too_far & ~too_close
    azimuth_sign = jnp.where(too_far, 1, jnp.where(too_close, -1, azimuth_sign))
    elevation_sign = jnp.where(in_band, elevation_sign, 0)
    return in_band & azimuth_ok & elevation_ok, azimuth_sign, elevation_sign, in_band


def laser_segment(pos: Array, quat: Array, target_pos: Array, length: Array) -> tuple[Array, Array]:
    """Start and end of the laser, `_calc_laser`: from the muzzle straight at the target."""
    start = quat_to_matrix(quat) @ jnp.asarray(LASER_OFFSET, dtype=pos.dtype) + pos
    heading = (target_pos - start) / norm(target_pos - start)[..., None]
    return start, start + length[..., None] * heading


def _box_planes(half_extents: NDArray[np.floating]) -> tuple[NDArray, NDArray]:
    """Face normals and offsets of boxes, shape (b, 6, 3) and (b, 6)."""
    normals = np.concatenate([np.eye(3), -np.eye(3)])
    offsets = np.concatenate([half_extents, half_extents], axis=-1)
    return np.broadcast_to(normals, (len(half_extents), 6, 3)), offsets


def _drone_planes() -> tuple[NDArray, NDArray]:
    """Face normals and offsets of the drone hull, shape (34, 3) and (34,)."""
    angles = (np.arange(DRONE_HULL_SIDES) + 0.5) * 2 * np.pi / DRONE_HULL_SIDES
    sides = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=-1)
    apothem = DRONE_RADIUS * np.cos(np.pi / DRONE_HULL_SIDES)
    normals = np.concatenate([sides, [[0, 0, 1], [0, 0, -1]]])
    offsets = np.concatenate([np.full(DRONE_HULL_SIDES, apothem), np.full(2, DRONE_HALF_HEIGHT)])
    return normals, offsets + COLLISION_MARGIN + RAY_GRAZE_TOLERANCE


def drone_hull_vertices(offset: float) -> NDArray[np.float64]:
    """Vertices of the drone hull with every face moved out by offset, shape (64, 3)."""
    angles = np.arange(DRONE_HULL_SIDES) * 2 * np.pi / DRONE_HULL_SIDES
    radius = DRONE_RADIUS + offset / np.cos(np.pi / DRONE_HULL_SIDES)
    ring = radius * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    height = np.full((DRONE_HULL_SIDES, 1), DRONE_HALF_HEIGHT + offset)
    return np.concatenate([np.hstack([ring, height]), np.hstack([ring, -height])])


def laser_obstacles(render_obs: list[dict]) -> dict[str, NDArray[np.float64]]:
    """Static boxes the laser can hit: the ground and `render_obs[6:]`, as `_createObstacle` adds.

    Args:
        render_obs: The `render_obs` of the map, dicts with `pos`, `ori` (xyzw) and `size`.

    Returns:
        Box centres (b, 3), rotations (b, 3, 3) and half extents (b, 3), the ground first.
    """
    boxes = render_obs[N_ARENA_WALLS:]
    centers = np.array([GROUND_CENTER] + [b["pos"] for b in boxes], dtype=np.float64)
    quats = np.array([[0.0, 0.0, 0.0, 1.0]] + [b["ori"] for b in boxes], dtype=np.float64)
    half = np.array([GROUND_HALF_EXTENTS] + [np.array(b["size"]) / 2 for b in boxes])
    rotations = np.asarray(quat_to_matrix(jnp.asarray(quats)), dtype=np.float64)
    return {"center": centers, "rotation": rotations, "half_extents": half}


def _segment_polytopes(
    start: Array, end: Array, center: Array, rotation: Array, normals: Array, offsets: Array
) -> Array:
    """Entry fraction of the segment into convex polytopes, inf if it misses or starts inside.

    Polytopes are {x : n . R^T (x - c) <= h} with face normals n (s, p, 3) and offsets h (s, p).
    """
    local_start = jnp.einsum("sji,sj->si", rotation, start[None] - center)
    local_dir = jnp.einsum("sji,j->si", rotation, end - start)
    a = jnp.einsum("spi,si->sp", normals, local_dir)
    b = offsets - jnp.einsum("spi,si->sp", normals, local_start)
    inside = jnp.all(b >= 0.0, axis=-1)
    ratio = b / jnp.where(a == 0.0, 1.0, a)
    enter = jnp.max(jnp.where(a < 0.0, ratio, -jnp.inf), axis=-1)
    leave = jnp.min(jnp.where(a > 0.0, ratio, jnp.inf), axis=-1)
    blocked = jnp.any((a == 0.0) & (b < 0.0), axis=-1)  # Parallel and outside a face
    hit = ~inside & ~blocked & (enter <= leave) & (enter >= 0.0) & (enter <= 1.0)
    return jnp.where(hit, enter, jnp.inf)


def laser_hit(
    start: Array, end: Array, drone_pos: Array, drone_quat: Array, obstacles: dict[str, NDArray]
) -> tuple[Array, Array]:
    """First body on the laser segment, as `p.rayTest` reports it.

    Args:
        start: Laser start, shape (3,).
        end: Laser end, shape (3,).
        drone_pos: Positions of every drone body in the world, alive or not, shape (n, 3).
        drone_quat: Their xyzw attitudes, shape (n, 4).
        obstacles: The static boxes of `laser_obstacles`.

    Returns:
        The index of the drone hit first, -1 if the laser hits nothing or an obstacle first, and the
        hit fraction along the segment, inf for no hit.
    """
    n_drones = drone_pos.shape[0]
    drone_normals, drone_offsets = _drone_planes()
    box_normals, box_offsets = _box_planes(obstacles["half_extents"])
    # Pad the box faces with planes every point satisfies, so all shapes share one face count
    n_pad = drone_normals.shape[0] - box_normals.shape[1]
    box_normals = np.concatenate([box_normals, np.zeros((len(box_offsets), n_pad, 3))], axis=1)
    box_offsets = np.concatenate([box_offsets, np.ones((len(box_offsets), n_pad))], axis=1)
    dtype = drone_pos.dtype
    center = jnp.concatenate([drone_pos, jnp.asarray(obstacles["center"], dtype=dtype)])
    rotation = jnp.concatenate(
        [quat_to_matrix(drone_quat), jnp.asarray(obstacles["rotation"], dtype=dtype)]
    )
    normals = jnp.concatenate(
        [
            jnp.broadcast_to(
                jnp.asarray(drone_normals, dtype=dtype), (n_drones, *drone_normals.shape)
            ),
            jnp.asarray(box_normals, dtype=dtype),
        ]
    )
    offsets = jnp.concatenate(
        [
            jnp.broadcast_to(
                jnp.asarray(drone_offsets, dtype=dtype), (n_drones, len(drone_offsets))
            ),
            jnp.asarray(box_offsets, dtype=dtype),
        ]
    )
    fraction = _segment_polytopes(start, end, center, rotation, normals, offsets)
    first = jnp.argmin(fraction)
    hit = jnp.isfinite(fraction[first]) & (first < n_drones)
    return jnp.where(hit, first, -1), fraction[first]


def _hull_support(axes: Array, rotation: Array) -> Array:
    """Half width of the drone hull grown by the margin along the unit axes (k, 3).

    The prism is symmetric, so its half width is its support: the height term plus the ring vertex
    whose direction lies closest to the axis.
    """
    local = axes @ rotation
    step = 2 * np.pi / DRONE_HULL_SIDES
    radius = DRONE_RADIUS + COLLISION_MARGIN / np.cos(step / 2)
    planar = jnp.hypot(local[:, 0], local[:, 1])
    angle = jnp.arctan2(local[:, 1], local[:, 0])
    off_vertex = jnp.abs(jnp.mod(angle + step / 2, step) - step / 2)
    height = DRONE_HALF_HEIGHT + COLLISION_MARGIN
    return height * jnp.abs(local[:, 2]) + radius * planar * jnp.cos(off_vertex)


def _box_support(axes: Array, rotation: Array, half_extents: Array) -> Array:
    """Half width of a box along the unit axes (k, 3)."""
    return jnp.abs(axes @ rotation) @ half_extents


def _cross_axes(a: Array, b: Array) -> Array:
    """Unit cross products of every edge direction in a (p, 3) with every one in b (q, 3).

    Parallel edges give a zero axis, whose gap of zero never decides a test against a positive
    threshold.
    """
    cross = jnp.cross(a[:, None], b[None]).reshape(-1, 3)
    length = norm(cross)[:, None]
    return jnp.where(length > 1e-9, cross / jnp.where(length > 1e-9, length, 1.0), 0.0)


def contact_pairs(
    drone_pos: Array, drone_quat: Array, obstacles: dict[str, NDArray]
) -> tuple[Array, Array]:
    """Which drones touch each other and which touch the obstacles, as `p.getContactPoints` reports.

    Args:
        drone_pos: Positions of every drone body, alive or not, shape (n, 3).
        drone_quat: Their xyzw attitudes, shape (n, 4).
        obstacles: The ground and boxes of `laser_obstacles`.

    Returns:
        Drone pairs in contact, shape (n, n) with a false diagonal, and drones in contact with each
        obstacle, shape (n, b).
    """
    dtype = drone_pos.dtype
    # Faces and edges of the prism share their directions, half the sides up to sign plus the axis
    angles = (np.arange(DRONE_HULL_SIDES // 2) + 0.5) * 2 * np.pi / DRONE_HULL_SIDES
    sides = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=-1)
    drone_axes = jnp.asarray(np.concatenate([sides, [[0.0, 0.0, 1.0]]]), dtype=dtype)
    rotation = quat_to_matrix(drone_quat)
    axes = jnp.einsum("nij,kj->nki", rotation, drone_axes)
    box_rotation = jnp.asarray(obstacles["rotation"], dtype=dtype)
    box_axes = jnp.swapaxes(box_rotation, -1, -2)  # The columns are the face normals
    box_half = jnp.asarray(obstacles["half_extents"], dtype=dtype)
    box_center = jnp.asarray(obstacles["center"], dtype=dtype)

    # Both shapes are symmetric about their centre, so the gap along an axis is the projected
    # distance of the centres less both half widths
    def drone_gap(i: Array, j: Array) -> Array:
        all_axes = jnp.concatenate([axes[i], axes[j], _cross_axes(axes[i], axes[j])])
        centers = jnp.abs(all_axes @ (drone_pos[j] - drone_pos[i]))
        support = _hull_support(all_axes, rotation[i]) + _hull_support(all_axes, rotation[j])
        return jnp.max(centers - support)

    def obstacle_gap(i: Array, k: Array) -> Array:
        all_axes = jnp.concatenate([axes[i], box_axes[k], _cross_axes(axes[i], box_axes[k])])
        centers = jnp.abs(all_axes @ (box_center[k] - drone_pos[i]))
        support = _hull_support(all_axes, rotation[i])
        support = support + _box_support(all_axes, box_rotation[k], box_half[k])
        return jnp.max(centers - support)

    n, n_boxes = drone_pos.shape[0], box_center.shape[0]
    i, j = jnp.triu_indices(n, k=1)
    drone = jnp.zeros((n, n), dtype=bool).at[i, j].set(jax.vmap(drone_gap)(i, j) < CONTACT_DISTANCE)
    i, k = jnp.meshgrid(jnp.arange(n), jnp.arange(n_boxes), indexing="ij")
    obstacle = jax.vmap(jax.vmap(obstacle_gap))(i, k) < CONTACT_DISTANCE
    return drone | drone.T, obstacle


def collided(drone_contact: Array, obstacle_contact: Array, alive: Array) -> Array:
    """Live drones that crash, `BaseRLAviary._check_collision` after take off.

    A dead drone stays out of the check, and its collisions with every other drone are disabled.

    Args:
        drone_contact: Drone pairs in contact, shape (n, n).
        obstacle_contact: Drones in contact with each obstacle, shape (n, b).
        alive: Which drones are alive, shape (n,).

    Returns:
        Which drones crash, shape (n,).
    """
    hit_drone = jnp.any(drone_contact & alive[None], axis=-1)
    return alive & (hit_drone | jnp.any(obstacle_contact, axis=-1))


def can_turn(quat: Array) -> Array:
    """`__can_turn`: roll and pitch both smaller than the limit in magnitude."""
    rpy = quat_to_rpy(quat)
    return (jnp.abs(rpy[..., 0]) < TURN_TILT_LIMIT) & (jnp.abs(rpy[..., 1]) < TURN_TILT_LIMIT)


def build_can_move(
    radius: NDArray[np.floating],
    pref_speed: NDArray[np.floating],
    scan_range: NDArray[np.floating],
    obstacle_pos: NDArray[np.floating],
    obstacle_radius: NDArray[np.floating],
    map_size: tuple[float, float, float],
    max_neighbors: int = 16,
    wall_margin: NDArray[np.floating] | None = None,
) -> Callable[[Array, Array, Array], Array]:
    """Build `__can_move` for every unit slot: may the unit step in each of the six directions.

    The probe sits `0.5 * pref_speed` ahead in the heading frame. It must stay inside the map and
    above `MIN_FLIGHT_HEIGHT`, and must not overlap any agent or obstacle among the neighbours the
    kd-tree finds within `(radius + minimum_scan_range)**2`.

    Args:
        radius: Radius of every unit slot, shape (n,).
        pref_speed: Preferred speed of every unit slot.
        scan_range: `minimum_scan_range` of every unit slot.
        obstacle_pos: Centres of the ORCA obstacle spheres, `maca_obs`, shape (m, 3).
        obstacle_radius: Radii of the obstacle spheres, shape (m,).
        map_size: The extents of the arena along x, y and z, smaclike's `[width, length, height]`.
            The original keeps x within the length and y within the width, which swaps the axes
            of non-square presets such as the corridor. Their walls of spheres keep the units in
            the arena regardless. The check with `wall_margin` uses the true axes.
        max_neighbors: `maxNeighbors` of the smaclike agents.
        wall_margin: Distance every unit slot's probe must keep from the walls and the floor, for
            maps whose walls are no obstacle spheres. None checks the bare map bounds, as the
            original does for its walls of spheres.

    Returns:
        A function `(pos, yaw, active) -> can_move` for one world. `pos` (n, 3) and `yaw` (n,) are
        the smaclike position and heading yaw of every slot, `active` (n,) marks the units in the
        MACA env. `can_move` has shape (n, 6), in the order of `DIRECTIONS`.
    """
    radius = np.asarray(radius, dtype=np.float64)
    n = len(radius)
    width, length, height = map_size
    obstacle_pos = np.asarray(obstacle_pos, dtype=np.float64).reshape(-1, 3)
    obstacle_radius = np.asarray(obstacle_radius, dtype=np.float64).reshape(-1)
    query_radius = np.repeat(radius, len(DIRECTIONS))
    range_sq = np.repeat((radius + np.asarray(scan_range)) ** 2, len(DIRECTIONS))
    owner = np.repeat(np.arange(n), len(DIRECTIONS))
    all_radius = np.concatenate([radius, obstacle_radius])
    horizon = MOVE_CHECK_HORIZON * np.asarray(pref_speed, dtype=np.float64)

    def can_move(pos: Array, yaw: Array, active: Array) -> Array:
        cos, sin = jnp.cos(yaw)[:, None], jnp.sin(yaw)[:, None]
        dx, dy, dz = DIRECTIONS[None, :, 0], DIRECTIONS[None, :, 1], DIRECTIONS[None, :, 2]
        step = jnp.stack([dx * cos - dy * sin, dx * sin + dy * cos, dz + 0.0 * cos], -1)
        probe = pos[:, None] + step * jnp.asarray(horizon, dtype=pos.dtype)[:, None, None]
        if wall_margin is None:
            in_map = (
                (jnp.abs(probe[..., 0]) < length / 2)
                & (jnp.abs(probe[..., 1]) < width / 2)
                & (probe[..., 2] > MIN_FLIGHT_HEIGHT)
                & (probe[..., 2] < height)
            )
        else:
            margin = jnp.asarray(wall_margin, dtype=pos.dtype)[:, None]
            in_map = (
                (jnp.abs(probe[..., 0]) < width / 2 - margin)  # The extent along x
                & (jnp.abs(probe[..., 1]) < length / 2 - margin)
                & (probe[..., 2] > jnp.maximum(MIN_FLIGHT_HEIGHT, margin))
                & (probe[..., 2] < height - margin)
            )
        probe = probe.reshape(-1, 3)
        candidate = active[None, :] & (np.arange(n)[None, :] != owner[:, None])
        idx, selected, _, _ = select_neighbors(
            probe,
            query_radius,
            jnp.zeros(len(owner), dtype=bool),
            pos,
            radius,
            candidate,
            obstacle_pos,
            obstacle_radius,
            range_sq,
            max_neighbors,
        )
        all_pos = jnp.concatenate([pos, jnp.asarray(obstacle_pos, dtype=pos.dtype)])
        rel = all_pos[idx] - probe[:, None]
        nb_radius = jnp.asarray(all_radius, dtype=pos.dtype)[idx]
        overlap = dot(rel, rel) <= (query_radius[:, None] + nb_radius) ** 2
        blocked = jnp.any(selected & overlap, axis=-1).reshape(n, len(DIRECTIONS))
        return in_map & ~blocked

    return can_move


def visible_units(
    pos: Array,
    radius: NDArray[np.floating],
    active: Array,
    is_ally: NDArray[np.bool_],
    collision: Array,
    find_allies: bool,
    max_neighbors: int = 16,
) -> tuple[Array, Array, Array]:
    """`__find_neighbor` with `AGENT_SIGHT_RANGE_SQ` for every unit, among allies or enemies.

    The caller drops neighbours whose own `is_collision` is set, as `_computeObs` does.

    Args:
        pos: smaclike positions of every unit slot, shape (n, 3).
        radius: Radius of every unit slot, shape (n,).
        active: Units in the MACA env, shape (n,).
        is_ally: Faction of every unit slot, shape (n,).
        collision: `is_collision` of every unit before its query, shape (n,).
        find_allies: Search allies (`option=True`) or enemies (`option=False`).
        max_neighbors: `maxNeighbors` of the smaclike agents.

    Returns:
        The neighbour mask (n, n), the rounded squared distances (n, n) and `is_collision` after
        each unit's own query.
    """
    n = pos.shape[0]
    faction = is_ally if find_allies else ~np.asarray(is_ally)
    candidate = active[None, :] & ~np.eye(n, dtype=bool) & faction[None, :]
    no_obstacles = np.zeros((0, 3))
    idx, selected, metric, collision = select_neighbors(
        pos,
        radius,
        collision,
        pos,
        radius,
        candidate,
        no_obstacles,
        np.zeros(0),
        SIGHT_RANGE**2,
        max_neighbors,
    )
    rows = jnp.arange(n)[:, None]
    mask = jnp.zeros((n, n), dtype=bool).at[rows, idx].max(selected)
    dist_sq = (
        jnp.zeros((n, n), dtype=metric.dtype).at[rows, idx].add(jnp.where(selected, metric, 0))
    )
    return mask, dist_sq, collision


def ally_avail_actions(
    alive: Array,
    can_move: Array,
    can_turn: Array,
    enemy_visible: Array,
    enemy_dist_sq: Array,
    attack_range: Array,
) -> Array:
    """`__get_agent_avail_actions` as `_computeObs` calls it, with the visible enemies as targets.

    Attacking enemy j is available when it is visible and its squared distance is within the attack
    range. The original compares the squared distance from the kd-tree with the range itself.

    Args:
        alive: Alive allies, shape (a,).
        can_move: `build_can_move` of the allies, shape (a, 6).
        can_turn: `can_turn` of the allies, shape (a,).
        enemy_visible: Visible enemies of every ally, shape (a, e).
        enemy_dist_sq: Their rounded squared distances, shape (a, e).
        attack_range: Attack range of every ally, shape (a,).

    Returns:
        The (a, 10 + e) mask: noop, stop, six moves, two turns, one attack per enemy. Dead allies
        may only noop.
    """
    n_allies = alive.shape[0]
    turn = jnp.stack([can_turn, can_turn], axis=-1)
    attack = enemy_visible & (enemy_dist_sq <= attack_range[:, None])
    live = jnp.concatenate(
        [jnp.zeros((n_allies, 1), bool), jnp.ones((n_allies, 1), bool), can_move, turn, attack],
        axis=-1,
    )
    dead = jnp.zeros_like(live).at[:, 0].set(True)
    return jnp.where(alive[:, None], live, dead)
