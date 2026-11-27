"""Contacts and laser ray tests of SimpleCAAviary through MuJoCo, on the MJX model of the Crazyflow sim.

The alternative to the analytic tests of `geometry.py`. `add_obstacles` rebuilds the MuJoCo model of
the sim with pybullet's collision shapes: every drone gets the 32-sided prism hull of `cf2_cs.urdf`
as a convex mesh in place of Crazyflow's collision sphere, and the boxes of `render_obs[6:]` join
the floor plane, which stands in for the top of pybullet's ground box. `contact_pairs` then reads
MJX's contacts and `laser_hit` casts `mjx.ray`, both on the MJX data that `sync_sim2mjx` updates.

Rays and contacts see separate geoms. The rays see the hulls grown by the collision margin and the
graze tolerance of `geometry.laser_hit`, the same polytopes as the analytic laser, and the boxes and
the floor as they are. MJX supports no contact margin on meshes, so the contact geoms are grown
instead: the hulls by the margin plus half of pybullet's contact distance, the boxes by the other
half and the floor raised by it. Two contact geoms then interpenetrate where pybullet reports a
contact, except that the boxes grow with sharp corners where Bullet would round them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from crazyflow_experiments.combat.geometry import (
    COLLISION_MARGIN,
    CONTACT_DISTANCE,
    N_ARENA_WALLS,
    RAY_GRAZE_TOLERANCE,
    drone_hull_vertices,
)

if TYPE_CHECKING:
    from crazyflow.sim import Sim
    from jax import Array
    from mujoco.mjx import Data, Model
    from numpy.typing import NDArray

HULL_MESH, CONTACT_HULL_MESH = "cf2cs_hull", "cf2cs_contact_hull"
RAY_GROUP, CONTACT_GROUP = 3, 4  # Both hidden in renders
OBSTACLE_RGBA = (176 / 255, 155 / 255, 113 / 255, 1.0)  # The box colour of SimpleCAAviary
RAY_GEOMGROUP = (True, False, False, True, False, False)  # Floor, boxes and ray hulls


@dataclass(frozen=True)
class SceneIndex:
    """What each geom of the rebuilt model is to the combat scene.

    Attributes:
        geom_drone: Drone index of each geom, -1 for the floor, the boxes and visuals.
        geom_obstacle: Obstacle index of each geom in the order of `geometry.laser_obstacles`, 0
            for the floor, -1 for drones and visuals.
        n_drones: Drones per world.
        n_obstacles: The floor and the boxes.
    """

    geom_drone: NDArray[np.int32]
    geom_obstacle: NDArray[np.int32]
    n_drones: int
    n_obstacles: int


def add_obstacles(sim: Sim, render_obs: list[dict], collision: bool = True) -> SceneIndex:
    """Rebuild the MuJoCo model of the sim with the drone hulls and the boxes of the map.

    The geoms go into a fresh spec of the sim, which replaces `sim.spec` before `sim.build_mjx`
    rebuilds the model. Not into the existing `sim.spec` as lsy_drone_racing loads its track: that
    spec is already compiled, and in MuJoCo 3.3.7 geoms added to a body of a compiled spec shift the
    edits of other geoms onto the wrong geoms in the next compile, so the collision spheres of all
    drones but the first would keep colliding and block the rays.

    Args:
        sim: The Crazyflow sim, rebuilt in place.
        render_obs: The `render_obs` of the map, dicts with `pos`, `ori` (xyzw) and `size`.
        collision: Whether to add the hulls and the grown contact geoms of `contact_pairs` and
            `laser_hit`. Without them the scene holds only the visible boxes, all a render needs,
            and skips MJX's check of the 32-sided contact hull, whose two caps have more than the
            20 vertices MJX warns about. The hull stays 32-sided, as pybullet's: 16 sides miss about
            5 % of the drone and box contacts pybullet reports.

    Returns:
        The index of the geoms of the rebuilt model, without drone geoms if collision is off.
    """
    spec = sim.build_mjx_spec()
    grow = CONTACT_DISTANCE / 2
    if collision:
        spec.add_mesh(
            name=HULL_MESH,
            uservert=drone_hull_vertices(COLLISION_MARGIN + RAY_GRAZE_TOLERANCE).ravel(),
        )
        spec.add_mesh(
            name=CONTACT_HULL_MESH, uservert=drone_hull_vertices(COLLISION_MARGIN + grow).ravel()
        )
    for i in range(sim.n_drones):
        for name in (f"col_sphere:{i}", f"col_box:{i}"):
            geom = spec.geom(name)
            geom.contype, geom.conaffinity, geom.rgba = 0, 0, (0, 0, 0, 0)  # No contacts, no rays
        if not collision:
            continue
        body = spec.body(f"drone:{i}")
        for name, mesh, group, collides in (
            (f"hull:{i}", HULL_MESH, RAY_GROUP, 0),
            (f"contact_hull:{i}", CONTACT_HULL_MESH, CONTACT_GROUP, 1),
        ):
            body.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh,
                group=group,
                contype=collides,
                conaffinity=collides,
                rgba=(0.5, 0.5, 0.5, 1.0),  # mjx.ray skips transparent geoms
            )
    floor = spec.geom("floor")
    floor.contype, floor.conaffinity = 0, 0
    if collision:
        spec.worldbody.add_geom(
            name="contact_floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=(0, 0, 0.05),
            pos=(0, 0, grow),
            group=CONTACT_GROUP,
        )
    for k, box in enumerate(render_obs[N_ARENA_WALLS:]):
        x, y, z, w = box["ori"]
        half = np.asarray(box["size"]) / 2
        geoms = [(f"obstacle:{k}", half, 0, 0, box.get("rgba", OBSTACLE_RGBA))]
        if collision:
            geoms.append(
                (f"contact_obstacle:{k}", half + grow, CONTACT_GROUP, 1, (0.5, 0.5, 0.5, 1.0))
            )
        for name, size, group, collides, rgba in geoms:
            spec.worldbody.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=size,
                pos=box["pos"],
                quat=(w, x, y, z),
                group=group,
                contype=collides,
                conaffinity=collides,
                rgba=rgba,
            )
    sim.spec = spec
    sim.build_mjx()
    sim.data = sim.data.replace(core=sim.data.core.replace(mjx_synced=False))
    model = sim.mj_model
    geom_drone = np.full(model.ngeom, -1, dtype=np.int32)
    geom_obstacle = np.full(model.ngeom, -1, dtype=np.int32)
    n_boxes = len(render_obs) - N_ARENA_WALLS
    names = ("{}", "contact_{}") if collision else ("{}",)
    if collision:
        for i in range(sim.n_drones):
            geom_drone[[model.geom(f"hull:{i}").id, model.geom(f"contact_hull:{i}").id]] = i
    geom_obstacle[[model.geom(n.format("floor")).id for n in names]] = 0
    for k in range(n_boxes):
        geom_obstacle[[model.geom(n.format(f"obstacle:{k}")).id for n in names]] = k + 1
    return SceneIndex(geom_drone, geom_obstacle, sim.n_drones, n_boxes + 1)


def contact_pairs(index: SceneIndex, mjx_data: Data) -> tuple[Array, Array]:
    """Which drones touch each other and which touch the obstacles, from MJX's contacts.

    Args:
        index: The geom index of `add_obstacles`.
        mjx_data: MJX data of one world after collision detection.

    Returns:
        Drone pairs in contact, shape (n, n) with a false diagonal, and drones in contact with each
        obstacle, shape (n, b), as `geometry.contact_pairs`.
    """
    contact = mjx_data._impl.contact
    drone1 = jnp.asarray(index.geom_drone)[contact.geom1]
    drone2 = jnp.asarray(index.geom_drone)[contact.geom2]
    obstacle = jnp.maximum(
        jnp.asarray(index.geom_obstacle)[contact.geom1],
        jnp.asarray(index.geom_obstacle)[contact.geom2],
    )
    both = (drone1 >= 0) & (drone2 >= 0)
    touch = contact.dist < 0.0  # The grown contact geoms interpenetrate
    n, b = index.n_drones, index.n_obstacles
    drone = jnp.zeros((n, n), dtype=bool)
    drone = drone.at[drone1, drone2].max(touch & both, mode="drop")
    drone = drone | drone.T
    drone_of_obstacle = jnp.maximum(drone1, drone2)
    on_obstacle = touch & ~both & (obstacle >= 0) & (drone_of_obstacle >= 0)
    obstacles = jnp.zeros((n, b), dtype=bool)
    obstacles = obstacles.at[drone_of_obstacle, obstacle].max(on_obstacle, mode="drop")
    return drone, obstacles


def laser_hit(
    index: SceneIndex, mjx_model: Model, mjx_data: Data, start: Array, end: Array
) -> tuple[Array, Array]:
    """First body on the laser segment through `mjx.ray`, as `geometry.laser_hit`.

    Args:
        index: The geom index of `add_obstacles`.
        mjx_model: The MJX model of the sim.
        mjx_data: MJX data of one world after kinematics.
        start: Laser start, shape (3,).
        end: Laser end, shape (3,).

    Returns:
        The index of the drone hit first, -1 if the laser hits nothing or an obstacle first, and the
        hit fraction along the segment, inf for no hit.
    """
    dist, geom = mjx.ray(mjx_model, mjx_data, start, end - start, geomgroup=RAY_GEOMGROUP)
    on_segment = (geom >= 0) & (dist <= 1.0)
    drone = jnp.asarray(index.geom_drone)[jnp.maximum(geom, 0)]
    return jnp.where(on_segment, drone, -1), jnp.where(on_segment, dist, jnp.inf)
