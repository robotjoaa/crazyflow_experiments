"""Contacts and laser hits through MuJoCo on the recorded pybullet scenes of the geometry test.

The MuJoCo route is the alternative to the analytic tests of `geometry.py`, which the geometry test
holds to tighter bounds. MJX's mesh collision misses no contact either, but reports more spurious
ones, up to centimetres out where hull edges cross.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from tests.conftest import REPO_ROOT, module_requires_env

module_requires_env("combat")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from crazyflow.sim.sim import sync_sim2mjx  # noqa: E402

from crazyflow_experiments.combat import drone, geometry, mujoco_scene  # noqa: E402

REFERENCE = np.load(REPO_ROOT / "tests" / "data" / "geometry_reference.npz")
LASER_PRESETS = ("BOX_V2", "BOX_SIMPLE", "EMPTY")
LASER_MISMATCH_RATE = 0.005  # As the analytic laser, rays grazing a hull may disagree with Bullet
SPURIOUS_CONTACT_RATE = 0.25  # Spurious contacts per contact pybullet reports


def synced_scene(prefix: str) -> tuple:
    """A sim with one world per recorded scene, the map's boxes and the MJX data synced."""
    pos, quat = REFERENCE[f"{prefix}/pos"], REFERENCE[f"{prefix}/quat"]
    sim = drone.build_sim(len(pos), pos.shape[1])
    boxes = [
        {"pos": b[:3], "ori": b[3:7], "size": b[7:]} for b in REFERENCE[f"{prefix}/render_obs"]
    ]
    index = mujoco_scene.add_obstacles(sim, boxes)
    states = sim.data.states.replace(
        pos=jnp.asarray(pos, jnp.float32), quat=jnp.asarray(quat, jnp.float32)
    )
    data, mjx_data = sync_sim2mjx(sim.data.replace(states=states), sim.mjx_data, sim.mjx_model)
    return sim, index, mjx_data


def test_contacts_never_miss_pybullet():
    """MJX finds every contact pybullet reports."""
    _, index, mjx_data = synced_scene("contacts")
    pairs = jax.jit(jax.vmap(lambda d: mujoco_scene.contact_pairs(index, d)))
    drone_contact, obstacle_contact = map(np.asarray, pairs(mjx_data))
    off = ~np.eye(drone_contact.shape[1], dtype=bool)
    for name, contact, expected in (
        ("drone", drone_contact[:, off], REFERENCE["contacts/drone_contact"][:, off]),
        ("obstacle", obstacle_contact, REFERENCE["contacts/obstacle_contact"]),
    ):
        assert not np.any(expected & ~contact), f"Missed {name} contacts"
        assert np.sum(contact & ~expected) < SPURIOUS_CONTACT_RATE * expected.sum()


@pytest.mark.parametrize("preset", LASER_PRESETS)
def test_laser_hits_what_pybullet_hits(preset: str):
    """mjx.ray hits the same body as p.rayTest, up to rays grazing a hull."""
    sim, index, mjx_data = synced_scene(f"laser/{preset}")
    pos, quat, length = (
        jnp.asarray(REFERENCE[f"laser/{preset}/{k}"], jnp.float32)
        for k in ("pos", "quat", "length")
    )
    n = pos.shape[1]

    def scene(pos: jax.Array, quat: jax.Array, length: jax.Array, data: jax.Array) -> jax.Array:
        def pair(i: jax.Array, j: jax.Array) -> jax.Array:
            start, end = geometry.laser_segment(pos[i], quat[i], pos[j], length[i, j])
            return mujoco_scene.laser_hit(index, sim.mjx_model, data, start, end)[0]

        i, j = jnp.meshgrid(jnp.arange(n), jnp.arange(n), indexing="ij")
        return jax.vmap(jax.vmap(pair))(i, j)

    hits = np.asarray(jax.jit(jax.vmap(scene))(pos, quat, length, mjx_data))
    expected = REFERENCE[f"laser/{preset}/hit"]
    pairs = ~np.eye(n, dtype=bool)[None].repeat(len(hits), axis=0)
    mismatch = np.mean(hits[pairs] != expected[pairs])
    assert mismatch <= LASER_MISMATCH_RATE, f"{mismatch:.2%} of lasers disagree with pybullet"


def test_render_scene_holds_only_the_boxes():
    """Without collision geoms the scene has the boxes but no hulls, and MJX warns about no mesh."""
    boxes = [{"pos": b[:3], "ori": b[3:7], "size": b[7:]} for b in REFERENCE["contacts/render_obs"]]
    sim = drone.build_sim(1, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # The 32-sided contact hull would warn
        index = mujoco_scene.add_obstacles(sim, boxes, collision=False)
    assert index.n_obstacles == 1 + len(boxes) - geometry.N_ARENA_WALLS
    assert np.all(index.geom_drone == -1)
    names = [sim.mj_model.geom(g).name for g in range(sim.mj_model.ngeom)]
    assert not any(n.startswith(("hull:", "contact_")) for n in names)
