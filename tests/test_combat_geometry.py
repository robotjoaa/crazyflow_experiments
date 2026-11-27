"""Parity of the JAX SimpleCAAviary geometry with the originals on recorded reference results.

The reference results come from `crazyflow_experiments/combat/geometry_reference.py`, which calls
the original methods of SimpleCAAviary, smaclike and pybullet in the maddpg_drone environment.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import REPO_ROOT, module_requires_env

module_requires_env("combat")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

from crazyflow_experiments.combat import geometry  # noqa: E402

REFERENCE = np.load(REPO_ROOT / "tests" / "data" / "geometry_reference.npz")
LASER_PRESETS = ("BOX_V2", "BOX_SIMPLE", "EMPTY")
MOVE_PRESETS = ("BOX_V2", "CORRIDOR", "EMPTY")
# Lasers grazing a hull within a millimetre may disagree with Bullet, see the geometry docstring
LASER_MISMATCH_RATE = 0.005


def ref(key: str) -> np.ndarray:
    """One array of the reference results."""
    return REFERENCE[key]


def test_attitude():
    """Rotation matrix, roll pitch yaw and smaclike heading match pybullet and rpy_to_global."""
    with jax.enable_x64(True):
        quat = ref("attitude/quat")
        np.testing.assert_allclose(
            geometry.quat_to_matrix(quat), ref("attitude/matrix"), atol=1e-12
        )
        np.testing.assert_allclose(geometry.quat_to_rpy(quat), ref("attitude/rpy"), atol=1e-12)
        heading = geometry.maca_heading(ref("attitude/rpy"))
        np.testing.assert_allclose(heading, ref("attitude/heading"), atol=1e-12)


def test_targeting():
    """point_inside_cone and point_inside_sphere agree with smaclike on every sample."""
    with jax.enable_x64(True):
        inside, azimuth, elevation, in_band = geometry.point_inside_cone(
            ref("cone/center"),
            ref("cone/point"),
            ref("cone/heading"),
            ref("cone/fov"),
            0.15,
            ref("cone/max_range"),
        )
        sphere = geometry.point_inside_sphere(
            ref("cone/point"), ref("cone/center"), ref("cone/max_range")
        )
    np.testing.assert_array_equal(inside, ref("cone/inside"))
    np.testing.assert_array_equal(azimuth, ref("cone/azimuth_sign"))
    np.testing.assert_array_equal(elevation, ref("cone/elevation_sign"))
    np.testing.assert_array_equal(in_band, ref("cone/in_band"))
    np.testing.assert_array_equal(sphere, ref("sphere/inside"))


def laser_hits(preset: str) -> np.ndarray:
    """Body each drone's laser hits when aimed at each other drone, -1 for none or an obstacle."""

    def get(key: str) -> np.ndarray:
        return ref(f"laser/{preset}/{key}")

    boxes = [{"pos": b[:3], "ori": b[3:7], "size": b[7:]} for b in get("render_obs")]
    obstacles = geometry.laser_obstacles(boxes)
    n = get("pos").shape[1]

    def scene(pos: jax.Array, quat: jax.Array, length: jax.Array) -> jax.Array:
        def pair(i: jax.Array, j: jax.Array) -> jax.Array:
            start, end = geometry.laser_segment(pos[i], quat[i], pos[j], length[i, j])
            return geometry.laser_hit(start, end, pos, quat, obstacles)[0]

        i, j = jnp.meshgrid(jnp.arange(n), jnp.arange(n), indexing="ij")
        return jax.vmap(jax.vmap(pair))(i, j)

    return np.asarray(jax.jit(jax.vmap(scene))(get("pos"), get("quat"), get("length")))


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
@pytest.mark.parametrize("preset", LASER_PRESETS)
def test_laser_hits_what_pybullet_hits(preset: str, x64: bool):
    """The laser hits the same body as p.rayTest, up to rays grazing a hull."""
    with jax.enable_x64(x64):
        hits = laser_hits(preset)
    expected = ref(f"laser/{preset}/hit")
    pairs = ~np.eye(hits.shape[1], dtype=bool)[None].repeat(len(hits), axis=0)
    mismatch = np.mean(hits[pairs] != expected[pairs])
    assert mismatch <= LASER_MISMATCH_RATE, f"{mismatch:.2%} of lasers disagree with pybullet"
    # The references exercise hits on the target, on other drones and blocked lasers
    assert np.mean(expected[pairs] >= 0) > 0.3 and np.mean(expected[pairs] == -1) > 0.1


@pytest.mark.parametrize("preset", MOVE_PRESETS)
def test_can_move(preset: str):
    """build_can_move reproduces __can_move for every active unit and direction."""

    def get(key: str) -> np.ndarray:
        return ref(f"moves/{preset}/{key}")

    can_move = geometry.build_can_move(
        ref("radius"),
        ref("pref_speed"),
        ref("scan_range"),
        get("obstacle_pos"),
        get("obstacle_radius"),
        tuple(get("map_size")),
    )
    with jax.enable_x64(True):
        result = np.asarray(jax.jit(jax.vmap(can_move))(get("pos"), get("yaw"), get("active")))
    active = get("active")
    np.testing.assert_array_equal(result[active], get("can_move")[active])
    assert 0.2 < np.mean(~get("can_move")[active]) < 0.8  # Both outcomes are exercised


@pytest.mark.parametrize("find_allies", [True, False], ids=["allies", "enemies"])
@pytest.mark.parametrize("preset", MOVE_PRESETS)
def test_visible_units(preset: str, find_allies: bool):
    """visible_units reproduces __find_neighbor within sight, including the collision flags."""

    def get(key: str) -> np.ndarray:
        return ref(f"moves/{preset}/{key}")

    name = "allies" if find_allies else "enemies"

    def visible(pos: jax.Array, active: jax.Array, collision: jax.Array) -> tuple:
        return geometry.visible_units(
            pos, ref("radius"), active, ref("is_ally"), collision, find_allies
        )

    with jax.enable_x64(True):
        mask, dist_sq, collision = map(
            np.asarray, jax.jit(jax.vmap(visible))(get("pos"), get("active"), get("collision"))
        )
    active = get("active")
    np.testing.assert_array_equal(mask[active], get(f"visible_{name}")[active])
    np.testing.assert_array_equal(dist_sq[active], get(f"dist_{name}")[active])
    np.testing.assert_array_equal(collision[active], get(f"collision_{name}")[active])


def test_ally_avail_actions():
    """Dead allies may only noop, live ones always stop and attack visible enemies in range."""
    alive = jnp.array([True, False])
    can_move = jnp.array([[True, False, True, False, True, False]] * 2)
    can_turn = jnp.array([False, True])
    visible = jnp.array([[True, True, False], [True, True, True]])
    dist_sq = jnp.array([[0.9, 1.1, 0.1], [0.1, 0.1, 0.1]])
    avail = geometry.ally_avail_actions(alive, can_move, can_turn, visible, dist_sq, jnp.ones(2))
    expected_live = [0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0]
    expected_dead = [1] + [0] * 12
    np.testing.assert_array_equal(avail, np.array([expected_live, expected_dead], dtype=bool))


def contact_ref(key: str) -> np.ndarray:
    """One array of the recorded contact scenes."""
    return ref(f"contacts/{key}")


def contact_disagreements() -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Pairs of drones, the ground and boxes with the port's and pybullet's verdict and distance."""
    boxes = [{"pos": b[:3], "ori": b[3:7], "size": b[7:]} for b in contact_ref("render_obs")]
    obstacles = geometry.laser_obstacles(boxes)
    pairs = jax.jit(jax.vmap(lambda p, q: geometry.contact_pairs(p, q, obstacles)))
    drone, obstacle = map(np.asarray, pairs(contact_ref("pos"), contact_ref("quat")))
    off = ~np.eye(drone.shape[1], dtype=bool)[None].repeat(len(drone), axis=0)
    ref_drone, ref_obstacle = contact_ref("drone_contact"), contact_ref("obstacle_contact")
    drone_dist, obstacle_dist = contact_ref("drone_dist"), contact_ref("obstacle_dist")
    return [
        ("drone", drone[off], ref_drone[off], drone_dist[off]),
        ("ground", obstacle[..., 0], ref_obstacle[..., 0], obstacle_dist[..., 0]),
        ("box", obstacle[..., 1:], ref_obstacle[..., 1:], obstacle_dist[..., 1:]),
    ]


@pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])
def test_contacts_never_miss_pybullet(x64: bool):
    """Every contact pybullet reports is found, extra ones lie within a millimetre of the threshold."""
    with jax.enable_x64(x64):
        disagreements = contact_disagreements()
    for name, contact, expected, dist in disagreements:
        assert expected.sum() > 500, f"Too few {name} contacts recorded"
        assert not np.any(expected & ~contact), f"Missed {name} contacts"
        extra = dist[contact & ~expected]
        assert np.all(extra < geometry.CONTACT_DISTANCE + 1e-3), f"{name} contacts too far out"
        assert len(extra) < 0.1 * expected.sum()


def test_collided():
    """Dead drones neither crash nor make others crash, obstacles kill live drones."""
    drone = jnp.array([[False, True, False], [True, False, False], [False, False, False]])
    obstacle = jnp.array([[False], [False], [True]])
    np.testing.assert_array_equal(
        geometry.collided(drone, obstacle, jnp.array([True, True, True])), [True, True, True]
    )
    np.testing.assert_array_equal(
        geometry.collided(drone, obstacle, jnp.array([True, False, False])), [False, False, False]
    )


def test_can_turn_limits_the_tilt_in_both_directions():
    """Turning needs roll and pitch below the limit in magnitude, as in 471c2fa."""
    rpy = jnp.array([[0.1, -0.1, 0.0], [-0.3, 0.0, 0.0], [0.0, -0.3, 1.0], [0.3, 0.0, 0.0]])
    quat = jnp.asarray(R.from_euler("xyz", np.asarray(rpy)).as_quat(), jnp.float32)
    np.testing.assert_array_equal(np.asarray(geometry.can_turn(quat)), [True, False, False, False])
