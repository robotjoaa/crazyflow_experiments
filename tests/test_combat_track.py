"""lsy_drone_racing tracks as combat maps: scaled gates to fly and shoot through, walls that block."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import module_requires_env

module_requires_env("combat")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

from crazyflow_experiments.combat import drone, geometry, mujoco_scene  # noqa: E402
from crazyflow_experiments.combat.env import CombatEnv  # noqa: E402
from crazyflow_experiments.combat.geometry import N_ARENA_WALLS  # noqa: E402
from crazyflow_experiments.combat.maps import cover_spheres, load_map, load_track  # noqa: E402

SCALE = 2.0  # The scale of level2_2vs3
GATE = np.array([0.5, 0.25, 0.7]) * SCALE  # The first gate of level2, yaw -0.78
GATE_ROT = R.from_euler("z", -0.78)
NORMAL, LATERAL, UP = (
    GATE_ROT.apply([1.0, 0, 0]),
    GATE_ROT.apply([0, 1.0, 0]),
    np.array([0, 0, 1.0]),
)
OPENING = 0.4 * SCALE  # Inner edges of the collision bars of gate.xml at +-0.2 m


@pytest.fixture(scope="module")
def env() -> CombatEnv:
    """Two allies against three enemies on level2, scaled by two."""
    return CombatEnv("level2_2vs3")


def test_track_follows_the_racing_config():
    """Four gates of four bars and a stand, four poles and the safety box as arena, all scaled."""
    size, _, _, boxes = load_track("level2", SCALE)
    assert size == (10.0, 6.0, 4.0)  # Along x, y and z
    assert len(boxes) == N_ARENA_WALLS + 4 * 5 + 4
    gate_boxes = boxes[N_ARENA_WALLS : N_ARENA_WALLS + 5]
    bars = [b for b in gate_boxes if b["rgba"] == (0.5, 0.5, 0.5, 1.0)]
    assert len(bars) == 4
    for bar in bars:  # Each bar's inner edge lies on the opening
        local = GATE_ROT.inv().apply(np.asarray(bar["pos"]) - GATE)
        half = np.asarray(bar["size"]) / 2
        inner = np.abs(local[1:]).max() - half[1:][np.argmax(np.abs(local[1:]))]
        assert inner == pytest.approx(OPENING / 2)
    pole = boxes[-1]  # The last pole of level2 at (-0.5, -0.75, 1.55)
    np.testing.assert_allclose(pole["size"], [0.06, 0.06, 3.2])
    np.testing.assert_allclose(np.asarray(pole["pos"]) + [0, 0, 1.6], [-1.0, -1.5, 3.1])


def test_track_world_state_scales_every_axis_by_its_extent(env: CombatEnv):
    """The world state divides the offsets from the centre by the half extents along x, y and z."""
    np.testing.assert_allclose(env.half_size, [5.0, 3.0, 2.0])
    assert env.map.n_allies == 2 and env.map.n_enemies == 3


def test_spheres_cover_every_track_box_and_keep_the_gates_open():
    """Every point of a box lies in one of its spheres, and the bars reach little into the opening.

    The spheres of the thin bars reach less than 5 cm past the inner edges into the gate opening.
    """
    _, _, _, boxes = load_track("level2", SCALE)
    rng = np.random.default_rng(0)
    for box in boxes[N_ARENA_WALLS:]:
        centers, radius = cover_spheres(box)
        local = rng.uniform(-0.5, 0.5, (500, 3)) * np.asarray(box["size"])
        points = R.from_quat(box["ori"]).apply(local) + box["pos"]
        dist = np.linalg.norm(points[:, None] - centers[None], axis=-1)
        assert np.all(np.any(dist <= radius[None] + 1e-9, axis=-1))
    for bar in boxes[N_ARENA_WALLS + 1 : N_ARENA_WALLS + 5]:
        centers, radius = cover_spheres(bar)
        local = GATE_ROT.inv().apply(centers - GATE)
        reach = np.min(np.maximum(np.abs(local[:, 1]), np.abs(local[:, 2])) - radius)
        assert reach > OPENING / 2 - 0.05


def test_track_walls_are_planes_and_presets_keep_their_spheres():
    """The track's ORCA spheres are those of its obstacles alone, its walls are the arena box."""
    track = load_map("level2_2vs3")
    assert track.wall_planes
    n_spheres = sum(len(cover_spheres(b)[0]) for b in track.render_obs[N_ARENA_WALLS:])
    assert len(track.obstacle_pos) == n_spheres
    low, high = track.arena_box
    np.testing.assert_allclose(low, [-5.0, -3.0, 0.0])
    np.testing.assert_allclose(high, [5.0, 3.0, 4.0])
    assert not load_map("test_2vs3").wall_planes


def test_tracks_back_out_by_least_violation_and_presets_keep_rvo():
    """level2 steers by least violation unless told otherwise, the presets as the original."""
    assert CombatEnv("level2_2vs3").orca_fallback == "least_violation"
    assert CombatEnv("level2_2vs3", orca_fallback="rvo").orca_fallback == "rvo"
    assert CombatEnv("test_2vs3").orca_fallback == "rvo"


def test_moves_toward_a_wall_plane_are_masked(env: CombatEnv):
    """A unit next to a wall may not move into it, the probe keeps its radius and pads off it."""
    pos = env.park_spots.astype(np.float32)
    pos[0] = [4.6, 0.0, 2.0]  # 0.4 m from the wall at x = 5, facing it
    active = np.zeros(env.n_units, bool)
    active[0] = True
    can_move = np.asarray(
        env.can_move(jnp.asarray(pos), jnp.zeros(env.n_units), jnp.asarray(active))
    )
    assert not can_move[0, 2]  # East, toward the wall
    assert can_move[0, 3]  # West, back into the arena


def test_rejects_bad_scales():
    """A track scale must be positive."""
    with pytest.raises(ValueError, match="scale"):
        load_track("level2", 0.0)


def fly(env: CombatEnv, start: np.ndarray, goal: np.ndarray, steps: int = 200) -> np.ndarray:
    """Positions of a lone unit that ORCA3D steers from start to goal, the others parked."""
    orca = jax.jit(env.orca)
    pos = env.park_spots.astype(np.float32)
    pos[0] = start
    goals = pos.copy()
    goals[0] = goal
    active = np.zeros(env.n_units, bool)
    active[0] = True
    vel = np.zeros_like(pos)
    at_goal, collision = jnp.zeros(env.n_units, bool), jnp.zeros(env.n_units, bool)
    path = []
    for _ in range(steps):
        new_vel, at_goal, collision = orca(pos, vel, goals, active, at_goal, collision)
        vel = np.asarray(new_vel)
        pos = pos + vel * env.dt
        path.append(pos[0].copy())
    return np.array(path)


def touches_obstacle(env: CombatEnv, path: np.ndarray) -> bool:
    """Whether a level drone along the path touches any obstacle."""
    pos = jnp.asarray(
        np.concatenate(
            [path[:, None], np.broadcast_to(env.park_spots[1:], (len(path), env.n_units - 1, 3))], 1
        ),
        jnp.float32,
    )
    quat = jnp.tile(jnp.array([0.0, 0.0, 0.0, 1.0]), (env.n_units, 1))
    contacts = jax.vmap(lambda p: geometry.contact_pairs(p, quat, env.obstacles)[1][0])(pos)
    return bool(jnp.any(contacts))


def crossing(path: np.ndarray) -> np.ndarray:
    """Where the path crosses the plane of the gate, in the gate's lateral and up coordinates."""
    k = np.argmax((path - GATE) @ NORMAL > 0)
    assert k > 0, "The path never crosses the gate plane"
    return np.array([(path[k] - GATE) @ LATERAL, (path[k] - GATE) @ UP])


def test_orca_flies_through_the_gate(env: CombatEnv):
    """A unit sent through the opening flies straight through and arrives, touching nothing."""
    path = fly(env, GATE - NORMAL, GATE + NORMAL)
    np.testing.assert_allclose(crossing(path), 0.0, atol=0.02)
    assert np.linalg.norm(path[-1] - (GATE + NORMAL)) < 0.1
    assert not touches_obstacle(env, path)


@pytest.mark.parametrize("bar", [UP, LATERAL])
def test_orca_steers_clear_of_the_bars(env: CombatEnv, bar: np.ndarray):
    """A unit sent straight at a bar passes through the opening or around the gate, touching nothing."""
    offset = 0.56 * bar  # The bar centres lie 0.56 m from the gate centre
    path = fly(env, GATE - NORMAL + offset, GATE + NORMAL + offset)
    lateral, up = crossing(path)
    inside = max(abs(lateral), abs(up)) < OPENING / 2 - env.radius[0]
    outside = max(abs(lateral), abs(up)) > 0.72 + env.radius[0]  # Beyond the outer edge
    assert inside or outside
    assert not touches_obstacle(env, path)


def laser_target(env: CombatEnv, start: np.ndarray, end: np.ndarray) -> int:
    """The unit a laser from unit 0 at start hits, with unit 1 at end and the others parked."""
    pos = jnp.asarray(np.vstack([start, end, env.park_spots[2:]]), jnp.float32)
    quat = jnp.tile(jnp.array([0.0, 0.0, 0.0, 1.0]), (env.n_units, 1))
    hit, _ = geometry.laser_hit(
        jnp.asarray(start, jnp.float32), jnp.asarray(end, jnp.float32), pos, quat, env.obstacles
    )
    return int(hit)


def test_lasers_pass_the_opening_and_stop_at_the_bars(env: CombatEnv):
    """A laser through the opening hits its target, one through a bar or a pole hits nothing."""
    assert laser_target(env, GATE - 0.45 * NORMAL, GATE + 0.45 * NORMAL) == 1
    bar = GATE + 0.56 * UP
    assert laser_target(env, bar - 0.45 * NORMAL, bar + 0.45 * NORMAL) == -1
    pole = np.array([0.0, 1.5, 2.0])  # The first pole of level2, scaled
    assert laser_target(env, pole - [0.45, 0, 0], pole + [0.45, 0, 0]) == -1


def test_level2_episodes_start_clear_and_run(env: CombatEnv):
    """Every start pose is clear of the track, and random fights on it stay finite."""
    reset, step = jax.jit(env.reset), jax.jit(env.step_env)
    for seed in range(8):
        obs, state = reset(jax.random.key(seed))
        _, touching = geometry.contact_pairs(
            state.sim.states.pos[0], state.sim.states.quat[0], env.obstacles
        )
        assert not bool(jnp.any(touching))
    key = jax.random.key(0)
    for _ in range(100):
        key, act_key, step_key = jax.random.split(key, 3)
        acts = jax.random.categorical(act_key, jnp.where(state.avail, 0.0, -jnp.inf))
        obs, state, reward, _, _ = step(step_key, state, dict(zip(env.agents, acts)))
        assert all(np.all(np.isfinite(np.asarray(v))) for v in obs.values())
    assert np.all(np.abs(np.asarray(obs["world_state"])) <= 1.0 + 1e-6)


def test_render_scene_holds_the_track():
    """The MuJoCo scene of a track map has the floor and every track box as obstacles."""
    env = CombatEnv("level2_2vs3")
    sim = drone.build_sim(1, env.n_units)
    index = mujoco_scene.add_obstacles(sim, env.map.render_obs)
    assert index.n_obstacles == 1 + len(env.map.render_obs) - N_ARENA_WALLS
