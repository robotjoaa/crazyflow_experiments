"""Parity of the JAX ORCA3D port with the smaclike original on recorded reference steps.

The reference steps come from `crazyflow_experiments/combat/orca_reference.py`, which runs the
original in the maddpg_drone environment. The original stores its velocities as float32, so they
match to float32 precision.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import REPO_ROOT, module_requires_env

module_requires_env("combat")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from crazyflow_experiments.combat.maps import load_map  # noqa: E402
from crazyflow_experiments.combat.numerics import round5, trunc5  # noqa: E402
from crazyflow_experiments.combat.orca import build_orca3d  # noqa: E402

REFERENCE = np.load(REPO_ROOT / "tests" / "data" / "orca3d_reference.npz")
PRESETS = ("EMPTY", "BOX", "CORRIDOR", "BOX_V2")
TIES = {"": False, "_tie": True}  # Suffix of the reference outputs and tie_to_velocity
FLOAT32_TOL = 1e-6  # The original casts its velocities to float32
# In float32 the port may land up to three truncation steps off, on top of the float32 cast
TRUNCATION_TOL = 3e-5 + FLOAT32_TOL


def run_port(preset: str, tie: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the port on every recorded scene of the preset, with ties broken as the suffix says."""

    def get(key: str) -> np.ndarray:
        return REFERENCE[f"{preset}/{key}"]

    step = build_orca3d(
        REFERENCE["radius"],
        REFERENCE["pref_speed"],
        get("obstacle_pos"),
        get("obstacle_radius"),
        float(REFERENCE["dt"]),
        tie_to_velocity=TIES[tie],
    )
    inputs = [get(k) for k in ("pos", "vel", "goal", "active", "at_goal", "collision")]
    return tuple(np.asarray(x) for x in jax.jit(jax.vmap(step))(*inputs))


@pytest.mark.parametrize("tie", TIES)
@pytest.mark.parametrize("preset", PRESETS)
def test_matches_original_in_float64(preset: str, tie: str):
    """With x64 enabled the port picks the same velocity and flags as the original."""
    with jax.enable_x64(True):
        vel, at_goal, collision = run_port(preset, tie)
    np.testing.assert_allclose(vel, REFERENCE[f"{preset}/vel_out{tie}"], rtol=0, atol=FLOAT32_TOL)
    np.testing.assert_array_equal(at_goal, REFERENCE[f"{preset}/at_goal_out{tie}"])
    np.testing.assert_array_equal(collision, REFERENCE[f"{preset}/collision_out{tie}"])


@pytest.mark.parametrize("tie", TIES)
@pytest.mark.parametrize("preset", PRESETS)
def test_float32_picks_the_same_candidates(preset: str, tie: str):
    """In float32 only the five decimal truncation can differ, never the chosen candidate."""
    vel, at_goal, collision = run_port(preset, tie)
    np.testing.assert_allclose(
        vel, REFERENCE[f"{preset}/vel_out{tie}"], rtol=0, atol=TRUNCATION_TOL
    )
    np.testing.assert_array_equal(at_goal, REFERENCE[f"{preset}/at_goal_out{tie}"])
    np.testing.assert_array_equal(collision, REFERENCE[f"{preset}/collision_out{tie}"])


@pytest.mark.parametrize("device", sorted({"cpu", jax.default_backend()}))
def test_rounding_matches_python(device: str):
    """Rounding and truncation reproduce Python's round and int, also applied twice."""
    x = np.random.default_rng(0).uniform(-3, 3, 20_000)
    truncated = np.array([int(v * 10**5) / 10**5 for v in x])
    twice = np.array([int(v * 10**5) / 10**5 for v in truncated])
    rounded = np.array([round(v, 5) for v in x])
    with jax.enable_x64(True), jax.default_device(jax.devices(device)[0]):
        np.testing.assert_array_equal(jax.jit(trunc5)(x), truncated)
        np.testing.assert_array_equal(jax.jit(lambda v: trunc5(trunc5(v)))(x), twice)
        np.testing.assert_array_equal(jax.jit(round5)(x), rounded)


@pytest.mark.parametrize("tie_to_velocity", [False, True])
def test_vertical_symmetry(tie_to_velocity: bool):
    """A drone at a standstill command in the middle of the symmetric BOX_V2 arena.

    Moving up or down at the same speed, it should pick mirrored vertical velocities. The
    original breaks ties toward the bottom of its candidate sphere: down it dives at the inner
    shell speed, up it climbs slower. With ties broken toward the current velocity it mirrors.
    """
    m = load_map("test_2vs3")
    step = build_orca3d(
        m.radius[:1],
        m.speed[:1],
        m.obstacle_pos,
        m.obstacle_radius,
        1 / 30,
        tie_to_velocity=tie_to_velocity,
    )
    pos, flag = jnp.array([[0.0, 0.0, 2.0]]), jnp.array([False])

    def vz(v: float) -> float:
        return float(step(pos, jnp.array([[0.0, 0.0, v]]), pos, ~flag, flag, flag)[0][0, 2])

    down, up = vz(-0.3), vz(0.3)
    assert down == pytest.approx(-0.498, abs=1e-3)
    if tie_to_velocity:
        assert up == pytest.approx(-down, abs=1e-3)
    else:
        assert up == pytest.approx(0.365, abs=1e-3)


def lone_agent(fallback: str = "rvo", walls: tuple | None = None, obstacle: bool = True) -> tuple:
    """ORCA3D of one agent of radius 0.15 and speed 0.8, with one obstacle sphere at the origin."""
    step = build_orca3d(
        np.array([0.15]),
        np.array([0.8]),
        np.zeros((1, 3)) if obstacle else np.zeros((0, 3)),
        np.array([0.3]) if obstacle else np.zeros(0),
        1 / 30,
        tie_to_velocity=True,
        fallback=fallback,
        walls=walls,
    )
    return jax.jit(step)


def fly(step: tuple, pos: list[float], goal: list[float], steps: int = 1) -> np.ndarray:
    """Positions of the agent after each of its steps, moved by its ORCA velocity."""
    pos, vel = jnp.asarray([pos]), jnp.asarray([[0.0, 0.0, 0.0]])
    at_goal, collision, path = jnp.zeros(1, bool), jnp.zeros(1, bool), []
    for _ in range(steps):
        vel, at_goal, collision = step(
            pos, vel, jnp.asarray([goal]), jnp.ones(1, bool), at_goal, collision
        )
        pos = pos + vel / 30
        path.append(np.asarray(pos[0]))
    return np.array(path)


def test_least_violation_backs_out_of_an_overlapped_obstacle():
    """An agent inside an obstacle's margin flies on into it under rvo, out under least violation."""
    start, goal = [-0.5, 0.0, 2.0], [2.0, 0.0, 2.0]  # Overlapping the sphere, goal behind it
    obstacle = np.array([0.0, 0.0, 0.0])
    rvo = fly(lone_agent("rvo"), [start[0], 0, 0], [goal[0], 0, 0], steps=10)
    least = fly(lone_agent("least_violation"), [start[0], 0, 0], [goal[0], 0, 0], steps=10)
    assert np.linalg.norm(rvo[-1] - obstacle) < 0.5  # Deeper in
    assert np.linalg.norm(least[-1] - obstacle) > 0.5  # Backed out


def test_least_violation_keeps_the_admissible_choice():
    """Where some candidate is admissible, both fallbacks pick the same velocity."""
    rvo = fly(lone_agent("rvo"), [-2.0, 0.5, 0.0], [2.0, 0.5, 0.0], steps=20)
    least = fly(lone_agent("least_violation"), [-2.0, 0.5, 0.0], [2.0, 0.5, 0.0], steps=20)
    np.testing.assert_allclose(least, rvo)


def test_wall_planes_hold_agents_inside_the_arena():
    """An agent sent through a wall closes in on it but never comes within its radius and pads.

    The wall's time horizon slows the approach in proportion to the gap, so it ends near the margin.
    """
    walls = (np.array([-2.0, -2.0, 0.0]), np.array([2.0, 2.0, 4.0]))
    for fallback in ("rvo", "least_violation"):
        path = fly(
            lone_agent(fallback, walls, obstacle=False), [0.0, 0.0, 2.0], [5.0, 0.0, 2.0], 150
        )
        margin = 2.0 - 0.15 - 2 * 0.05
        assert path[:, 0].max() < margin  # Never within its radius and pads of the wall
        assert path[-1, 0] > margin - 0.3  # But close to them after five seconds


def test_wall_planes_leave_the_open_arena_alone():
    """Far from every wall an agent flies at its preferred velocity, as without walls."""
    walls = (np.array([-5.0, -5.0, 0.0]), np.array([5.0, 5.0, 4.0]))
    with_walls = fly(
        lone_agent("rvo", walls, obstacle=False), [-1.0, 0.0, 2.0], [1.0, 0.0, 2.0], 30
    )
    without = fly(lone_agent("rvo", None, obstacle=False), [-1.0, 0.0, 2.0], [1.0, 0.0, 2.0], 30)
    np.testing.assert_allclose(with_walls, without)


def test_rejects_unknown_fallbacks():
    """Only the original's fallback and least violation exist."""
    with pytest.raises(ValueError, match="fallback"):
        lone_agent("random")


STEP = 3.0 / 30  # accel_step of a 3 m/s^2 limit at 30 Hz


def reaching(radius: list[float], obstacle: bool = False, walls: tuple | None = None) -> tuple:
    """ORCA3D on the velocities within STEP of the last command, agents of speed 0.8."""
    step = build_orca3d(
        np.array(radius),
        np.full(len(radius), 0.8),
        np.zeros((1, 3)) if obstacle else np.zeros((0, 3)),
        np.array([0.3]) if obstacle else np.zeros(0),
        1 / 30,
        tie_to_velocity=True,
        fallback="least_violation",
        walls=walls,
        accel_step=STEP,
    )
    return jax.jit(step)


def fly_reaching(step: tuple, pos: list, goal: list, vel: list, steps: int) -> tuple:
    """Paths and commands of agents that fly their commands exactly, from the given velocities."""
    pos, vel, goal = (jnp.asarray(x, jnp.float32) for x in (pos, vel, goal))
    n = len(pos)
    at_goal, collision, paths, cmds = jnp.zeros(n, bool), jnp.zeros(n, bool), [], []
    for _ in range(steps):
        vel, at_goal, collision = step(pos, vel, goal, jnp.ones(n, bool), at_goal, collision, vel)
        pos = pos + vel / 30
        paths.append(np.asarray(pos))
        cmds.append(np.asarray(vel))
    return np.array(paths), np.array(cmds)


def test_reaching_changes_the_velocity_by_at_most_the_step():
    """From rest the agent speeds up by STEP a tick to its preferred speed, and no faster."""
    _, cmds = fly_reaching(reaching([0.15]), [[0, 0, 2]], [[3, 0, 2]], [[0, 0, 0]], 20)
    changes = np.linalg.norm(np.diff(cmds[:, 0], axis=0, prepend=0.0), axis=-1)
    assert changes.max() <= STEP + 1e-4
    np.testing.assert_allclose(
        np.linalg.norm(cmds[:, 0], axis=-1)[[0, 7, -1]], [0.1, 0.8, 0.8], atol=1e-4
    )


def test_reaching_avoids_a_head_on_drone_and_an_obstacle():
    """Two agents meeting head-on at full speed pass apart, and an agent clears an obstacle."""
    paths, cmds = fly_reaching(
        reaching([0.15, 0.15]),
        [[-1.5, 0, 2], [1.5, 0, 2]],
        [[3, 0, 2], [-3, 0, 2]],
        [[0.8, 0, 0], [-0.8, 0, 0]],
        120,
    )
    assert np.linalg.norm(paths[:, 0] - paths[:, 1], axis=-1).min() > 0.3  # Radii sum
    assert np.linalg.norm(np.diff(cmds, axis=0), axis=-1).max() <= STEP + 1e-4
    path, _ = fly_reaching(
        reaching([0.15], obstacle=True), [[-2, 0, 0]], [[2, 0, 0]], [[0.8, 0, 0]], 150
    )
    assert np.linalg.norm(path[:, 0], axis=-1).min() > 0.45  # Radius and obstacle radius
    assert path[-1, 0, 0] > 1.5  # And goes on to its goal


def test_reaching_slows_skipped_agents_and_stops_inactive_ones():
    """An agent in collision slows by STEP toward rest, an inactive one stops at once."""
    step = reaching([0.15, 0.15])
    pos = jnp.asarray([[-1, 0, 2], [1, 0, 2]], jnp.float32)
    last = jnp.asarray([[0.8, 0, 0], [0.8, 0, 0]], jnp.float32)
    collision = jnp.asarray([True, False])
    vel, _, _ = step(pos, last, pos + 1, jnp.ones(2, bool), jnp.zeros(2, bool), collision, last)
    np.testing.assert_allclose(np.asarray(vel[0]), [0.7, 0, 0], atol=1e-4)
    vel, _, _ = step(
        pos, last, pos + 1, jnp.asarray([True, False]), jnp.zeros(2, bool), jnp.zeros(2, bool), last
    )
    np.testing.assert_array_equal(np.asarray(vel[1]), 0.0)


def test_reaching_needs_the_last_command():
    """The last command is required with accel_step, and refused without it."""
    with pytest.raises(ValueError, match="last_cmd"):
        reaching([0.15])(
            jnp.zeros((1, 3)),
            jnp.zeros((1, 3)),
            jnp.ones((1, 3)),
            jnp.ones(1, bool),
            jnp.zeros(1, bool),
            jnp.zeros(1, bool),
        )
    with pytest.raises(ValueError, match="last_cmd"):
        lone_agent()(
            jnp.zeros((1, 3)),
            jnp.zeros((1, 3)),
            jnp.ones((1, 3)),
            jnp.ones(1, bool),
            jnp.zeros(1, bool),
            jnp.zeros(1, bool),
            jnp.zeros((1, 3)),
        )
