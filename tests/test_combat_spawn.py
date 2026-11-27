"""Random start poses: every mode's layouts are valid, reproducible and shaped as SMACv2's."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import module_requires_env

module_requires_env("combat")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from crazyflow_experiments.combat import geometry, spawn  # noqa: E402
from crazyflow_experiments.combat.env import CombatEnv  # noqa: E402
from crazyflow_experiments.combat.orca import RADIUS_PAD  # noqa: E402

RANDOM_MODES = ("uniform", "reflect", "surround", "surround_and_reflect")


def starts(env: CombatEnv, n: int = 64) -> tuple[np.ndarray, np.ndarray, object]:
    """Start positions (n, units, 3) and attitudes (n, units, 4) of n resets, and the states."""
    _, state = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.key(0), n))
    return np.asarray(state.sim.states.pos[:, 0]), np.asarray(state.sim.states.quat[:, 0]), state


@pytest.mark.parametrize("name", ["level2_2vs3", "test_2vs2"])
@pytest.mark.parametrize("mode", RANDOM_MODES)
def test_random_starts_are_valid_and_vary(name: str, mode: str):
    """Every start keeps off the walls, the obstacles and the other units, and starts differ."""
    env = CombatEnv(name, spawn_mode=mode)
    pos, quat, state = starts(env)
    low, high = env.map.arena_box
    margin = env.spawn_margin[:, None]
    assert np.all((pos >= low + margin - 1e-5) & (pos <= high - margin + 1e-5))
    r = env.map.radius + RADIUS_PAD
    gaps = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1) + 10 * np.eye(env.n_units)
    assert np.all(gaps > r[:, None] + r[None])
    centers, radius = env.spawn_spheres
    if len(radius):
        dist = np.linalg.norm(pos[:, :, None] - centers[None, None], axis=-1)
        assert np.all(dist > r[None, :, None] + radius[None, None] + RADIUS_PAD - 1e-5)
    touching = jax.vmap(lambda p, q: geometry.contact_pairs(p, q, env.obstacles)[1])(
        jnp.asarray(pos), jnp.asarray(quat)
    )
    assert not np.any(np.asarray(touching))
    assert len({tuple(np.round(p[0], 4)) for p in pos}) > 32  # Mostly different starts
    np.testing.assert_allclose(np.asarray(state.unit_pos), pos, atol=1e-6)  # In the air already


def test_spawns_are_reproducible():
    """The same key starts the same layout."""
    env = CombatEnv("level2_2vs3", spawn_mode="surround_and_reflect")
    first, _, _ = starts(env, 8)
    second, _, _ = starts(env, 8)
    np.testing.assert_array_equal(first, second)


def test_reflect_mirrors_the_allies_and_aims_at_them():
    """Enemies start at the allies' mirror images and attack-move to the allies' side."""
    env = CombatEnv("level2_2vs3", spawn_mode="reflect")
    a = env.num_allies
    pos, yaw, attack = (np.asarray(x) for x in env.spawn(jax.random.key(3)))
    assert np.all(pos[:, :a, 0] <= 0.0)
    np.testing.assert_allclose(pos[:, a : 2 * a], pos[:, :a] * [-1.0, 1.0, 1.0], atol=1e-6)
    assert np.all(pos[:, 2 * a :, 0] >= 0.0)  # The third enemy has no ally to mirror
    np.testing.assert_allclose(attack, pos[:, a:] * [-1.0, 1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(yaw[:, :a], 0.0)
    np.testing.assert_allclose(yaw[:, a:], np.pi)


def test_surround_puts_one_faction_in_the_middle_facing_it():
    """One faction starts near the centre, and every unit faces the centre."""
    env = CombatEnv("level2_2vs3", spawn_mode="surround")
    a = env.num_allies
    pos, yaw, attack = (np.asarray(x) for x in env.spawn(jax.random.key(4)))
    low, high = spawn.flight_band(env.map, env.spawn_margin, None)
    center = (low + high) / 2
    spread = spawn.SURROUND_SPREAD * env.map.radius.max() + 1e-6
    near = np.all(np.abs(pos - center) <= spread, axis=-1)  # (tries, units)
    allies_in, enemies_in = np.all(near[:, :a], axis=1), np.all(near[:, a:], axis=1)
    assert np.all(allies_in | enemies_in)
    assert np.any(allies_in) and np.any(enemies_in)  # Either faction, by chance
    to_center = center - pos
    np.testing.assert_allclose(yaw, np.arctan2(to_center[..., 1], to_center[..., 0]), atol=1e-5)
    np.testing.assert_allclose(attack, np.broadcast_to(center, attack.shape), atol=1e-6)


def test_uniform_stays_around_the_map_poses():
    """Uniform starts lie within the offsets around the map's poses, and keep its attack points."""
    noise = (0.3, 0.2, 0.1, 0.5)
    env = CombatEnv("level2_2vs3", spawn_mode="uniform", spawn_noise=noise)
    pos, _, state = starts(env)
    init = np.array([0.1, 0.1, 0.0])  # SimpleCAAviary's random_init on top
    assert np.all(np.abs(pos - env.lifted_start) <= np.array(noise[:3]) + init + 1e-5)
    np.testing.assert_allclose(np.asarray(state.attack_point[0]), env.map.attack_point)


def test_no_valid_layout_starts_from_the_map():
    """When no layout is valid, the episode starts at the map's poses as without random spawns."""
    env = CombatEnv("level2_2vs3", spawn_mode="uniform", spawn_noise=(50.0, 50.0, 50.0, 0.0))
    _, fallback = env.reset(jax.random.key(1))
    _, plain = CombatEnv("level2_2vs3").reset(jax.random.key(1))
    np.testing.assert_array_equal(
        np.asarray(fallback.sim.states.pos), np.asarray(plain.sim.states.pos)
    )
    np.testing.assert_array_equal(np.asarray(fallback.attack_point), np.asarray(plain.attack_point))


def test_enemies_attack_move_to_the_attack_points_of_the_state():
    """Scripted enemies without a target head for the attack points their state holds.

    Spawns move the attack points, so the preferred velocity must follow the state's, not the map's.
    """
    env = CombatEnv("level2_2vs3")
    _, state = env.reset(jax.random.key(0))
    a, n = env.num_allies, env.n_units
    points = state.unit_pos[a:] + jnp.array([0.0, 0.0, 1.0])  # Straight above every enemy
    pos = state.sim.states.pos[0]
    pref_vel, _, _ = env._prepare_velocity(
        jnp.zeros(n, jnp.int32),
        jnp.full(n, -1),
        state.hp,
        state.alive,
        state.unit_pos,
        state.unit_heading,
        pos,
        jnp.asarray(env.map.speed, jnp.float32),
        jnp.asarray(env.map.attack_range, jnp.float32),
        points,
    )
    direction = np.asarray(pref_vel[a:]) / np.linalg.norm(
        np.asarray(pref_vel[a:]), axis=-1, keepdims=True
    )
    np.testing.assert_allclose(
        direction, np.broadcast_to([0.0, 0.0, 1.0], direction.shape), atol=1e-5
    )


def test_default_keeps_the_map_and_rejects_unknown_modes():
    """Without a random spawn the map's poses start, and only the known modes exist."""
    env = CombatEnv("test_2vs3")
    assert env.spawn is None
    _, state = env.reset(jax.random.key(0))
    np.testing.assert_allclose(np.asarray(state.attack_point), env.map.attack_point)
    with pytest.raises(ValueError, match="spawn mode"):
        CombatEnv("test_2vs3", spawn_mode="corners")
    with pytest.raises(ValueError, match="tries"):
        CombatEnv("test_2vs3", spawn_mode="reflect", spawn_tries=0)


def test_boxes_covered_by_their_spheres():
    """Track spheres cover their boxes, presets' cubes only where box sizes fit whole cubes."""
    assert spawn.boxes_covered(CombatEnv("level2_2vs3").map)
    assert spawn.boxes_covered(CombatEnv("test_2vs3").map)
    assert not spawn.boxes_covered(CombatEnv("test_3vs3").map)
