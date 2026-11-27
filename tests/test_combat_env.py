"""CombatEnv plays SimpleCAAviary's rules in scenes whose outcome is known."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.conftest import REPO_ROOT, module_requires_env

module_requires_env("combat")

if TYPE_CHECKING:
    from jax import Array

from jax.scipy.spatial.transform import Rotation as R  # noqa: E402

from crazyflow_experiments.combat import drone  # noqa: E402
from crazyflow_experiments.combat.env import (  # noqa: E402
    INIT_NOISE,
    CombatEnv,
    CombatLogWrapper,
    CombatState,
)

MAPS = np.load(REPO_ROOT / "tests" / "data" / "maps_reference.npz")
SCALE = 20 / 302  # REWARD_SCALE / max_reward of test_2vs3: 3 kills, the win and 3 * 24 hp
STOP, ATTACK_FIRST_ENEMY = 1, 10
# A scene in the open middle of BOX_V2: ally 0 faces enemy 0 (unit 2) at 0.6 m, which faces away.
# Ally 1 and the other enemies are more than an attack range away from everyone.
POS = np.array(
    [[-0.3, 0.0, 2.0], [0.0, 0.0, 3.5], [0.3, 0.0, 2.0], [-1.5, 1.5, 0.8], [-1.5, -1.5, 0.8]]
)
YAW = np.zeros(5)


@pytest.fixture(scope="module")
def env() -> CombatEnv:
    """The map of the EPyMARL config."""
    return CombatEnv("test_2vs3")


@pytest.fixture(scope="module")
def step(env: CombatEnv) -> Callable:
    """The jitted step with autoreset, shared by every scene."""
    return jax.jit(env.step)


def scene(env: CombatEnv, pos: np.ndarray, yaw: np.ndarray, **fields: Array) -> CombatState:
    """A state with the drones hovering at pos with yaw, and other fields replaced."""
    _, state = env.reset(jax.random.key(0))
    pos = jnp.asarray(pos, jnp.float32)
    quat = R.from_euler("xyz", jnp.stack([0 * yaw, 0 * yaw, yaw], -1)).as_quat()
    states = state.sim.states.replace(
        pos=pos[None],
        quat=jnp.asarray(quat, jnp.float32)[None],
        vel=jnp.zeros_like(state.sim.states.vel),
        ang_vel=jnp.zeros_like(state.sim.states.ang_vel),
        rotor_vel=jnp.full_like(state.sim.states.rotor_vel, drone.hover_rpm()),
    )
    heading = jnp.stack([jnp.asarray(yaw, jnp.float32), jnp.zeros(len(yaw))], -1)
    state = state.replace(sim=state.sim.replace(states=states), unit_pos=pos, unit_heading=heading)
    return state.replace(**fields)


def actions(env: CombatEnv, *acts: int) -> dict:
    """Actions of the allies, in order."""
    return {agent: jnp.int32(a) for agent, a in zip(env.agents, acts)}


@pytest.mark.parametrize("name", list(MAPS["names"]))
def test_sizes_match_simplecaaviary(name: str):
    """Observation, state and action sizes equal those of the original on every map."""
    env = CombatEnv(name)
    assert (env.obs_size, env.state_size, env.n_actions) == tuple(MAPS[f"{name}/sizes"])
    assert env.observation_space(env.agents[0]).shape == (env.obs_size,)
    assert env.action_space(env.agents[0]).n == env.n_actions


def test_reset_hovers_at_the_start_poses(env: CombatEnv):
    """Drones start in the air at the map's poses with random offsets, and see no other unit."""
    obs, state = env.reset(jax.random.key(3))
    pos = np.asarray(state.sim.states.pos[0])
    start = MAPS["test_2vs3/start_pos"]
    assert np.all(np.abs(pos[:, :2] - start[:, :2]) <= 0.1 + 1e-6)
    np.testing.assert_allclose(pos[:, 2], start[:, 2], atol=1e-6)
    yaw = np.asarray(R.from_quat(state.sim.states.quat[0]).as_euler("xyz"))[:, 2]
    assert np.all(
        np.abs((yaw - MAPS["test_2vs3/start_rpy"][:, 2] + np.pi) % (2 * np.pi) - np.pi)
        <= 0.5 + 1e-5
    )
    avail = np.asarray(state.avail)
    assert np.all(avail[:, 1]) and not np.any(avail[:, 0]) and not np.any(avail[:, 10:])
    for agent in env.agents:
        assert obs[agent].shape == (env.obs_size,)
        np.testing.assert_array_equal(np.asarray(obs[agent][8:-1]), 0.0)  # No unit in sight
        assert obs[agent][-1] == 1.0  # Full health
    assert obs["world_state"].shape == (env.state_size,)


def test_laser_hits_the_target(env: CombatEnv, step: Callable):
    """An ally facing an enemy in range fires, deals its damage and gets the dense reward."""
    state = scene(env, POS, YAW)
    _, state, reward, done, _ = step(
        jax.random.key(0), state, actions(env, ATTACK_FIRST_ENEMY, STOP)
    )
    assert float(state.hp[2]) == 12.0
    assert float(state.cooldown[0]) == pytest.approx(0.61)
    assert float(reward["agent_0"]) == pytest.approx(12 * SCALE)
    assert not bool(done["__all__"])


def test_continuous_attack_fires_with_every_cooldown(env: CombatEnv):
    """A unit that keeps attacking fires every 19 steps, the 0.61 s cooldown rounded up to steps.

    A step without attacking delays the next shot by one step.
    """
    state = scene(env, POS, YAW)
    bodies, quat = state.sim.states.pos[0], state.sim.states.quat[0]
    target = jnp.array([2, -1, -1, -1, -1])
    attack_range = jnp.asarray(env.map.attack_range, jnp.float32)
    alive = jnp.ones(5, bool)
    fire = jax.jit(env._fire)

    def hits(pause: int | None) -> list[int]:
        hp, cooldown, steps = jnp.full(5, 1000.0), jnp.zeros(5), []
        for k in range(40):
            attacking = jnp.zeros(5, bool).at[0].set(k != pause)
            new_hp, cooldown, _ = fire(
                jax.random.key(k),
                target,
                attacking,
                hp,
                cooldown,
                alive,
                bodies,
                quat,
                attack_range,
            )
            if new_hp[2] < hp[2]:
                steps.append(k)
            hp = new_hp
        return steps

    assert hits(pause=None) == [0, 19, 38]
    assert hits(pause=19) == [0, 20, 39]


def test_last_kill_wins(env: CombatEnv, step: Callable):
    """Killing the last enemy ends the episode with the kill and win rewards."""
    state = scene(
        env,
        POS,
        YAW,
        hp=jnp.array([45.0, 45.0, 12.0, 0.0, 0.0]),
        alive=jnp.array([True, True, True, False, False]),
    )
    _, state, reward, done, info = step(
        jax.random.key(0), state, actions(env, ATTACK_FIRST_ENEMY, STOP)
    )
    assert bool(done["__all__"])
    assert float(info["battle_won"][0]) == 1.0
    assert float(reward["agent_0"]) == pytest.approx((12 + 10 + 200) * SCALE)
    assert int(state.step) == 0  # Autoreset


def test_killed_drones_are_parked(env: CombatEnv):
    """A drone killed in a step is parked in its spot at rest, and its unit keeps its last pose."""
    state = scene(env, POS, YAW, hp=jnp.array([45.0, 45.0, 12.0, 24.0, 24.0]))
    _, state, _, done, _ = env.step_env(
        jax.random.key(0), state, actions(env, ATTACK_FIRST_ENEMY, STOP)
    )
    assert not bool(state.alive[2]) and not bool(done["__all__"])
    for _ in range(20):  # It stays parked while the fight goes on
        _, state, _, _, _ = env.step_env(jax.random.key(1), state, actions(env, STOP, STOP))
    np.testing.assert_allclose(np.asarray(state.sim.states.pos[0, 2]), env.park_spots[2], atol=1e-3)
    np.testing.assert_allclose(np.asarray(state.sim.states.vel[0, 2]), 0.0, atol=1e-3)
    np.testing.assert_allclose(np.asarray(state.unit_pos[2]), POS[2], atol=1e-6)
    assert np.all(np.asarray(state.sim.states.pos[0, [0, 1, 3, 4], 2]) > 0)  # The others fly on


def test_dead_drones_block_no_laser(env: CombatEnv, step: Callable):
    """A dead drone not yet parked, as in a state built by hand, is out of the lasers' way."""
    pos = POS.copy()
    pos[3] = [0.0, 0.0, 2.0]  # Between ally 0 and its target, enemy 0
    state = scene(
        env,
        pos,
        YAW,
        hp=jnp.array([45.0, 45.0, 24.0, 0.0, 24.0]),
        alive=jnp.array([True, True, True, False, True]),
    )
    _, state, _, _, _ = step(jax.random.key(0), state, actions(env, ATTACK_FIRST_ENEMY, STOP))
    assert float(state.hp[2]) == 12.0


def test_touching_allies_crash_after_takeoff(env: CombatEnv, step: Callable):
    """Two live allies in contact both die and are penalized, which loses the episode."""
    pos = POS.copy()
    pos[1] = pos[0] + [0.0, 0.1, 0.0]
    pos[2] = [0.5, 1.5, 3.0]  # Out of range, so no laser decides the step
    state = scene(env, pos, YAW, takeoff=jnp.zeros(5, jnp.int32))
    obs, _, reward, done, info = step(jax.random.key(0), state, actions(env, STOP, STOP))
    assert bool(done["agent_0"]) and bool(done["agent_1"]) and bool(done["__all__"])
    assert float(info["ally_collision"][0]) == 2.0
    assert float(reward["agent_0"]) == pytest.approx(-2 * 5 * SCALE)


def test_contacts_kill_from_the_first_step(env: CombatEnv, step: Callable):
    """Starting after takeoff leaves no grace: touching allies die in the first step."""
    pos = POS.copy()
    pos[1] = pos[0] + [0.0, 0.1, 0.0]
    pos[2] = [0.5, 1.5, 3.0]
    state = scene(env, pos, YAW)
    _, _, _, done, info = step(jax.random.key(0), state, actions(env, STOP, STOP))
    assert bool(done["agent_0"]) and bool(done["agent_1"]) and bool(done["__all__"])
    assert float(info["ally_collision"][0]) == 2.0


def test_ground_contact_kills(env: CombatEnv, step: Callable):
    """A drone touching the ground dies, the dead ally may only noop and observes nothing."""
    pos = POS.copy()
    pos[1] = [0.5, -1.0, 0.01]
    pos[2] = [0.5, 1.5, 3.0]
    state = scene(env, pos, YAW, takeoff=jnp.zeros(5, jnp.int32))
    obs, state, reward, done, _ = step(jax.random.key(0), state, actions(env, STOP, STOP))
    assert not bool(state.alive[1]) and bool(done["agent_1"]) and not bool(done["__all__"])
    np.testing.assert_array_equal(np.asarray(state.avail[1]), np.eye(env.n_actions)[0])
    np.testing.assert_array_equal(np.asarray(obs["agent_1"]), 0.0)
    assert float(reward["agent_0"]) == pytest.approx(-5 * SCALE)


def test_vmapped_episodes_log_wins(env: CombatEnv):
    """Batched steps under the log wrapper reset finished episodes and record their wins."""
    wrapped = CombatLogWrapper(env)
    _, log_state = jax.vmap(wrapped.reset)(jax.random.split(jax.random.key(0), 2))
    won = scene(
        env,
        POS,
        YAW,
        hp=jnp.array([45.0, 45.0, 12.0, 0.0, 0.0]),
        alive=jnp.array([True, True, True, False, False]),
    )
    batch = jax.tree.map(lambda w, b: b.at[0].set(w), won, log_state.env_state)
    log_state = log_state.replace(env_state=batch)  # Episode 0 is one kill from winning
    acts = {a: jnp.full(2, v, jnp.int32) for a, v in zip(env.agents, (ATTACK_FIRST_ENEMY, STOP))}
    _, log_state, _, done, info = jax.vmap(wrapped.step)(
        jax.random.split(jax.random.key(1), 2), log_state, acts
    )
    np.testing.assert_array_equal(np.asarray(done["__all__"]), [True, False])
    np.testing.assert_array_equal(np.asarray(info["returned_won_episode"][:, 0]), [1.0, 0.0])
    np.testing.assert_array_equal(np.asarray(log_state.env_state.step), [0, 1])


def test_ally_overlapping_an_enemy_is_flagged(env: CombatEnv, step: Callable):
    """An ally within the combined radius of an enemy stands still and is hidden from its allies.

    The target scan of 471c2fa flags it in collision, so smaclike skips it, and the observations
    leave out units flagged in collision.
    """
    allies = slice(8 + env.num_enemies * 7, -1)  # Features of the other ally
    shown = []
    for gap in (0.25, 0.4):  # Inside and outside the combined radius of 0.3
        pos = POS.copy()
        pos[2] = pos[0] + [gap, 0.0, 0.0]
        state = scene(env, pos, YAW, step=jnp.int32(1))  # The kd-tree is built after step 0
        up = 6
        obs, after, _, _, _ = step(jax.random.key(0), state, actions(env, up, STOP))
        moving = np.linalg.norm(np.asarray(after.sim.states.vel[0, 0])) > 1e-3
        shown.append((moving, bool(np.any(np.asarray(obs["agent_1"][allies]) != 0))))
    assert shown == [(False, False), (True, True)]


def test_tied_targets_go_to_the_lowest_id(env: CombatEnv):
    """Allies within 0.05 m of the closest tie, flagged allies are no candidates."""
    upos = jnp.array(POS, jnp.float32).at[0].set([1.53, 0, 2]).at[1].set([1.5, 0, 2])
    upos = upos.at[2].set([0.0, 0.0, 2.0])
    dist_sq = jnp.sum((upos[2:, None] - upos[None, :2]) ** 2, axis=-1)
    attack_range = jnp.asarray(env.map.attack_range, jnp.float32)

    def pick(upos: Array, collision: list[bool]) -> int:
        d = jnp.sum((upos[2:, None] - upos[None, :2]) ** 2, axis=-1)
        args = (jnp.ones((3, 2), bool), d, jnp.array(collision), jnp.full(2, -1), jnp.full(5, 45.0))
        return int(env._pick_enemy_targets(*args, upos, attack_range)[0])

    assert dist_sq[0, 0] > dist_sq[0, 1]
    assert pick(upos, [False, False]) == 0  # 3 cm farther, tied
    assert pick(upos.at[0].set([1.6, 0, 2]), [False, False]) == 1  # 10 cm farther
    assert pick(upos, [True, False]) == 1


def test_passive_enemies_hold_still_and_hold_fire():
    """With `enemy_policy_mode="passive"` an enemy facing an ally in range neither moves nor fires."""
    env = CombatEnv("test_2vs3", enemy_policy_mode="passive")
    yaw = YAW.copy()
    yaw[2] = np.pi  # Enemy 0 faces ally 0 at 0.6 m
    state = scene(env, POS, yaw)
    for k in range(30):
        _, state, _, _, _ = jax.jit(env.step)(jax.random.key(k), state, actions(env, STOP, STOP))
    assert float(state.hp[0]) == env.map.hp[0]
    np.testing.assert_array_equal(np.asarray(state.target[2:]), -1)
    np.testing.assert_allclose(np.asarray(state.unit_pos[2:]), POS[2:], atol=0.02)


def test_reset_starts_in_hover(env: CombatEnv, step: Callable):
    """The drones start at rest with the rotors at hover speed, and holding still they stay so."""
    obs, state = env.reset(jax.random.key(5))
    np.testing.assert_array_equal(np.asarray(state.sim.states.vel), 0.0)
    np.testing.assert_array_equal(np.asarray(state.sim.states.ang_vel), 0.0)
    _, after, _, _, _ = step(jax.random.key(0), state, actions(env, STOP, STOP))
    np.testing.assert_allclose(np.asarray(after.sim.states.vel[0, :2]), 0.0, atol=1e-3)


def test_reset_velocity_noise():
    """With `init_vel_noise` every drone starts with a random velocity within the bound."""
    env = CombatEnv("test_2vs3", init_vel_noise=0.2)
    _, state = env.reset(jax.random.key(5))
    vel = np.asarray(state.sim.states.vel[0])
    assert np.all(np.abs(vel) <= 0.2) and np.all(np.linalg.norm(vel, axis=-1) > 0)
    _, same = CombatEnv("test_2vs3").reset(jax.random.key(5))
    np.testing.assert_array_equal(np.asarray(same.sim.states.pos), np.asarray(state.sim.states.pos))


@pytest.mark.parametrize("make_key", [jax.random.key, jax.random.PRNGKey])
def test_reset_draws_from_its_random_streams(make_key: Callable):
    """The pose noise comes from the reset key itself and the velocity noise from stream 1.

    Pins the draws of the original reset, so new random draws must come from streams of their own.
    Raw uint32 keys, which JaxMARL's baselines pass, draw the same as typed keys of the same seed.
    """
    env = CombatEnv("test_2vs3", init_vel_noise=0.2)
    key = make_key(7)
    _, state = env.reset(key)
    n = env.n_units
    noise = np.asarray(jax.random.uniform(key, (n, 6), minval=-1.0, maxval=1.0)) * INIT_NOISE
    vel = 0.2 * np.asarray(
        jax.random.uniform(jax.random.fold_in(key, 1), (n, 3), minval=-1.0, maxval=1.0)
    )
    np.testing.assert_allclose(np.asarray(state.sim.states.pos[0]), env.lifted_start + noise[:, :3])
    np.testing.assert_allclose(np.asarray(state.unit_pos), env.map.start_pos + noise[:, :3])
    rpy = R.from_quat(state.sim.states.quat[0]).as_euler("xyz")
    wrapped = (np.asarray(rpy) - env.map.start_rpy - noise[:, 3:] + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(wrapped, 0.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(state.sim.states.vel[0]), vel, rtol=1e-6)


@pytest.mark.parametrize("make_key", [jax.random.key, jax.random.PRNGKey])
def test_every_episode_gets_its_own_sim_key(env: CombatEnv, make_key: Callable):
    """Vmapped resets give each world its own Crazyflow rng key, reproducibly from the reset key."""
    keys = jax.random.split(make_key(0), 4)
    _, state = jax.vmap(env.reset)(keys)
    sim_keys = state.sim.core.rng_key
    assert sim_keys.dtype == env.sim.default_data.core.rng_key.dtype  # Typed, as Crazyflow keeps it
    data = np.asarray(jax.random.key_data(sim_keys)).reshape(len(keys), -1)
    default = np.asarray(jax.random.key_data(env.sim.default_data.core.rng_key)).ravel()
    assert len({tuple(d) for d in data}) == len(keys)
    assert not np.any(np.all(data == default, axis=-1))
    _, again = jax.vmap(env.reset)(keys)
    np.testing.assert_array_equal(np.asarray(jax.random.key_data(again.sim.core.rng_key)), data)


def test_same_keys_replay_the_same_episode(env: CombatEnv, step: Callable):
    """Reset and step keys alone decide an episode, with heuristic enemies and the laser order."""

    def rollout(seed: int) -> CombatState:
        key = jax.random.key(seed)
        key, reset_key = jax.random.split(key)
        _, state = env.reset(reset_key)
        for _ in range(40):
            key, step_key = jax.random.split(key)
            _, state, _, _, _ = step(step_key, state, actions(env, ATTACK_FIRST_ENEMY, 2))
        return state

    first, second = rollout(11), rollout(11)
    jax.tree.map(
        lambda a, b: np.testing.assert_array_equal(
            np.asarray(
                jax.random.key_data(a) if jnp.issubdtype(a.dtype, jax.dtypes.prng_key) else a
            ),
            np.asarray(
                jax.random.key_data(b) if jnp.issubdtype(b.dtype, jax.dtypes.prng_key) else b
            ),
        ),
        first,
        second,
    )


def assert_trees_equal(a: dict, b: dict):
    """Two trees of arrays hold the same values."""
    jax.tree.map(lambda x, y: np.testing.assert_array_equal(np.asarray(x), np.asarray(y)), a, b)


@pytest.mark.parametrize("name", ["test_2vs3", "test_1vs1_medium"])
def test_get_obs_reproduces_reset_and_step(name: str):
    """`get_obs` of a state equals the observations returned with it, and its masks the state's.

    Random valid actions on the map until the fights and crashes have changed the units, so the
    states hold flagged, dead and attackable units.
    """
    env = CombatEnv(name)
    reset, step, get_obs = jax.jit(env.reset), jax.jit(env.step_env), jax.jit(env.get_obs)
    key = jax.random.key(4)
    obs, state = reset(key)
    assert_trees_equal(get_obs(state), obs)
    for _ in range(60):
        key, act_key, step_key = jax.random.split(key, 3)
        acts = jax.random.categorical(act_key, jnp.where(state.avail, 0.0, -jnp.inf))
        obs, state, _, _, _ = step(step_key, state, dict(zip(env.agents, acts)))
        assert_trees_equal(get_obs(state), obs)
    assert not np.all(np.asarray(state.hp) == env.map.hp), "The rollout should have fought"


def test_step_resets_to_a_given_state(env: CombatEnv, step: Callable):
    """`step` with `reset_state` ends a finished episode in that state and its observations."""
    reset_obs, reset_state = env.reset(jax.random.key(9))
    _, state = env.reset(jax.random.key(1))
    state = state.replace(step=jnp.int32(env.episode_limit - 1))  # The next step hits the limit
    obs, after, _, done, _ = jax.jit(env.step)(
        jax.random.key(2), state, actions(env, STOP, STOP), reset_state
    )
    assert bool(done["__all__"])
    assert_trees_equal(obs, reset_obs)
    assert int(after.step) == 0
    np.testing.assert_array_equal(np.asarray(after.unit_pos), np.asarray(reset_state.unit_pos))


@pytest.fixture(scope="module")
def smax_env() -> CombatEnv:
    """The EPyMARL map with the SMAX heuristic as the enemy policy."""
    return CombatEnv("test_2vs3", enemy_policy_mode="smax")


def test_enemies_observe_as_the_allies_do(smax_env: CombatEnv):
    """An enemy sees an ally as the ally sees it, mirrored, with its own sizes and masks."""
    env = smax_env
    state = scene(env, POS, YAW)
    _, state, _, _, _ = env.step_env(jax.random.key(0), state, actions(env, STOP, STOP))
    obs = env.get_obs(state)
    enemy_obs, enemy_avail = env.get_enemy_obs(state)
    assert enemy_obs.shape == (env.num_enemies, env.enemy_obs_size)
    assert enemy_avail.shape == (env.num_enemies, env.enemy_n_actions)
    ally_sees_enemy = np.asarray(obs["agent_0"][8 : 8 + 7])  # Enemy 0, the first foe
    enemy_sees_ally = np.asarray(enemy_obs[0, 8 : 8 + 7])  # Ally 0, the first foe
    assert ally_sees_enemy[6] > 0 and enemy_sees_ally[6] > 0  # Both in sight
    np.testing.assert_allclose(enemy_sees_ally[1], ally_sees_enemy[1])  # Distance
    np.testing.assert_allclose(enemy_sees_ally[2:5], -ally_sees_enemy[2:5], atol=1e-6)
    assert bool(enemy_avail[0, 10])  # Ally 0 is within the enemy's 0.8 m attack range


def test_smax_enemies_turn_and_shoot_an_ally_in_range(smax_env: CombatEnv):
    """An enemy facing away from an ally in range turns to it and fires.

    At its turn rate of 1 rad/s the half turn takes about 95 steps.
    """
    env = smax_env
    state = scene(env, POS, YAW)
    step = jax.jit(env.step_env)
    for k in range(130):
        _, state, _, _, _ = step(jax.random.key(k), state, actions(env, STOP, STOP))
    assert float(state.hp[0]) < 45.0
    assert int(state.enemy_policy.last_attacked[0]) == 0


def test_smax_enemies_without_shooting_deal_no_damage():
    """With `smax_shoot=False` the enemies follow the allies but never fire, also long enough to."""
    env = CombatEnv("test_2vs3", enemy_policy_mode="smax", smax_shoot=False)
    state = scene(env, POS, YAW)
    step = jax.jit(env.step_env)
    for k in range(130):
        _, state, _, _, _ = step(jax.random.key(k), state, actions(env, STOP, STOP))
    np.testing.assert_array_equal(np.asarray(state.hp[:2]), 45.0)


def test_smax_enemies_head_for_their_default_target(smax_env: CombatEnv):
    """An enemy that sees no ally flies toward its default target."""
    env = smax_env
    targets = jnp.asarray([[0.3, 0.0, 2.0], [-1.5, 1.5, 1.6], [-1.5, -1.5, 0.8]], jnp.float32)
    state = scene(env, POS, YAW)
    state = state.replace(enemy_policy=state.enemy_policy.replace(default_target=targets))
    step = jax.jit(env.step_env)
    for k in range(20):
        _, state, _, _, _ = step(jax.random.key(k), state, actions(env, STOP, STOP))
    assert float(state.unit_pos[3, 2]) > POS[3, 2] + 0.3  # Enemy 1 climbed toward its target


def test_reset_starts_the_smax_memory(smax_env: CombatEnv):
    """Reset mirrors the enemies' start positions into their default targets."""
    _, state = smax_env.reset(jax.random.key(2))
    expected = np.asarray(state.unit_pos[2:]) * [-1.0, -1.0, 1.0]
    np.testing.assert_allclose(np.asarray(state.enemy_policy.default_target), expected)
    np.testing.assert_array_equal(np.asarray(state.enemy_policy.last_attacked), -1)
    _, scripted = CombatEnv("test_2vs3").reset(jax.random.key(2))
    assert scripted.enemy_policy is None


def test_vmapped_smax_episodes_run():
    """Batched episodes against SMAX enemies run under the log wrapper with finite outputs."""
    env = CombatEnv("test_2vs2", enemy_policy_mode="smax", smax_attack_mode="random")
    wrapped = CombatLogWrapper(env)
    keys = jax.random.split(jax.random.key(3), 4)
    obs, state = jax.vmap(wrapped.reset)(keys)

    def body(carry: tuple, key: Array) -> tuple[tuple, Array]:
        state, obs = carry
        act_key, step_key = jax.random.split(key)
        avail = jax.vmap(env.get_avail_actions)(state.env_state)
        acts = {
            a: jax.random.categorical(k, jnp.where(avail[a], 0.0, -jnp.inf))
            for a, k in zip(env.agents, jax.random.split(act_key, env.num_agents))
        }
        step_keys = jax.random.split(step_key, len(keys))
        obs, state, reward, _, _ = jax.vmap(wrapped.step)(step_keys, state, acts)
        return (state, obs), reward["agent_0"]

    (state, obs), rewards = jax.jit(
        lambda s, o: jax.lax.scan(body, (s, o), jax.random.split(jax.random.key(4), 150))
    )(state, obs)
    assert np.all(np.isfinite(np.asarray(rewards)))
    assert all(np.all(np.isfinite(np.asarray(v))) for v in obs.values())


@pytest.mark.parametrize("enemies", ["heuristic", "smax"])
def test_heuristic_plays_the_allies(enemies: str):
    """The SMAX heuristic also plays the allies, always with an available action."""
    env = CombatEnv("test_2vs3", enemy_policy_mode=enemies)
    step = jax.jit(env.step_env)
    _, state = env.reset(jax.random.key(6))
    memory = env.heuristic_state(state, "ally")
    for k in range(60):
        acts, memory = env.heuristic_actions(jax.random.key(100 + k), memory, state, "ally")
        assert np.all(np.asarray(state.avail)[np.arange(env.num_allies), np.asarray(acts)])
        _, state, _, _, _ = step(jax.random.key(k), state, dict(zip(env.agents, acts)))


def test_rejects_unknown_policies():
    """Only the known enemy policies and SMAX attack modes exist."""
    with pytest.raises(ValueError, match="enemy policy"):
        CombatEnv("test_2vs3", enemy_policy_mode="learned")
    with pytest.raises(ValueError, match="attack mode"):
        CombatEnv("test_2vs3", enemy_policy_mode="smax", smax_attack_mode="weakest")


def test_enemies_find_no_target_in_the_first_step(env: CombatEnv, step: Callable):
    """The kd-tree is built in the first MACA step, so the first target scan finds nobody."""
    targets = []
    for k in (0, 1):
        state = scene(env, POS, YAW, step=jnp.int32(k))
        _, after, _, _, _ = step(jax.random.key(0), state, actions(env, STOP, STOP))
        targets.append(int(after.target[2]))
    assert targets == [-1, 0]  # Enemy 0 then takes ally 0, 0.6 m away


@pytest.mark.parametrize("scan", [None, 4.0])
def test_smax_scan_range_follows_foes_beyond_sight(scan: float | None):
    """With a scan beyond the 2 m sight an enemy flies to an ally 3 m away, without it it does not."""
    env = CombatEnv("test_2vs3", enemy_policy_mode="smax", smax_scan_range=scan)
    pos = np.array(
        [[-1.5, 0.0, 2.0], [0.0, 0.0, 3.5], [1.5, 0.0, 2.0], [-1.5, 1.5, 0.8], [-1.5, -1.5, 0.8]]
    )
    state = scene(env, pos, np.array([0.0, 0.0, np.pi, 0.0, 0.0]), step=jnp.int32(1))
    away = jnp.asarray(pos[2] + [2.0, 0.0, 0.0], jnp.float32)  # Default target behind enemy 0
    policy = state.enemy_policy.replace(
        default_target=state.enemy_policy.default_target.at[0].set(away)
    )
    act, _ = env.heuristic_actions(jax.random.key(0), policy, state, "enemy")
    # Facing -x, forward (action 4) flies to the ally, backward (5) to the default target at +x
    assert int(act[0]) == (4 if scan is not None else 5)


def test_weakest_enemies_focus_the_weakest_ally_and_keep_it():
    """Every enemy attacks the ally of the lowest health share, far or not, until it dies."""
    env = CombatEnv("test_2vs3", enemy_policy_mode="weakest")
    hp = jnp.asarray(env.map.hp, jnp.float32).at[1].set(30.0)  # Ally 1, far up, is the weakest
    state = scene(env, POS, YAW, hp=hp, step=jnp.int32(1))
    step = jax.jit(env.step_env)
    _, state, _, _, _ = step(jax.random.key(0), state, actions(env, STOP, STOP))
    np.testing.assert_array_equal(np.asarray(state.target[2:]), 1)
    state = state.replace(hp=state.hp.at[0].set(10.0))  # Ally 0 weaker now, the targets stay
    _, state, _, _, _ = step(jax.random.key(1), state, actions(env, STOP, STOP))
    np.testing.assert_array_equal(np.asarray(state.target[2:]), 1)
    hp = state.hp.at[1].set(0.0)
    state = state.replace(hp=hp, alive=state.alive.at[1].set(False))  # Ally 1 dies
    _, state, _, _, _ = step(jax.random.key(2), state, actions(env, STOP, STOP))
    np.testing.assert_array_equal(np.asarray(state.target[2:]), 0)
