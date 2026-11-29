"""The drone models, payload, randomization and perturbations of CombatEnv (milestone 2)."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import module_requires_env

module_requires_env("combat")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from crazyflow_experiments.combat import drone  # noqa: E402
from crazyflow_experiments.combat.env import CombatEnv, CombatState  # noqa: E402
from crazyflow_experiments.combat.game import contract  # noqa: E402

MAP = "lab_2vs2"
L250_MASS = 0.0328


def actions(env: CombatEnv, act: int) -> dict:
    """The same action for every ally."""
    return {agent: jnp.int32(act) for agent in env.agents}


def roll(env: CombatEnv, state: CombatState, act: int, n: int) -> CombatState:
    """N steps of the same ally action."""
    step = jax.jit(env.step_env)
    for k in range(n):
        _, state, _, _, _ = step(jax.random.key(k), state, actions(env, act))
    return state


def test_defaults_keep_the_original_physics():
    """Without options the env takes the cf2_cs path that the golden fixture pins."""
    env = CombatEnv(MAP)
    assert not env.own_physics and not env.measured
    assert (env.delay_steps, env.jitter_steps, env.telemetry_steps) == (0, 0, 0)
    _, state = env.reset(jax.random.key(0))
    assert state.meas is None and state.setpoints is None


def test_the_led_ring_adds_its_mass_and_inertia():
    """cf2x_L250 with the deck: 3.3 g more, a few percent more inertia, the same for every drone."""
    bare = CombatEnv(MAP, drone_model="cf2x_L250")
    ring = CombatEnv(MAP, drone_model="cf2x_L250", led_ring=True)
    p0 = bare.reset(jax.random.key(0))[1].sim.params
    p1 = ring.reset(jax.random.key(0))[1].sim.params
    np.testing.assert_allclose(np.asarray(p0.mass).ravel(), L250_MASS, rtol=1e-6)
    np.testing.assert_allclose(
        np.asarray(p1.mass).ravel(), L250_MASS + drone.LED_RING_MASS, rtol=1e-6
    )
    ratio = np.diagonal(np.asarray(p1.J)[0, 0]) / np.diagonal(np.asarray(p0.J)[0, 0])
    assert np.all(ratio > 1.01) and np.all(ratio < 1.08)
    assert ratio[0] > ratio[2]  # The deck hangs below: roll and pitch gain more than yaw


def test_randomization_differs_per_drone_and_episode_within_bounds():
    """Every drone of every reset draws its own scales, inside the bounds."""
    env = CombatEnv(MAP, drone_model="cf2x_L250", dr_mass=0.1, dr_thrust=0.05, dr_rotor=0.2)
    masses = np.stack(
        [np.asarray(env.reset(jax.random.key(k))[1].sim.params.mass).ravel() for k in range(5)]
    )
    assert len(np.unique(masses.round(9))) == masses.size
    assert np.all(np.abs(masses / L250_MASS - 1) <= 0.1 + 1e-6)


def test_drones_hover_on_their_own_rotor_speed():
    """A randomized drone starts at its own hover speed, so it neither drops nor shoots up."""
    env = CombatEnv(
        MAP, drone_model="cf2x_L250", led_ring=True, dr_mass=0.1, enemy_policy_mode="passive"
    )
    _, state = env.reset(jax.random.key(3))
    start = np.asarray(state.sim.states.pos[0, :, 2])
    state = roll(env, state, contract.STOP, 3)
    drift = np.asarray(state.sim.states.pos[0, :, 2]) - start
    assert np.all(np.abs(drift) < 0.15)


def test_a_command_delay_makes_the_drones_respond_later():
    """With 50 ms of delay the drones have moved less after two ticks of a move."""
    moved = []
    for delay in (0.0, 0.05):
        env = CombatEnv(MAP, enemy_policy_mode="passive", cmd_delay=delay)
        _, state = env.reset(jax.random.key(0))
        state = roll(env, state, contract.STOP, 1)  # Build the kd-tree
        before = np.asarray(state.sim.states.pos[0, :2])
        state = roll(env, state, contract.MOVE_UP, 2)
        moved.append(np.linalg.norm(np.asarray(state.sim.states.pos[0, :2]) - before, axis=-1))
    assert np.all(moved[1] < moved[0])
    assert env.delay_steps == 75 and state.setpoints.shape[0] == 2  # 1.5 ticks: two in flight


def test_noise_is_one_draw_per_measurement():
    """The game reads a noisy measurement, and measuring the same physics again gives it again."""
    env = CombatEnv(MAP, obs_noise=(0.01, 0.05, 0.02), enemy_policy_mode="passive")
    _, state = env.reset(jax.random.key(0))
    state = roll(env, state, contract.MOVE_EAST, 2)
    err = np.asarray(state.meas.pos - state.sim.states.pos[0])
    assert 0.001 < np.abs(err).max() < 0.06
    again = env._measure(state.sim, None)
    np.testing.assert_array_equal(np.asarray(again.pos), np.asarray(state.meas.pos))


def test_telemetry_delay_ages_the_velocity_not_the_position():
    """Positions are current, velocities lag behind while the drones speed up."""
    env = CombatEnv(MAP, telemetry_delay=0.02, enemy_policy_mode="passive")
    _, state = env.reset(jax.random.key(0))
    state = roll(env, state, contract.MOVE_UP, 2)
    np.testing.assert_array_equal(np.asarray(state.meas.pos), np.asarray(state.sim.states.pos[0]))
    assert np.abs(np.asarray(state.meas.vel - state.sim.states.vel[0])).max() > 1e-3


@pytest.mark.parametrize("jitter", [0.2])
def test_tick_jitter_varies_the_tick_length(jitter: float):
    """The physics runs between n - J and n + J steps per tick, not always n."""
    env = CombatEnv(MAP, tick_jitter=jitter, enemy_policy_mode="passive")
    _, state = env.reset(jax.random.key(0))
    step = jax.jit(env.step_env)
    lengths = []
    for k in range(12):
        before = int(state.sim.core.steps.ravel()[0])
        _, state, _, _, _ = step(jax.random.key(k), state, actions(env, contract.STOP))
        lengths.append(int(state.sim.core.steps.ravel()[0]) - before)
    n, j = env.n_substeps, env.jitter_steps
    assert j == 10 and len(set(lengths)) > 1
    assert all(n - j <= x <= n + j for x in lengths)


def test_controller_mass_sets_the_feed_forward_only():
    """`nominal` gives Mellinger the flying mass with the ring; the physics keeps its own mass."""
    env = CombatEnv(MAP, drone_model="cf2x_L250", led_ring=True, controller_mass="nominal")
    _, state = env.reset(jax.random.key(0))
    flying = L250_MASS + drone.LED_RING_MASS
    assert float(state.sim.controls.state.params["mass"]) == pytest.approx(flying, rel=1e-6)
    np.testing.assert_allclose(np.asarray(state.sim.params.mass).ravel(), flying, rtol=1e-6)
    stock = CombatEnv(MAP, drone_model="cf2x_L250").reset(jax.random.key(0))[1]
    assert float(stock.sim.controls.state.params["mass"]) == pytest.approx(0.029, rel=1e-6)


@pytest.mark.parametrize(
    "kwargs, max_drift",
    [
        ({}, None),  # The stock controller: the drone sinks
        ({"controller_mass": "nominal", "setpoint_anchor": "reference"}, 0.03),  # Option C
    ],
    ids=["stock", "option_c"],
)
def test_option_c_holds_the_ringed_drone_up(kwargs: dict, max_drift: float | None):
    """On `stop` the ringed L250 sinks with the stock controller and holds its height with C."""
    env = CombatEnv(
        "lab_1vs1", enemy_policy_mode="passive", drone_model="cf2x_L250", led_ring=True, **kwargs
    )
    _, state = env.reset(jax.random.key(0))
    start = float(state.sim.states.pos[0, 0, 2])
    state = roll(env, state, contract.STOP, 60)  # 2 s
    drop = start - float(state.sim.states.pos[0, 0, 2])
    if max_drift is None:
        assert drop > 0.2
    else:
        assert drop < max_drift
