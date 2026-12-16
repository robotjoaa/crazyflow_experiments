"""The cf2_cs drone flies the 30 Hz velocity commands of SimpleCAAviary under Mellinger."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from tests.conftest import module_requires_env

module_requires_env("combat")

import jax.numpy as jnp  # noqa: E402
from jax.scipy.spatial.transform import Rotation as R  # noqa: E402

from crazyflow_experiments.combat import drone  # noqa: E402

if TYPE_CHECKING:
    from crazyflow.sim import Sim

START = jnp.array([0.0, 0.0, 2.0])


@pytest.fixture(scope="module")
def sim() -> Sim:
    """One cf2_cs drone at the firmware rates."""
    return drone.build_sim(1, 1)


def fly(sim: Sim, vel: np.ndarray, yaw_rate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fly one velocity and yaw rate command per control step from a hover at START."""
    sim.reset()
    states = sim.data.states.replace(
        pos=START[None, None], rotor_vel=jnp.full((1, 1, 4), drone.hover_rpm())
    )
    sim.data = sim.data.replace(states=states)
    pos, yaw = [], []
    for v, w in zip(vel, yaw_rate):
        s = sim.data.states
        current_yaw = R.from_quat(s.quat).as_euler("xyz")[..., 2]
        pos.append(np.asarray(s.pos[0, 0]))
        yaw.append(float(current_yaw[0, 0]))
        setpoint = drone.state_setpoint(
            s.pos, current_yaw, jnp.asarray(v, jnp.float32)[None, None], jnp.full((1, 1), w)
        )
        sim.state_control(setpoint)
        sim.step(sim.freq // drone.CTRL_FREQ)
    return np.array(pos), np.unwrap(yaw)


def test_body_matches_pybullet():
    """Mass, inertia and motor range are the ones pybullet flies cf2_cs with."""
    assert drone.MASS == pytest.approx(0.035)
    np.testing.assert_allclose(
        np.diag(drone.inertia()), [2.0937e-5, 2.1681e-5, 3.6084e-5], rtol=1e-4
    )
    assert (drone.RPM_MIN, drone.RPM_MAX) == pytest.approx((11424.6, 29155.9), abs=0.1)


def test_hover_does_not_sink(sim: Sim):
    """With the true mass in the controller the drone holds its height, unlike DSLPIDControl."""
    n = 3 * drone.CTRL_FREQ
    pos, _ = fly(sim, np.zeros((n, 3)), np.zeros(n))
    assert np.abs(pos - np.asarray(START)).max() < 1e-3


def test_tracks_velocity(sim: Sim):
    """A 0.8 m/s step along x settles on the command and stops where the command stops."""
    n_move, n_stop = 45, 45
    vel = np.zeros((n_move + n_stop, 3))
    vel[:n_move, 0] = 0.8
    pos, _ = fly(sim, vel, np.zeros(len(vel)))
    speed = np.diff(pos[:, 0]) * drone.CTRL_FREQ
    assert np.abs(speed[n_move - 10 : n_move] - 0.8).max() < 0.05
    assert pos[-1, 0] == pytest.approx(0.8 * n_move / drone.CTRL_FREQ, abs=0.1)
    assert np.abs(pos[:, 1:] - np.asarray(START[1:])).max() < 0.02


def test_tracks_yaw_rate(sim: Sim):
    """A yaw rate of 1 rad/s, the ang_speed of SimpleCAAviary, turns the drone by the command."""
    n = 2 * drone.CTRL_FREQ
    _, yaw = fly(sim, np.zeros((n + 15, 3)), np.r_[np.ones(n), np.zeros(15)])
    commanded = np.minimum(np.arange(n + 15), n) / drone.CTRL_FREQ
    assert np.abs(yaw - commanded).max() < 0.1


def test_rejects_incommensurate_frequencies():
    """The physics must step a whole number of times per control and controller period."""
    with pytest.raises(ValueError, match="no multiple"):
        drone.build_sim(1, 1, freq=1000)


def test_floor_clip_leaves_parked_drones_alone():
    """Drones below the floor go back onto it with their velocity zeroed, parked ones stay."""
    sim = drone.build_sim(1, 3)
    pos = jnp.array([[[0.0, 0.0, -0.01], [1.0, 0.0, drone.PARK_Z], [2.0, 0.0, 1.0]]])
    vel = jnp.full((1, 3, 3), 0.5)
    data = sim.data.replace(states=sim.data.states.replace(pos=pos, vel=vel))
    clipped = drone.clip_floor_pos(data).states
    np.testing.assert_allclose(np.asarray(clipped.pos[0, :, 2]), [-0.001, drone.PARK_Z, 1.0])
    np.testing.assert_array_equal(np.asarray(clipped.vel[0, 0]), 0.0)
    np.testing.assert_array_equal(np.asarray(clipped.vel[0, 1:]), 0.5)


def test_parked_drones_hover_in_their_spots():
    """A parked drone holding its spot stays there, level and at rest, through many control steps."""
    sim = drone.build_sim(1, 2)
    sim.data = drone.park(sim.data, jnp.array([True, False]))
    spot = drone.park_spots(2)[0]
    for _ in range(30):
        s = sim.data.states
        sim.state_control(
            drone.state_setpoint(s.pos, jnp.zeros((1, 2)), 0 * s.vel, jnp.zeros((1, 2)))
        )
        sim.step(sim.freq // drone.CTRL_FREQ)
    states = sim.data.states
    assert np.all(np.isfinite(np.asarray(states.pos))) and np.all(
        np.isfinite(np.asarray(states.quat))
    )
    np.testing.assert_allclose(np.asarray(states.pos[0, 0]), spot, atol=1e-3)
    np.testing.assert_allclose(np.asarray(states.vel[0, 0]), 0.0, atol=1e-3)


def test_cap_lowers_every_motor_by_the_excess():
    """The firmware's cap: all motors drop by the highest one's excess, then each meets the minimum."""
    params = drone.build_sim(1, 1, model="cf2x_L250").data.controls.attitude.params
    T, P, L, c, M = (
        params[k] for k in ("thrust_max", "pwm_max", "L", "thrust2torque", "mixing_matrix")
    )
    arm = jnp.stack([L, L, c])

    def cmd(pwm: list) -> jnp.ndarray:
        f = jnp.asarray(pwm, jnp.float32) / P * T
        return jnp.concatenate([f.sum(keepdims=True), (M @ f) * arm])

    def capped(pwm: list) -> np.ndarray:
        out = drone.cap_motors(cmd(pwm), params["pwm_min"], P, T, L, c, M)
        return np.asarray(((out[1:] / arm) @ M + out[0]) / 4 / T * P)

    np.testing.assert_allclose(
        capped([40000, 30000, 45000, 35000]), [40000, 30000, 45000, 35000], rtol=1e-5
    )
    excess = 72000 - float(P)
    np.testing.assert_allclose(
        capped([70000, 50000, 72000, 52000]),
        np.array([70000, 50000, 72000, 52000]) - excess,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        capped([20000, 0, 5000, 30000])[[1, 2]], float(params["pwm_min"]), rtol=1e-5
    )
    np.testing.assert_array_equal(capped([0, 0, 0, 0]), 0.0)


def test_cap_keeps_the_torque_the_clip_loses():
    """Rolled and asked for more than full thrust, the clip levels nothing, the cap gives up thrust."""
    q = R.from_euler("xyz", jnp.array([[[0.5, 0.0, 0.0]]])).as_quat()
    out = {}
    for cap in (False, True):
        sim = drone.build_sim(1, 1, model="cf2x_L250", power_cap=cap)
        d = sim.data
        attitude = d.controls.attitude.replace(staged_cmd=jnp.array([[[0.0, 0.0, 0.0, 0.6]]]))
        d = d.replace(
            states=d.states.replace(quat=q), controls=d.controls.replace(attitude=attitude)
        )
        out[cap] = np.asarray(
            sim.step_pipeline["attitude_controller"](d).controls.force_torque.staged_cmd[0, 0]
        )
    assert out[False][1] == 0.0  # Every motor at its top, no roll torque
    assert out[True][1] < -1e-3 and out[True][0] < out[False][0]  # Levels out, with less thrust


def test_cap_changes_nothing_below_the_limits():
    """In hover no motor saturates, and the capped controller flies as the stock one."""
    pos = {}
    for cap in (False, True):
        sim = drone.build_sim(1, 1, model="cf2x_L250", power_cap=cap)
        sim.reset()
        sim.data = sim.data.replace(states=sim.data.states.replace(pos=START[None, None]))
        for _ in range(30):
            s = sim.data.states
            sim.state_control(
                drone.state_setpoint(
                    START[None, None], jnp.zeros((1, 1)), 0 * s.vel, jnp.zeros((1, 1))
                )
            )
            sim.step(sim.freq // drone.CTRL_FREQ)
        pos[cap] = np.asarray(sim.data.states.pos[0, 0])
    np.testing.assert_allclose(pos[True], pos[False], atol=1e-5)


def test_cap_lowers_the_floor_to_the_firmware_idle_thrust():
    """With the cap, a motor may be cut to zero thrust, as with the firmware's idle thrust of zero."""
    stock = drone.build_sim(1, 1, model="cf2x_L250")
    sim = drone.build_sim(1, 1, model="cf2x_L250", power_cap=True)
    assert float(stock.data.controls.attitude.params["pwm_min"]) > 0
    assert float(sim.data.controls.attitude.params["pwm_min"]) == 0.0
    assert float(sim.data.controls.force_torque.params["thrust_min"]) == 0.0
    k = np.asarray(sim.data.controls.force_torque.params["rpm2thrust"]).reshape(-1)[-3:]
    lower = sim.step_pipeline["clip_rotor_vel_cmd"].keywords["lower"]
    assert lower < stock.step_pipeline["clip_rotor_vel_cmd"].keywords["lower"]
    assert abs(k[0] + k[1] * lower + k[2] * lower**2) < 1e-6  # Zero thrust
