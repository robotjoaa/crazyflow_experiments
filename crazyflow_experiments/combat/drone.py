"""The cf2_cs quadrotor of gym_pybullet_drones, flown by Crazyflow's Mellinger controller.

SimpleCAAviary flies `cf2_cs.urdf` under `DSLPIDControl`. Crazyflow has no such model, so the sim
starts from `cf2x_P250` and replaces its body and motors with the cf2_cs values:

    - Mass 0.035 kg, the base and the four prop links, with the inertia pybullet assembles from the
      links about their combined centre of mass. The props sit 0.031 m off both body axes.
    - Thrust and yaw torque quadratic in RPM with the URDF's `kf` and `km`.
    - The motor range is DSLPIDControl's PWM range [20000, 65535] mapped to RPM with the cf2_cs
      coefficients `PWM2RPM_SCALE` and `PWM2RPM_CONST`. The mixer is the cf2x one in both.

Everything else is Crazyflow's: the rotor dynamics, drag and integrator of `cf2x_P250`, and the
firmware gains of Mellinger. The controller knows the true mass and maps PWM linearly onto the
motor force range, so the drone neither sinks in hover like under DSLPIDControl, whose gravity
feed-forward uses the base mass alone, nor needs pybullet's lagged LINK_FRAME thrust to damp it.

Dead drones are parked below the arena at `PARK_Z`, where they hover until the episode ends. Crazyflow
clips every drone below the floor back onto it, so the sim swaps in a floor clip that leaves the
parked drones alone.

The physics runs faster than the 30 Hz of the environment. The policy and ORCA3D decide at the
control frequency, and each decision is sent as a full state setpoint that Mellinger tracks at the
firmware rates, 100 Hz position and 500 Hz attitude, as on a Crazyflie in CrazySim.

`model="cf2x_L250"` builds the brushed Crazyflie of the real experiments instead, Crazyflow's
`cf2x_L250` unchanged. Its Mellinger, like the firmware's, assumes 29 g against a 32.8 g body, so
the drone hovers a few centimetres below its setpoint. `led_ring` adds the LED ring deck of the real
drones as a payload the controller does not know about, and `randomize` draws per drone scales of
mass, inertia, thrust curve and rotor dynamics. Both change the physics parameters only, never the
controller's, as a real drone's firmware keeps its parameters whatever is mounted on it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.control import Control
from crazyflow.dynamics import Dynamics
from crazyflow.sim import Sim
from crazyflow.sim.pipeline import replace_fn

from crazyflow_experiments.combat.game.contract import GAME_FREQ
from crazyflow_experiments.combat.game.core import (  # noqa: F401, re-exported
    PARK_SPACING,
    PARK_Z,
    park_spots,
    state_setpoint,
)

if TYPE_CHECKING:
    from crazyflow.sim.data import SimData
    from jax import Array

KF, KM = 1.97e-10, 1.175e-12  # Thrust and torque coefficients of cf2_cs.urdf
PWM2RPM_SCALE, PWM2RPM_CONST = 0.3894, 3636.6  # DSLPIDControl for DroneModel.CF2CS
MIN_PWM, MAX_PWM = 20000, 65535
BASE_MASS, PROP_MASS = 0.0318, 0.0008
BASE_INERTIA = np.array([1.6572e-5, 1.6656e-5, 2.9262e-5])
PROP_INERTIA = np.array([2e-9, 1.67e-7, 1.68e-7])  # The URDF's ixx "0.000000002*50" parses as 2e-9
PROP_XY, PROP_Z = 0.031, 0.021  # Prop link offsets from the base frame
MASS = BASE_MASS + 4 * PROP_MASS
RPM_MIN = PWM2RPM_SCALE * MIN_PWM + PWM2RPM_CONST
RPM_MAX = PWM2RPM_SCALE * MAX_PWM + PWM2RPM_CONST
THRUST_MIN, THRUST_MAX = KF * RPM_MIN**2, KF * RPM_MAX**2  # Per motor in N
CTRL_FREQ = GAME_FREQ  # SimpleCAAviary's ctrl_freq, the rate of the policy and of ORCA3D
DRONE_MODELS = ("cf2_cs", "cf2x_L250")
GRAVITY = 9.81
# LED ring deck: 3.3 g, a 33 x 33 mm board under the drone. The offset of its plane below the
# drone's centre of mass is an estimate, to be measured
LED_RING_MASS, LED_RING_SIZE, LED_RING_OFFSET = 0.0033, 0.033, 0.015


def inertia() -> np.ndarray:
    """Inertia of the base and the prop links about their combined centre of mass."""
    z_com = 4 * PROP_MASS * PROP_Z / MASS
    prop_arm_sq = np.array(
        [PROP_XY**2 + (PROP_Z - z_com) ** 2, PROP_XY**2 + (PROP_Z - z_com) ** 2, 2 * PROP_XY**2]
    )
    base_shift = BASE_MASS * np.array([z_com**2, z_com**2, 0.0])
    return np.diag(BASE_INERTIA + base_shift + 4 * (PROP_INERTIA + PROP_MASS * prop_arm_sq))


def hover_rpm(gravity: float = 9.81) -> float:
    """Rotor velocity at which the four motors carry the cf2_cs drone."""
    return float(np.sqrt(MASS * gravity / (4 * KF)))


def per_drone(params: object, n_drones: int) -> object:
    """Physics parameters with a leading (1, n_drones) axis, so that every drone has its own."""
    names = ("mass", "J", "J_inv", "rpm2thrust", "rotor_dyn_coef")
    return params.replace(
        **{
            k: jnp.broadcast_to(getattr(params, k), (1, n_drones, *getattr(params, k).shape))
            for k in names
        }
    )


def hover_rotor_vel(params: object) -> Array:
    """Rotor velocity at which each drone's motors carry it, from its mass and thrust curve.

    Args:
        params: Per drone physics parameters, see `per_drone`.

    Returns:
        The rotor velocities, shape (1, n_drones, 4).
    """
    thrust = params.mass[..., 0] * GRAVITY / 4
    k = params.rpm2thrust[..., 0, :]
    k0, k1, k2 = k[..., 0], k[..., 1], k[..., 2]
    rpm = (-k1 + jnp.sqrt(k1**2 + 4 * k2 * (thrust - k0))) / (2 * k2)
    return jnp.broadcast_to(rpm[..., None], (*rpm.shape, 4))


def led_ring_inertia(mass: float) -> np.ndarray:
    """Added diagonal inertia of the LED ring deck about the new centre of mass of a drone.

    The deck is a thin square plate `LED_RING_OFFSET` below the drone's centre of mass, which
    moves toward it by the payload's share of that offset.
    """
    total = mass + LED_RING_MASS
    shift = LED_RING_MASS * LED_RING_OFFSET / total
    plate = LED_RING_MASS * LED_RING_SIZE**2 / 12
    parallel = LED_RING_MASS * (LED_RING_OFFSET - shift) ** 2 + mass * shift**2
    return np.array([plate + parallel, plate + parallel, 2 * plate])


def with_led_ring(params: object, mass: float) -> object:
    """Per drone physics parameters with the LED ring deck mounted.

    Args:
        params: Per drone physics parameters, see `per_drone`.
        mass: The drone's mass without the deck, which places its centre of mass.
    """
    J = params.J + jnp.diag(jnp.asarray(led_ring_inertia(mass), params.J.dtype))
    return params.replace(mass=params.mass + LED_RING_MASS, J=J, J_inv=jnp.linalg.inv(J))


def randomize(
    params: object,
    key: Array,
    mass: float = 0.0,
    inertia: float = 0.0,
    thrust: float = 0.0,
    rotor: float = 0.0,
) -> object:
    """Per drone physics parameters scaled by uniform draws in [1 - bound, 1 + bound].

    Args:
        params: Per drone physics parameters, see `per_drone`.
        key: Key of the draws.
        mass: Bound of the mass scale.
        inertia: Bound of the scale of the diagonal inertia, one draw per axis.
        thrust: Bound of the scale of the thrust curve, the battery and propeller spread.
        rotor: Bound of the scale of the rotor dynamics coefficients, the motors' response rate.

    Returns:
        The parameters with the drawn scales.
    """
    n = params.mass.shape[1]
    keys = jax.random.split(key, 4)

    def scale(k: Array, bound: float, shape: tuple) -> Array:
        return 1.0 + bound * jax.random.uniform(k, shape, minval=-1.0, maxval=1.0)

    J = params.J * scale(keys[1], inertia, (1, n, 1, 3))
    return params.replace(
        mass=params.mass * scale(keys[0], mass, (1, n, 1)),
        J=J,
        J_inv=jnp.linalg.inv(J),
        rpm2thrust=params.rpm2thrust * scale(keys[2], thrust, (1, n, 1, 1)),
        rotor_dyn_coef=params.rotor_dyn_coef * scale(keys[3], rotor, (1, n, 1, 1)),
    )


def build_sim(
    n_worlds: int,
    n_drones: int,
    freq: int = 1500,
    state_freq: int = 100,
    attitude_freq: int = 500,
    device: str = "cpu",
    model: str = "cf2_cs",
) -> Sim:
    """A Crazyflow sim of cf2_cs or cf2x_L250 drones under Mellinger state control.

    Args:
        n_worlds: Number of parallel worlds.
        n_drones: Drones per world.
        freq: Physics frequency in Hz, a multiple of `CTRL_FREQ` and of both controller rates.
        state_freq: Rate of Mellinger's position loop in Hz.
        attitude_freq: Rate of Mellinger's attitude loop in Hz.
        device: Device the sim runs on.
        model: `cf2_cs`, the drone of SimpleCAAviary, or `cf2x_L250`, Crazyflow's brushed
            Crazyflie as it is.

    Returns:
        The sim, with its default data holding the model's parameters.
    """
    for rate in (CTRL_FREQ, state_freq, attitude_freq):
        if freq % rate:
            raise ValueError(f"Physics frequency {freq} Hz is no multiple of {rate} Hz")
    if model not in DRONE_MODELS:
        raise ValueError(f"Unknown drone model {model}, not one of {DRONE_MODELS}")
    if model == "cf2x_L250":
        sim = Sim(
            n_worlds=n_worlds,
            n_drones=n_drones,
            drone="cf2x_L250",
            dynamics=Dynamics.first_principles,
            control=Control.state,
            freq=freq,
            state_freq=state_freq,
            attitude_freq=attitude_freq,
            force_torque_freq=attitude_freq,
            device=device,
        )
        replace_fn(sim.step_pipeline, clip_floor_pos, "clip_floor_pos")
        sim.build_step_fn()
        sim.build_default_data()
        return sim
    sim = Sim(
        n_worlds=n_worlds,
        n_drones=n_drones,
        drone="cf2x_P250",
        dynamics=Dynamics.first_principles,
        control=Control.state,
        freq=freq,
        state_freq=state_freq,
        attitude_freq=attitude_freq,
        force_torque_freq=attitude_freq,
        device=device,
    )
    J = jnp.asarray(inertia(), dtype=jnp.float32)
    params = sim.data.params.replace(
        mass=jnp.array([MASS]),
        L=jnp.array([PROP_XY]),
        J=J,
        J_inv=jnp.linalg.inv(J),
        rpm2thrust=jnp.array([[0.0, 0.0, KF]]),
        rpm2torque=jnp.array([[0.0, 0.0, KM]]),
    )
    controls = sim.data.controls
    # PWM maps linearly onto the motor force up to THRUST_MAX, and mass_thrust is the inverse map
    state = dict(
        controls.state.params,
        mass=MASS,
        thrust_max=THRUST_MAX,
        mass_thrust=MAX_PWM / (4 * THRUST_MAX),
    )
    attitude = dict(
        controls.attitude.params,
        pwm_min=MAX_PWM * THRUST_MIN / THRUST_MAX,
        thrust_max=THRUST_MAX,
        L=PROP_XY,
        thrust2torque=KM / KF,
    )
    force_torque = dict(
        controls.force_torque.params,
        thrust_min=THRUST_MIN,
        thrust_max=THRUST_MAX,
        L=PROP_XY,
        rpm2thrust=jnp.array([0.0, 0.0, KF]),
        thrust2torque=KM / KF,
    )

    def float32(params: dict) -> dict:
        return {k: jnp.asarray(v, dtype=jnp.float32) for k, v in params.items()}

    controls = controls.replace(
        state=controls.state.replace(params=float32(state)),
        attitude=controls.attitude.replace(params=float32(attitude)),
        force_torque=controls.force_torque.replace(params=float32(force_torque)),
    )
    sim.data = sim.data.replace(params=params, controls=controls)
    # The stock clip derives the motor range from the cf2x_P250 parameter file
    replace_fn(sim.step_pipeline, clip_rotor_vel_cmd, "clip_rotor_vel_cmd")
    replace_fn(sim.step_pipeline, clip_floor_pos, "clip_floor_pos")
    sim.build_step_fn()
    sim.build_default_data()
    return sim


def clip_rotor_vel_cmd(data: SimData) -> SimData:
    """Keep the commanded rotor velocities within the cf2_cs motor range."""
    rotor_vel = jnp.clip(data.controls.rotor_vel, RPM_MIN, RPM_MAX)
    return data.replace(controls=data.controls.replace(rotor_vel=rotor_vel))


def clip_floor_pos(data: SimData) -> SimData:
    """Crazyflow's floor clip, except for the drones parked below the arena.

    Like the stock stage, drones below -1 mm are put back at -1 mm and their velocity is zeroed.
    """
    z = data.states.pos[..., 2]
    clip = (z < -0.001) & (z > PARK_Z / 2)
    pos = data.states.pos.at[..., 2].set(jnp.where(clip, -0.001, z))
    vel = jnp.where(clip[..., None], 0.0, data.states.vel)
    return data.replace(states=data.states.replace(pos=pos, vel=vel))


def park(data: SimData, parked: Array, rotor_vel: Array | float | None = None) -> SimData:
    """Move the parked drones of a single world to their spots, level and hovering at rest.

    Args:
        data: Crazyflow data of one world.
        parked: Drones to park, shape (n_drones,).
        rotor_vel: Their hovering rotor velocity, None for the cf2_cs drone's.

    Returns:
        The data with the parked drones at rest in their spots.
    """
    hover = hover_rpm() if rotor_vel is None else rotor_vel
    states = data.states
    spots = jnp.asarray(park_spots(parked.shape[0]), states.pos.dtype)[None]
    level = jnp.zeros_like(states.quat).at[..., 3].set(1.0)
    mask = parked[None, :, None]
    states = states.replace(
        pos=jnp.where(mask, spots, states.pos),
        quat=jnp.where(mask, level, states.quat),
        vel=jnp.where(mask, 0.0, states.vel),
        ang_vel=jnp.where(mask, 0.0, states.ang_vel),
        rotor_vel=jnp.where(mask, jnp.asarray(hover, states.rotor_vel.dtype), states.rotor_vel),
    )
    return data.replace(states=states)
