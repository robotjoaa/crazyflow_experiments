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

The parameters of the cf2_cs model, of the LED ring and the measured overrides of the cf2x_L250
come from `config/drones.toml`, read into a `DroneConfig` by `load_config`. Every function that
uses them takes a `config`, the default file's if none; the module constants such as `KF` or
`LED_RING_MASS` are the default file's values.

Crazyflow's Mellinger clips each motor's PWM on its own, as pybullet's DSLPIDControl does. A motor
at its top then loses the torque the others still make, and the drone tilts away. `power_cap=True`
limits the motors as the Crazyflie firmware does instead (`powerDistributionCap` of
`power_distribution_quadrotor.c`): when a motor asks for more than the maximum, all four drop by the
excess, which gives up thrust but keeps the torque, and only then is each raised to the minimum. The
minimum is the firmware's too, an idle thrust of zero (`motorPowerSet.idleThrust`), rather than
Crazyflow's lowest PWM: a motor may be cut off entirely and coast down at the rate of its rotor
dynamics.
"""

from __future__ import annotations

import functools
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.control import Control
from crazyflow.control.mellinger import control_attitude2force_torque
from crazyflow.control.transform import motor_force2rotor_vel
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

CONFIG_FILE = Path(__file__).parent / "config" / "drones.toml"
CTRL_FREQ = GAME_FREQ  # SimpleCAAviary's ctrl_freq, the rate of the policy and of ORCA3D
DRONE_MODELS = ("cf2_cs", "cf2x_L250")
GRAVITY = 9.81


@dataclass(frozen=True)
class Cf2csConfig:
    """The cf2_cs quadrotor of gym_pybullet_drones, see `config/drones.toml`."""

    kf: float
    km: float
    pwm2rpm_scale: float
    pwm2rpm_const: float
    min_pwm: float
    max_pwm: float
    base_mass: float
    prop_mass: float
    base_inertia: tuple[float, float, float]
    prop_inertia: tuple[float, float, float]
    prop_xy: float
    prop_z: float

    @property
    def mass(self) -> float:
        """The base and the four prop links."""
        return self.base_mass + 4 * self.prop_mass

    @property
    def rpm_min(self) -> float:
        """Rotor speed at the lowest PWM."""
        return self.pwm2rpm_scale * self.min_pwm + self.pwm2rpm_const

    @property
    def rpm_max(self) -> float:
        """Rotor speed at the highest PWM."""
        return self.pwm2rpm_scale * self.max_pwm + self.pwm2rpm_const

    @property
    def thrust_min(self) -> float:
        """Thrust of one motor at the lowest PWM, N."""
        return self.kf * self.rpm_min**2

    @property
    def thrust_max(self) -> float:
        """Thrust of one motor at the highest PWM, N."""
        return self.kf * self.rpm_max**2


@dataclass(frozen=True)
class L250Config:
    """Measured values that replace Crazyflow's cf2x_L250, None to keep Crazyflow's."""

    mass: float | None = None
    inertia: tuple[float, float, float] | None = None
    thrust_scale: float | None = None


@dataclass(frozen=True)
class LedRingConfig:
    """The LED ring deck, a square board under the drone."""

    mass: float
    size: float
    offset: float


@dataclass(frozen=True)
class DroneConfig:
    """Every drone parameter of the combat experiment, from one file."""

    cf2_cs: Cf2csConfig
    cf2x_L250: L250Config
    led_ring: LedRingConfig
    source: str


def _table(cls: type, data: dict, name: str, path: Path) -> object:
    """A dataclass from a table, refusing unknown keys and, for required fields, missing ones."""
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)} in [{name}]")
    values = {k: tuple(float(x) for x in v) if isinstance(v, list) else v for k, v in data.items()}
    return cls(**values)


@functools.cache
def load_config(path: Path | str | None = None) -> DroneConfig:
    """The drone parameters of a file of the layout of `config/drones.toml`, its own if None."""
    path = CONFIG_FILE if path is None else Path(path)
    with open(path, "rb") as f:
        data = tomllib.load(f)
    unknown = set(data) - {"cf2_cs", "cf2x_L250", "led_ring"}
    if unknown:
        raise ValueError(f"{path}: unknown tables {sorted(unknown)}")
    for name in ("cf2_cs", "led_ring"):
        if name not in data:
            raise ValueError(f"{path}: needs a [{name}] table")
    config = DroneConfig(
        cf2_cs=_table(Cf2csConfig, data["cf2_cs"], "cf2_cs", path),
        cf2x_L250=_table(L250Config, data.get("cf2x_L250", {}), "cf2x_L250", path),
        led_ring=_table(LedRingConfig, data["led_ring"], "led_ring", path),
        source=str(path),
    )
    l250 = config.cf2x_L250
    if (l250.mass is not None and l250.mass <= 0) or (
        l250.thrust_scale is not None and l250.thrust_scale <= 0
    ):
        raise ValueError(f"{path}: the cf2x_L250 mass and thrust scale must be positive")
    return config


DEFAULT = load_config()
_CS = DEFAULT.cf2_cs
KF, KM = _CS.kf, _CS.km  # Thrust and torque coefficients of cf2_cs.urdf
PWM2RPM_SCALE, PWM2RPM_CONST = _CS.pwm2rpm_scale, _CS.pwm2rpm_const
MIN_PWM, MAX_PWM = _CS.min_pwm, _CS.max_pwm
BASE_MASS, PROP_MASS = _CS.base_mass, _CS.prop_mass
BASE_INERTIA, PROP_INERTIA = np.array(_CS.base_inertia), np.array(_CS.prop_inertia)
PROP_XY, PROP_Z = _CS.prop_xy, _CS.prop_z
MASS, RPM_MIN, RPM_MAX = _CS.mass, _CS.rpm_min, _CS.rpm_max
THRUST_MIN, THRUST_MAX = _CS.thrust_min, _CS.thrust_max  # Per motor in N
LED_RING_MASS = DEFAULT.led_ring.mass
LED_RING_SIZE, LED_RING_OFFSET = DEFAULT.led_ring.size, DEFAULT.led_ring.offset


def inertia(config: DroneConfig = DEFAULT) -> np.ndarray:
    """Inertia of the cf2_cs base and prop links about their combined centre of mass."""
    c = config.cf2_cs
    z_com = 4 * c.prop_mass * c.prop_z / c.mass
    prop_arm_sq = np.array(
        [
            c.prop_xy**2 + (c.prop_z - z_com) ** 2,
            c.prop_xy**2 + (c.prop_z - z_com) ** 2,
            2 * c.prop_xy**2,
        ]
    )
    base_shift = c.base_mass * np.array([z_com**2, z_com**2, 0.0])
    base_inertia, prop_inertia = np.array(c.base_inertia), np.array(c.prop_inertia)
    return np.diag(base_inertia + base_shift + 4 * (prop_inertia + c.prop_mass * prop_arm_sq))


def hover_rpm(gravity: float = 9.81, config: DroneConfig = DEFAULT) -> float:
    """Rotor velocity at which the four motors carry the cf2_cs drone."""
    return float(np.sqrt(config.cf2_cs.mass * gravity / (4 * config.cf2_cs.kf)))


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


def led_ring_inertia(mass: float, config: DroneConfig = DEFAULT) -> np.ndarray:
    """Added diagonal inertia of the LED ring deck about the new centre of mass of a drone.

    The deck is a thin square plate `LED_RING_OFFSET` below the drone's centre of mass, which
    moves toward it by the payload's share of that offset.
    """
    ring = config.led_ring
    total = mass + ring.mass
    shift = ring.mass * ring.offset / total
    plate = ring.mass * ring.size**2 / 12
    parallel = ring.mass * (ring.offset - shift) ** 2 + mass * shift**2
    return np.array([plate + parallel, plate + parallel, 2 * plate])


def with_led_ring(params: object, mass: float, config: DroneConfig = DEFAULT) -> object:
    """Per drone physics parameters with the LED ring deck mounted.

    Args:
        params: Per drone physics parameters, see `per_drone`.
        mass: The drone's mass without the deck, which places its centre of mass.
        config: The drone parameters, the deck's among them.
    """
    J = params.J + jnp.diag(jnp.asarray(led_ring_inertia(mass, config), params.J.dtype))
    return params.replace(mass=params.mass + config.led_ring.mass, J=J, J_inv=jnp.linalg.inv(J))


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
    config: DroneConfig = DEFAULT,
    power_cap: bool = False,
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
            Crazyflie with the measured values of `config` where it gives them.
        config: The drone parameters, `config/drones.toml` by default.
        power_cap: Limit the motors as the Crazyflie firmware does, all four lowered by the excess
            of the highest rather than clipping each, down to an idle thrust of zero, see the module
            docstring.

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
        l250 = config.cf2x_L250
        params = sim.data.params
        if l250.mass is not None:
            params = params.replace(mass=jnp.full_like(params.mass, l250.mass))
        if l250.inertia is not None:
            J = jnp.diag(jnp.asarray(l250.inertia, params.J.dtype))
            params = params.replace(J=J, J_inv=jnp.linalg.inv(J))
        if l250.thrust_scale is not None:
            params = params.replace(rpm2thrust=params.rpm2thrust * l250.thrust_scale)
        sim.data = sim.data.replace(params=params)
        if power_cap:
            firmware_motor_limits(sim)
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
    c = config.cf2_cs
    J = jnp.asarray(inertia(config), dtype=jnp.float32)
    params = sim.data.params.replace(
        mass=jnp.array([c.mass]),
        L=jnp.array([c.prop_xy]),
        J=J,
        J_inv=jnp.linalg.inv(J),
        rpm2thrust=jnp.array([[0.0, 0.0, c.kf]]),
        rpm2torque=jnp.array([[0.0, 0.0, c.km]]),
    )
    controls = sim.data.controls
    # PWM maps linearly onto the motor force up to THRUST_MAX, and mass_thrust is the inverse map
    state = dict(
        controls.state.params,
        mass=c.mass,
        thrust_max=c.thrust_max,
        mass_thrust=c.max_pwm / (4 * c.thrust_max),
    )
    attitude = dict(
        controls.attitude.params,
        pwm_min=c.max_pwm * c.thrust_min / c.thrust_max,
        thrust_max=c.thrust_max,
        L=c.prop_xy,
        thrust2torque=c.km / c.kf,
    )
    force_torque = dict(
        controls.force_torque.params,
        thrust_min=c.thrust_min,
        thrust_max=c.thrust_max,
        L=c.prop_xy,
        rpm2thrust=jnp.array([0.0, 0.0, c.kf]),
        thrust2torque=c.km / c.kf,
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
    clip = functools.partial(clip_rotor_vel_cmd, lower=c.rpm_min, upper=c.rpm_max)
    replace_fn(sim.step_pipeline, clip, "clip_rotor_vel_cmd")
    replace_fn(sim.step_pipeline, clip_floor_pos, "clip_floor_pos")
    if power_cap:
        firmware_motor_limits(sim)
    sim.build_step_fn()
    sim.build_default_data()
    return sim


UNCAPPED = 1e3  # Factor on the PWM range that lifts Crazyflow's clip out of reach


def firmware_motor_limits(sim: Sim):
    """Limit the sim's motors as the firmware does: `capped_attitude_controller`, idle thrust zero.

    The lowest PWM, the lowest motor force of the force-torque stage and the lowest rotor command
    all drop to those of zero thrust. Changes `sim` in place; its step function must be rebuilt.
    """
    controls = sim.data.controls
    attitude, force_torque = controls.attitude.params, controls.force_torque.params
    attitude = dict(attitude, pwm_min=jnp.zeros_like(attitude["pwm_min"]))
    force_torque = dict(force_torque, thrust_min=jnp.zeros_like(force_torque["thrust_min"]))
    controls = controls.replace(
        attitude=controls.attitude.replace(params=attitude),
        force_torque=controls.force_torque.replace(params=force_torque),
    )
    sim.data = sim.data.replace(controls=controls)
    rpm2thrust = np.asarray(force_torque["rpm2thrust"], np.float64).reshape(-1)[-3:]
    idle = float(motor_force2rotor_vel(np.zeros(1), rpm2thrust)[0])  # Rotor speed of zero thrust
    clip = sim.step_pipeline["clip_rotor_vel_cmd"]
    clip = functools.partial(clip.func, **{**clip.keywords, "lower": idle})
    replace_fn(sim.step_pipeline, clip, "clip_rotor_vel_cmd")
    replace_fn(sim.step_pipeline, capped_attitude_controller, "attitude_controller")


def capped_attitude_controller(data: SimData) -> SimData:
    """Crazyflow's Mellinger attitude stage with the firmware's motor cap instead of its clip.

    The stock stage runs on a PWM range widened by `UNCAPPED`, which maps PWM to force as the true
    range does but never clips, and `cap_motors` then limits the motors of its output.
    """
    attitude = data.controls.attitude
    p = attitude.params
    wide = dict(
        p,
        pwm_min=-UNCAPPED * p["pwm_max"],
        pwm_max=UNCAPPED * p["pwm_max"],
        thrust_max=UNCAPPED * p["thrust_max"],
    )
    controls = data.controls.replace(attitude=attitude.replace(params=wide))
    data = control_attitude2force_torque(data.replace(controls=controls))
    controls = data.controls
    ft = controls.force_torque
    keys = ("pwm_min", "pwm_max", "thrust_max", "L", "thrust2torque", "mixing_matrix")
    cmd = cap_motors(ft.staged_cmd, **{k: p[k] for k in keys})
    return data.replace(
        controls=controls.replace(
            attitude=controls.attitude.replace(params=p), force_torque=ft.replace(staged_cmd=cmd)
        )
    )


def cap_motors(
    cmd: Array,
    pwm_min: Array,
    pwm_max: Array,
    thrust_max: Array,
    L: Array,  # noqa: N803, Crazyflow's name
    thrust2torque: Array,
    mixing_matrix: Array,
) -> Array:
    """Collective force and torques of the motors limited as `powerDistributionCap` limits them.

    Every motor drops by the excess of the highest over `pwm_max`, then each is raised to `pwm_min`.
    Motors that are all off stay off, as in Crazyflow. Idempotent: a command within the range passes
    unchanged.

    Args:
        cmd: Force (N) and torques (Nm) with shape (..., 4), Mellinger's `force_torque` command.
        pwm_min: Lowest PWM of a running motor.
        pwm_max: Highest PWM.
        thrust_max: Force of a motor at `pwm_max` in N.
        L: Arm length in m.
        thrust2torque: Yaw torque per motor force in m.
        mixing_matrix: Crazyflow's mixing matrix with shape (3, 4).

    Returns:
        The limited force and torques with shape (..., 4).
    """
    arm = jnp.stack([L, L, thrust2torque])
    force, torque = cmd[..., :1], cmd[..., 1:]
    motor = ((torque / arm) @ mixing_matrix + force) / 4  # Inverse of the stock mixing below
    pwm = motor / thrust_max * pwm_max
    excess = jnp.maximum(jnp.max(pwm, axis=-1, keepdims=True) - pwm_max, 0.0)
    idle = jnp.all(pwm == 0, axis=-1, keepdims=True)
    pwm = jnp.where(idle, 0.0, jnp.maximum(pwm - excess, pwm_min))
    motor = pwm / pwm_max * thrust_max
    torque = (mixing_matrix @ motor[..., None])[..., 0] * arm
    return jnp.concatenate([jnp.sum(motor, axis=-1, keepdims=True), torque], axis=-1)


def clip_rotor_vel_cmd(data: SimData, lower: float = RPM_MIN, upper: float = RPM_MAX) -> SimData:
    """Keep the commanded rotor velocities within the cf2_cs motor range."""
    rotor_vel = jnp.clip(data.controls.rotor_vel, lower, upper)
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
