"""SimpleCAAviary on Crazyflow, as a JaxMARL environment.

Port of the pybullet `SimpleCAAviary` of maddpg_drone (`dr` branch at b3b26ab) with the configuration
the EPyMARL runs trained with (`simplecaaviary.yaml`): velocity actions through the controller, dense
reward, no reward for time, random initial offsets, the start after takeoff and no domain
randomization. The allies are the learning agents. The enemies attack-move to their attack points and fight whatever
ally comes in range, both factions avoid collisions through ORCA3D, and the lasers and contacts
follow pybullet's shapes. `reset` places the drones hovering at the map's start poses, as
`_preResetAction` does, rather than taking off from the ground.

The rules below are `CombatGame` of `game/core.py`, which plays them on measured poses without a
simulator, so that real drones run the same code. The env adds the Crazyflow world: the start of an
episode, the physics of every tick (step 4) and the parking of dead drones.

One environment step is one decision of the allies and the enemies, which `ticks_per_step` game
ticks carry out, as SMAX's `world_steps_per_env_step` world steps do. A tick is one control step
of the original at `ctrl_freq = 30` Hz, and one tick per step, the default, is the original. Step 1
runs once per decision, steps 2 to 6 every tick, all with the decision's actions, and step 7 after
the last tick:

    1. The ally actions become smaclike commands. Enemies keep their target while it lives and stays
       in range or attacks them back, and enemies without a target look for allies in scan range.
    2. Every unit prepares its velocity and turn rate from its command, and ORCA3D (`orca.py`) makes
       the velocities collision free. Every tick after the first scans again for the collision
       flags of step 1, and drops the targets that died in an earlier tick of the step: allies
       attacking them hold still, as SMAX ignores an attack on a dead unit, and scripted enemies
       attack-move until the next decision picks a new target.
    3. The units fire their lasers in a random order, all on the poses at the start of the tick.
    4. The controller tracks the ORCA velocities for one control period. Here this is Crazyflow's
       Mellinger on the cf2_cs drone of `drone.py`, at a physics rate faster than 30 Hz.
    5. Live drones that touch another live drone, a box or the ground die, on the poses at the
       start of the tick like pybullet's contact query. Starting after takeoff, as
       `enable_takeoff` does, leaves no takeoff grace.
    6. The units take the poses of the drones after the physics. Once one faction is gone, the
       remaining ticks of the step leave the state as it is. The reward sums the ticks, and the
       world state and termination follow after the last one.
    7. `get_obs` computes the observations and action masks from the new state, on the poses
       smaclike's agents hold after the last ORCA step: moved by one tick of their new velocity and
       heading along it. The state keeps these poses, the collision flags of the step and the units
       in smaclike's kd-tree in its `obs_*` fields, so that `get_obs` works on any state, also one
       passed to `step` as `reset_state`.

Randomness comes only from the keys of `reset` and `step`, typed or raw uint32 as JaxMARL's
baselines pass them. Each draw takes a stream of its own, the key itself or `fold_in(key, stream)`,
so that new draws leave the existing ones and the episodes they produce unchanged. The reset key
draws the pose offsets itself and the velocity noise, Crazyflow's rng key and, with a random
`spawn`, the start layouts from `RESET_STREAMS`.
The step key draws the laser order of the first tick itself, and the choices of SMAX enemies and the
laser orders of the later ticks from `STEP_STREAMS`.

With `enemy_policy_mode="weakest"` the enemies follow smac-hard's `attack_weakest` script
(`smac_hard/env/scripts/attack_weakest.py`): every enemy keeps attacking its target while it lives,
and otherwise attacks the live ally with the lowest share of its hit points, the first one on a tie,
so all enemies focus one ally. They know where every ally is, as the script does in StarCraft II, and
the attack command flies them to it. The script's 10 idle iterations at the start are left out.

With `enemy_policy_mode="smax"` the enemies follow the heuristic of SMAX instead of attack-moving,
see `heuristic.py`. They observe the fight as the allies do, from `get_enemy_obs`, with the factions
swapped, and their actions become commands as the allies' do: they attack the ally of their attack
action, and move and turn in their heading frame otherwise.

Deviations from the original:
    - Crazyflow's dynamics and Mellinger replace pybullet and DSLPIDControl, see `drone.py`.
    - Contacts are tested once per tick, as in the original, also though the physics runs faster.
      That misses no contact in play, since ORCA keeps the drones apart and a tick moves them at
      most 5.3 cm.
    - Dead drones leave the world: at the end of the step they die in they are parked far below the
      arena, as lsy_drone_racing warps its disabled drones, and the lasers and contacts place every
      dead drone there. In pybullet they fall with their motors off, and their bodies still block
      lasers until they hit the ground.
    - pybullet disables the collisions between a drone killed by a laser and the other drones only
      once its own turn in the shuffled order has passed. Here they end with the laser.
    - The kd-tree neighbour queries are dense, as in `orca.py` and `geometry.py`.
    - ORCA3D breaks ties between equally good velocities toward the current velocity, unless
      `orca_tie_to_velocity` is off. The original's ties favour downward velocities, which makes
      the drones sink, see `orca.py`.
    - A unit fires whenever it restarts its cooldown, once the step has decremented it to zero, as
      smaclite's `AttackUnitCommand.execute` does. SimpleCAAviary casts the laser only when the
      cooldown is below 1e-7 before the decrement but restarts it when it is zero after, so with a
      cooldown of 0.61 s at 30 Hz a unit that keeps attacking restarts it once without firing.
    - An episode also ends at `episode_limit` steps, the `time_limit` of the EPyMARL config, which
      the original leaves to a TimeLimit wrapper.

Quirks of the original that the port keeps:
    - After a reset smaclike's agents hold `[roll, pitch]` as their heading and no neighbours,
      because their kd-tree has not been built. The first observation shows no other units, the
      first commands move relative to yaw zero, and no enemy finds a target in the first step.
    - The observations measure angles from each unit's ORCA velocity, the world state from its yaw.
    - Every unit scans the other faction for targets with smaclike's neighbour query, which flags
      the scanning unit in collision when a scanned unit lies within their combined radius. A
      flagged unit stands still for the step, as smaclike skips agents in collision, enemies do
      not pick a flagged ally as a new target unless it attacks them, and the observations hide
      it from the other allies and show it only the units it overlaps.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.sim.functional import state_control
from jax.scipy.spatial.transform import Rotation as R
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from jaxmarl.environments.spaces import Box, Discrete
from jaxmarl.wrappers.baselines import JaxMARLWrapper, SMAXLogEnvState

from crazyflow_experiments.combat import drone, spawn
from crazyflow_experiments.combat.game import core as game_core
from crazyflow_experiments.combat.game import pytree
from crazyflow_experiments.combat.game.core import (  # noqa: F401, re-exported
    ENEMY_POLICY_MODES,
    STEP_STREAMS,
    CombatGame,
    GameState,
    TickOutput,
)
from crazyflow_experiments.combat.orca import RADIUS_PAD

if TYPE_CHECKING:
    from crazyflow.sim.data import SimData
    from jax import Array

    from crazyflow_experiments.combat import heuristic

TAKEOFF_LIFT = 1.0  # _preResetAction lifts drones starting at or below 1 m by this much
INIT_NOISE = np.array([0.1, 0.1, 0.0, 0.0, 0.0, 0.5])  # random_init offsets of xyz and rpy
RESET_STREAMS = {"vel": 1, "sim": 2, "spawn": 3, "physics": 4}  # fold_in streams of the reset key
TICK_STREAMS = {"jitter": 1}  # fold_in streams of a tick's key
MEASURE_STREAM = 7  # fold_in stream of Crazyflow's rng key for the measurement noise


@pytree.dataclass
class Measurement:
    """What the drones' sensors report: poses and velocities as the game reads them.

    Attributes:
        pos: Positions, shape (n, 3).
        vel: Velocities, shape (n, 3).
        quat: Attitudes, scalar-last quaternions, shape (n, 4).
    """

    pos: Array
    vel: Array
    quat: Array


@pytree.dataclass
class CombatState(GameState):
    """State of one combat episode: the game's state and the Crazyflow world it is played in.

    Attributes:
        sim: Crazyflow data of the single world. The other fields are those of `GameState`.
        meas: The measurement the game reads, taken after the last tick, with `obs_noise` or
            `telemetry_delay`. None otherwise: the game reads the true states of `sim`.
        setpoints: Setpoints still on their way to the drones with `cmd_delay`, oldest first,
            shape (k, n, 16). None without a delay.
    """

    sim: SimData
    meas: Measurement | None = None
    setpoints: Array | None = None


def typed_key(key: Array) -> Array:
    """The key as a typed PRNG key, the kind Crazyflow keeps, also when it is a raw uint32 key."""
    if jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
        return key
    return jax.random.wrap_key_data(key)


class CombatEnv(MultiAgentEnv):
    """Allied drones against scripted enemies with lasers, SimpleCAAviary on Crazyflow.

    The rules are `self.game`, a `CombatGame`, and the env adds the Crazyflow world they are played
    in: the start of an episode, the physics of every tick and the parking of dead drones. The
    attributes of the game, such as `map`, `n_units` or `orca`, are the env's as well.
    """

    def __init__(
        self,
        map_name: str = "test_2vs3",
        episode_limit: int = 600,
        ticks_per_step: int = 1,
        freq: int = 1500,
        state_freq: int = 100,
        attitude_freq: int = 500,
        orca_tie_to_velocity: bool = True,
        orca_fallback: str | None = None,
        enemy_policy_mode: str = "heuristic",
        init_vel_noise: float = 0.0,
        smax_attack_mode: str = "closest",
        smax_shoot: bool = True,
        smax_scan_range: float | None = None,
        spawn_mode: str = "map",
        spawn_noise: tuple[float, float, float, float] = (0.5, 0.5, 0.3, np.pi),
        spawn_height: tuple[float, float] | None = None,
        spawn_tries: int = 64,
        drone_model: str = "cf2_cs",
        led_ring: bool = False,
        dr_mass: float = 0.0,
        dr_inertia: float = 0.0,
        dr_thrust: float = 0.0,
        dr_rotor: float = 0.0,
        obs_noise: tuple[float, float, float] = (0.0, 0.0, 0.0),
        telemetry_delay: float = 0.0,
        cmd_delay: float = 0.0,
        tick_jitter: float = 0.0,
        controller_mass: float | str | None = None,
        drone_config: str | None = None,
        power_cap: bool = False,
        setpoint_anchor: str = "measured",
        anchor_bound: float = 0.2,
        accel_limit: float | None = None,
        accel_mode: str = "clip",
    ):
        """Build the environment for one map.

        Args:
            map_name: A map of `maps/`, `test_2vs3` in the EPyMARL config.
            episode_limit: Steps, decisions, after which an episode ends, the `time_limit` of
                the config.
            ticks_per_step: Game ticks of 1 / CTRL_FREQ s that one step, one decision of allies
                and enemies, runs with the same actions, as SMAX's `world_steps_per_env_step`.
                One is the original, a decision every tick at 30 Hz.
            freq: Physics frequency of Crazyflow in Hz.
            state_freq: Rate of Mellinger's position loop in Hz.
            attitude_freq: Rate of Mellinger's attitude loop in Hz.
            orca_tie_to_velocity: Break ORCA3D's ties toward the current velocity rather than
                toward the bottom of its candidate sphere, see `orca.py`. False restores the
                original, where the drones sink.
            orca_fallback: How ORCA3D picks a velocity when none is admissible, `rvo` as the
                original or `least_violation`, which backs units out of the obstacles they overlap
                rather than flying them on toward their goal, see `orca.py`. None takes the map's,
                `least_violation` on the tracks and `rvo` on the presets.
            enemy_policy_mode: `heuristic` enemies attack-move to their attack points and fight,
                as smaclike scripts them, `passive` ones stop where they start and never attack,
                `smax` ones follow the heuristic policy of SMAX, see `heuristic.py`, and `weakest`
                ones focus the weakest ally, as smac-hard's `attack_weakest` script.
            init_vel_noise: Bound in m/s of the uniform noise on every axis of the initial velocity,
                for the motion a real drone keeps when it is handed over after takeoff. Zero starts
                every drone at rest, as the original intends.
            smax_attack_mode: How `smax` enemies pick a new ally to attack, `closest` or `random`.
            smax_shoot: Whether `smax` enemies attack at all.
            smax_scan_range: Range in m within which units of the SMAX heuristic, `smax` enemies
                and the scripted SMAX allies, find foes to move toward, by their centre distance.
                None follows only the foes in sight, as SMAX. Attacks need sight either way.
            spawn_mode: Where the units start, `map` at the map's start poses as the original or
                one of the random modes of `spawn.py`: `uniform`, `reflect`, `surround` or
                `surround_and_reflect`.
            spawn_noise: Largest offsets in x, y, z (m) and yaw (rad) of the `uniform` spawn.
            spawn_height: Band `(low, high)` of the start heights of the random spawns, None for
                1 m above the floor to 1 m below the ceiling.
            spawn_tries: Layouts a random spawn draws per reset, of which the first valid one
                starts the episode, and the map's poses if none is.
            drone_model: `cf2_cs`, the drone of SimpleCAAviary, or `cf2x_L250`, the brushed
                Crazyflie of the real experiments, see `drone.py`.
            led_ring: Mount the LED ring deck on every drone, a payload its controller does not
                know.
            dr_mass: Bound of the uniform scale of every drone's mass, drawn at every reset.
            dr_inertia: The same for every drone's diagonal inertia, one draw per axis.
            dr_thrust: The same for its thrust curve, the battery and propeller spread.
            dr_rotor: The same for its rotor dynamics coefficients, the motors' response rate.
            obs_noise: Standard deviations of the Gaussian noise on the measured positions (m),
                velocities (m/s) and attitudes (rad, a random rotation), drawn once per tick, so
                the commit after a tick and the next tick see the same measurement, as on hardware.
            telemetry_delay: Age in s of the measured velocities and attitudes against the
                positions, the onboard estimate arriving later than the motion capture pose. At
                most one tick.
            cmd_delay: Delay in s from a tick's measurement to its setpoint reaching the drones, in
                steps of the physics. The drones fly the previous setpoint meanwhile. Its remainder
                within a tick also sets the phase of the setpoint against the firmware's loops.
            tick_jitter: Bound of the uniform variation of a tick's duration, as a share of the
                tick. The game still counts every tick as 1 / 30 s, as the runtime on hardware does.
            controller_mass: The mass Mellinger's feed-forward assumes, in kg, or `nominal` for the
                drone's nominal flying mass, the model's with the LED ring if mounted, as a
                calibrated firmware would hold it. None keeps the model's controller: the true mass
                for cf2_cs, 29 g for cf2x_L250. The randomized mass stays unknown to it.
            drone_config: A file of the layout of `config/drones.toml` with the parameters of the
                drones and the LED ring, e.g. the measured mass of the lab's drones. None reads
                `config/drones.toml`.
            power_cap: Limit the motors as the Crazyflie firmware does, all four lowered by the
                excess of the highest so the torque survives, rather than clipping each motor as
                Crazyflow and pybullet do, and down to the firmware's idle thrust of zero, see
                `drone.py`.
            setpoint_anchor: `measured` or `reference`, see `CombatGame`.
            anchor_bound: Distance at which the reference re-anchors, see `CombatGame`.
            accel_limit: Largest acceleration in m/s^2 the setpoints ask for, see `CombatGame`.
            accel_mode: `clip` or `orca`, how the limit acts, see `CombatGame`.
        """
        self.game = CombatGame(
            map_name,
            episode_limit=episode_limit,
            ticks_per_step=ticks_per_step,
            orca_tie_to_velocity=orca_tie_to_velocity,
            orca_fallback=orca_fallback,
            enemy_policy_mode=enemy_policy_mode,
            smax_attack_mode=smax_attack_mode,
            smax_shoot=smax_shoot,
            smax_scan_range=smax_scan_range,
            setpoint_anchor=setpoint_anchor,
            anchor_bound=anchor_bound,
            accel_limit=accel_limit,
            accel_mode=accel_mode,
        )
        if init_vel_noise < 0:
            raise ValueError(f"Initial velocity noise {init_vel_noise} must not be negative")
        self.init_vel_noise = init_vel_noise
        self.spawn_mode = spawn_mode
        if drone_model not in drone.DRONE_MODELS:
            raise ValueError(f"Unknown drone model {drone_model}, not one of {drone.DRONE_MODELS}")
        self.drone_model, self.led_ring = drone_model, led_ring
        self.dr = {"mass": dr_mass, "inertia": dr_inertia, "thrust": dr_thrust, "rotor": dr_rotor}
        if not all(0.0 <= v < 1.0 for v in self.dr.values()):
            raise ValueError(f"Randomization bounds {self.dr} must lie in [0, 1)")
        self.obs_noise = tuple(float(x) for x in obs_noise)
        if len(self.obs_noise) != 3 or min(self.obs_noise) < 0:
            raise ValueError(f"Measurement noise {obs_noise} needs three non-negative values")
        if min(telemetry_delay, cmd_delay, tick_jitter) < 0 or tick_jitter >= 1:
            raise ValueError("Delays must be non-negative and the tick jitter below one tick")
        self.telemetry_delay = telemetry_delay
        self.cmd_delay = cmd_delay
        self.tick_jitter = tick_jitter
        m = self.map
        super().__init__(num_agents=m.n_allies)
        self.observation_spaces = {a: Box(-1.0, 1.0, (self.obs_size,)) for a in self.agents}
        self.action_spaces = {a: Discrete(self.n_actions) for a in self.agents}

        self.drone_config = drone.load_config(drone_config)
        self.hover = drone.hover_rpm(config=self.drone_config)  # Of the cf2_cs drone
        self.sim = drone.build_sim(
            1,
            m.n_units,
            freq,
            state_freq,
            attitude_freq,
            device=jax.default_backend(),
            model=drone_model,
            config=self.drone_config,
            power_cap=power_cap,
        )
        self.power_cap = power_cap
        self.sim_step = self.sim.build_step_fn()  # The pure step of the sim's pipeline
        self.n_substeps = freq // drone.CTRL_FREQ
        # Physics parameters per drone, with another model, the payload or randomization
        self.own_physics = drone_model != "cf2_cs" or led_ring or any(self.dr.values())
        self.nominal_mass = float(np.asarray(self.sim.default_data.params.mass).ravel()[0])
        if controller_mass == "nominal":
            ring = self.drone_config.led_ring.mass if led_ring else 0.0
            controller_mass = self.nominal_mass + ring
        if controller_mass is not None and not (
            isinstance(controller_mass, (int, float)) and controller_mass > 0
        ):
            raise ValueError(f"Controller mass {controller_mass} must be positive or 'nominal'")
        self.controller_mass = controller_mass
        self.measured = any(self.obs_noise) or telemetry_delay > 0
        self.delay_steps = round(cmd_delay * freq)
        self.jitter_steps = round(tick_jitter * self.n_substeps)
        self.telemetry_steps = round(telemetry_delay * freq)
        if self.telemetry_steps > self.n_substeps - self.jitter_steps:
            raise ValueError(f"Telemetry delay {telemetry_delay} s is longer than a tick")
        self.lifted_start = m.start_pos.copy()
        self.lifted_start[:, 2] += np.where(m.start_pos[:, 2] > 1.0, 0.0, TAKEOFF_LIFT)
        *self.spawn_spheres, wall_reach = spawn.obstacle_spheres(m)
        self.spawn_margin = m.radius + 2 * RADIUS_PAD + wall_reach  # Off the walls, as ORCA keeps
        self.spawn = (
            None
            if spawn_mode == "map"
            else spawn.build_spawn(
                spawn_mode,
                m,
                self.lifted_start,
                self.spawn_margin,
                noise=spawn_noise,
                height=spawn_height,
                tries=spawn_tries,
            )
        )

    def __getattr__(self, name: str) -> object:
        """The attributes of the game, for those the env does not have itself."""
        game = self.__dict__.get("game")
        if game is None:
            raise AttributeError(name)
        return getattr(game, name)

    @property
    def name(self) -> str:
        """Environment name."""
        return "CombatEnv"

    @property
    def agent_classes(self) -> dict:
        """All allies share one class."""
        return {"ally": self.agents}

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: Array) -> tuple[dict[str, Array], CombatState]:
        """Start an episode after takeoff, with the drones in hover at the map's start poses.

        The state is set directly rather than flown to: position and attitude from the start pose
        and the random offsets, no angular velocity, the rotors at hover speed so that a level drone
        does not accelerate, and a velocity of zero or, with `init_vel_noise`, a random one. The
        controllers start from their default state, and Crazyflow's rng key, the source of its
        disturbances, is drawn from the reset key so that every episode has its own.
        """
        m = self.map
        noise = jax.random.uniform(key, (m.n_units, 6), minval=-1.0, maxval=1.0) * INIT_NOISE
        rpy = m.start_rpy + noise[:, 3:]
        pos = self.lifted_start + noise[:, :3]
        vel = self.init_vel_noise * jax.random.uniform(
            jax.random.fold_in(key, RESET_STREAMS["vel"]), (m.n_units, 3), minval=-1.0, maxval=1.0
        )
        default = self.sim.default_data
        sim_key = jax.random.fold_in(typed_key(key), RESET_STREAMS["sim"])
        dtype = default.states.pos.dtype
        rotor_vel = jnp.full_like(default.states.rotor_vel, self.hover)
        if self.own_physics:
            params = drone.per_drone(default.params, m.n_units)
            if self.led_ring:
                params = drone.with_led_ring(params, self.nominal_mass, self.drone_config)
            if any(self.dr.values()):
                params = drone.randomize(
                    params, jax.random.fold_in(key, RESET_STREAMS["physics"]), **self.dr
                )
            default = default.replace(params=params)
            rotor_vel = drone.hover_rotor_vel(params).astype(default.states.rotor_vel.dtype)
        if self.controller_mass is not None:
            controls = default.controls
            state_params = dict(controls.state.params, mass=jnp.float32(self.controller_mass))
            default = default.replace(
                controls=controls.replace(state=controls.state.replace(params=state_params))
            )
        states = default.states.replace(
            pos=pos[None].astype(dtype),
            quat=R.from_euler("xyz", rpy).as_quat()[None].astype(default.states.quat.dtype),
            vel=vel[None].astype(dtype),
            ang_vel=jnp.zeros_like(default.states.ang_vel),
            rotor_vel=rotor_vel,
        )
        unit_pos = jnp.asarray(m.start_pos + noise[:, :3], jnp.float32)
        attack_point = jnp.asarray(m.attack_point, jnp.float32)
        if self.spawn is not None:
            pos, rpy, unit_pos, attack_point = self._spawn(
                key, noise, pos, rpy, unit_pos, attack_point
            )
            states = states.replace(
                pos=pos[None].astype(dtype),
                quat=R.from_euler("xyz", rpy).as_quat()[None].astype(default.states.quat.dtype),
            )
        unit_heading = jnp.asarray(rpy[:, :2], jnp.float32)  # Agent heading is [roll, pitch, yaw]
        game = self.game.initial_state(unit_pos, unit_heading, attack_point)
        sim = default.replace(states=states, core=default.core.replace(rng_key=sim_key))
        setpoints = None
        if self.delay_steps:  # Until the first setpoint arrives, the drones hold their start pose
            hold = game_core.state_setpoint(
                states.pos[0], rpy[:, 2], jnp.zeros_like(states.pos[0]), jnp.zeros(m.n_units)
            )
            n_past = self.delay_steps // self.n_substeps + 1
            setpoints = jnp.broadcast_to(hold.astype(dtype), (n_past, *hold.shape))
        state = CombatState(
            sim=sim,
            meas=self._measure(sim, None) if self.measured else None,
            setpoints=setpoints,
            **{f.name: getattr(game, f.name) for f in dataclasses.fields(GameState)},
        )
        obs, avail = self._observation(state)
        return obs, state.replace(avail=avail)

    def _spawn(
        self, key: Array, noise: Array, pos: Array, rpy: Array, unit_pos: Array, attack_point: Array
    ) -> tuple[Array, Array, Array, Array]:
        """Start poses and attack points of the first valid random layout, else of the map.

        The layouts get the same `random_init` offsets as the map's poses, and start in the air, so
        smaclike's units take the drones' poses.

        Returns:
            Positions, attitudes rpy and unit positions of every unit, and the attack points.
        """
        m = self.map
        layout_pos, layout_yaw, layout_attack = self.spawn(
            jax.random.fold_in(key, RESET_STREAMS["spawn"])
        )
        layout_pos = layout_pos + noise[:, :3]
        layout_rpy = (
            jnp.concatenate(
                [
                    jnp.broadcast_to(m.start_rpy[:, :2], (*layout_yaw.shape, 2)),
                    layout_yaw[..., None],
                ],
                -1,
            )
            + noise[:, 3:]
        )
        quat = (
            R.from_euler("xyz", layout_rpy.reshape(-1, 3)).as_quat().reshape(*layout_yaw.shape, 4)
        )
        valid = spawn.valid_layouts(
            layout_pos,
            quat,
            m.radius,
            self.spawn_margin,
            m.arena_box,
            tuple(self.spawn_spheres),
            None if spawn.boxes_covered(m) else self.obstacles,
        )
        k, ok = jnp.argmax(valid), jnp.any(valid)
        return (
            jnp.where(ok, layout_pos[k], pos),
            jnp.where(ok, layout_rpy[k], rpy),
            jnp.where(ok, layout_pos[k], unit_pos),
            jnp.where(ok, layout_attack[k], attack_point),
        )

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self, key: Array, state: CombatState, actions: dict[str, Array]
    ) -> tuple[dict[str, Array], CombatState, dict, dict, dict]:
        """Advance the fight by one decision of `ticks_per_step` ticks, see the module docstring."""
        return self._step(key, state, actions)[:5]

    @partial(jax.jit, static_argnums=(0,))
    def step_ticks(
        self, key: Array, state: CombatState, actions: dict[str, Array]
    ) -> tuple[dict[str, Array], CombatState, dict, dict, dict, CombatState]:
        """`step_env`, and the state after every tick of the step, for renders at the tick rate.

        Returns:
            What `step_env` returns, and the states after each tick, stacked along a leading axis of
            `ticks_per_step`. They hold the poses, health, cooldowns and targets of the tick, but
            the step counter, last actions and masks of the state before the step.
        """
        return self._step(key, state, actions)[:6]

    @partial(jax.jit, static_argnums=(0,))
    def step_record(
        self, key: Array, state: CombatState, actions: dict[str, Array]
    ) -> tuple[dict[str, Array], CombatState, dict, dict, dict, CombatState, TickOutput]:
        """`step_ticks`, and what every tick commanded: setpoints, velocities, attacks.

        Returns:
            What `step_ticks` returns, and the `TickOutput` of each tick, stacked along a leading
            axis of `ticks_per_step`. Ticks after one faction is gone leave the state unchanged,
            but their outputs are those the tick would have commanded.
        """
        return self._step(key, state, actions)

    def _step(
        self, key: Array, state: CombatState, actions: dict[str, Array]
    ) -> tuple[dict[str, Array], CombatState, dict, dict, dict, CombatState, TickOutput]:
        a = self.num_allies
        act = jnp.stack([jnp.asarray(actions[agent]) for agent in self.agents]).astype(jnp.int32)
        act = act.reshape(a)
        # 1. Commands of the decision
        decision = self.game.decide(key, state, act, self._measured(state).quat)

        # 2.-6. The ticks of the decision, all on its commands
        state, out = self._tick(key, state, decision.unit_act, decision.target, decision.collision)
        hit_reward, ally_crashed = out.hit_reward, out.ally_crashed
        ticks = jax.tree.map(lambda x: x[None], state)
        outs = jax.tree.map(lambda x: x[None], out)
        if self.ticks_per_step > 1:
            tick_keys = jax.random.split(
                jax.random.fold_in(key, STEP_STREAMS["ticks"]), self.ticks_per_step - 1
            )

            def later_tick(carry: tuple, tick_key: Array) -> tuple[tuple, tuple]:
                state, hit_reward, ally_crashed = carry
                over = self.game.over(state)
                target, collision = self.game.retarget(state)
                ticked, out = self._tick(tick_key, state, decision.unit_act, target, collision)
                state = jax.tree.map(lambda x, y: jnp.where(over, x, y), state, ticked)
                carry = (
                    state,
                    hit_reward + jnp.where(over, 0.0, out.hit_reward),
                    ally_crashed + jnp.where(over, 0, out.ally_crashed),
                )
                return carry, (state, out)

            (state, hit_reward, ally_crashed), (later, later_outs) = jax.lax.scan(
                later_tick, (state, hit_reward, ally_crashed), tick_keys
            )
            ticks = jax.tree.map(lambda x, y: jnp.concatenate([x, y]), ticks, later)
            outs = jax.tree.map(lambda x, y: jnp.concatenate([x, y]), outs, later_outs)
        state = self.game.end_decision(state, act, decision.enemy_policy)

        # 7. Observations and action masks of the new state
        obs, avail = self._observation(state)
        state = state.replace(avail=avail)
        reward, done, ally_done, info = self.game.outcome(state, hit_reward, ally_crashed)
        rewards = {agent: reward for agent in self.agents}
        dones = {agent: ally_done[i] for i, agent in enumerate(self.agents)}
        dones["__all__"] = done
        return obs, state, rewards, dones, info, ticks, outs

    def _tick(
        self, key: Array, state: CombatState, unit_act: Array, target: Array, collision: Array
    ) -> tuple[CombatState, TickOutput]:
        """One game tick on Crazyflow: the game's tick, the physics, the parking and the commit.

        The game reads the measurement of the drones, the true states unless `obs_noise` or
        `telemetry_delay` perturb it. Live drones then track the tick's setpoints, delayed by
        `cmd_delay`, for one control period, `n_substeps` steps of Crazyflow's Mellinger and
        physics varied by `tick_jitter`. The drones that died in the tick are parked, and the live
        units take the poses of their drones as measured after the tick.
        """
        meas = self._measured(state)
        state, out = self.game.tick(
            key, state, unit_act, target, collision, meas.pos, meas.vel, meas.quat
        )
        sim, setpoints, telemetry = self._fly(state.sim, state.setpoints, out.setpoint, key)
        hover = drone.hover_rotor_vel(sim.params) if self.own_physics else self.hover
        sim = drone.park(sim, ~state.alive, hover)  # The dead leave the world
        state = state.replace(sim=sim, setpoints=setpoints)
        if self.measured:
            state = state.replace(meas=self._measure(sim, telemetry))
        after = self._measured(state)
        state = self.game.commit(state, after.pos, after.quat)
        return state, out

    def _measured(self, state: CombatState) -> Measurement:
        """The measurement the game reads: the state's, or the true states of the drones."""
        if state.meas is not None:
            return state.meas
        s = state.sim.states
        return Measurement(s.pos[0], s.vel[0], s.quat[0])

    def _measure(self, sim: SimData, telemetry: tuple[Array, Array] | None) -> Measurement:
        """A measurement of the drones now, with the velocities and attitudes of `telemetry`.

        The noise is drawn from Crazyflow's rng key and step counter, so a measurement of the same
        physics state is the same measurement.
        """
        s = sim.states
        vel, quat = (s.vel[0], s.quat[0]) if telemetry is None else telemetry
        pos = s.pos[0]
        pos_std, vel_std, att_std = self.obs_noise
        key = jax.random.fold_in(
            jax.random.fold_in(sim.core.rng_key, MEASURE_STREAM), sim.core.steps.reshape(-1)[0]
        )
        k_pos, k_vel, k_att = jax.random.split(key, 3)
        if pos_std:
            pos = pos + pos_std * jax.random.normal(k_pos, pos.shape, pos.dtype)
        if vel_std:
            vel = vel + vel_std * jax.random.normal(k_vel, vel.shape, vel.dtype)
        if att_std:
            turn = R.from_rotvec(att_std * jax.random.normal(k_att, pos.shape, pos.dtype))
            quat = (turn * R.from_quat(quat)).as_quat().astype(quat.dtype)
        return Measurement(pos, vel, quat)

    def _fly(
        self, sim: SimData, setpoints: Array | None, setpoint: Array, key: Array
    ) -> tuple[SimData, Array | None, tuple[Array, Array] | None]:
        """The physics of one tick: the drones fly the setpoints that reach them in it.

        Without perturbations the tick's setpoint holds for all `n_substeps` steps. With
        `cmd_delay` of `q` whole ticks and `r` steps, the setpoint of `q + 1` ticks ago holds for
        the first `r` steps and the one of `q` ticks ago for the rest. `tick_jitter` adds or
        removes up to `jitter_steps` steps at the end. With `telemetry_delay` the velocities and
        attitudes are sampled `telemetry_steps` before the end of the tick without jitter.

        Returns:
            The sim after the tick, the setpoints still in flight, and the sampled telemetry.
        """
        new = setpoint.astype(sim.states.pos.dtype)
        if not (self.delay_steps or self.jitter_steps or self.telemetry_steps):
            sim = state_control(sim, new[None])
            return self.sim_step(sim, n_steps=self.n_substeps), setpoints, None
        first = second = new
        switch = 0
        if self.delay_steps:
            seq = jnp.concatenate([setpoints, new[None]])
            first, second, setpoints = seq[0], seq[1], seq[1:]
            switch = self.delay_steps % self.n_substeps
        base = self.n_substeps - self.jitter_steps  # The tick's steps before the jitter
        switch = min(switch, base)
        sample = base - self.telemetry_steps
        telemetry = None
        sim = state_control(sim, (first if switch else second)[None])
        done = 0
        for cut in sorted({switch, sample, base}):
            if cut > done:
                sim = self.sim_step(sim, n_steps=cut - done)
                done = cut
            if self.telemetry_steps and cut == sample:
                telemetry = (sim.states.vel[0], sim.states.quat[0])
            if switch and cut == switch:
                sim = state_control(sim, second[None])
        if self.jitter_steps:
            extra = jax.random.randint(
                jax.random.fold_in(key, TICK_STREAMS["jitter"]), (), 0, 2 * self.jitter_steps + 1
            )
            sim = jax.lax.fori_loop(0, extra, lambda _, d: self.sim_step(d, n_steps=1), sim)
        return sim, setpoints, telemetry

    @partial(jax.jit, static_argnums=(0,))
    def get_avail_actions(self, state: CombatState) -> dict[str, Array]:
        """Action masks of the allies, computed with the last observation."""
        return {agent: state.avail[i] for i, agent in enumerate(self.agents)}

    @partial(jax.jit, static_argnums=(0,))
    def get_obs(self, state: CombatState) -> dict[str, Array]:
        """Observations of the allies and the world state, as `reset` and `step` return them."""
        return self._observation(state)[0]

    def _observation(self, state: CombatState) -> tuple[dict[str, Array], Array]:
        """Observations and action masks of a state, see `CombatGame.observe`."""
        obs, world_state, avail = self.game.observe(state, self._measured(state).quat)
        return self._obs_dict(obs, world_state), avail

    @partial(jax.jit, static_argnums=(0,))
    def get_enemy_obs(self, state: CombatState) -> tuple[Array, Array]:
        """Observations and action masks of the enemies, see `CombatGame.observe_enemies`."""
        return self.game.observe_enemies(state, self._measured(state).quat)

    def heuristic_state(self, state: CombatState, team: str) -> heuristic.HeuristicState:
        """Start memory of the SMAX heuristic for the units of `team`, from their positions."""
        return self.game.heuristic_state(state, team)

    @partial(jax.jit, static_argnums=(0, 4))
    def heuristic_actions(
        self, key: Array, policy_state: heuristic.HeuristicState, state: CombatState, team: str
    ) -> tuple[Array, heuristic.HeuristicState]:
        """Actions of the SMAX heuristic for the units of `team`, see `CombatGame`."""
        return self.game.heuristic_actions(
            key, policy_state, state, team, self._measured(state).quat
        )

    def _obs_dict(self, obs: Array, world_state: Array) -> dict[str, Array]:
        out = {agent: obs[i] for i, agent in enumerate(self.agents)}
        out["world_state"] = world_state
        return out


class CombatLogWrapper(JaxMARLWrapper):
    """`SMAXLogWrapper` that takes the win from the environment rather than from the reward.

    SMAXLogWrapper counts a step reward of at least one as a win. The combat reward reaches that
    with a single kill, so the win comes from `battle_won` here. `returned_allies_alive` adds the
    allies alive at the end of each finished episode.
    """

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: Array) -> tuple[dict[str, Array], SMAXLogEnvState]:
        """Reset the environment and the episode statistics."""
        obs, env_state = self._env.reset(key)
        zeros = jnp.zeros((self._env.num_agents,))
        return obs, SMAXLogEnvState(env_state, zeros, zeros, zeros, zeros, zeros, zeros)

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self, key: Array, state: SMAXLogEnvState, action: dict[str, Array]
    ) -> tuple[dict[str, Array], SMAXLogEnvState, dict, dict, dict]:
        """Step the environment and log returns, lengths and wins of finished episodes."""
        obs, env_state, reward, done, info = self._env.step(key, state.env_state, action)
        ep_done = done["__all__"]
        returns = state.episode_returns + self.stack_agent_values(reward)
        lengths = state.episode_lengths + 1
        won = info["battle_won"]
        state = SMAXLogEnvState(
            env_state=env_state,
            won_episode=won * (1 - ep_done),
            episode_returns=returns * (1 - ep_done),
            episode_lengths=lengths * (1 - ep_done),
            returned_episode_returns=jnp.where(ep_done, returns, state.returned_episode_returns),
            returned_episode_lengths=jnp.where(ep_done, lengths, state.returned_episode_lengths),
            returned_won_episode=jnp.where(ep_done, won, state.returned_won_episode),
        )
        info["returned_episode_returns"] = state.returned_episode_returns
        info["returned_episode_lengths"] = state.returned_episode_lengths
        info["returned_won_episode"] = state.returned_won_episode
        info["returned_episode"] = jnp.full((self._env.num_agents,), ep_done)
        # Allies alive at the end of the step, read at the steps that end an episode
        info["returned_allies_alive"] = self._env.num_allies - info["ally_died"]
        return obs, state, reward, done, info
