"""SimpleCAAviary on Crazyflow, as a JaxMARL environment.

Port of the pybullet `SimpleCAAviary` of maddpg_drone (`dr` branch at b3b26ab) with the configuration
the EPyMARL runs trained with (`simplecaaviary.yaml`): velocity actions through the controller, dense
reward, no reward for time, random initial offsets, the start after takeoff and no domain
randomization. The allies are the learning agents. The enemies attack-move to their attack points and fight whatever
ally comes in range, both factions avoid collisions through ORCA3D, and the lasers and contacts
follow pybullet's shapes. `reset` places the drones hovering at the map's start poses, as
`_preResetAction` does, rather than taking off from the ground.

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

from functools import partial
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.sim.functional import state_control
from flax import struct
from jax.scipy.spatial.transform import Rotation as R
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from jaxmarl.environments.spaces import Box, Discrete
from jaxmarl.wrappers.baselines import JaxMARLWrapper, SMAXLogEnvState

from crazyflow_experiments.combat import drone, geometry, heuristic, spawn
from crazyflow_experiments.combat.maps import SIGHT_RANGE, load_map
from crazyflow_experiments.combat.neighbors import select_neighbors
from crazyflow_experiments.combat.orca import RADIUS_PAD, build_orca3d

if TYPE_CHECKING:
    from crazyflow.sim.data import SimData
    from jax import Array

MOVE_AMOUNT = 0.2  # Distance of the move goals
TARGET_TIE_EPSILON = 0.05  # Allies this much farther than the closest still tie as targets
FOV = np.pi / 3  # Azimuth and elevation opening of the attack cone
TAKEOFF_STEPS = 0  # is_takeoff, the grace steps before contacts count: enable_takeoff sets none
TAKEOFF_LIFT = 1.0  # _preResetAction lifts drones starting at or below 1 m by this much
INIT_NOISE = np.array([0.1, 0.1, 0.0, 0.0, 0.0, 0.5])  # random_init offsets of xyz and rpy
MAX_NEIGHBORS = 16  # maxNeighbors of the smaclike agents
REWARD_SCALE, REWARD_WIN, REWARD_KILL, NEG_SCALE = 20.0, 200.0, 10.0, 0.5
MOVE_FEATS = 8  # The observation starts with the masks of the six moves and two turns
ENEMY_FEATS = ALLY_FEATS = 7  # Attackable or visible, distance, dx, dy, dz, dyaw, health
ALLY_STATE_FEATS, ENEMY_STATE_FEATS = 6, 5  # Health, (cooldown,) dx, dy, dz, dyaw
RESET_STREAMS = {"vel": 1, "sim": 2, "spawn": 3}  # fold_in streams of the reset key
STEP_STREAMS = {"enemy_policy": 1, "ticks": 2}  # fold_in streams of the step key
ENEMY_POLICY_MODES = ("heuristic", "passive", "smax", "weakest")


@struct.dataclass
class CombatState:
    """State of one combat episode, units ordered allies first.

    Attributes:
        sim: Crazyflow data of the single world.
        step: Steps, decisions, taken in the episode.
        hp: Hit points of every unit.
        cooldown: Remaining laser cooldown in seconds.
        alive: Units still in the fight.
        takeoff: Remaining takeoff grace ticks.
        unit_pos: Position smaclike holds for every unit, which commands are computed from.
        unit_heading: Heading `[yaw, elevation]` smaclike holds for every unit.
        target: Unit each unit attacks, -1 for none. Only enemies keep theirs between steps.
        avail: Action mask of every ally.
        last_action: Actions of the allies in the last step.
        ally_collision: Allies crashed in the episode.
        enemy_collision: Enemies crashed in the episode.
        obs_pos: Positions smaclike's agents hold after the ORCA step, which observations use.
        obs_heading: Their headings `[yaw, elevation]`.
        obs_collision: Units flagged in collision in the step, hidden from the other allies.
        obs_active: Units in smaclike's kd-tree during the step, the live units at its start. None
            after a reset, whose tree is not built yet.
        enemy_policy: Memory of the SMAX heuristic of the enemies, None in the other modes.
        attack_point: Point each enemy attack-moves to, the map's or the spawn's, see `spawn.py`.
    """

    sim: SimData
    step: Array
    hp: Array
    cooldown: Array
    alive: Array
    takeoff: Array
    unit_pos: Array
    unit_heading: Array
    target: Array
    avail: Array
    last_action: Array
    ally_collision: Array
    enemy_collision: Array
    obs_pos: Array
    obs_heading: Array
    obs_collision: Array
    obs_active: Array
    enemy_policy: heuristic.HeuristicState | None
    attack_point: Array


def wrap(angle: Array) -> Array:
    """Angle in [-pi, pi), `pi_2_pi`."""
    return (angle + jnp.pi) % (2 * jnp.pi) - jnp.pi


def typed_key(key: Array) -> Array:
    """The key as a typed PRNG key, the kind Crazyflow keeps, also when it is a raw uint32 key."""
    if jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
        return key
    return jax.random.wrap_key_data(key)


def others(n: int) -> np.ndarray:
    """For each of n units the indices of the other n - 1, shape (n, n - 1), integer also if empty."""
    return np.array([[j for j in range(n) if j != i] for i in range(n)], dtype=np.int32).reshape(
        n, n - 1
    )


def action_targets(act: Array, alive: Array, hp: Array, first_foe: int, n_foes: int) -> Array:
    """Units attacked by attack actions, -1 for other actions, dead units and dead foes.

    Attack action `N_BASE_ACTIONS + k` attacks foe k, the unit `first_foe + k`.
    """
    foe = first_foe + jnp.clip(act - geometry.N_BASE_ACTIONS, 0, n_foes - 1)
    return jnp.where(alive & (act >= geometry.N_BASE_ACTIONS) & (hp[foe] > 0), foe, -1)


def unit_vector_speed(delta: Array, speed: Array) -> Array:
    """`MoveCommand.prepare_velocity`: full speed towards the goal, zero on the goal."""
    distance = jnp.linalg.norm(delta, axis=-1, keepdims=True)
    safe = jnp.where(distance > 0, distance, 1.0)
    return jnp.where(distance > 0, delta * speed[:, None] / safe, 0.0)


class CombatEnv(MultiAgentEnv):
    """Allied drones against scripted enemies with lasers, SimpleCAAviary on Crazyflow."""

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
        """
        if enemy_policy_mode not in ENEMY_POLICY_MODES:
            raise ValueError(f"Unknown enemy policy mode {enemy_policy_mode}")
        if smax_attack_mode not in ("closest", "random"):
            raise ValueError(f"Unknown SMAX attack mode {smax_attack_mode}")
        self.enemy_policy_mode, self.spawn_mode = enemy_policy_mode, spawn_mode
        self.passive_enemies = enemy_policy_mode == "passive"
        self.weakest_enemies = enemy_policy_mode == "weakest"
        self.smax_enemies = enemy_policy_mode == "smax"
        self.smax_attack_mode, self.smax_shoot = smax_attack_mode, smax_shoot
        if smax_scan_range is not None and smax_scan_range <= 0:
            raise ValueError(f"SMAX scan range {smax_scan_range} must be positive")
        self.smax_scan_range = smax_scan_range
        if ticks_per_step < 1:
            raise ValueError(f"A step needs at least one tick, not {ticks_per_step}")
        self.ticks_per_step = ticks_per_step
        if init_vel_noise < 0:
            raise ValueError(f"Initial velocity noise {init_vel_noise} must not be negative")
        self.init_vel_noise = init_vel_noise
        self.map = load_map(map_name)
        m = self.map
        super().__init__(num_agents=m.n_allies)
        self.num_allies, self.num_enemies, self.n_units = m.n_allies, m.n_enemies, m.n_units
        self.episode_limit = episode_limit
        self.n_actions = geometry.N_BASE_ACTIONS + m.n_enemies
        self.obs_size = MOVE_FEATS + m.n_enemies * ENEMY_FEATS + (m.n_allies - 1) * ALLY_FEATS + 1
        self.enemy_n_actions = geometry.N_BASE_ACTIONS + m.n_allies  # One attack per ally
        self.enemy_obs_size = (
            MOVE_FEATS + m.n_allies * ENEMY_FEATS + (m.n_enemies - 1) * ALLY_FEATS + 1
        )
        self.state_size = (
            m.n_allies * ALLY_STATE_FEATS
            + m.n_enemies * ENEMY_STATE_FEATS
            + m.n_allies * self.n_actions
        )
        self.observation_spaces = {a: Box(-1.0, 1.0, (self.obs_size,)) for a in self.agents}
        self.action_spaces = {a: Discrete(self.n_actions) for a in self.agents}

        self.sim = drone.build_sim(
            1, m.n_units, freq, state_freq, attitude_freq, device=jax.default_backend()
        )
        self.sim_step = self.sim.build_step_fn()  # The pure step of the sim's pipeline
        self.n_substeps = freq // drone.CTRL_FREQ
        self.dt = 1.0 / drone.CTRL_FREQ
        self.park_spots = drone.park_spots(m.n_units)
        self.is_ally = m.is_ally
        self.radius = m.radius
        self.max_radius = float(m.radius.max())
        self.lifted_start = m.start_pos.copy()
        self.lifted_start[:, 2] += np.where(m.start_pos[:, 2] > 1.0, 0.0, TAKEOFF_LIFT)
        self.obstacles = geometry.laser_obstacles(m.render_obs)
        self.orca_fallback = orca_fallback or m.orca_fallback
        self.orca = build_orca3d(
            m.radius,
            m.speed,
            m.obstacle_pos,
            m.obstacle_radius,
            self.dt,
            tie_to_velocity=orca_tie_to_velocity,
            fallback=self.orca_fallback,
            walls=m.arena_box if m.wall_planes else None,
        )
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
        self.can_move = geometry.build_can_move(
            m.radius,
            m.speed,
            m.scan_range,
            m.obstacle_pos,
            m.obstacle_radius,
            m.map_size,
            wall_margin=m.radius + 2 * RADIUS_PAD if m.wall_planes else None,
        )
        self.center = np.array([0.0, 0.0, m.map_size[2] / 2])
        self.half_size = np.array(m.map_size) / 2
        self.max_reward = m.n_enemies * REWARD_KILL + REWARD_WIN + m.hp[m.n_allies :].sum()
        allies, enemies = np.arange(m.n_allies), np.arange(m.n_allies, m.n_units)
        # Every faction's units, its foes, and for each unit the other units of its faction
        self.teams = {
            "ally": (allies, enemies, others(m.n_allies)),
            "enemy": (enemies, allies, others(m.n_enemies)),
        }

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
        states = default.states.replace(
            pos=pos[None].astype(dtype),
            quat=R.from_euler("xyz", rpy).as_quat()[None].astype(default.states.quat.dtype),
            vel=vel[None].astype(dtype),
            ang_vel=jnp.zeros_like(default.states.ang_vel),
            rotor_vel=jnp.full_like(default.states.rotor_vel, drone.hover_rpm()),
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
        nobody = jnp.zeros(m.n_units, bool)  # The kd-tree holds no agents before the first step
        state = CombatState(
            sim=default.replace(states=states, core=default.core.replace(rng_key=sim_key)),
            step=jnp.int32(0),
            hp=jnp.asarray(m.hp, jnp.float32),
            cooldown=jnp.zeros(m.n_units, jnp.float32),
            alive=jnp.ones(m.n_units, bool),
            takeoff=jnp.full(m.n_units, TAKEOFF_STEPS, jnp.int32),
            unit_pos=unit_pos,
            unit_heading=unit_heading,
            target=jnp.full(m.n_units, -1, jnp.int32),
            avail=jnp.zeros((m.n_allies, self.n_actions), bool),  # Set below with the observations
            last_action=jnp.zeros(m.n_allies, jnp.int32),
            ally_collision=jnp.int32(0),
            enemy_collision=jnp.int32(0),
            obs_pos=unit_pos,
            obs_heading=unit_heading,
            obs_collision=nobody,
            obs_active=nobody,
            enemy_policy=None,
            attack_point=attack_point,
        )
        if self.smax_enemies:
            state = state.replace(enemy_policy=self.heuristic_state(state, "enemy"))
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
        return self._step(key, state, actions)

    def _step(
        self, key: Array, state: CombatState, actions: dict[str, Array]
    ) -> tuple[dict[str, Array], CombatState, dict, dict, dict, CombatState]:
        m, a = self.map, self.num_allies
        act = jnp.stack([jnp.asarray(actions[agent]) for agent in self.agents]).astype(jnp.int32)
        act = act.reshape(a)
        hp, alive = state.hp, state.alive
        upos = state.unit_pos
        attack_range = jnp.asarray(m.attack_range, jnp.float32)

        # 1. Commands. Allies attack the enemy of their action, enemies keep or pick a target
        if self.smax_enemies:
            policy_key = jax.random.fold_in(key, STEP_STREAMS["enemy_policy"])
            enemy_act, enemy_policy = self.heuristic_actions(
                policy_key, state.enemy_policy, state, "enemy"
            )
        else:  # Scripted enemies take no actions
            enemy_act, enemy_policy = jnp.zeros(m.n_enemies, jnp.int32), state.enemy_policy
        unit_act = jnp.concatenate([act, enemy_act])
        ally_target = action_targets(act, alive[:a], hp, a, m.n_enemies)
        target = jnp.concatenate([ally_target, state.target[a:]])
        enemy_target = self._clean_enemy_targets(target, hp, upos, attack_range)
        targetless = alive[a:] & (enemy_target < 0)
        # Every unit scans the other faction, and a unit overlapping one is flagged in collision.
        # The first MACA step builds the kd-tree, so the scan of the first step finds nobody
        nb, nb_dist, collision = self._scan(upos, alive, state.step > 0)
        picked = self._pick_enemy_targets(
            nb[a:, :a], nb_dist[a:, :a], collision[:a], ally_target, hp, upos, attack_range
        )
        enemy_target = jnp.where(targetless, picked, enemy_target)
        if self.passive_enemies:  # StopCommand clears every target
            enemy_target = jnp.full(m.n_enemies, -1, jnp.int32)
        if self.smax_enemies:  # The attack actions replace the targets of the attack-move
            enemy_target = action_targets(enemy_act, alive[a:], hp, 0, a)
        if self.weakest_enemies:  # Keep a live target, else the ally of the lowest health share
            share = jnp.where(alive[:a], hp[:a] / jnp.asarray(m.hp[:a], jnp.float32), jnp.inf)
            kept = state.target[a:]
            live = (kept >= 0) & alive[jnp.clip(kept, 0)] & (hp[jnp.clip(kept, 0)] > 0)
            enemy_target = jnp.where(alive[a:], jnp.where(live, kept, jnp.argmin(share)), -1)
        target = jnp.concatenate([ally_target, enemy_target])

        # 2.-6. The ticks of the decision, all on its commands
        state, hit_reward, ally_crashed = self._tick(key, state, unit_act, target, collision)
        ticks = jax.tree.map(lambda x: x[None], state)
        if self.ticks_per_step > 1:
            tick_keys = jax.random.split(
                jax.random.fold_in(key, STEP_STREAMS["ticks"]), self.ticks_per_step - 1
            )

            def later_tick(carry: tuple, tick_key: Array) -> tuple[tuple, None]:
                state, hit_reward, ally_crashed = carry
                over = ~jnp.any(state.alive[a:]) | ~jnp.any(state.alive[:a])
                _, _, collision = self._scan(state.unit_pos, state.alive, jnp.bool_(True))
                t = jnp.clip(state.target, 0)
                target = jnp.where((state.target >= 0) & state.alive[t], state.target, -1)
                ticked, hit, crashed = self._tick(tick_key, state, unit_act, target, collision)
                state = jax.tree.map(lambda x, y: jnp.where(over, x, y), state, ticked)
                carry = (
                    state,
                    hit_reward + jnp.where(over, 0.0, hit),
                    ally_crashed + jnp.where(over, 0, crashed),
                )
                return carry, state

            (state, hit_reward, ally_crashed), later = jax.lax.scan(
                later_tick, (state, hit_reward, ally_crashed), tick_keys
            )
            ticks = jax.tree.map(lambda x, y: jnp.concatenate([x, y]), ticks, later)
        state = state.replace(step=state.step + 1, last_action=act, enemy_policy=enemy_policy)

        # 7. Observations and action masks of the new state
        obs, avail = self._observation(state)
        state = state.replace(avail=avail)
        won = ~jnp.any(state.alive[a:])
        lost = ~jnp.any(state.alive[:a])
        done = won | lost | (state.step >= self.episode_limit)
        reward = hit_reward - ally_crashed * REWARD_KILL * NEG_SCALE + won * REWARD_WIN
        reward = reward * REWARD_SCALE / self.max_reward
        rewards = {agent: reward for agent in self.agents}
        dones = {agent: ~state.alive[i] | done for i, agent in enumerate(self.agents)}
        dones["__all__"] = done
        info = self._info(state, won)
        return obs, state, rewards, dones, info, ticks

    def _scan(self, upos: Array, alive: Array, tree_built: Array) -> tuple[Array, Array, Array]:
        """The neighbour query of smaclike of every unit over the other faction.

        Returns:
            Which units each unit finds (n, n), their distances (n, n) and the collision flags.
        """
        m = self.map
        is_ally = jnp.asarray(self.is_ally)
        candidates = tree_built & alive[None, :] & (is_ally[:, None] != is_ally[None, :])
        idx, selected, metric, collision = select_neighbors(
            upos,
            self.radius,
            jnp.zeros(m.n_units, bool),
            upos,
            self.radius,
            candidates,
            np.zeros((0, 3)),
            np.zeros(0),
            (m.scan_range + self.max_radius) ** 2,
            MAX_NEIGHBORS,
        )
        collision = collision & alive
        rows = jnp.arange(m.n_units)[:, None]
        nb = jnp.zeros((m.n_units, m.n_units), bool).at[rows, idx].max(selected)
        nb_dist = (
            jnp.zeros((m.n_units, m.n_units)).at[rows, idx].add(jnp.where(selected, metric, 0))
        )
        return nb, nb_dist, collision

    def _tick(
        self, key: Array, state: CombatState, unit_act: Array, target: Array, collision: Array
    ) -> tuple[CombatState, Array, Array]:
        """One game tick of 1 / CTRL_FREQ s, steps 2 to 6 of the module docstring.

        Args:
            key: Key of the laser order.
            state: State at the start of the tick.
            unit_act: Actions of every unit, held for the whole decision.
            target: Unit each unit attacks, -1 for none.
            collision: The collision flags of the units' scan.

        Returns:
            The state after the tick, the summed hit rewards and the allies that crashed.
        """
        m = self.map
        hp, alive = state.hp, state.alive
        upos, uhead = state.unit_pos, state.unit_heading
        speed = jnp.asarray(m.speed, jnp.float32)
        attack_range = jnp.asarray(m.attack_range, jnp.float32)
        pos, quat = state.sim.states.pos[0], state.sim.states.quat[0]
        vel = state.sim.states.vel[0]
        rpy = geometry.quat_to_rpy(quat)
        # 2. Velocities from the commands, made collision free by ORCA3D
        pref_vel, pref_yaw, attacking = self._prepare_velocity(
            unit_act, target, hp, alive, upos, uhead, pos, speed, attack_range, state.attack_point
        )
        heading = geometry.maca_heading(rpy)[:, :2].at[:, 0].add(pref_yaw * self.dt)
        new_vel, _, collision = self.orca(
            pos, vel, pos + pref_vel, alive, jnp.zeros(m.n_units, bool), collision
        )
        moving = jnp.linalg.norm(new_vel, axis=-1) >= 1e-3
        vel_heading = jnp.stack(
            [
                jnp.arctan2(new_vel[:, 1], new_vel[:, 0]),
                jnp.arctan2(new_vel[:, 2], jnp.hypot(new_vel[:, 0], new_vel[:, 1])),
            ],
            axis=-1,
        )
        maca_pos = pos + new_vel * self.dt
        maca_heading = jnp.where(moving[:, None], vel_heading, wrap(heading))

        # 3. Lasers in a random order, on the poses at the start of the step, dead drones parked
        bodies = jnp.where(alive[:, None], pos, jnp.asarray(self.park_spots, pos.dtype))
        hp, cooldown, hit_reward = self._fire(
            key, target, attacking, hp, state.cooldown, alive, bodies, quat, attack_range
        )
        alive_after_laser = alive & (hp > 0)

        # 4. Physics. Live drones track the ORCA velocity, dead ones hold their position
        cmd = drone.state_setpoint(
            pos,
            rpy[:, 2],
            jnp.where(alive_after_laser[:, None], new_vel, 0.0),
            jnp.where(alive_after_laser, wrap(pref_yaw), 0.0),
        )
        sim = state_control(state.sim, cmd[None].astype(pos.dtype))
        sim = self.sim_step(sim, n_steps=self.n_substeps)

        # 5. Contacts on the poses at the start of the step, after the takeoff grace
        drone_contact, obstacle_contact = geometry.contact_pairs(bodies, quat, self.obstacles)
        grounded = obstacle_contact[:, 0]
        takeoff = jnp.where(
            alive & (state.takeoff > 0) & ~grounded, state.takeoff - 1, state.takeoff
        )
        touches_drone = jnp.any(drone_contact & alive_after_laser[None], axis=-1)
        crashed = (
            alive
            & (state.takeoff == 0)
            & (jnp.any(obstacle_contact, axis=-1) | (alive_after_laser & touches_drone))
        )
        hp_final = jnp.where(crashed, 0.0, hp)
        alive_final = alive_after_laser & ~crashed
        sim = drone.park(sim, ~alive_final)  # The dead leave the world

        # 6. Units take the poses of the drones, then world state, reward and termination
        new_pos = sim.states.pos[0]
        new_heading = geometry.maca_heading(geometry.quat_to_rpy(sim.states.quat[0]))[:, :2]
        ally_crashed = jnp.sum(crashed & self.is_ally)
        state = state.replace(
            sim=sim,
            hp=hp_final,
            cooldown=cooldown,
            alive=alive_final,
            takeoff=takeoff,
            unit_pos=jnp.where(alive_final[:, None], new_pos, upos),
            unit_heading=jnp.where(alive_final[:, None], new_heading, uhead),
            target=jnp.where(alive_final, target, -1),
            ally_collision=state.ally_collision + ally_crashed.astype(jnp.int32),
            enemy_collision=state.enemy_collision
            + jnp.sum(crashed & ~self.is_ally).astype(jnp.int32),
            obs_pos=maca_pos,
            obs_heading=maca_heading,
            obs_collision=collision,
            obs_active=alive,
        )
        return state, hit_reward, ally_crashed

    @partial(jax.jit, static_argnums=(0,))
    def get_avail_actions(self, state: CombatState) -> dict[str, Array]:
        """Action masks of the allies, computed with the last observation."""
        return {agent: state.avail[i] for i, agent in enumerate(self.agents)}

    @partial(jax.jit, static_argnums=(0,))
    def get_obs(self, state: CombatState) -> dict[str, Array]:
        """Observations of the allies and the world state, as `reset` and `step` return them."""
        return self._observation(state)[0]

    def _observation(self, state: CombatState) -> tuple[dict[str, Array], Array]:
        """Observations and action masks of a state, see step 7 of the module docstring.

        The scans that decide what each ally sees run on the units of smaclike's kd-tree,
        `obs_active`, and the observations then hide the units that died in the step.
        """
        vis, dist = self._sight(state.obs_pos, state.obs_collision, state.obs_active, state.hp)
        can_move = self.can_move(state.obs_pos, state.obs_heading[:, 0], state.obs_active)
        obs, avail = self._observe(
            "ally",
            state.obs_pos,
            state.obs_heading,
            state.hp,
            state.alive,
            vis,
            dist,
            can_move,
            geometry.can_turn(state.sim.states.quat[0]),
        )
        return self._obs_dict(obs, self._world_state(state)), avail

    @partial(jax.jit, static_argnums=(0,))
    def get_enemy_obs(self, state: CombatState) -> tuple[Array, Array]:
        """Observations and action masks of the enemies, as the allies get theirs.

        The layout is the allies' with the factions swapped: the move and turn masks, the features
        of every ally, of the other enemies and the own health. The enemies see on the same poses
        and scans of smaclike's kd-tree as the allies, but each queries independently, so only the
        collision flags of ORCA hide units from them.

        Returns:
            The observations, shape (e, enemy_obs_size), and action masks, (e, enemy_n_actions).
        """
        vis, dist = self._enemy_sight(
            state.obs_pos, state.obs_collision, state.obs_active, state.hp
        )
        can_move = self.can_move(state.obs_pos, state.obs_heading[:, 0], state.obs_active)
        return self._observe(
            "enemy",
            state.obs_pos,
            state.obs_heading,
            state.hp,
            state.alive,
            vis,
            dist,
            can_move,
            geometry.can_turn(state.sim.states.quat[0]),
        )

    def heuristic_state(self, state: CombatState, team: str) -> heuristic.HeuristicState:
        """Start memory of the SMAX heuristic for the units of `team`, from their positions."""
        own = self.teams[team][0]
        return heuristic.initial_state(state.unit_pos[own], jnp.asarray(self.center, jnp.float32))

    @partial(jax.jit, static_argnums=(0, 4))
    def heuristic_actions(
        self, key: Array, policy_state: heuristic.HeuristicState, state: CombatState, team: str
    ) -> tuple[Array, heuristic.HeuristicState]:
        """Actions of the SMAX heuristic for the units of `team`, from their observations.

        The enemies act by it in `smax` mode. For the allies it is a scripted baseline, as in
        `render.py --policy smax`.

        Returns:
            The actions of the team's units and the new memory of the heuristic.
        """
        own, foes, _ = self.teams[team]
        if team == "enemy":
            obs, avail = self.get_enemy_obs(state)
        else:
            obs, avail = jnp.stack([self.get_obs(state)[a] for a in self.agents]), state.avail
        span = slice(MOVE_FEATS, MOVE_FEATS + len(foes) * ENEMY_FEATS)
        follow = None
        if self.smax_scan_range is not None:  # Every live foe within the scan range
            offset = state.obs_pos[foes][None] - state.obs_pos[own][:, None]
            near = jnp.linalg.norm(offset, axis=-1) <= self.smax_scan_range
            follow = (near & state.alive[foes][None] & state.alive[own][:, None], offset)
        return heuristic.actions(
            key,
            policy_state,
            obs[:, span].reshape(len(own), len(foes), ENEMY_FEATS),
            avail,
            state.obs_pos[own],
            state.unit_heading[own, 0],  # The frame the moves of the next commands fly in
            self.smax_attack_mode,
            self.smax_shoot,
            follow,
        )

    def _clean_enemy_targets(
        self, target: Array, hp: Array, upos: Array, attack_range: Array
    ) -> Array:
        """`AttackMoveCommand.clean_up_target` of every enemy, after the allies chose targets."""
        a = self.num_allies
        own = target[a:]
        t = jnp.clip(own, 0)
        attacked_back = target[t] == jnp.arange(a, self.n_units)
        in_range = geometry.point_inside_sphere(upos[a:], upos[t], attack_range[a:])
        keep = (own >= 0) & (hp[t] > 0) & (attacked_back | in_range)
        return jnp.where(keep, own, -1)

    def _pick_enemy_targets(
        self,
        neighbor: Array,
        neighbor_dist_sq: Array,
        ally_collision: Array,
        ally_target: Array,
        hp: Array,
        upos: Array,
        attack_range: Array,
    ) -> Array:
        """`__pick_target_damage`: an ally in attack range first, then the closest.

        The candidates are the allies the enemy found in scan range that are not flagged in
        collision and, with a distance of 2e9, the allies attacking it. Allies within
        `TARGET_TIE_EPSILON` of the closest count as tied, and the one with the lowest id wins.
        """
        a, m = self.num_allies, self.map
        enemy_ids = jnp.arange(a, self.n_units)[:, None]
        attacked_by = (ally_target[None, :] == enemy_ids) & (hp[None, :a] > 0)
        neighbor_dist = jnp.sqrt(jnp.maximum(neighbor_dist_sq, 0.0))
        close = neighbor_dist < m.scan_range[a:, None] + self.radius[None, :a]
        found = neighbor & ~ally_collision[None] & (hp[None, :a] > 0) & close
        dist = jnp.where(found, neighbor_dist, jnp.inf)
        dist = jnp.where(attacked_by, jnp.minimum(dist, 2e9), dist)
        candidate = jnp.isfinite(dist)
        in_range = geometry.point_inside_sphere(
            upos[a:, None], upos[None, :a], attack_range[a:, None]
        )
        any_in_range = jnp.any(candidate & in_range, axis=-1, keepdims=True)
        pool = candidate & (in_range | ~any_in_range)
        closest = jnp.min(jnp.where(pool, dist, jnp.inf), axis=-1, keepdims=True)
        tied = pool & (dist <= closest + TARGET_TIE_EPSILON)
        return jnp.where(jnp.any(candidate, axis=-1), jnp.argmax(tied, axis=-1), -1)

    def _prepare_velocity(
        self,
        unit_act: Array,
        target: Array,
        hp: Array,
        alive: Array,
        upos: Array,
        uhead: Array,
        pos: Array,
        speed: Array,
        attack_range: Array,
        attack_point: Array,
    ) -> tuple[Array, Array, Array]:
        """`prepare_velocity` of every unit: preferred velocity, turn rate and attacking flag.

        `unit_act` holds the actions of every unit. The allies move and turn by theirs, as do the
        SMAX enemies, other enemies ignore them.
        """
        a, m = self.num_allies, self.map
        ang_speed = jnp.asarray(m.ang_speed, jnp.float32)
        # Attacks, AttackUnitCommand.prepare_velocity
        has_target = alive & (target >= 0)
        t = jnp.clip(target, 0)
        target_pos = upos[t]
        delta = target_pos - upos
        towards = unit_vector_speed(delta, speed)
        in_range = geometry.point_inside_sphere(upos, target_pos, attack_range)
        inside, azimuth, elevation, in_band = geometry.point_inside_cone(
            upos,
            target_pos,
            uhead,
            jnp.full((m.n_units, 2), FOV),
            jnp.asarray(self.radius)[t],
            attack_range,
        )
        back_or_forth = azimuth[:, None] * towards  # Too far or too close: move along the line
        vertical = jnp.zeros_like(upos).at[:, 2].set(elevation * speed)
        dyaw = wrap(jnp.arctan2(delta[:, 1], delta[:, 0]) - uhead[:, 0])
        turn = jnp.where(dyaw < -ang_speed / 2, -1.0, jnp.where(dyaw > ang_speed / 2, 1.0, 0.0))
        attack_vel = jnp.where(
            (~in_range)[:, None],
            towards,
            jnp.where(
                inside[:, None],
                0.0,
                jnp.where(
                    (~in_band)[:, None],
                    back_or_forth,
                    jnp.where((elevation != 0)[:, None], vertical, 0.0),
                ),
            ),
        )
        turning = in_range & ~inside & in_band & (elevation == 0) & (azimuth != 0)
        attack_yaw = jnp.where(turning, turn * ang_speed, 0.0)
        attacking = has_target & in_range & inside

        # Moves and turns by action. Moves aim 0.2 m ahead of the drone in the heading frame
        move = (unit_act >= 2) & (unit_act <= 7)
        direction = jnp.asarray(geometry.DIRECTIONS, jnp.float32)[jnp.clip(unit_act - 2, 0, 5)]
        cos, sin = jnp.cos(uhead[:, 0]), jnp.sin(uhead[:, 0])
        step = MOVE_AMOUNT * jnp.stack(
            [
                direction[:, 0] * cos - direction[:, 1] * sin,
                direction[:, 0] * sin + direction[:, 1] * cos,
                direction[:, 2],
            ],
            axis=-1,
        )
        move_vel = unit_vector_speed(pos + step - upos, speed)
        action_vel = jnp.where(move[:, None], move_vel, 0.0)
        action_yaw = jnp.where(unit_act == 8, 1.0, jnp.where(unit_act == 9, -1.0, 0.0)) * ang_speed
        if self.smax_enemies:
            idle_vel, idle_yaw = action_vel, action_yaw
        else:  # Scripted enemies without a target attack-move to their attack point
            enemy_vel = unit_vector_speed(attack_point - upos[a:], speed[a:])
            if self.passive_enemies:
                enemy_vel = jnp.zeros_like(enemy_vel)
            idle_vel = jnp.concatenate([action_vel[:a], enemy_vel])
            idle_yaw = jnp.concatenate([action_yaw[:a], jnp.zeros(m.n_enemies)])
        pref_vel = jnp.where(has_target[:, None], attack_vel, idle_vel)
        pref_yaw = jnp.where(has_target, attack_yaw, idle_yaw)
        pref_vel = jnp.where(alive[:, None], pref_vel, 0.0)
        pref_yaw = jnp.where(alive, pref_yaw, 0.0)
        return pref_vel, pref_yaw, attacking

    def _fire(
        self,
        key: Array,
        target: Array,
        attacking: Array,
        hp: Array,
        cooldown: Array,
        alive: Array,
        bodies: Array,
        quat: Array,
        attack_range: Array,
    ) -> tuple[Array, Array, Array]:
        """`game_step` of every unit in a random order: cooldown, laser and damage.

        Returns:
            Hit points and cooldowns after the lasers, and the summed hit rewards.
        """
        m = self.map
        start, end = geometry.laser_segment(bodies, quat, bodies[jnp.clip(target, 0)], attack_range)
        hit, _ = jax.vmap(geometry.laser_hit, in_axes=(0, 0, None, None, None))(
            start, end, bodies, quat, self.obstacles
        )
        damage = jnp.asarray(m.damage, jnp.float32)
        max_cooldown = jnp.asarray(m.cooldown, jnp.float32)
        is_ally = jnp.asarray(self.is_ally)

        def unit_turn(carry: tuple, k: Array) -> tuple[tuple, None]:
            hp, cooldown, reward = carry
            live = alive[k] & (hp[k] > 0)
            cd = jnp.where(cooldown[k] > 0, jnp.maximum(0.0, cooldown[k] - self.dt), cooldown[k])
            shoots = attacking[k] & ~(cd > 0)
            cd = jnp.where(shoots, max_cooldown[k], cd)
            h = jnp.clip(hit[k], 0)
            hits = live & shoots & (hit[k] >= 0)
            dealt = jnp.where(hits, jnp.minimum(damage[k], hp[h]), 0.0)
            killed = hits & (hp[h] > 0) & (hp[h] - dealt <= 0)
            gain = dealt + killed * REWARD_KILL
            reward = reward + jnp.where(is_ally[h], -NEG_SCALE * gain, gain)
            hp = hp.at[h].add(-dealt)
            cooldown = cooldown.at[k].set(jnp.where(live, cd, cooldown[k]))
            return (hp, cooldown, reward), None

        order = jax.random.permutation(key, m.n_units)
        (hp, cooldown, reward), _ = jax.lax.scan(unit_turn, (hp, cooldown, jnp.float32(0.0)), order)
        return hp, cooldown, reward

    def _sight(
        self, maca_pos: Array, collision: Array, active: Array, hp: Array
    ) -> tuple[Array, Array]:
        """Allies and enemies every ally sees, `_computeObs`'s neighbour queries in ally order.

        Each query may flag the querying ally in collision, and units flagged in collision are not
        seen, so the allies query one after another, first for allies, then for enemies.

        Returns:
            Visible units (a, n) and their rounded squared distances (a, n).
        """
        n = self.n_units
        vis = jnp.zeros((self.num_allies, n), bool)
        dist = jnp.zeros((self.num_allies, n), jnp.float32)
        flags = collision
        for i in range(self.num_allies):
            for faction in (self.is_ally, ~self.is_ally):
                candidate = active & faction & (np.arange(n) != i)
                idx, selected, metric, flag = select_neighbors(
                    maca_pos[i : i + 1],
                    self.radius[i : i + 1],
                    flags[i : i + 1],
                    maca_pos,
                    self.radius,
                    candidate[None],
                    np.zeros((0, 3)),
                    np.zeros(0),
                    SIGHT_RANGE**2,
                    MAX_NEIGHBORS,
                )
                flags = flags.at[i].set(jnp.where(active[i], flag[0], flags[i]))
                found = jnp.zeros(n, bool).at[idx[0]].max(selected[0])
                d = jnp.zeros(n, jnp.float32).at[idx[0]].add(jnp.where(selected[0], metric[0], 0))
                seen = found & ~flags & (hp > 0)
                vis = vis.at[i].set(vis[i] | (seen & faction))
                dist = dist.at[i].set(jnp.where(seen & faction, d, dist[i]))
        return vis, dist

    def _enemy_sight(
        self, maca_pos: Array, collision: Array, active: Array, hp: Array
    ) -> tuple[Array, Array]:
        """Allies and enemies every enemy sees, with the neighbour queries of `_sight`.

        The original computes no enemy observations, so these queries run for all enemies at once
        and leave the collision flags as they are.

        Returns:
            Visible units (e, n) and their rounded squared distances (e, n).
        """
        own, n = self.teams["enemy"][0], self.n_units
        rows = np.arange(len(own))[:, None]
        vis = jnp.zeros((len(own), n), bool)
        dist = jnp.zeros((len(own), n), jnp.float32)
        for faction in (~self.is_ally, self.is_ally):
            candidate = active[None] & faction[None] & (own[:, None] != np.arange(n)[None])
            idx, selected, metric, _ = select_neighbors(
                maca_pos[own],
                self.radius[own],
                collision[own],
                maca_pos,
                self.radius,
                candidate,
                np.zeros((0, 3)),
                np.zeros(0),
                SIGHT_RANGE**2,
                MAX_NEIGHBORS,
            )
            found = jnp.zeros((len(own), n), bool).at[rows, idx].max(selected)
            d = (
                jnp.zeros((len(own), n), jnp.float32)
                .at[rows, idx]
                .add(jnp.where(selected, metric, 0))
            )
            seen = found & ~collision[None] & (hp > 0)[None] & faction[None]
            vis = vis | seen
            dist = jnp.where(seen, d, dist)
        return vis, dist

    def _observe(
        self,
        team: str,
        maca_pos: Array,
        maca_heading: Array,
        hp: Array,
        alive: Array,
        vis: Array,
        dist: Array,
        can_move: Array,
        can_turn: Array,
    ) -> tuple[Array, Array]:
        """`__get_agent_obs` of every unit of a team with the dead masked, and the action masks.

        The `team`, `ally` or `enemy`, is the one whose units observe, and `vis` and `dist` hold a
        row for each of its units.
        """
        m = self.map
        own, foes, friends = self.teams[team]
        k = len(own)
        vis = vis & alive[None]
        avail = geometry.ally_avail_actions(
            alive[own],
            can_move[own],
            can_turn[own],
            vis[:, foes],
            dist[:, foes],
            jnp.asarray(m.attack_range[own], jnp.float32),
        )
        delta = maca_pos[None] - maca_pos[own, None]  # (k, n, 3)
        dyaw = wrap(jnp.arctan2(delta[..., 1], delta[..., 0]) - maca_heading[own, None, 0])
        health = hp / jnp.asarray(m.hp, jnp.float32)
        # Visible for friends, attackable for foes
        first = (
            jnp.ones((k, self.n_units), bool).at[:, foes].set(avail[:, geometry.N_BASE_ACTIONS :])
        )
        feats = jnp.concatenate(
            [
                first[..., None].astype(jnp.float32),
                jnp.sqrt(dist)[..., None] / SIGHT_RANGE,
                delta / SIGHT_RANGE,
                dyaw[..., None] / jnp.pi,
                jnp.broadcast_to(health[None, :, None], (k, self.n_units, 1)),
            ],
            axis=-1,
        )
        feats = jnp.where(vis[..., None], feats, 0.0)
        foe = feats[:, foes].reshape(k, -1)
        friend = jnp.take_along_axis(feats[:, own], jnp.asarray(friends)[..., None], 1)
        moves = jnp.concatenate([avail[:, 2:8], avail[:, 8:10]], axis=-1).astype(jnp.float32)
        obs = jnp.concatenate([moves, foe, friend.reshape(k, -1), health[own, None]], axis=-1)
        obs = jnp.where(alive[own, None], obs, 0.0)
        return obs, avail

    def _world_state(self, state: CombatState) -> Array:
        """`_computeState`: health, cooldown and pose of every live unit, and the last actions."""
        a, m = self.num_allies, self.map
        delta = state.unit_pos - self.center
        dyaw = wrap(jnp.arctan2(delta[:, 1], delta[:, 0]) - state.unit_heading[:, 0])
        pose = jnp.concatenate([delta / self.half_size, dyaw[:, None] / jnp.pi], axis=-1)
        health = (state.hp / jnp.asarray(m.hp, jnp.float32))[:, None]
        cooldown = (state.cooldown / jnp.asarray(m.cooldown, jnp.float32))[:, None]
        ally = jnp.concatenate([health[:a], cooldown[:a], pose[:a]], axis=-1)
        enemy = jnp.concatenate([health[a:], pose[a:]], axis=-1)
        ally = jnp.where(state.alive[:a, None], ally, 0.0)
        enemy = jnp.where(state.alive[a:, None], enemy, 0.0)
        actions = jax.nn.one_hot(state.last_action, self.n_actions)
        return jnp.concatenate([ally.ravel(), enemy.ravel(), actions.ravel()])

    def _obs_dict(self, obs: Array, world_state: Array) -> dict[str, Array]:
        out = {agent: obs[i] for i, agent in enumerate(self.agents)}
        out["world_state"] = world_state
        return out

    def _info(self, state: CombatState, won: Array) -> dict[str, Array]:
        """`_computeInfo`, each value repeated per ally as JaxMARL's baselines expect."""
        a, m = self.num_allies, self.map
        hp = jnp.where(state.alive, state.hp, 0.0)
        info = {
            "battle_won": won.astype(jnp.float32),
            "ally_died": jnp.sum(~state.alive[:a]).astype(jnp.float32),
            "enemy_died": jnp.sum(~state.alive[a:]).astype(jnp.float32),
            "damage_dealt": jnp.float32(m.hp[a:].sum()) - jnp.sum(hp[a:]),
            "damage_taken": jnp.float32(m.hp[:a].sum()) - jnp.sum(hp[:a]),
            "ally_collision": state.ally_collision.astype(jnp.float32),
            "enemy_collision": state.enemy_collision.astype(jnp.float32),
        }
        return {k: jnp.full((a,), v) for k, v in info.items()}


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
