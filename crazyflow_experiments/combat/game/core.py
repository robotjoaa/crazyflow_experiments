"""The combat game without a simulator: rules, state and the steps a decision goes through.

`CombatGame` holds the rules of one map, the code of SimpleCAAviary's game that `CombatEnv` ran
inline before, unchanged. It reads the drones only through the measured `pos`, `vel` and `quat` of
every unit that its steps take as arguments, and it returns the setpoints the drones should fly, so
the same rules run on Crazyflow (`env.py`) and on real drones (`sim2real/`). It imports no
simulator: JAX, scipy and numpy only.

A decision of `ticks_per_step` ticks runs as

    decision = game.decide(key, state, ally_actions, quat)       # once
    for every tick:
        state, out = game.tick(key, state, decision.unit_act, target, collision, pos, vel, quat)
        <the drones fly out.setpoint for one tick>
        state = game.commit(state, pos_next, quat_next)
        target, collision = game.retarget(state)                  # before every later tick
    state = game.end_decision(state, ally_actions, decision.enemy_policy)
    obs, world_state, avail = game.observe(state, quat_next)
    reward, done, ally_done, info = game.outcome(state, hit_reward, ally_crashed)

where the first tick takes the decision's `target` and `collision`, and a tick after one faction is
gone leaves the state as it is (`over`). See `CombatEnv._step` for the loop and the module docstring
of `env.py` for the rules themselves.

`tick` runs everything that the poses at the start of the tick decide: commands, ORCA3D, lasers,
contacts and deaths. `commit` then takes the poses after the tick, which smaclike's units follow.
Dead units leave the world: lasers, contacts and sensing place them at `park_spots`, far below the
arena, where `CombatEnv` also parks their drones.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.combat import geometry, heuristic
from crazyflow_experiments.combat.game import pytree
from crazyflow_experiments.combat.game.contract import (
    ENEMY_FEATS,
    GAME_FREQ,
    MOVE_AMOUNT,
    MOVE_FEATS,
    SIGHT_RANGE,
    n_actions,
    obs_size,
    state_size,
)
from crazyflow_experiments.combat.maps import load_map
from crazyflow_experiments.combat.neighbors import select_neighbors
from crazyflow_experiments.combat.orca import RADIUS_PAD, build_orca3d

if TYPE_CHECKING:
    from jax import Array

TARGET_TIE_EPSILON = 0.05  # Allies this much farther than the closest still tie as targets
FOV = np.pi / 3  # Azimuth and elevation opening of the attack cone
TAKEOFF_STEPS = 0  # is_takeoff, the grace steps before contacts count: enable_takeoff sets none
MAX_NEIGHBORS = 16  # maxNeighbors of the smaclike agents
REWARD_SCALE, REWARD_WIN, REWARD_KILL, NEG_SCALE = 20.0, 200.0, 10.0, 0.5
STEP_STREAMS = {"enemy_policy": 1, "ticks": 2}  # fold_in streams of the step key
ENEMY_POLICY_MODES = ("heuristic", "passive", "smax", "weakest")
SETPOINT_ANCHORS = ("measured", "reference")
ACCEL_MODES = ("clip", "orca")
PARK_Z = -1e3  # Height of the parked dead drones, far out of laser, contact and sensing range
PARK_SPACING = 1.0  # Distance between the parking spots along x, apart for any contact test


@pytree.dataclass
class GameState:
    """State of one combat game, units ordered allies first.

    Attributes:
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
        ref_pos: The position reference the setpoints start from with `setpoint_anchor =
            "reference"`, advanced by every tick's commanded velocity. Unused otherwise.
        ref_vel: The velocity the last tick commanded, which `accel_limit` changes by at most
            `accel_limit / GAME_FREQ` per tick. Zero at the start, unused without the limit.
    """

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
    ref_pos: Array
    ref_vel: Array


@pytree.dataclass
class Decision:
    """The commands of one decision, held for all its ticks.

    Attributes:
        unit_act: Actions of every unit. Allies and SMAX enemies act by theirs, other enemies'
            are zero and unused.
        target: Unit each unit attacks in the first tick, -1 for none.
        collision: Collision flags of the decision's scan, for the first tick.
        enemy_policy: Memory of the SMAX heuristic after the decision, None in the other modes.
    """

    unit_act: Array
    target: Array
    collision: Array
    enemy_policy: heuristic.HeuristicState | None


@pytree.dataclass
class TickOutput:
    """What one tick commands and decides, besides the new state.

    Attributes:
        setpoint: Full state setpoint of every drone for the tick, shape (n, 16), see
            `state_setpoint`. Dead drones get their position with zero velocity.
        pref_vel: Velocity every unit's command asks for, before ORCA3D, m/s.
        pref_yaw_rate: Yaw rate every unit's command asks for, rad/s.
        orca_vel: The collision-free velocity of ORCA3D, m/s.
        attacking: Units that fire this tick if their cooldown allows.
        hit_reward: Damage and kill reward of the lasers, allies' losses negative.
        ally_crashed: Allies that died by a contact in the tick.
        crashed: Units that died by a contact in the tick.
    """

    setpoint: Array
    pref_vel: Array
    pref_yaw_rate: Array
    orca_vel: Array
    attacking: Array
    hit_reward: Array
    ally_crashed: Array
    crashed: Array


def wrap(angle: Array) -> Array:
    """Angle in [-pi, pi), `pi_2_pi`."""
    return (angle + jnp.pi) % (2 * jnp.pi) - jnp.pi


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


def park_spots(n_units: int) -> np.ndarray:
    """Parking spot of every unit, in a row along x at `PARK_Z`."""
    return np.stack(
        [PARK_SPACING * np.arange(n_units), np.zeros(n_units), np.full(n_units, PARK_Z)], -1
    )


def state_setpoint(pos: Array, yaw: Array, vel: Array, yaw_rate: Array) -> Array:
    """Full state setpoint that flies a velocity command until the next control step.

    The position leads the current one by one control period along the command, so the position
    loop tracks the commanded velocity rather than holding the drone in place. The yaw leads by half
    a period: with the current yaw Mellinger turns 16% slower than commanded, with a full period
    16% faster, and in between it follows the command to within 2%.

    Args:
        pos: Current positions, shape (..., 3).
        yaw: Current yaws, shape (...).
        vel: Commanded velocities, shape (..., 3).
        yaw_rate: Commanded yaw rates, shape (...).

    Returns:
        The Mellinger command, shape (..., 16).
    """
    target_yaw = yaw + yaw_rate / (2 * GAME_FREQ)
    zeros = jnp.zeros_like(yaw)
    quat = jnp.stack([zeros, zeros, jnp.sin(target_yaw / 2), jnp.cos(target_yaw / 2)], axis=-1)
    acc = jnp.zeros_like(vel)
    rates = jnp.stack([zeros, zeros, yaw_rate], axis=-1)
    return jnp.concatenate([pos + vel / GAME_FREQ, vel, acc, quat, rates], axis=-1)


class CombatGame:
    """The rules of SimpleCAAviary's game on one map, without a simulator."""

    def __init__(
        self,
        map_name: str = "test_2vs3",
        episode_limit: int = 600,
        ticks_per_step: int = 1,
        orca_tie_to_velocity: bool = True,
        orca_fallback: str | None = None,
        enemy_policy_mode: str = "heuristic",
        smax_attack_mode: str = "closest",
        smax_shoot: bool = True,
        smax_scan_range: float | None = None,
        setpoint_anchor: str = "measured",
        anchor_bound: float = 0.2,
        accel_limit: float | None = None,
        accel_mode: str = "clip",
    ):
        """Build the rules of one map.

        Args:
            map_name: A map of `maps/`.
            episode_limit: Steps, decisions, after which an episode ends.
            ticks_per_step: Game ticks of 1 / GAME_FREQ s that one decision holds for.
            orca_tie_to_velocity: Break ORCA3D's ties toward the current velocity.
            orca_fallback: ORCA3D's choice when no velocity is admissible, `rvo` or
                `least_violation`, None for the map's.
            enemy_policy_mode: `heuristic`, `passive`, `smax` or `weakest`.
            smax_attack_mode: How `smax` enemies pick a new ally to attack, `closest` or `random`.
            smax_shoot: Whether `smax` enemies attack at all.
            smax_scan_range: Range in m within which SMAX units follow foes, None for sight only.
            setpoint_anchor: Where a tick's setpoint starts: `measured`, the measured position,
                as the original, or `reference`, a position reference that every tick advances by
                its commanded velocity. With `measured` the setpoint follows the drone, so a steady
                force error, a controller that misjudges the mass or a sagging battery, makes the
                drone drift at a constant velocity. With `reference` the error builds up between
                the reference and the drone, and the controller's position loop removes it.
            anchor_bound: Distance in m from the measured position beyond which the reference
                jumps back to it, after a push, an ORCA swerve or a stall.
            accel_limit: Largest acceleration in m/s^2 the setpoints ask for, None for none, as
                the original. The commanded velocity then moves toward ORCA's by at most
                `accel_limit / GAME_FREQ` per tick, and the setpoint's position advances by it,
                so a drone with little thrust headroom is not told to reverse 0.8 m/s within one
                tick, which saturates its motors and flips it (docs/Combat_Sim2Real_Plan.md,
                2.4.2). The game's rules, ORCA, observations and lasers keep ORCA's velocity;
                only what the drones are told to fly is smoothed. Dead drones hold at once.
            accel_mode: How `accel_limit` acts. `clip` moves ORCA's velocity into reach after
                ORCA chose it, so the command can leave ORCA's planes. `orca` lets ORCA3D choose
                among the reachable velocities only (`build_orca3d`'s `accel_step`), with the least
                violation of its planes, so the command, the observations and the rules all use
                that velocity.

        See `CombatEnv` for the options in full.
        """
        if enemy_policy_mode not in ENEMY_POLICY_MODES:
            raise ValueError(f"Unknown enemy policy mode {enemy_policy_mode}")
        if smax_attack_mode not in ("closest", "random"):
            raise ValueError(f"Unknown SMAX attack mode {smax_attack_mode}")
        self.enemy_policy_mode = enemy_policy_mode
        self.passive_enemies = enemy_policy_mode == "passive"
        self.weakest_enemies = enemy_policy_mode == "weakest"
        self.smax_enemies = enemy_policy_mode == "smax"
        self.smax_attack_mode, self.smax_shoot = smax_attack_mode, smax_shoot
        if smax_scan_range is not None and smax_scan_range <= 0:
            raise ValueError(f"SMAX scan range {smax_scan_range} must be positive")
        self.smax_scan_range = smax_scan_range
        if setpoint_anchor not in SETPOINT_ANCHORS:
            raise ValueError(
                f"Unknown setpoint anchor {setpoint_anchor}, not one of {SETPOINT_ANCHORS}"
            )
        if anchor_bound <= 0:
            raise ValueError(f"Anchor bound {anchor_bound} must be positive")
        self.setpoint_anchor, self.anchor_bound = setpoint_anchor, anchor_bound
        if accel_limit is not None and accel_limit <= 0:
            raise ValueError(f"Acceleration limit {accel_limit} must be positive")
        self.accel_limit = accel_limit
        if accel_mode not in ACCEL_MODES:
            raise ValueError(f"Unknown acceleration mode {accel_mode}, not one of {ACCEL_MODES}")
        self.accel_mode = accel_mode
        self.orca_accel = accel_limit is not None and accel_mode == "orca"
        if ticks_per_step < 1:
            raise ValueError(f"A step needs at least one tick, not {ticks_per_step}")
        self.ticks_per_step = ticks_per_step
        self.map = load_map(map_name)
        m = self.map
        self.num_allies, self.num_enemies, self.n_units = m.n_allies, m.n_enemies, m.n_units
        self.agents = [f"agent_{i}" for i in range(m.n_allies)]  # JaxMARL's agent names
        self.episode_limit = episode_limit
        self.n_actions = n_actions(m.n_enemies)
        self.obs_size = obs_size(m.n_allies, m.n_enemies)
        self.enemy_n_actions = n_actions(m.n_allies)  # One attack per ally
        self.enemy_obs_size = obs_size(m.n_enemies, m.n_allies)
        self.state_size = state_size(m.n_allies, m.n_enemies)
        self.dt = 1.0 / GAME_FREQ
        self.park_spots = park_spots(m.n_units)
        self.is_ally = m.is_ally
        self.radius = m.radius
        self.max_radius = float(m.radius.max())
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
            accel_step=accel_limit / GAME_FREQ if self.orca_accel else None,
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

    def initial_state(self, unit_pos: Array, unit_heading: Array, attack_point: Array) -> GameState:
        """The state at the start of an episode, from the units' start poses.

        The kd-tree of smaclike holds no agents before the first step, so the first observation
        shows no other units. The action masks are left empty: `observe` computes them once the
        drones' attitudes are known.

        Args:
            unit_pos: Start position of every unit, shape (n, 3).
            unit_heading: Start heading of every unit, `[roll, pitch]` of its start attitude as
                smaclike's agents hold after a reset, shape (n, 2).
            attack_point: Point each enemy attack-moves to, shape (e, 3).
        """
        m = self.map
        nobody = jnp.zeros(m.n_units, bool)
        state = GameState(
            step=jnp.int32(0),
            hp=jnp.asarray(m.hp, jnp.float32),
            cooldown=jnp.zeros(m.n_units, jnp.float32),
            alive=jnp.ones(m.n_units, bool),
            takeoff=jnp.full(m.n_units, TAKEOFF_STEPS, jnp.int32),
            unit_pos=unit_pos,
            unit_heading=unit_heading,
            target=jnp.full(m.n_units, -1, jnp.int32),
            avail=jnp.zeros((m.n_allies, self.n_actions), bool),  # Set from the observations
            last_action=jnp.zeros(m.n_allies, jnp.int32),
            ally_collision=jnp.int32(0),
            enemy_collision=jnp.int32(0),
            obs_pos=unit_pos,
            obs_heading=unit_heading,
            obs_collision=nobody,
            obs_active=nobody,
            enemy_policy=None,
            attack_point=attack_point,
            ref_pos=unit_pos,
            ref_vel=jnp.zeros_like(unit_pos),
        )
        if self.smax_enemies:
            state = state.replace(enemy_policy=self.heuristic_state(state, "enemy"))
        return state

    def decide(self, key: Array, state: GameState, act: Array, quat: Array) -> Decision:
        """Step 1 of a decision: the allies' actions become commands, the enemies decide.

        Args:
            key: The step key. SMAX enemies draw from its `enemy_policy` stream.
            state: The state at the decision.
            act: Actions of the allies, shape (a,).
            quat: Attitudes of the drones, which the SMAX enemies' turn masks read.
        """
        m, a = self.map, self.num_allies
        hp, alive = state.hp, state.alive
        upos = state.unit_pos
        attack_range = jnp.asarray(m.attack_range, jnp.float32)

        # 1. Commands. Allies attack the enemy of their action, enemies keep or pick a target
        if self.smax_enemies:
            policy_key = jax.random.fold_in(key, STEP_STREAMS["enemy_policy"])
            enemy_act, enemy_policy = self.heuristic_actions(
                policy_key, state.enemy_policy, state, "enemy", quat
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
        return Decision(unit_act, target, collision, enemy_policy)

    def over(self, state: GameState) -> Array:
        """Whether one faction is gone, after which ticks leave the state as it is."""
        a = self.num_allies
        return ~jnp.any(state.alive[a:]) | ~jnp.any(state.alive[:a])

    def retarget(self, state: GameState) -> tuple[Array, Array]:
        """Targets and collision flags for a tick after the first of a decision.

        The units scan again for ORCA's collision flags, and targets that died in an earlier tick of
        the decision are dropped: allies attacking them hold still, as SMAX ignores an attack on a
        dead unit, and scripted enemies attack-move until the next decision picks a new target.
        """
        _, _, collision = self._scan(state.unit_pos, state.alive, jnp.bool_(True))
        t = jnp.clip(state.target, 0)
        target = jnp.where((state.target >= 0) & state.alive[t], state.target, -1)
        return target, collision

    def tick(
        self,
        key: Array,
        state: GameState,
        unit_act: Array,
        target: Array,
        collision: Array,
        pos: Array,
        vel: Array,
        quat: Array,
        avoid: Array | None = None,
    ) -> tuple[GameState, TickOutput]:
        """One game tick of 1 / GAME_FREQ s on the poses at its start, steps 2 to 5 of `env.py`.

        Args:
            key: Key of the laser order.
            state: State at the start of the tick.
            unit_act: Actions of every unit, held for the whole decision.
            target: Unit each unit attacks, -1 for none.
            collision: The collision flags of the units' scan.
            pos: Measured positions of the drones at the start of the tick, shape (n, 3).
            vel: Their measured velocities, shape (n, 3).
            quat: Their measured attitudes, scalar-last quaternions, shape (n, 4).
            avoid: Units ORCA3D plans for and avoids, None for the live ones. A dead drone that is
                still in the air has to stay in it.

        Returns:
            The state after the tick, except the units' poses, which `commit` takes after the
            drones flew the setpoints, and what the tick commanded and decided.
        """
        m = self.map
        hp, alive = state.hp, state.alive
        upos, uhead = state.unit_pos, state.unit_heading
        speed = jnp.asarray(m.speed, jnp.float32)
        attack_range = jnp.asarray(m.attack_range, jnp.float32)
        rpy = geometry.quat_to_rpy(quat)
        # 2. Velocities from the commands, made collision free by ORCA3D
        pref_vel, pref_yaw, attacking = self._prepare_velocity(
            unit_act, target, hp, alive, upos, uhead, pos, speed, attack_range, state.attack_point
        )
        heading = geometry.maca_heading(rpy)[:, :2].at[:, 0].add(pref_yaw * self.dt)
        reach = {"last_cmd": state.ref_vel} if self.orca_accel else {}
        new_vel, _, collision = self.orca(
            pos,
            vel,
            pos + pref_vel,
            alive if avoid is None else avoid,
            jnp.zeros(m.n_units, bool),
            collision,
            **reach,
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

        # 4. The setpoint of the tick. Live drones fly the ORCA velocity, dead ones hold
        cmd_vel = new_vel
        if self.accel_limit is not None and not self.orca_accel:  # Toward ORCA's, within reach
            change = new_vel - state.ref_vel
            norm = jnp.linalg.norm(change, axis=-1, keepdims=True)
            step = self.accel_limit * self.dt
            cmd_vel = state.ref_vel + change * jnp.minimum(1.0, step / jnp.maximum(norm, 1e-9))
        cmd_vel = jnp.where(alive_after_laser[:, None], cmd_vel, 0.0)
        anchor, ref_pos = pos, state.ref_pos
        if self.setpoint_anchor == "reference":  # Start at the reference, unless it strayed
            far = jnp.linalg.norm(state.ref_pos - pos, axis=-1) > self.anchor_bound
            anchor = jnp.where((far | ~alive_after_laser)[:, None], pos, state.ref_pos)
            ref_pos = anchor + cmd_vel * self.dt
        setpoint = state_setpoint(
            anchor, rpy[:, 2], cmd_vel, jnp.where(alive_after_laser, wrap(pref_yaw), 0.0)
        )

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
        ally_crashed = jnp.sum(crashed & self.is_ally)
        state = state.replace(
            hp=hp_final,
            cooldown=cooldown,
            alive=alive_final,
            takeoff=takeoff,
            target=jnp.where(alive_final, target, -1),
            ally_collision=state.ally_collision + ally_crashed.astype(jnp.int32),
            enemy_collision=state.enemy_collision
            + jnp.sum(crashed & ~self.is_ally).astype(jnp.int32),
            obs_pos=maca_pos,
            obs_heading=maca_heading,
            obs_collision=collision,
            obs_active=alive,
            ref_pos=ref_pos,
            ref_vel=cmd_vel,
        )
        out = TickOutput(
            setpoint=setpoint,
            pref_vel=pref_vel,
            pref_yaw_rate=pref_yaw,
            orca_vel=new_vel,
            attacking=attacking,
            hit_reward=hit_reward,
            ally_crashed=ally_crashed,
            crashed=crashed,
        )
        return state, out

    def commit(self, state: GameState, pos: Array, quat: Array) -> GameState:
        """Step 6: the live units take the poses of their drones after the tick.

        Args:
            state: The state `tick` returned.
            pos: Positions of the drones after the tick, shape (n, 3).
            quat: Their attitudes, shape (n, 4).
        """
        new_heading = geometry.maca_heading(geometry.quat_to_rpy(quat))[:, :2]
        return state.replace(
            unit_pos=jnp.where(state.alive[:, None], pos, state.unit_pos),
            unit_heading=jnp.where(state.alive[:, None], new_heading, state.unit_heading),
        )

    def end_decision(
        self, state: GameState, act: Array, enemy_policy: heuristic.HeuristicState | None
    ) -> GameState:
        """Count the decision and keep the allies' actions and the enemies' memory."""
        return state.replace(step=state.step + 1, last_action=act, enemy_policy=enemy_policy)

    def observe(self, state: GameState, quat: Array) -> tuple[Array, Array, Array]:
        """Observations and action masks of a state, step 7 of `env.py`.

        The scans that decide what each ally sees run on the units of smaclike's kd-tree,
        `obs_active`, and the observations then hide the units that died in the step.

        Args:
            state: The state after the decision.
            quat: Attitudes of the drones now, which the turn masks read.

        Returns:
            The observations (a, obs_size), the world state (state_size,) and the action masks
            (a, n_actions).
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
            geometry.can_turn(quat),
        )
        return obs, self._world_state(state), avail

    def observe_enemies(self, state: GameState, quat: Array) -> tuple[Array, Array]:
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
            geometry.can_turn(quat),
        )

    def outcome(
        self, state: GameState, hit_reward: Array, ally_crashed: Array
    ) -> tuple[Array, Array, Array, dict[str, Array]]:
        """Reward, termination and statistics of a decision.

        Args:
            state: The state after the decision.
            hit_reward: The hit rewards summed over the decision's ticks.
            ally_crashed: The allies that crashed in the decision's ticks.

        Returns:
            The shared reward, whether the episode is done, whether each ally is done (dead or the
            episode done), and the statistics of `_info`.
        """
        a = self.num_allies
        won = ~jnp.any(state.alive[a:])
        lost = ~jnp.any(state.alive[:a])
        done = won | lost | (state.step >= self.episode_limit)
        reward = hit_reward - ally_crashed * REWARD_KILL * NEG_SCALE + won * REWARD_WIN
        reward = reward * REWARD_SCALE / self.max_reward
        return reward, done, ~state.alive[:a] | done, self._info(state, won)

    def heuristic_actions(
        self,
        key: Array,
        policy_state: heuristic.HeuristicState,
        state: GameState,
        team: str,
        quat: Array,
    ) -> tuple[Array, heuristic.HeuristicState]:
        """Actions of the SMAX heuristic for the units of `team`, from their observations.

        The enemies act by it in `smax` mode. For the allies it is a scripted baseline, as in
        `render.py --policy smax`.

        Args:
            key: Key of the heuristic's random choices.
            policy_state: Memory of the heuristic.
            state: The state at the decision.
            team: `ally` or `enemy`.
            quat: Attitudes of the drones, which the turn masks read.

        Returns:
            The actions of the team's units and the new memory of the heuristic.
        """
        own, foes, _ = self.teams[team]
        if team == "enemy":
            obs, avail = self.observe_enemies(state, quat)
        else:
            obs, avail = self.observe(state, quat)[0], state.avail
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

    def heuristic_state(self, state: GameState, team: str) -> heuristic.HeuristicState:
        """Start memory of the SMAX heuristic for the units of `team`, from their positions."""
        own = self.teams[team][0]
        return heuristic.initial_state(state.unit_pos[own], jnp.asarray(self.center, jnp.float32))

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

    def _world_state(self, state: GameState) -> Array:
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

    def _info(self, state: GameState, won: Array) -> dict[str, Array]:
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
