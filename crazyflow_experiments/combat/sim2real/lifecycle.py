r"""The lifecycle of the drones around a combat episode: take off, fight, retire, land (milestone 8a).

`Mission` wraps a `CombatAgent` and owns every drone that the game does not: from its pad it
takes off to its start pose, holds there until all drones are steady, and is handed over to the
game. A unit that dies retires: it is given an exit zone near the arena's walls, away from the
other drones in the air, flies there and lands. At the end of the fight the survivors do the same.
Every drone in the air, dead or alive, stays an obstacle for everyone's collision avoidance until
it has landed:

    GROUNDED -> TAKEOFF -> HOLD -> ACTIVE -> RETIRING -> LANDING -> LANDED
                                       \\-> (abort) RETIRING ...
    any phase in the air -> (its measurement fails) FAULT_LANDING -> LANDED
    HOLD, ACTIVE, RETIRING -> (it hits the floor) CRASHED

A fault aborts the fight: an invalid measurement of a drone (stale, missing, not finite), a drone
outside the geofence, the takeoff or hand-over not completing in time, or the operator's `abort`.
The game stops, the drones whose measurements are good retire and land, and a drone whose
measurement failed lands where it was last known, which on hardware is the firmware's own landing.
A drone that cannot reach its exit zone in time lands where it is. A drone that hits the floor
while it holds, fights or retires has crashed: its motors stop, and the others carry on, as in the
game, where a contact with the ground is the unit's death; `abort_on_crash` stops the fight instead.

The mission computes setpoints only: full-state setpoints in the world frame like the agent's,
which a backend flies. The setpoints of the lifecycle start from a held reference that advances at
the phase's speed, so a drone whose controller misjudges its mass lags instead of drifting, and the
retiring drones' velocities come from their own ORCA3D, among every drone in the air and the map's
obstacles. Timing, radio and the safety latches of the runtime are not here (milestone 7); a runtime
calls `step` once per tick with a snapshot of every drone and flies what it returns.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from crazyflow_experiments.combat.game.contract import GAME_FREQ
from crazyflow_experiments.combat.orca import build_orca3d

if TYPE_CHECKING:
    from crazyflow_experiments.combat.sim2real.agent import CombatAgent
    from crazyflow_experiments.combat.sim2real.types import Snapshot, TickResult

DT = 1.0 / GAME_FREQ


class Phase(enum.IntEnum):
    """Where a drone is in its lifecycle."""

    GROUNDED = 0
    TAKEOFF = 1
    HOLD = 2
    ACTIVE = 3
    RETIRING = 4
    LANDING = 5
    LANDED = 6
    FAULT_LANDING = 7
    CRASHED = 8


AIRBORNE = (Phase.TAKEOFF, Phase.HOLD, Phase.ACTIVE, Phase.RETIRING, Phase.LANDING)
ON_GROUND = (Phase.LANDED, Phase.CRASHED)


@dataclass(frozen=True)
class LifecycleConfig:
    """Speeds, tolerances and timeouts of the lifecycle. Lengths in m, speeds in m/s, times in s.

    Attributes:
        takeoff_speed: Climb rate of the takeoff from the pad to the start pose.
        land_speed: Descent rate of a landing.
        retire_speed: Speed of a retiring drone toward its exit zone.
        retire_accel: Acceleration bound in m/s^2 of a retiring drone's ORCA3D velocity changes,
            letting it decelerate smoothly into walls and corners without bouncing.
        handover_pos: Largest distance of a holding drone from its start pose to be handed over.
        handover_yaw: Largest yaw error, rad.
        handover_speed: Largest speed.
        handover_ticks: Ticks in a row every drone must meet the three before the hand-over.
        takeoff_timeout: Time from the start of the mission by which the hand-over must happen.
        retire_timeout: Time a retiring drone has to reach its exit zone before it lands in place.
        zone_margin: Distance of the exit zones from the arena's walls.
        zone_spacing: Spacing of the exit zones along the walls.
        zone_clearance: Smallest distance between two exit zones taken in the same episode.
        zone_reached: Horizontal distance to the zone at which the drone starts to land, more
            than the 0.2 m within which ORCA3D stops short of a goal.
        travel_weight: Weight of the travel distance against the clearance from the other drones in
            the choice of an exit zone.
        transit_height: Band of heights a retiring drone flies to its zone in.
        landed_height: Height below which a landing drone counts as landed.
        anchor_bound: Distance between reference and drone beyond which the reference re-anchors.
        land_survivors: Retire and land the survivors at the end of the fight through exit zones,
            or land them where they are.
        abort_on_crash: Abort the fight when a drone crashes into the floor.
        floor_tolerance: How far below the floor a measurement may be before it counts as outside
            the geofence rather than a drone on the floor.
    """

    takeoff_speed: float = 0.4
    land_speed: float = 0.3
    retire_speed: float = 0.55
    retire_accel: float = 2.5
    handover_pos: float = 0.1
    handover_yaw: float = 0.3
    handover_speed: float = 0.1
    handover_ticks: int = 15
    takeoff_timeout: float = 15.0
    retire_timeout: float = 20.0
    zone_margin: float = 0.4
    zone_spacing: float = 0.6
    zone_clearance: float = 0.7
    zone_reached: float = 0.25
    travel_weight: float = 0.3
    transit_height: tuple[float, float] = (0.8, 2.2)
    landed_height: float = 0.05
    anchor_bound: float = 0.3
    land_survivors: bool = True
    abort_on_crash: bool = False
    floor_tolerance: float = 0.05


@dataclass(frozen=True)
class Event:
    """A transition of a drone's lifecycle, or of the mission when `unit` is None."""

    tick: int
    unit: int | None
    phase: Phase | None
    reason: str


@dataclass(frozen=True)
class MissionStep:
    """What the mission commands for one tick.

    Attributes:
        setpoint: Full-state setpoint of every drone, shape (n, 16), as `TickResult.setpoint`.
        phases: The phase of every drone after the tick.
        events: The transitions of this tick.
        result: The agent's answer, on the ticks the game ran.
        done: Every drone is on the ground, landed or crashed.
        aborted: The reason of the abort, None while the mission runs normally.
    """

    setpoint: np.ndarray
    phases: tuple[Phase, ...]
    events: tuple[Event, ...]
    result: TickResult | None = None
    done: bool = False
    aborted: str | None = None


def perimeter_zones(low: np.ndarray, high: np.ndarray, margin: float, spacing: float) -> np.ndarray:
    """Exit zones along the walls of an arena, `margin` inside them, shape (k, 2), x and y."""
    x0, y0, x1, y1 = low[0] + margin, low[1] + margin, high[0] - margin, high[1] - margin
    nx = max(int(round((x1 - x0) / spacing)), 1)
    ny = max(int(round((y1 - y0) / spacing)), 1)
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    points = (
        [(x, y0) for x in xs]
        + [(x, y1) for x in xs]
        + [(x0, y) for y in ys]
        + [(x1, y) for y in ys]
    )
    return np.unique(np.round(np.array(points), 6), axis=0)


def full_state(pos: np.ndarray, vel: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Full-state setpoints at `pos` with velocity `vel` and yaw `yaw`, shape (n, 16)."""
    n = len(pos)
    quat = np.stack([np.zeros(n), np.zeros(n), np.sin(yaw / 2), np.cos(yaw / 2)], -1)
    zeros = np.zeros((n, 3))
    return np.concatenate([pos, vel, zeros, quat, zeros], -1).astype(np.float32)


@dataclass
class _Drones:
    """The lifecycle state of the drones, kept by `Mission`."""

    phase: np.ndarray
    ref: np.ndarray  # Position reference the lifecycle's setpoints start from
    yaw: np.ndarray  # Yaw the lifecycle holds
    target: np.ndarray  # Where the phase goes: start pose, exit zone, landing point
    since: np.ndarray  # Tick the phase began
    steady: np.ndarray  # Ticks in a row within the hand-over tolerances
    zone: np.ndarray  # Exit zone index, -1 for none
    last_pos: np.ndarray  # Last valid measured position
    last_vel: np.ndarray  # Last valid measured velocity
    last_yaw: np.ndarray  # Last valid measured yaw
    retire_vel: np.ndarray  # Last commanded velocity of retiring ORCA3D
    events: list[Event] = field(default_factory=list)


class Mission:
    """The lifecycle of every drone around one combat episode, see the module docstring."""

    def __init__(
        self,
        agent: CombatAgent,
        config: LifecycleConfig | None = None,
        zones: np.ndarray | None = None,
        geofence: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        """A mission for the agent's game.

        Args:
            agent: The agent that plays the game once the drones are handed over.
            config: Speeds, tolerances and timeouts.
            zones: Exit zones, x and y, shape (k, 2). None places them along the arena's walls.
            geofence: Lower and upper corners of the box no drone may leave, the arena by default.
        """
        self.agent, self.config = agent, config or LifecycleConfig()
        game = agent.game
        low, high = (np.asarray(x, np.float64) for x in game.map.arena_box)
        self.geofence = (low, high) if geofence is None else tuple(np.asarray(g) for g in geofence)
        cfg = self.config
        self.zones = (
            perimeter_zones(low, high, cfg.zone_margin, cfg.zone_spacing)
            if zones is None
            else np.asarray(zones, np.float64).reshape(-1, 2)
        )
        self.n = game.n_units
        self.radius = np.asarray(game.map.radius, np.float64)
        self.start_pos = np.array([u.start_pos for u in agent.spec.units], np.float64)
        self.start_yaw = np.array([u.start_yaw for u in agent.spec.units], np.float64)
        orca = build_orca3d(
            game.map.radius,
            np.full(self.n, cfg.retire_speed),
            game.map.obstacle_pos,
            game.map.obstacle_radius,
            DT,
            min_speed=min(0.5, 0.5 * cfg.retire_speed),
            tie_to_velocity=True,
            fallback="least_violation",
            walls=game.map.arena_box if game.map.wall_planes else None,
            accel_step=cfg.retire_accel * DT,
        )
        self._orca = jax.jit(orca)
        self.drones = None

    # -- the episode -------------------------------------------------------------------------

    def start(self, snapshot: Snapshot):
        """Start the mission with every drone on its pad, as the snapshot shows them."""
        pos = np.asarray(snapshot.pos, np.float64)
        n = self.n
        self.drones = _Drones(
            phase=np.full(n, Phase.TAKEOFF),
            ref=pos.copy(),
            yaw=self.start_yaw.copy(),
            target=self.start_pos.copy(),
            since=np.zeros(n, int),
            steady=np.zeros(n, int),
            zone=np.full(n, -1),
            last_pos=pos.copy(),
            last_vel=np.zeros((n, 3)),
            last_yaw=self.start_yaw.copy(),
            retire_vel=np.zeros((n, 3)),
        )
        self.tick = 0
        self.aborted = None
        self.game_over = False
        for i in range(n):
            self._event(i, Phase.TAKEOFF, "takeoff from the pad")

    def abort(self, reason: str):
        """Stop the fight: every drone in the air with a good measurement retires and lands."""
        if self.aborted is not None:
            return
        self.aborted = reason
        self._event(None, None, f"abort: {reason}")
        d = self.drones
        for i in range(self.n):
            if d.phase[i] in (Phase.TAKEOFF, Phase.HOLD, Phase.ACTIVE):
                self._retire(i, d.last_pos, "mission aborted")

    def step(self, snapshot: Snapshot) -> MissionStep:
        """One tick: check the drones, advance their lifecycles, and command every drone."""
        d, cfg = self.drones, self.config
        first_event = len(d.events)
        pos = np.asarray(snapshot.pos, np.float64)
        vel = np.asarray(snapshot.vel, np.float64)
        bad = self._invalid(snapshot)
        good_pos = np.where(bad[:, None], d.last_pos, pos)
        d.last_pos = good_pos
        d.last_vel = np.where(bad[:, None], 0.0, vel)
        quat = np.where(bad[:, None], [0.0, 0.0, 0.0, 1.0], np.asarray(snapshot.quat, np.float64))
        yaw = Rotation.from_quat(quat).as_euler("xyz")[:, 2]
        d.last_yaw = np.where(bad, d.last_yaw, yaw)
        airborne = np.isin(d.phase, AIRBORNE)
        ref_before = d.ref.copy()

        # Faults: a failed measurement, a drone outside the geofence, a takeoff that takes too long
        for i in np.flatnonzero(bad & airborne):
            self._enter(i, Phase.FAULT_LANDING, "measurement failed: land where last known")
            d.target[i] = np.array([d.last_pos[i, 0], d.last_pos[i, 1], 0.0])
        if (bad & airborne).any():
            self.abort(f"invalid measurement of {self._names(bad & airborne)}")
        # A drone on the floor while holding, fighting or retiring has crashed
        flying = np.isin(d.phase, (Phase.HOLD, Phase.ACTIVE, Phase.RETIRING))
        crashed = flying & ~bad & (pos[:, 2] < cfg.landed_height)
        for i in np.flatnonzero(crashed):
            self._enter(i, Phase.CRASHED, "hit the floor: motors off")
            d.target[i] = np.array([pos[i, 0], pos[i, 1], 0.0])
            d.ref[i] = d.target[i].copy()
        if crashed.any() and cfg.abort_on_crash:
            self.abort(f"{self._names(crashed)} crashed")
        airborne = np.isin(d.phase, AIRBORNE)
        low, high = self.geofence
        below = (pos[:, :2] < low[:2]).any(axis=1) | (pos[:, 2] < low[2] - cfg.floor_tolerance)
        out = airborne & ~bad & (below | (pos > high).any(axis=1))
        if out.any():
            self.abort(f"{self._names(out)} left the geofence")
        waiting = np.isin(d.phase, (Phase.TAKEOFF, Phase.HOLD))
        if waiting.any() and self.tick * DT > cfg.takeoff_timeout:
            self.abort("the hand-over did not happen in time")

        # Takeoff and hold, then the hand-over to the game
        for i in np.flatnonzero(d.phase == Phase.TAKEOFF):
            d.ref[i] = self._toward(d.ref[i], d.target[i], cfg.takeoff_speed)
            if np.allclose(d.ref[i], d.target[i]):
                self._enter(i, Phase.HOLD, "at the start pose")
        for i in np.flatnonzero(d.phase == Phase.HOLD):
            ok = (
                np.linalg.norm(pos[i] - self.start_pos[i]) < cfg.handover_pos
                and np.linalg.norm(vel[i]) < cfg.handover_speed
                and abs(_wrap(yaw[i] - self.start_yaw[i])) < cfg.handover_yaw
            )
            d.steady[i] = d.steady[i] + 1 if ok else 0
        if (
            self.aborted is None
            and (d.phase == Phase.HOLD).all()
            and (d.steady >= cfg.handover_ticks).all()
        ):
            self.agent.reset(snapshot)
            for i in range(self.n):
                self._enter(i, Phase.ACTIVE, "handed over to the game")

        # The game, while it runs
        result = None
        active = d.phase == Phase.ACTIVE
        if active.any() and self.aborted is None and not self.game_over:
            result = self.agent.step(snapshot, avoid=np.isin(d.phase, AIRBORNE))
            if result.done:
                self.game_over = True
                self._event(None, None, f"game over: {result.outcome}")
            for i in np.flatnonzero(active):
                if not result.alive[i]:
                    self._retire(i, good_pos, "killed")
                elif result.done:
                    if cfg.land_survivors:
                        self._retire(i, good_pos, "survived")
                    else:
                        self._land_here(i, good_pos, "survived")

        # Retiring drones fly to their zones among every drone in the air
        retiring = d.phase == Phase.RETIRING
        orca_vel = np.zeros((self.n, 3))
        if retiring.any():
            in_air = np.isin(d.phase, AIRBORNE) & ~bad
            goal = np.where(retiring[:, None], d.target, good_pos)
            new_vel, _, _ = self._orca(
                jnp.asarray(good_pos, jnp.float32),
                jnp.asarray(np.where(bad[:, None], 0.0, vel), jnp.float32),
                jnp.asarray(goal, jnp.float32),
                jnp.asarray(in_air),
                jnp.zeros(self.n, bool),
                jnp.zeros(self.n, bool),
                last_cmd=jnp.asarray(d.retire_vel, jnp.float32),
            )
            orca_vel = np.where(retiring[:, None], np.asarray(new_vel, np.float64), 0.0)
        d.retire_vel = orca_vel
        for i in np.flatnonzero(retiring):
            far = np.linalg.norm(d.ref[i] - good_pos[i]) > cfg.anchor_bound
            d.ref[i] = (good_pos[i] if far else d.ref[i]) + orca_vel[i] * DT
            if np.linalg.norm(good_pos[i, :2] - d.target[i, :2]) < cfg.zone_reached:
                self._enter(i, Phase.LANDING, "over its exit zone")
                d.target[i] = np.array([d.target[i, 0], d.target[i, 1], 0.0])
                d.ref[i] = good_pos[i].copy()
            elif (self.tick - d.since[i]) * DT > cfg.retire_timeout:
                self._land_here(i, good_pos, "exit zone not reached in time")

        # Landings
        for i in np.flatnonzero(np.isin(d.phase, (Phase.LANDING, Phase.FAULT_LANDING))):
            d.ref[i] = self._toward(d.ref[i], d.target[i], cfg.land_speed)
            low_enough = good_pos[i, 2] < cfg.landed_height or bad[i]
            if np.allclose(d.ref[i], d.target[i]) and low_enough:
                self._enter(i, Phase.LANDED, "landed")

        # Velocity feed-forward: ORCA's for the retiring, the reference's for takeoff and landing
        moving = np.isin(d.phase, (Phase.TAKEOFF, Phase.LANDING, Phase.FAULT_LANDING))
        ref_vel = np.where(moving[:, None], (d.ref - ref_before) / DT, 0.0)
        ref_vel = np.where((d.phase == Phase.RETIRING)[:, None], orca_vel, ref_vel)
        setpoint = self._setpoints(result, ref_vel)
        self.tick += 1
        done = bool(np.isin(d.phase, ON_GROUND).all())
        return MissionStep(
            setpoint=setpoint,
            phases=tuple(Phase(int(p)) for p in d.phase),
            events=tuple(d.events[first_event:]),
            result=result,
            done=done,
            aborted=self.aborted,
        )

    @property
    def events(self) -> list[Event]:
        """Every transition of the mission so far."""
        return self.drones.events

    # -- helpers -------------------------------------------------------------------------------

    def _setpoints(self, result: TickResult | None, ref_vel: np.ndarray) -> np.ndarray:
        """The agent's setpoints for the drones in the game, the lifecycle's for the others."""
        d = self.drones
        own = full_state(d.ref, ref_vel, d.yaw)
        active = d.phase == Phase.ACTIVE
        if result is not None and active.any():
            own[active] = np.asarray(result.setpoint)[active]
        elif active.any():  # The game is over or aborted this tick: hold where they are
            own[active] = full_state(d.last_pos[active], np.zeros((active.sum(), 3)), d.yaw[active])
        return own

    def _retire(self, i: int, pos: np.ndarray, reason: str):
        """Send drone i to an exit zone away from the other drones in the air, or land it."""
        d, cfg = self.drones, self.config
        zone = self._choose_zone(i, pos)
        if zone < 0:
            self._land_here(i, pos, f"{reason}, no free exit zone")
            return
        d.zone[i] = zone
        low, high = cfg.transit_height
        height = float(np.clip(pos[i, 2], low, high))
        d.target[i] = np.array([*self.zones[zone], height])
        d.ref[i] = pos[i].copy()
        d.yaw[i] = self._yaw_of(i)
        v = d.last_vel[i]
        speed = float(np.linalg.norm(v))
        d.retire_vel[i] = v * min(1.0, cfg.retire_speed / max(speed, 1e-9))
        self._enter(i, Phase.RETIRING, f"{reason}: to exit zone {zone}")

    def _land_here(self, i: int, pos: np.ndarray, reason: str):
        """Land drone i where it is."""
        d = self.drones
        d.target[i] = np.array([pos[i, 0], pos[i, 1], 0.0])
        d.ref[i] = pos[i].copy()
        d.yaw[i] = self._yaw_of(i)
        self._enter(i, Phase.LANDING, f"{reason}: land in place")

    def _choose_zone(self, i: int, pos: np.ndarray) -> int:
        """The free exit zone with the most clearance from the other drones, near drone i.

        A zone is free when it lies `zone_clearance` from every zone taken in the episode. Its
        score is its horizontal distance to the nearest other drone in the air, less
        `travel_weight` times its distance from drone i.
        """
        d, cfg = self.drones, self.config
        taken = self.zones[d.zone[d.zone >= 0]]
        free = np.ones(len(self.zones), bool)
        if len(taken):
            gap = np.linalg.norm(self.zones[:, None] - taken[None], axis=-1)
            free &= (gap >= cfg.zone_clearance).all(axis=1)
        if not free.any():
            return -1
        others = np.isin(d.phase, AIRBORNE) & (np.arange(self.n) != i)
        if others.any():
            clear = np.linalg.norm(self.zones[:, None] - pos[others][None, :, :2], axis=-1).min(1)
        else:
            clear = np.zeros(len(self.zones))
        travel = np.linalg.norm(self.zones - pos[i, :2], axis=-1)
        score = np.where(free, clear - cfg.travel_weight * travel, -np.inf)
        return int(np.argmax(score))

    def _yaw_of(self, i: int) -> float:
        """The yaw drone i holds from now on: its last measured yaw."""
        return float(self.drones.last_yaw[i])

    def _toward(self, ref: np.ndarray, target: np.ndarray, speed: float) -> np.ndarray:
        """`ref` moved toward `target` by one tick at `speed`."""
        delta = target - ref
        dist = np.linalg.norm(delta)
        step = speed * DT
        return target.copy() if dist <= step else ref + delta / dist * step

    def _invalid(self, snapshot: Snapshot) -> np.ndarray:
        """Drones whose measurement the mission cannot use, shape (n,)."""
        values = np.concatenate([snapshot.pos, snapshot.vel, snapshot.quat], axis=1)
        norm = np.linalg.norm(snapshot.quat, axis=1)
        return (
            ~np.asarray(snapshot.valid, bool)
            | ~np.isfinite(values).all(axis=1)
            | (np.abs(norm - 1.0) > 1e-3)
        )

    def _enter(self, i: int, phase: Phase, reason: str):
        """Drone i enters `phase`."""
        d = self.drones
        d.phase[i] = phase
        d.since[i] = self.tick
        self._event(i, phase, reason)

    def _event(self, unit: int | None, phase: Phase | None, reason: str):
        self.drones.events.append(Event(self.tick, unit, phase, reason))

    def _names(self, mask: np.ndarray) -> list[str]:
        return [self.agent.spec.ids[i] for i in np.flatnonzero(mask)]


def _wrap(angle: float) -> float:
    """Angle in [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi
