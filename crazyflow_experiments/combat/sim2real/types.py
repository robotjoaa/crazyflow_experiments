"""What crosses the boundary between the combat agent and the drones, real or simulated.

Plain numpy, SI units, one right-handed world frame, scalar-last quaternions, units in game order
(allies first). A backend turns its sensors into a `Snapshot`, the agent answers with a
`TickResult`, and the backend flies its setpoints for one tick.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SETPOINT_LAYOUT = (
    "x, y, z (m), vx, vy, vz (m/s), ax, ay, az (m/s^2), qx, qy, qz, qw (attitude, scalar-last), "
    "wx, wy, wz (body rates, rad/s)"
)
FRAMES = (
    "One right-handed world frame, z up, the map's frame: metres, seconds, radians. Quaternions are "
    "scalar-last (x, y, z, w). Units are in game order, allies first, see `AgentSpec.units`."
)


@dataclass(frozen=True)
class Snapshot:
    """One coherent measurement of every unit's drone, the input of one tick.

    Attributes:
        seq: Monotonically increasing number of the snapshot.
        t: Local monotonic time the snapshot was assembled at, s.
        pos: Positions, shape (n, 3), m. From motion capture on hardware.
        vel: Velocities, shape (n, 3), m/s. From the onboard estimate on hardware.
        quat: Attitudes, scalar-last quaternions, shape (n, 4). From the onboard estimate.
        valid: Whether each drone's measurement is fresh and complete, shape (n,).
    """

    seq: int | None
    t: float | None
    pos: np.ndarray
    vel: np.ndarray
    quat: np.ndarray
    valid: np.ndarray

    @classmethod
    def from_arrays(
        cls,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        valid: np.ndarray | None = None,
        t: float | None = None,
        seq: int | None = None,
    ) -> Snapshot:
        """A snapshot from plain arrays in game order, every drone valid unless said otherwise.

        Args:
            pos: Positions, shape (n, 3), m.
            vel: Velocities, shape (n, 3), m/s.
            quat: Attitudes, scalar-last quaternions, shape (n, 4).
            valid: Whether each drone's measurement is fresh, shape (n,), all True if None.
            t: Time of the measurement, s, None if the caller keeps no clock.
            seq: Sequence number, None to let the agent number the snapshots.
        """
        pos, vel, quat = (np.asarray(x, np.float32) for x in (pos, vel, quat))
        valid = np.ones(len(pos), bool) if valid is None else np.asarray(valid, bool)
        return cls(seq=seq, t=t, pos=pos, vel=vel, quat=quat, valid=valid)


@dataclass(frozen=True)
class StartPoses:
    """Where the units start an episode, as smaclike's units hold it after a reset.

    Attributes:
        unit_pos: Start position of every unit, shape (n, 3).
        unit_heading: `[roll, pitch]` of each start attitude, the heading smaclike's agents hold
            after a reset (a quirk of the original), shape (n, 2).
        attack_point: Point each enemy attack-moves to, shape (e, 3).
    """

    unit_pos: np.ndarray
    unit_heading: np.ndarray
    attack_point: np.ndarray


@dataclass(frozen=True)
class DecisionRecord:
    """What the agent decided at a decision tick.

    Attributes:
        index: Decision index in the episode.
        obs: Observations of the allies, shape (a, obs_size).
        avail: Their action masks, shape (a, n_actions).
        actions: The allies' actions, shape (a,).
    """

    index: int
    obs: np.ndarray
    avail: np.ndarray
    actions: np.ndarray


@dataclass(frozen=True)
class TickResult:
    """The agent's answer to one snapshot.

    Attributes:
        seq: The snapshot it answers.
        setpoint: Full state setpoint of every drone for the tick, shape (n, 16): position,
            velocity, acceleration, scalar-last attitude quaternion and body rates, SI units.
        alive: Units still in the fight after the tick, shape (n,). The others leave it, which
            a simulated backend parks and a real one retires.
        frozen: The fight is over within the decision: the state no longer changes, and the drones
            hold where they are.
        done: The episode ended at this tick's decision boundary; no setpoint was computed.
        outcome: `won`, `lost` or `draw` once done, else None.
        reward: Shared reward of the decision that ended at this tick, None between decisions.
        decision: What was decided at this tick, None between decisions.
        orca_vel: The collision-free velocities, shape (n, 3).
        shots: Units that attacked in the tick, shape (n,).
        info: Further outputs of the game for recording.
    """

    seq: int
    setpoint: np.ndarray
    alive: np.ndarray
    frozen: bool = False
    done: bool = False
    outcome: str | None = None
    reward: float | None = None
    decision: DecisionRecord | None = None
    orca_vel: np.ndarray | None = None
    shots: np.ndarray | None = None
    info: dict = field(default_factory=dict)


@dataclass(frozen=True)
class UnitSpec:
    """One unit of the game and the drone that plays it.

    Attributes:
        index: Row of the unit in every array, allies first.
        id: The caller's name of the drone, its index if none was given.
        faction: `ally` or `enemy`.
        hp: Hit points at the start.
        attack_range: Laser range, m.
        speed: Speed of its commands, m/s.
        start_pos: Start position of the map, m.
        start_yaw: Start yaw of the map, rad.
    """

    index: int
    id: str
    faction: str
    hp: float
    attack_range: float
    speed: float
    start_pos: tuple[float, float, float]
    start_yaw: float


@dataclass(frozen=True)
class AgentSpec:
    """Everything a caller needs to feed an agent and use its answers.

    Attributes:
        map: Name of the map.
        arena: Lower and upper corners of the arena box, m.
        units: The units in game order.
        game_freq: Ticks per second, the rate `step` is to be called at.
        ticks_per_step: Ticks per decision of the policy.
        obs_size: Length of one ally's observation.
        n_actions: Actions of one ally.
        setpoint_layout: The 16 columns of a setpoint.
        frames: Frames, units and conventions of every array.
        api_version: Version of this interface.
    """

    map: str
    arena: tuple[tuple[float, float, float], tuple[float, float, float]]
    units: tuple[UnitSpec, ...]
    game_freq: int
    ticks_per_step: int
    obs_size: int
    n_actions: int
    setpoint_layout: str = SETPOINT_LAYOUT
    frames: str = FRAMES
    api_version: str = ""

    @property
    def ids(self) -> tuple[str, ...]:
        """The drone names in game order."""
        return tuple(u.id for u in self.units)
