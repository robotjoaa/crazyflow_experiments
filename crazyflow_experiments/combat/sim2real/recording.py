"""Versioned raw run logs for combat sim2real: capture ticks without disk I/O, replay anywhere.

`RunRecorder` buffers every tick of a `Mission` or `CombatAgent` run in memory as plain numpy
arrays and writes a single self-contained `.npz` file on `save()` or context exit. The file holds
the run manifest, the unit/arena spec, the lifecycle events, every snapshot, setpoint, combat
state and optional hardware diagnostics, so a recorded flight can be replayed deterministically
through `ReplayBackend` or rendered offline in `RerunViewer`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from crazyflow_experiments.combat.game.contract import GAME_FREQ
from crazyflow_experiments.combat.sim2real.lifecycle import Event, Mission, MissionStep, Phase
from crazyflow_experiments.combat.sim2real.types import Snapshot, TickResult

if TYPE_CHECKING:
    from collections.abc import Mapping

    from crazyflow_experiments.combat.sim2real.agent import CombatAgent

RECORDING_FORMAT = "combat_sim2real_log"
RECORDING_VERSION = 1


@dataclass(frozen=True)
class TickFrame:
    """Normalized per-tick data extracted from either a `MissionStep` or a `TickResult`.

    Attributes:
        tick: Zero-based tick index within the recorded run.
        seq: Snapshot sequence number.
        t: Monotonic elapsed time in seconds (`tick / GAME_FREQ` if the snapshot carries no clock).
        pos: Measured positions, shape (n, 3).
        vel: Measured velocities, shape (n, 3).
        quat: Measured attitudes, scalar-last xyzw, shape (n, 4).
        valid: Sensor validity mask, shape (n,).
        setpoint: Commanded full-state setpoints, shape (n, 16).
        phases: Lifecycle phase IDs (`Phase` int values), or -1 when recording an agent directly.
        zones: Assigned exit zone indices, or -1 for none.
        alive: Combat alive mask, shape (n,).
        hp: Current hit points, shape (n,).
        cooldown: Remaining laser cooldown in s, shape (n,).
        target: Current attack target index per unit, -1 for none.
        fired: Units that actually discharged a laser in this tick, shape (n,).
        fired_target: Target index of each laser fired in this tick, -1 if not fired.
        orca_vel: ORCA3D collision-free velocities, shape (n, 3), zeros outside active combat.
        pref_vel: Preferred velocities before ORCA3D, shape (n, 3), zeros outside active combat.
        crashed: Combat contact crash flags of this tick, shape (n,).
        decision_index: Decision index if a decision happened this tick, else -1.
        actions: Ally discrete actions on decision ticks, shape (a,), else -1.
        reward: Decision reward on decision boundaries, else NaN.
        outcome: Episode outcome (`won`, `lost`, `draw`) when the game finishes, else None.
        aborted: Mission abort reason if aborted, else None.
        events: Lifecycle events emitted during this tick.
        diagnostics: Optional scalar or per-drone numeric telemetry from the caller.
    """

    tick: int
    seq: int
    t: float
    pos: np.ndarray
    vel: np.ndarray
    quat: np.ndarray
    valid: np.ndarray
    setpoint: np.ndarray
    phases: np.ndarray
    zones: np.ndarray
    alive: np.ndarray
    hp: np.ndarray
    cooldown: np.ndarray
    target: np.ndarray
    fired: np.ndarray
    fired_target: np.ndarray
    orca_vel: np.ndarray
    pref_vel: np.ndarray
    crashed: np.ndarray
    decision_index: int
    actions: np.ndarray
    reward: float
    outcome: str | None
    aborted: str | None
    events: tuple[Event, ...]
    diagnostics: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class Recording:
    """A loaded or finalized combat sim2real log, ready for deterministic replay or visualization.

    Attributes:
        format: Format identifier (`combat_sim2real_log`).
        version: Schema version integer.
        manifest: Run manifest (code revision, checkpoint/map hashes, game options, packages).
        spec: Serialized `AgentSpec` dictionary (map, arena, units, rates).
        events: Lifecycle events recorded across the run.
        outcome: Episode outcome (`won`, `lost`, `draw`) or None.
        aborted: Mission abort reason or None.
        seq: Snapshot sequence numbers, shape (T,).
        t: Timestamps in seconds, shape (T,).
        pos: Measured positions, shape (T, n, 3).
        vel: Measured velocities, shape (T, n, 3).
        quat: Measured attitudes xyzw, shape (T, n, 4).
        valid: Sensor validity flags, shape (T, n).
        setpoint: Commanded setpoints, shape (T, n, 16).
        phases: Lifecycle phase ints, shape (T, n), -1 when recorded without `Mission`.
        zones: Assigned exit zone indices, shape (T, n), -1 when none.
        alive: Combat alive mask, shape (T, n).
        hp: Hit points, shape (T, n).
        cooldown: Remaining cooldowns, shape (T, n).
        target: Current target indices, shape (T, n).
        fired: Laser fire flags, shape (T, n).
        fired_target: Laser target indices, shape (T, n).
        orca_vel: ORCA velocities, shape (T, n, 3).
        pref_vel: Preferred velocities, shape (T, n, 3).
        crashed: Combat crash flags, shape (T, n).
        decision_index: Decision index per tick, shape (T,), -1 between decisions.
        actions: Ally actions per tick, shape (T, a), -1 between decisions.
        reward: Decision reward per tick, shape (T,), NaN between decisions.
        diagnostics: Optional caller diagnostics keyed by metric name.
    """

    format: str
    version: int
    manifest: dict
    spec: dict
    events: tuple[Event, ...]
    outcome: str | None
    aborted: str | None
    seq: np.ndarray
    t: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    quat: np.ndarray
    valid: np.ndarray
    setpoint: np.ndarray
    phases: np.ndarray
    zones: np.ndarray
    alive: np.ndarray
    hp: np.ndarray
    cooldown: np.ndarray
    target: np.ndarray
    fired: np.ndarray
    fired_target: np.ndarray
    orca_vel: np.ndarray
    pref_vel: np.ndarray
    crashed: np.ndarray
    decision_index: np.ndarray
    actions: np.ndarray
    reward: np.ndarray
    diagnostics: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_ticks(self) -> int:
        """Number of ticks stored in the recording."""
        return int(len(self.t))

    @property
    def n_units(self) -> int:
        """Number of drones in the recorded scenario."""
        return len(self.spec["units"])

    def snapshot_at(self, index: int) -> Snapshot:
        """Reconstruct the `Snapshot` of tick `index`."""
        return Snapshot(
            seq=int(self.seq[index]),
            t=float(self.t[index]),
            pos=self.pos[index].copy(),
            vel=self.vel[index].copy(),
            quat=self.quat[index].copy(),
            valid=self.valid[index].copy(),
        )

    def frame_at(self, index: int) -> TickFrame:
        """Reconstruct the `TickFrame` of tick `index`."""
        tick_events = tuple(e for e in self.events if e.tick == index)
        diag = {k: v[index].copy() for k, v in self.diagnostics.items()}
        return TickFrame(
            tick=index,
            seq=int(self.seq[index]),
            t=float(self.t[index]),
            pos=self.pos[index].copy(),
            vel=self.vel[index].copy(),
            quat=self.quat[index].copy(),
            valid=self.valid[index].copy(),
            setpoint=self.setpoint[index].copy(),
            phases=self.phases[index].copy(),
            zones=self.zones[index].copy(),
            alive=self.alive[index].copy(),
            hp=self.hp[index].copy(),
            cooldown=self.cooldown[index].copy(),
            target=self.target[index].copy(),
            fired=self.fired[index].copy(),
            fired_target=self.fired_target[index].copy(),
            orca_vel=self.orca_vel[index].copy(),
            pref_vel=self.pref_vel[index].copy(),
            crashed=self.crashed[index].copy(),
            decision_index=int(self.decision_index[index]),
            actions=self.actions[index].copy(),
            reward=float(self.reward[index]),
            outcome=self.outcome if index == self.n_ticks - 1 else None,
            aborted=self.aborted if index == self.n_ticks - 1 else None,
            events=tick_events,
            diagnostics=diag,
        )


def resolve_target(target: Mission | CombatAgent) -> tuple[CombatAgent, Mission | None]:
    """Return `(agent, mission)` from either a `Mission` or a bare `CombatAgent`."""
    if isinstance(target, Mission):
        return target.agent, target
    return target, None


def serialize_spec(agent: CombatAgent) -> dict:
    """Serialize `agent.spec` and map geometry to plain JSON-compatible primitives."""
    spec = agent.spec
    m = agent.game.map
    return {
        "map": spec.map,
        "arena": [list(spec.arena[0]), list(spec.arena[1])],
        "game_freq": spec.game_freq,
        "ticks_per_step": spec.ticks_per_step,
        "obs_size": spec.obs_size,
        "n_actions": spec.n_actions,
        "api_version": spec.api_version,
        "units": [
            {
                "index": u.index,
                "id": u.id,
                "faction": u.faction,
                "hp": u.hp,
                "attack_range": u.attack_range,
                "speed": u.speed,
                "radius": float(m.radius[u.index]),
                "start_pos": list(u.start_pos),
                "start_yaw": u.start_yaw,
            }
            for u in spec.units
        ],
        "attack_point": np.asarray(m.attack_point, np.float64).tolist(),
        "obstacles": [
            {
                "pos": [float(x) for x in box["pos"]],
                "ori": [float(x) for x in box["ori"]],
                "size": [float(x) for x in box["size"]],
                **(
                    {"rgba": [float(x) for x in box["rgba"]]}
                    if "rgba" in box and box["rgba"] is not None
                    else {}
                ),
            }
            for box in m.render_obs
        ],
    }


def extract_frame(
    agent: CombatAgent,
    mission: Mission | None,
    tick: int,
    snapshot: Snapshot,
    output: MissionStep | TickResult,
    diagnostics: Mapping[str, object] | None = None,
) -> TickFrame:
    """Extract a copied, immutable `TickFrame` from one tick's inputs and outputs.

    Args:
        agent: The `CombatAgent` owning the game state.
        mission: The wrapping `Mission`, or None when stepping `agent` directly.
        tick: Zero-based tick counter of the recorder or viewer.
        snapshot: The `Snapshot` fed to `step`.
        output: The `MissionStep` or `TickResult` returned by `step`.
        diagnostics: Optional numeric telemetry dictionary (scalars or arrays).
    """
    n = agent.game.n_units
    a = agent.game.num_allies
    if isinstance(output, MissionStep):
        result = output.result
        setpoint = np.asarray(output.setpoint, np.float32).copy()
        phases = np.array([int(p) for p in output.phases], dtype=np.int8)
        zones = (
            np.asarray(mission.drones.zone, np.int16).copy()
            if mission is not None and mission.drones is not None
            else np.full(n, -1, dtype=np.int16)
        )
        events = output.events
        aborted = output.aborted
    elif isinstance(output, TickResult):
        result = output
        setpoint = np.asarray(output.setpoint, np.float32).copy()
        phases = np.full(n, -1, dtype=np.int8)
        zones = np.full(n, -1, dtype=np.int16)
        events = ()
        aborted = None
    else:
        raise TypeError(f"Expected MissionStep or TickResult, got {type(output).__name__}")

    max_hp = np.array([u.hp for u in agent.spec.units], dtype=np.float32)
    if result is not None:
        info = result.info
        alive = np.asarray(result.alive, bool).copy()
        hp = (
            np.asarray(info["hp"], np.float32).copy()
            if "hp" in info
            else (
                np.asarray(agent.state.hp, np.float32).copy()
                if agent.state is not None
                else np.where(alive, max_hp, 0.0)
            )
        )
        cooldown = (
            np.asarray(info["cooldown"], np.float32).copy()
            if "cooldown" in info
            else np.zeros(n, np.float32)
        )
        target = (
            np.asarray(info["target"], np.int16).copy()
            if "target" in info
            else np.full(n, -1, np.int16)
        )
        fired = (
            np.asarray(info["fired"], bool).copy() if "fired" in info else np.zeros(n, dtype=bool)
        )
        fired_target = (
            np.asarray(info["fired_target"], np.int16).copy()
            if "fired_target" in info
            else np.full(n, -1, np.int16)
        )
        orca_vel = (
            np.asarray(result.orca_vel, np.float32).copy()
            if result.orca_vel is not None
            else np.zeros((n, 3), np.float32)
        )
        pref_vel = (
            np.asarray(info["pref_vel"], np.float32).copy()
            if "pref_vel" in info
            else np.zeros((n, 3), np.float32)
        )
        crashed = (
            np.asarray(info["crashed"], bool).copy()
            if "crashed" in info
            else np.zeros(n, dtype=bool)
        )
        if result.decision is not None:
            decision_index = int(result.decision.index)
            actions = np.asarray(result.decision.actions, np.int32).copy()
        else:
            decision_index = -1
            actions = np.full(a, -1, dtype=np.int32)
        reward = float("nan") if result.reward is None else float(result.reward)
        outcome = result.outcome
    else:
        if agent.state is not None:
            alive = np.asarray(agent.state.alive, bool).copy()
            hp = np.asarray(agent.state.hp, np.float32).copy()
            cooldown = np.asarray(agent.state.cooldown, np.float32).copy()
            target = np.asarray(agent.state.target, np.int16).copy()
        else:
            alive = np.ones(n, dtype=bool)
            hp = max_hp.copy()
            cooldown = np.zeros(n, np.float32)
            target = np.full(n, -1, np.int16)
        fired = np.zeros(n, dtype=bool)
        fired_target = np.full(n, -1, np.int16)
        orca_vel = np.zeros((n, 3), np.float32)
        pref_vel = np.zeros((n, 3), np.float32)
        crashed = phases == int(Phase.CRASHED)
        decision_index = -1
        actions = np.full(a, -1, dtype=np.int32)
        reward = float("nan")
        outcome = None

    seq = tick if snapshot.seq is None else int(snapshot.seq)
    t = tick / GAME_FREQ if snapshot.t is None else float(snapshot.t)
    diag = (
        {}
        if diagnostics is None
        else {str(k): np.asarray(v, np.float32).copy() for k, v in diagnostics.items()}
    )
    return TickFrame(
        tick=tick,
        seq=seq,
        t=t,
        pos=np.asarray(snapshot.pos, np.float32).copy(),
        vel=np.asarray(snapshot.vel, np.float32).copy(),
        quat=np.asarray(snapshot.quat, np.float32).copy(),
        valid=np.asarray(snapshot.valid, bool).copy(),
        setpoint=setpoint,
        phases=phases,
        zones=zones,
        alive=alive,
        hp=hp,
        cooldown=cooldown,
        target=target,
        fired=fired,
        fired_target=fired_target,
        orca_vel=orca_vel,
        pref_vel=pref_vel,
        crashed=crashed,
        decision_index=decision_index,
        actions=actions,
        reward=reward,
        outcome=outcome,
        aborted=aborted,
        events=events,
        diagnostics=diag,
    )


class RunRecorder:
    """In-memory raw tick recorder for a `Mission` or `CombatAgent`, flushed to `.npz` on save."""

    def __init__(self, target: Mission | CombatAgent, path: Path | str | None = None):
        """Prepare a recorder for one run.

        Args:
            target: The `Mission` or `CombatAgent` whose ticks are recorded.
            path: Optional output `.npz` path written automatically on `close()` / context exit.
        """
        self.agent, self.mission = resolve_target(target)
        self.path = None if path is None else Path(path)
        self._frames: list[TickFrame] = []
        self._events: list[Event] = []
        self._outcome: str | None = None
        self._aborted: str | None = None
        self._saved = False

    def __enter__(self) -> RunRecorder:
        """Enter context manager."""
        return self

    def __exit__(self, *_: object) -> None:
        """Save on context exit when an output path was configured."""
        self.close()

    @property
    def n_ticks(self) -> int:
        """Number of ticks recorded so far."""
        return len(self._frames)

    def record(
        self,
        snapshot: Snapshot,
        output: MissionStep | TickResult,
        diagnostics: Mapping[str, object] | None = None,
    ) -> TickFrame:
        """Capture one tick without performing any disk I/O."""
        frame = extract_frame(
            self.agent, self.mission, len(self._frames), snapshot, output, diagnostics
        )
        self.record_frame(frame)
        return frame

    def record_frame(self, frame: TickFrame) -> None:
        """Append an already-extracted `TickFrame`."""
        self._frames.append(frame)
        self._events.extend(frame.events)
        if frame.outcome is not None:
            self._outcome = frame.outcome
        if frame.aborted is not None:
            self._aborted = frame.aborted

    def to_recording(self) -> Recording:
        """Stack buffered frames into an immutable `Recording`."""
        n = self.agent.game.n_units
        a = self.agent.game.num_allies
        frames = self._frames
        spec = serialize_spec(self.agent)
        if self.mission is not None:
            spec["geofence"] = [
                np.asarray(self.mission.geofence[0], np.float64).tolist(),
                np.asarray(self.mission.geofence[1], np.float64).tolist(),
            ]
            spec["exit_zones"] = np.asarray(self.mission.zones, np.float64).tolist()
        manifest = getattr(self.agent, "manifest", {})
        if not frames:
            return Recording(
                format=RECORDING_FORMAT,
                version=RECORDING_VERSION,
                manifest=dict(manifest),
                spec=spec,
                events=tuple(self._events),
                outcome=self._outcome,
                aborted=self._aborted,
                seq=np.zeros((0,), np.int64),
                t=np.zeros((0,), np.float64),
                pos=np.zeros((0, n, 3), np.float32),
                vel=np.zeros((0, n, 3), np.float32),
                quat=np.zeros((0, n, 4), np.float32),
                valid=np.zeros((0, n), bool),
                setpoint=np.zeros((0, n, 16), np.float32),
                phases=np.zeros((0, n), np.int8),
                zones=np.zeros((0, n), np.int16),
                alive=np.zeros((0, n), bool),
                hp=np.zeros((0, n), np.float32),
                cooldown=np.zeros((0, n), np.float32),
                target=np.zeros((0, n), np.int16),
                fired=np.zeros((0, n), bool),
                fired_target=np.zeros((0, n), np.int16),
                orca_vel=np.zeros((0, n, 3), np.float32),
                pref_vel=np.zeros((0, n, 3), np.float32),
                crashed=np.zeros((0, n), bool),
                decision_index=np.zeros((0,), np.int32),
                actions=np.zeros((0, a), np.int32),
                reward=np.zeros((0,), np.float32),
                diagnostics={},
            )

        diag_keys = sorted({k for f in frames for k in f.diagnostics})
        diagnostics: dict[str, np.ndarray] = {}
        for k in diag_keys:
            sample = next(f.diagnostics[k] for f in frames if k in f.diagnostics)
            arr = np.full((len(frames), *sample.shape), np.nan, dtype=np.float32)
            for i, f in enumerate(frames):
                if k in f.diagnostics:
                    arr[i] = f.diagnostics[k]
            diagnostics[k] = arr

        return Recording(
            format=RECORDING_FORMAT,
            version=RECORDING_VERSION,
            manifest=dict(manifest),
            spec=spec,
            events=tuple(self._events),
            outcome=self._outcome,
            aborted=self._aborted,
            seq=np.array([f.seq for f in frames], np.int64),
            t=np.array([f.t for f in frames], np.float64),
            pos=np.stack([f.pos for f in frames]),
            vel=np.stack([f.vel for f in frames]),
            quat=np.stack([f.quat for f in frames]),
            valid=np.stack([f.valid for f in frames]),
            setpoint=np.stack([f.setpoint for f in frames]),
            phases=np.stack([f.phases for f in frames]),
            zones=np.stack([f.zones for f in frames]),
            alive=np.stack([f.alive for f in frames]),
            hp=np.stack([f.hp for f in frames]),
            cooldown=np.stack([f.cooldown for f in frames]),
            target=np.stack([f.target for f in frames]),
            fired=np.stack([f.fired for f in frames]),
            fired_target=np.stack([f.fired_target for f in frames]),
            orca_vel=np.stack([f.orca_vel for f in frames]),
            pref_vel=np.stack([f.pref_vel for f in frames]),
            crashed=np.stack([f.crashed for f in frames]),
            decision_index=np.array([f.decision_index for f in frames], np.int32),
            actions=np.stack([f.actions for f in frames]),
            reward=np.array([f.reward for f in frames], np.float32),
            diagnostics=diagnostics,
        )

    def save(self, path: Path | str | None = None) -> Path:
        """Write the recorded run to a self-contained `.npz` archive."""
        out = self.path if path is None else Path(path)
        if out is None:
            raise ValueError("No output path given to RunRecorder.save()")
        if out.suffix != ".npz":
            out = out.with_suffix(".npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        rec = self.to_recording()
        events_payload = [
            {
                "tick": int(e.tick),
                "unit": None if e.unit is None else int(e.unit),
                "phase": None if e.phase is None else int(e.phase),
                "reason": str(e.reason),
            }
            for e in rec.events
        ]
        meta = {
            "format": rec.format,
            "version": rec.version,
            "outcome": rec.outcome,
            "aborted": rec.aborted,
        }
        arrays: dict[str, np.ndarray] = {
            "meta_json": np.array(json.dumps(meta)),
            "manifest_json": np.array(json.dumps(rec.manifest)),
            "spec_json": np.array(json.dumps(rec.spec)),
            "events_json": np.array(json.dumps(events_payload)),
            "seq": rec.seq,
            "t": rec.t,
            "pos": rec.pos,
            "vel": rec.vel,
            "quat": rec.quat,
            "valid": rec.valid,
            "setpoint": rec.setpoint,
            "phases": rec.phases,
            "zones": rec.zones,
            "alive": rec.alive,
            "hp": rec.hp,
            "cooldown": rec.cooldown,
            "target": rec.target,
            "fired": rec.fired,
            "fired_target": rec.fired_target,
            "orca_vel": rec.orca_vel,
            "pref_vel": rec.pref_vel,
            "crashed": rec.crashed,
            "decision_index": rec.decision_index,
            "actions": rec.actions,
            "reward": rec.reward,
        }
        for k, v in rec.diagnostics.items():
            arrays[f"diag/{k}"] = v
        np.savez_compressed(out, **arrays)
        self._saved = True
        return out

    def close(self) -> Path | None:
        """Save once if a path was provided and the recording has not been saved yet."""
        if self.path is not None and not self._saved:
            return self.save(self.path)
        return None


def load_recording(path: Path | str) -> Recording:
    """Load and validate a `.npz` run recording written by `RunRecorder`."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"]))
        if meta.get("format") != RECORDING_FORMAT:
            raise ValueError(f"{path}: unexpected recording format {meta.get('format')!r}")
        if meta.get("version") != RECORDING_VERSION:
            raise ValueError(
                f"{path}: unsupported recording version {meta.get('version')!r}, "
                f"expected {RECORDING_VERSION}"
            )
        manifest = json.loads(str(data["manifest_json"]))
        spec = json.loads(str(data["spec_json"]))
        events = tuple(
            Event(
                tick=int(e["tick"]),
                unit=None if e["unit"] is None else int(e["unit"]),
                phase=None if e["phase"] is None else Phase(int(e["phase"])),
                reason=str(e["reason"]),
            )
            for e in json.loads(str(data["events_json"]))
        )
        diagnostics = {
            k.removeprefix("diag/"): data[k] for k in data.files if k.startswith("diag/")
        }
        return Recording(
            format=meta["format"],
            version=int(meta["version"]),
            manifest=manifest,
            spec=spec,
            events=events,
            outcome=meta["outcome"],
            aborted=meta["aborted"],
            seq=data["seq"],
            t=data["t"],
            pos=data["pos"],
            vel=data["vel"],
            quat=data["quat"],
            valid=data["valid"],
            setpoint=data["setpoint"],
            phases=data["phases"],
            zones=data["zones"],
            alive=data["alive"],
            hp=data["hp"],
            cooldown=data["cooldown"],
            target=data["target"],
            fired=data["fired"],
            fired_target=data["fired_target"],
            orca_vel=data["orca_vel"],
            pref_vel=data["pref_vel"],
            crashed=data["crashed"],
            decision_index=data["decision_index"],
            actions=data["actions"],
            reward=data["reward"],
            diagnostics=diagnostics,
        )
