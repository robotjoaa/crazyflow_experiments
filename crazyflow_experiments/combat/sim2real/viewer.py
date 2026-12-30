"""Real-time Rerun visualizer replacing RViz for combat sim2real flights and offline replays.

`RerunViewer` runs Rerun SDK logging on a dedicated background consumer thread fed by a bounded
queue, so calling `viewer.log(snapshot, step, diagnostics=...)` inside a 30 Hz flight loop never
blocks on visualization or disk I/O. It works with either a `Mission` (`MissionStep`), a bare
`CombatAgent` (`TickResult`), or an offline `Recording` (`.npz` log from `RunRecorder`).

Modes:
    - `live`: spawns a local Rerun viewer and streams to it (and to `record` `.rrd` if given).
    - `connect`: streams to an existing/remote Rerun viewer at `addr` (e.g. `192.168.0.10:9876`).
    - `serve`: hosts a gRPC relay server on `bind_ip:port` for remote Rerun viewers.
    - `off`: disables live viewing and writes only to `record` (`.rrd`) and/or `raw_record` (`.npz`).

Command-line offline replay of a saved `.npz` recording:
    pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat-deploy \
        python -m crazyflow_experiments.combat.sim2real.viewer path/to/run.npz --viewer live
"""

from __future__ import annotations

import argparse
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from crazyflow_experiments.combat.game.contract import GAME_FREQ
from crazyflow_experiments.combat.sim2real.lifecycle import AIRBORNE, Mission, MissionStep, Phase
from crazyflow_experiments.combat.sim2real.recording import (
    Recording,
    RunRecorder,
    TickFrame,
    extract_frame,
    load_recording,
    resolve_target,
    serialize_spec,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from crazyflow_experiments.combat.sim2real.agent import CombatAgent
    from crazyflow_experiments.combat.sim2real.types import Snapshot, TickResult

VIEWER_MODES = ("live", "connect", "serve", "off")
LASER_TTL = 0.6  # Seconds a fired laser remains visible in the 3D scene
LASER_OFFSET = np.array([0.1, 0.0, 0.0], dtype=np.float64)
DRONE_HALF_EXTENTS = np.array([0.061, 0.061, 0.0135], dtype=np.float64)

# RGBA (0-255) palette matching combat/render.py for consistent team recognition
ALLY_PALETTE = ((64, 105, 224, 255), (0, 191, 255, 255), (115, 76, 230, 255))
ENEMY_PALETTE = ((230, 26, 26, 255), (255, 140, 0, 255), (217, 51, 153, 255))
ALLY_LASER_RGBA = (0, 255, 255, 255)
ENEMY_LASER_RGBA = (252, 160, 200, 255)
DEAD_RGBA = (135, 135, 135, 140)
INVALID_RGBA = (255, 230, 0, 255)
ARENA_EDGE_RGBA = (160, 160, 170, 180)
GRID_RGBA = (90, 95, 105, 70)
GEOFENCE_RGBA = (255, 145, 40, 200)
SOLID_OBS_RGBA = (120, 130, 145, 220)
VIRTUAL_OBS_RGBA = (0, 215, 255, 95)
ZONE_FREE_RGBA = (110, 170, 130, 150)
ZONE_TAKEN_RGBA = (255, 190, 40, 255)
PAD_RGBA = (190, 195, 205, 200)
SETPOINT_RGBA = (70, 240, 140, 220)
MEAS_VEL_RGBA = (240, 240, 245, 200)
ORCA_VEL_RGBA = (50, 235, 150, 230)
TARGET_LINE_ALPHA = 110


@dataclass(frozen=True)
class _SceneSpec:
    """Static scene description shared across live runs and offline replays."""

    map_name: str
    arena_low: np.ndarray
    arena_high: np.ndarray
    geofence_low: np.ndarray
    geofence_high: np.ndarray
    units: tuple[dict, ...]
    attack_point: np.ndarray
    obstacles: tuple[dict, ...]
    exit_zones: np.ndarray | None
    game_freq: int
    n_allies: int
    obs_centers: np.ndarray
    obs_rot_t: np.ndarray  # World-to-box rotation matrices, shape (m, 3, 3)
    obs_half_sizes: np.ndarray


def _quat_to_rot(quat: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix from a scalar-last xyzw quaternion in pure NumPy."""
    x, y, z, w = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    s = 2.0 / max(x * x + y * y + z * z + w * w, 1e-12)
    xs, ys, zs = x * s, y * s, z * s
    wx, wy, wz = w * xs, w * ys, w * zs
    xx, xy, xz = x * xs, x * ys, x * zs
    yy, yz, zz = y * ys, y * zs, z * zs
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float64,
    )


def _quat_yaw(quat: np.ndarray) -> float:
    """Yaw angle (rad) from a scalar-last xyzw quaternion in pure NumPy."""
    x, y, z, w = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _ray_obb_fraction(
    start: np.ndarray, delta: np.ndarray, center: np.ndarray, rot_t: np.ndarray, half: np.ndarray
) -> float:
    """Smallest hit fraction in (0, 1] of segment `start + t*delta` against an OBB, else 1.0."""
    o = rot_t @ (start - center)
    d = rot_t @ delta
    if np.all(np.abs(o) <= half):  # Ray starts inside the shape: ignore as pybullet does
        return 1.0
    t_min, t_max = 0.0, 1.0
    for axis in range(3):
        if abs(d[axis]) < 1e-12:
            if abs(o[axis]) > half[axis]:
                return 1.0
        else:
            inv = 1.0 / d[axis]
            t0 = (-half[axis] - o[axis]) * inv
            t1 = (half[axis] - o[axis]) * inv
            if t0 > t1:
                t0, t1 = t1, t0
            t_min = max(t_min, t0)
            t_max = min(t_max, t1)
            if t_min > t_max:
                return 1.0
    return t_min if 0.0 < t_min <= 1.0 else 1.0


def _scene_from_spec(spec: dict) -> _SceneSpec:
    """Build a `_SceneSpec` from a serialized spec dictionary."""
    arena_low = np.asarray(spec["arena"][0], np.float64)
    arena_high = np.asarray(spec["arena"][1], np.float64)
    if "geofence" in spec:
        geo_low = np.asarray(spec["geofence"][0], np.float64)
        geo_high = np.asarray(spec["geofence"][1], np.float64)
    else:
        geo_low, geo_high = arena_low, arena_high
    units = tuple(spec["units"])
    n_allies = sum(1 for u in units if u["faction"] == "ally")
    obstacles = tuple(spec.get("obstacles", ()))
    attack_point = np.asarray(spec.get("attack_point", ()), np.float64).reshape(-1, 3)
    exit_zones = (
        np.asarray(spec["exit_zones"], np.float64).reshape(-1, 2) if "exit_zones" in spec else None
    )
    if obstacles:
        obs_centers = np.array([b["pos"] for b in obstacles], dtype=np.float64)
        obs_rot_t = np.stack([_quat_to_rot(np.asarray(b["ori"])).T for b in obstacles])
        obs_half_sizes = 0.5 * np.array([b["size"] for b in obstacles], dtype=np.float64)
    else:
        obs_centers = np.zeros((0, 3), dtype=np.float64)
        obs_rot_t = np.zeros((0, 3, 3), dtype=np.float64)
        obs_half_sizes = np.zeros((0, 3), dtype=np.float64)
    return _SceneSpec(
        map_name=str(spec["map"]),
        arena_low=arena_low,
        arena_high=arena_high,
        geofence_low=geo_low,
        geofence_high=geo_high,
        units=units,
        attack_point=attack_point,
        obstacles=obstacles,
        exit_zones=exit_zones,
        game_freq=int(spec.get("game_freq", GAME_FREQ)),
        n_allies=n_allies,
        obs_centers=obs_centers,
        obs_rot_t=obs_rot_t,
        obs_half_sizes=obs_half_sizes,
    )


def _unit_colors(units: tuple[dict, ...]) -> list[tuple[int, int, int, int]]:
    """Assign distinct team RGBA colors (blue for allies, red/orange for enemies)."""
    colors: list[tuple[int, int, int, int]] = []
    ally_idx = enemy_idx = 0
    for u in units:
        if u["faction"] == "ally":
            colors.append(ALLY_PALETTE[ally_idx % len(ALLY_PALETTE)])
            ally_idx += 1
        else:
            colors.append(ENEMY_PALETTE[enemy_idx % len(ENEMY_PALETTE)])
            enemy_idx += 1
    return colors


def _box_wireframe(low: np.ndarray, high: np.ndarray) -> list[np.ndarray]:
    """The 12 edge segments of an axis-aligned 3D box."""
    x0, y0, z0 = low
    x1, y1, z1 = high
    c = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    edges = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    )
    return [np.stack([c[i], c[j]]) for i, j in edges]


def _floor_grid(low: np.ndarray, high: np.ndarray, step: float = 0.5) -> list[np.ndarray]:
    """Floor grid line strips at z=0 with `step` m spacing for 3D depth perception."""
    strips: list[np.ndarray] = []
    xs = np.arange(np.ceil(low[0] / step) * step, high[0] + 1e-6, step)
    ys = np.arange(np.ceil(low[1] / step) * step, high[1] + 1e-6, step)
    for x in xs:
        strips.append(np.array([[x, low[1], 0.0], [x, high[1], 0.0]], dtype=np.float32))
    for y in ys:
        strips.append(np.array([[low[0], y, 0.0], [high[0], y, 0.0]], dtype=np.float32))
    return strips


def _circle_strip(center: np.ndarray, radius: float, segments: int = 24) -> np.ndarray:
    """Closed horizontal circle strip centered at `center` with radius `radius`."""
    angles = np.linspace(0.0, 2.0 * np.pi, segments + 1, dtype=np.float32)
    pts = np.empty((segments + 1, 3), dtype=np.float32)
    pts[:, 0] = center[0] + radius * np.cos(angles)
    pts[:, 1] = center[1] + radius * np.sin(angles)
    pts[:, 2] = center[2]
    return pts


def _normalize_grpc_url(addr: str) -> str:
    """Convert `host:port` to `rerun+http://host:port/relay` unless already a Rerun URL."""
    if addr.startswith(("rerun://", "rerun+http://", "rerun+https://")):
        return addr
    return f"rerun+http://{addr}/relay"


def _build_blueprint(scene: _SceneSpec) -> rrb.Blueprint:
    """Default Rerun layout: 3D arena on the left, HP/separation/diagnostics/events on the right."""
    center = 0.5 * (scene.arena_low + scene.arena_high)
    span = float(np.max(scene.arena_high - scene.arena_low))
    eye_pos = (float(center[0]), float(scene.arena_low[1] - 0.9 * span), float(0.85 * span))
    look_at = (float(center[0]), float(center[1]), float(0.45 * scene.arena_high[2]))
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                origin="/world",
                name=f"Combat Arena ({scene.map_name})",
                eye_controls=rrb.EyeControls3D(
                    position=eye_pos, look_target=look_at, eye_up=(0.0, 0.0, 1.0)
                ),
            ),
            rrb.Vertical(
                rrb.TimeSeriesView(origin="/telemetry/hp", name="Hit Points"),
                rrb.TimeSeriesView(origin="/telemetry/separation", name="Min Separation (m)"),
                rrb.Tabs(
                    rrb.TimeSeriesView(origin="/diagnostics", name="Diagnostics"),
                    rrb.TimeSeriesView(origin="/telemetry/motion", name="Speed & Tracking"),
                ),
                rrb.TextLogView(origin="/events", name="Combat & Lifecycle Events"),
                row_shares=[0.28, 0.24, 0.22, 0.26],
            ),
            column_shares=[0.68, 0.32],
        ),
        collapse_panels=True,
    )


class RerunViewer:
    """Non-blocking real-time Rerun visualizer and optional `.rrd`/`.npz` recorder.

    Call `log(snapshot, step_or_result, diagnostics=...)` once per 30 Hz tick. Frames are copied
    into a bounded deque and serialized to Rerun on a background thread so the flight loop never
    waits on visualization. If the consumer falls behind, the oldest queued frame is dropped and
    `dropped_frames` is incremented.
    """

    def __init__(
        self,
        target: Mission | CombatAgent | Recording,
        *,
        mode: str = "live",
        record: Path | str | None = None,
        raw_record: Path | str | None = None,
        addr: str | None = None,
        bind_ip: str = "127.0.0.1",
        port: int = 9876,
        app_id: str = "crazyflow_combat",
        virtual_obstacles: bool = False,
        trail_ticks: int = 90,
        laser_ttl: float = LASER_TTL,
        max_queue: int = 64,
        block_when_full: bool = False,
    ):
        """Start the Rerun viewer and background logging thread.

        Args:
            target: `Mission`, `CombatAgent`, or `Recording` describing the arena and units.
            mode: One of `live` (spawn local viewer), `connect` (remote viewer at `addr`),
                `serve` (host gRPC relay on `bind_ip:port`), or `off` (file recording only).
            record: Optional `.rrd` path to save the Rerun recording simultaneously.
            raw_record: Optional `.npz` path to also save a versioned raw `RunRecorder` log.
            addr: Remote Rerun viewer address for `mode="connect"`, e.g. `192.168.0.10:9876`.
            bind_ip: Bind address for `mode="serve"`.
            port: gRPC port for `live` and `serve`.
            app_id: Rerun application ID shown in the viewer.
            virtual_obstacles: Render map obstacles as translucent cyan wireframes labeled as
                virtual obstacles (for Stage 2 lab tests with no physical obstacles).
            trail_ticks: Maximum number of recent ticks kept in each drone's 3D trail.
            laser_ttl: Seconds a fired laser beam stays visible in the 3D scene.
            max_queue: Bounded queue length between `log()` and the background worker thread.
            block_when_full: Keep False (default) on real drones so `log()` never blocks the 30 Hz
                control loop (oldest frames drop when full). Set True for unpaced offline
                simulations or replays so zero frames are dropped.
        """
        if mode not in VIEWER_MODES:
            raise ValueError(f"Unknown viewer mode {mode!r}, expected one of {VIEWER_MODES}")
        if mode == "connect" and not addr:
            raise ValueError("mode='connect' requires `addr` (e.g. '127.0.0.1:9876')")
        if max_queue < 1:
            raise ValueError(f"max_queue must be >= 1, got {max_queue}")

        self.mode = mode
        self.record_path = None if record is None else Path(record)
        self.virtual_obstacles = virtual_obstacles
        self.trail_ticks = max(int(trail_ticks), 1)
        self.laser_ttl_ticks = max(int(round(laser_ttl * GAME_FREQ)), 1)
        self.block_when_full = block_when_full
        self._tick = 0
        self._dropped = 0
        self._closed = False

        if isinstance(target, Recording):
            self.agent: CombatAgent | None = None
            self.mission: Mission | None = None
            self._scene = _scene_from_spec(target.spec)
            self._raw_recorder: RunRecorder | None = None
        else:
            self.agent, self.mission = resolve_target(target)
            spec = serialize_spec(self.agent)
            if self.mission is not None:
                spec["geofence"] = [
                    np.asarray(self.mission.geofence[0], np.float64).tolist(),
                    np.asarray(self.mission.geofence[1], np.float64).tolist(),
                ]
                spec["exit_zones"] = np.asarray(self.mission.zones, np.float64).tolist()
            self._scene = _scene_from_spec(spec)
            self._raw_recorder = (
                None if raw_record is None else RunRecorder(target, path=raw_record)
            )

        self._colors = _unit_colors(self._scene.units)
        self._trails: list[deque[np.ndarray]] = [
            deque(maxlen=self.trail_ticks) for _ in self._scene.units
        ]
        # Active lasers: (start (3,), stop (3,), rgba, remaining_ticks)
        self._active_lasers: list[
            tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], int]
        ] = []
        self._prev_hp = np.array([float(u["hp"]) for u in self._scene.units], dtype=np.float32)
        self._prev_alive = np.ones(len(self._scene.units), dtype=bool)
        self._prev_setpoint_pos: np.ndarray | None = None

        self._active_stream = mode != "off" or self.record_path is not None
        self._stream: rr.RecordingStream | None = None
        if self._active_stream:
            self._stream = self._open_stream(app_id, mode, self.record_path, addr, bind_ip, port)
            self._log_static()

        self._queue: deque[TickFrame] = deque(maxlen=max_queue)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = False
        self._worker: threading.Thread | None = None
        if self._active_stream:
            self._worker = threading.Thread(
                target=self._run_worker, name="combat-rerun-viewer", daemon=True
            )
            self._worker.start()

    def __enter__(self) -> RerunViewer:
        """Enter context manager."""
        return self

    def __exit__(self, *_: object) -> None:
        """Flush and close on context exit."""
        self.close()

    @property
    def dropped_frames(self) -> int:
        """Number of visualization frames dropped because the bounded queue filled up."""
        with self._lock:
            return self._dropped

    def log(
        self,
        snapshot: Snapshot,
        output: MissionStep | TickResult,
        diagnostics: Mapping[str, object] | None = None,
    ) -> None:
        """Enqueue one tick for non-blocking Rerun visualization and optional raw recording.

        Args:
            snapshot: The `Snapshot` passed to `Mission.step` or `CombatAgent.step`.
            output: The returned `MissionStep` or `TickResult`.
            diagnostics: Optional numeric telemetry (e.g. `tick_duration_ms`, `pose_age_ms`,
                `battery_v`) to plot under `/diagnostics/`.
        """
        if self._closed:
            raise RuntimeError("RerunViewer is closed")
        if self.agent is None:
            raise RuntimeError("Use log_frame() when RerunViewer was constructed from a Recording")
        frame = extract_frame(self.agent, self.mission, self._tick, snapshot, output, diagnostics)
        self._tick += 1
        if self._raw_recorder is not None:
            self._raw_recorder.record_frame(frame)
        self.log_frame(frame)

    def log_frame(self, frame: TickFrame) -> None:
        """Enqueue a pre-extracted `TickFrame`, dropping oldest unless `block_when_full` is True."""
        if self._closed:
            raise RuntimeError("RerunViewer is closed")
        if not self._active_stream:
            return
        with self._cond:
            if self.block_when_full:
                while len(self._queue) == self._queue.maxlen and not self._stop:
                    self._cond.wait()
            elif len(self._queue) == self._queue.maxlen:
                self._dropped += 1
            self._queue.append(frame)
            self._cond.notify_all()

    def close(self, timeout: float = 5.0) -> None:
        """Drain queued frames, flush the Rerun stream and save any configured raw log."""
        if self._closed:
            return
        self._closed = True
        if self._worker is not None:
            with self._cond:
                self._stop = True
                self._cond.notify()
            self._worker.join(timeout=timeout)
        if self._stream is not None:
            self._stream.flush()
            self._stream.disconnect()
        if self._raw_recorder is not None:
            self._raw_recorder.close()

    # -- Rerun stream & static geometry --------------------------------------------------------

    def _open_stream(
        self,
        app_id: str,
        mode: str,
        record_path: Path | None,
        addr: str | None,
        bind_ip: str,
        port: int,
    ) -> rr.RecordingStream:
        """Create an isolated `RecordingStream` and attach live/file sinks."""
        stream = rr.RecordingStream(app_id, make_default=False)
        blueprint = _build_blueprint(self._scene)
        sinks: list[object] = []
        if record_path is not None:
            if record_path.suffix != ".rrd":
                record_path = record_path.with_suffix(".rrd")
                self.record_path = record_path
            record_path.parent.mkdir(parents=True, exist_ok=True)
            sinks.append(rr.FileSink(str(record_path)))
        if mode == "live":
            if sinks:
                stream.spawn(port=port, connect=False, hide_welcome_screen=True)
                sinks.insert(0, rr.GrpcSink(f"rerun+http://127.0.0.1:{port}/relay"))
                stream.set_sinks(*sinks, default_blueprint=blueprint)
            else:
                stream.spawn(
                    port=port, connect=True, hide_welcome_screen=True, default_blueprint=blueprint
                )
        elif mode == "connect":
            assert addr is not None
            sinks.insert(0, rr.GrpcSink(_normalize_grpc_url(addr)))
            stream.set_sinks(*sinks, default_blueprint=blueprint)
        elif mode == "serve":
            sinks.insert(0, rr.RelayServerSink(bind_ip=bind_ip, port=port))
            stream.set_sinks(*sinks, default_blueprint=blueprint)
        else:  # mode == "off" with record_path
            stream.set_sinks(*sinks, default_blueprint=blueprint)
        return stream

    def _log_static(self) -> None:
        """Log static world geometry, drone meshes/axes and time-series styling once."""
        assert self._stream is not None
        s = self._stream
        sc = self._scene
        s.log("/world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        s.log(
            "/world/arena/bounds",
            rr.LineStrips3D(
                _box_wireframe(sc.arena_low, sc.arena_high), radii=0.008, colors=ARENA_EDGE_RGBA
            ),
            static=True,
        )
        s.log(
            "/world/arena/floor_grid",
            rr.LineStrips3D(
                _floor_grid(sc.arena_low, sc.arena_high, step=0.5), radii=0.003, colors=GRID_RGBA
            ),
            static=True,
        )
        if not (
            np.allclose(sc.geofence_low, sc.arena_low)
            and np.allclose(sc.geofence_high, sc.arena_high)
        ):
            s.log(
                "/world/arena/geofence",
                rr.LineStrips3D(
                    _box_wireframe(sc.geofence_low, sc.geofence_high),
                    radii=0.01,
                    colors=GEOFENCE_RGBA,
                ),
                static=True,
            )

        if sc.obstacles:
            centers = np.array([b["pos"] for b in sc.obstacles], dtype=np.float32)
            sizes = np.array([b["size"] for b in sc.obstacles], dtype=np.float32)
            quats = [rr.Quaternion(xyzw=b["ori"]) for b in sc.obstacles]
            if self.virtual_obstacles:
                colors = [VIRTUAL_OBS_RGBA for _ in sc.obstacles]
                fill = rr.components.FillMode.TransparentFillMajorWireframe
                labels = [f"virtual_obs_{i}" for i in range(len(sc.obstacles))]
            else:
                colors = [
                    tuple(int(round(255 * c)) for c in b["rgba"]) if "rgba" in b else SOLID_OBS_RGBA
                    for b in sc.obstacles
                ]
                fill = rr.components.FillMode.Solid
                labels = [f"obs_{i}" for i in range(len(sc.obstacles))]
            s.log(
                "/world/arena/obstacles",
                rr.Boxes3D(
                    centers=centers,
                    sizes=sizes,
                    quaternions=quats,
                    colors=colors,
                    fill_mode=fill,
                    labels=labels,
                    show_labels=self.virtual_obstacles,
                ),
                static=True,
            )

        pads = np.array(
            [[u["start_pos"][0], u["start_pos"][1], 0.01] for u in sc.units], dtype=np.float32
        )
        s.log(
            "/world/arena/pads",
            rr.Points3D(
                pads,
                radii=0.06,
                colors=PAD_RGBA,
                labels=[f"pad:{u['id']}" for u in sc.units],
                show_labels=False,
            ),
            static=True,
        )
        if len(sc.attack_point):
            s.log(
                "/world/arena/attack_points",
                rr.Points3D(
                    sc.attack_point.astype(np.float32), radii=0.045, colors=ENEMY_PALETTE[0]
                ),
                static=True,
            )
        if sc.exit_zones is not None and len(sc.exit_zones):
            pts = np.column_stack(
                [sc.exit_zones, np.full(len(sc.exit_zones), 0.02, dtype=np.float64)]
            ).astype(np.float32)
            s.log(
                "/world/arena/exit_zones",
                rr.Points3D(pts, radii=0.04, colors=ZONE_FREE_RGBA),
                static=True,
            )

        # Static drone quadrotor body frame & time-series styling per unit
        arm_rot_a = rr.Quaternion(xyzw=(0.0, 0.0, np.sin(np.pi / 8), np.cos(np.pi / 8)))
        arm_rot_b = rr.Quaternion(xyzw=(0.0, 0.0, np.sin(-np.pi / 8), np.cos(-np.pi / 8)))
        for i, u in enumerate(sc.units):
            uid = u["id"]
            color = self._colors[i]
            s.log(
                f"/world/drones/{uid}/body/frame",
                rr.Boxes3D(
                    centers=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -0.012]],
                    sizes=[[0.11, 0.014, 0.014], [0.014, 0.11, 0.014], [0.036, 0.036, 0.008]],
                    quaternions=[arm_rot_a, arm_rot_b, rr.Quaternion(xyzw=(0.0, 0.0, 0.0, 1.0))],
                    colors=[color, color, (240, 240, 250, 255)],
                    fill_mode=rr.components.FillMode.Solid,
                ),
                static=True,
            )
            s.log(f"/world/drones/{uid}/body/axes", rr.TransformAxes3D(0.16), static=True)
            s.log(
                f"/telemetry/hp/{uid}",
                rr.SeriesLines(colors=color, names=f"{uid} ({u['faction']})", widths=2.0),
                static=True,
            )
            s.log(
                f"/telemetry/motion/speed/{uid}",
                rr.SeriesLines(colors=color, names=f"{uid} speed"),
                static=True,
            )
            s.log(
                f"/telemetry/motion/tracking_err/{uid}",
                rr.SeriesLines(colors=color, names=f"{uid} err"),
                static=True,
            )
        s.log(
            "/telemetry/separation/min_distance_m",
            rr.SeriesLines(colors=(60, 230, 160, 255), names="min separation (m)", widths=2.0),
            static=True,
        )
        s.log(
            "/telemetry/separation/safety_diameter_m",
            rr.SeriesLines(colors=(255, 70, 70, 200), names="2x ORCA radius (m)", widths=1.5),
            static=True,
        )

    # -- background worker & per-tick rendering ------------------------------------------------

    def _run_worker(self) -> None:
        """Drain queued frames until closed."""
        while True:
            with self._cond:
                while not self._queue and not self._stop:
                    self._cond.wait()
                if not self._queue and self._stop:
                    return
                frame = self._queue.popleft()
                dropped = self._dropped
                self._cond.notify_all()
            self._emit(frame, dropped)

    def _emit(self, frame: TickFrame, dropped: int) -> None:
        """Log one `TickFrame` to Rerun across 3D, time-series and text-log views."""
        assert self._stream is not None
        s = self._stream
        sc = self._scene
        n = len(sc.units)

        s.set_time("tick", sequence=frame.tick)
        s.set_time("time", duration=frame.t)

        # 1. Per-drone poses, status, rings, trails, velocities and setpoints
        retiring_lines: list[np.ndarray] = []
        taken_zone_pts: list[np.ndarray] = []
        for i, u in enumerate(sc.units):
            uid = u["id"]
            pos = frame.pos[i]
            vel = frame.vel[i]
            quat = frame.quat[i]
            valid = bool(frame.valid[i])
            alive = bool(frame.alive[i])
            phase_val = int(frame.phases[i])
            phase_name = Phase(phase_val).name if phase_val >= 0 else ("ALIVE" if alive else "DEAD")
            max_hp = float(u["hp"])

            if not valid:
                status_color = INVALID_RGBA
                label = f"{uid} | INVALID"
            elif phase_val in (int(Phase.CRASHED), int(Phase.FAULT_LANDING)):
                status_color = INVALID_RGBA
                label = f"{uid} | {phase_name}"
            elif not alive or phase_val in (
                int(Phase.RETIRING),
                int(Phase.LANDING),
                int(Phase.LANDED),
            ):
                status_color = DEAD_RGBA
                label = f"{uid} | {phase_name}"
            else:
                status_color = self._colors[i]
                label = f"{uid} | {phase_name} | {frame.hp[i]:.0f}/{max_hp:.0f}"

            if valid and np.isfinite(pos).all() and np.isfinite(quat).all():
                s.log(
                    f"/world/drones/{uid}/body",
                    rr.Transform3D(translation=pos, quaternion=rr.Quaternion(xyzw=quat)),
                )
                s.log(
                    f"/world/drones/{uid}/label",
                    rr.Points3D(
                        [pos + np.array([0.0, 0.0, 0.22], dtype=np.float32)],
                        radii=0.015,
                        colors=[status_color],
                        labels=[label],
                        show_labels=True,
                    ),
                )
                s.log(
                    f"/world/drones/{uid}/orca_ring",
                    rr.LineStrips3D(
                        [_circle_strip(pos, float(u["radius"]))], radii=0.005, colors=[status_color]
                    ),
                )
                yaw = _quat_yaw(quat)
                heading = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float32) * 0.26
                s.log(
                    f"/world/drones/{uid}/heading",
                    rr.Arrows3D(
                        origins=[pos], vectors=[heading], radii=0.008, colors=[status_color]
                    ),
                )
                self._trails[i].append(pos.copy())
                if len(self._trails[i]) >= 2:
                    s.log(
                        f"/world/drones/{uid}/trail",
                        rr.LineStrips3D(
                            [np.stack(list(self._trails[i]))],
                            radii=0.004,
                            colors=[(*status_color[:3], 150)],
                        ),
                    )
                s.log(
                    f"/world/drones/{uid}/measured_vel",
                    rr.Arrows3D(
                        origins=[pos], vectors=[vel * 0.4], radii=0.006, colors=[MEAS_VEL_RGBA]
                    ),
                )
                cmd_vel = (
                    frame.orca_vel[i]
                    if np.linalg.norm(frame.orca_vel[i]) > 1e-4
                    else frame.setpoint[i, 3:6]
                )
                s.log(
                    f"/world/drones/{uid}/cmd_vel",
                    rr.Arrows3D(
                        origins=[pos], vectors=[cmd_vel * 0.4], radii=0.006, colors=[ORCA_VEL_RGBA]
                    ),
                )
                s.log(
                    f"/world/drones/{uid}/setpoint",
                    rr.Points3D([frame.setpoint[i, 0:3]], radii=0.025, colors=[SETPOINT_RGBA]),
                )
                zone_idx = int(frame.zones[i])
                if sc.exit_zones is not None and 0 <= zone_idx < len(sc.exit_zones):
                    zxy = sc.exit_zones[zone_idx]
                    zpt = np.array([zxy[0], zxy[1], 0.03], dtype=np.float32)
                    taken_zone_pts.append(zpt)
                    if phase_val == int(Phase.RETIRING):
                        retiring_lines.append(
                            np.stack([pos, np.array([zxy[0], zxy[1], pos[2]], dtype=np.float32)])
                        )
            else:
                s.log(
                    f"/world/drones/{uid}/label",
                    rr.Points3D(
                        [pos if np.isfinite(pos).all() else np.zeros(3, dtype=np.float32)],
                        radii=0.06,
                        colors=[INVALID_RGBA],
                        labels=[label],
                        show_labels=True,
                    ),
                )
                s.log(f"/world/drones/{uid}/measured_vel", rr.Clear(recursive=False))
                s.log(f"/world/drones/{uid}/cmd_vel", rr.Clear(recursive=False))

            # Time-series per drone
            s.log(f"/telemetry/hp/{uid}", rr.Scalars(float(frame.hp[i])))
            speed = float(np.linalg.norm(vel)) if valid and np.isfinite(vel).all() else float("nan")
            s.log(f"/telemetry/motion/speed/{uid}", rr.Scalars(speed))
            if self._prev_setpoint_pos is not None and valid and np.isfinite(pos).all():
                err = float(np.linalg.norm(pos - self._prev_setpoint_pos[i]))
                s.log(f"/telemetry/motion/tracking_err/{uid}", rr.Scalars(err))

        self._prev_setpoint_pos = frame.setpoint[:, 0:3].copy()

        # 2. Assigned exit zones and retiring paths
        if taken_zone_pts:
            s.log(
                "/world/arena/assigned_zones",
                rr.Points3D(np.stack(taken_zone_pts), radii=0.07, colors=ZONE_TAKEN_RGBA),
            )
        else:
            s.log("/world/arena/assigned_zones", rr.Clear(recursive=False))
        if retiring_lines:
            s.log(
                "/world/combat/retire_paths",
                rr.LineStrips3D(retiring_lines, radii=0.005, colors=ZONE_TAKEN_RGBA),
            )
        else:
            s.log("/world/combat/retire_paths", rr.Clear(recursive=False))

        # 3. Combat lasers (with persistence) and target lines
        self._update_lasers(frame)
        if self._active_lasers:
            strips = [np.stack([a, b]) for a, b, _, _ in self._active_lasers]
            colors = [c for _, _, c, _ in self._active_lasers]
            hits = np.stack([b for _, b, _, _ in self._active_lasers])
            s.log("/world/combat/lasers", rr.LineStrips3D(strips, radii=0.012, colors=colors))
            s.log("/world/combat/laser_hits", rr.Points3D(hits, radii=0.035, colors=colors))
        else:
            s.log("/world/combat/lasers", rr.Clear(recursive=False))
            s.log("/world/combat/laser_hits", rr.Clear(recursive=False))

        target_strips: list[np.ndarray] = []
        target_colors: list[tuple[int, int, int, int]] = []
        for i in range(n):
            tgt = int(frame.target[i])
            if frame.alive[i] and 0 <= tgt < n and frame.alive[tgt]:
                target_strips.append(np.stack([frame.pos[i], frame.pos[tgt]]))
                c = self._colors[i]
                target_colors.append((c[0], c[1], c[2], TARGET_LINE_ALPHA))
        if target_strips:
            s.log(
                "/world/combat/targets",
                rr.LineStrips3D(target_strips, radii=0.003, colors=target_colors),
            )
        else:
            s.log("/world/combat/targets", rr.Clear(recursive=False))

        # 4. Pairwise minimum separation among airborne (or alive) valid drones
        if (frame.phases >= 0).any():
            air_mask = np.isin(frame.phases, [int(p) for p in AIRBORNE]) & frame.valid
        else:
            air_mask = frame.alive & frame.valid
        air_idx = np.flatnonzero(air_mask)
        if len(air_idx) >= 2:
            pts = frame.pos[air_idx]
            dists = np.linalg.norm(pts[:, None] - pts[None, :], axis=-1)
            min_sep = float(dists[np.triu_indices(len(air_idx), 1)].min())
            s.log("/telemetry/separation/min_distance_m", rr.Scalars(min_sep))
        safety_diam = 2.0 * max(float(u["radius"]) for u in sc.units)
        s.log("/telemetry/separation/safety_diameter_m", rr.Scalars(safety_diam))

        # 5. Caller diagnostics & queue drop count
        s.log("/diagnostics/queue_drops", rr.Scalars(float(dropped)))
        for key, val in frame.diagnostics.items():
            arr = np.asarray(val, dtype=np.float32)
            if arr.ndim == 0:
                s.log(f"/diagnostics/{key}", rr.Scalars(float(arr)))
            elif arr.ndim == 1 and len(arr) == n:
                for i, u in enumerate(sc.units):
                    s.log(f"/diagnostics/{key}/{u['id']}", rr.Scalars(float(arr[i])))
            else:
                for idx, elem in enumerate(arr.ravel()):
                    s.log(f"/diagnostics/{key}/{idx}", rr.Scalars(float(elem)))

        # 6. Lifecycle & combat events text log
        for e in frame.events:
            who = "mission" if e.unit is None else sc.units[e.unit]["id"]
            pname = "" if e.phase is None else f" [{e.phase.name}]"
            if e.phase in (Phase.CRASHED, Phase.FAULT_LANDING) or e.reason.startswith("abort"):
                level = rr.TextLogLevel.ERROR
            else:
                level = rr.TextLogLevel.INFO
            s.log("/events", rr.TextLog(f"{who}{pname}: {e.reason}", level=level))
        for i, u in enumerate(sc.units):
            if frame.hp[i] < self._prev_hp[i] - 1e-3:
                dmg = self._prev_hp[i] - frame.hp[i]
                s.log(
                    "/events",
                    rr.TextLog(
                        f"{u['id']} hit (-{dmg:.0f} hp -> {frame.hp[i]:.0f})",
                        level=rr.TextLogLevel.WARN,
                    ),
                )
            if self._prev_alive[i] and not frame.alive[i]:
                s.log("/events", rr.TextLog(f"{u['id']} eliminated", level=rr.TextLogLevel.WARN))
        if frame.outcome is not None:
            s.log(
                "/events",
                rr.TextLog(f"FIGHT OVER: {frame.outcome.upper()}", level=rr.TextLogLevel.INFO),
            )
        self._prev_hp = frame.hp.copy()
        self._prev_alive = frame.alive.copy()

    def _update_lasers(self, frame: TickFrame) -> None:
        """Age active lasers and compute exact ray segments in pure NumPy (no JAX on viewer)."""
        sc = self._scene
        kept: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], int]] = []
        for start, stop, color, ttl in self._active_lasers:
            if ttl > 1:
                kept.append((start, stop, color, ttl - 1))
        self._active_lasers = kept

        shooters = np.flatnonzero(frame.fired & (frame.fired_target >= 0))
        if not len(shooters):
            return
        pos = np.asarray(frame.pos, dtype=np.float64)
        quat = np.asarray(frame.quat, dtype=np.float64)
        live = np.flatnonzero(self._prev_alive)
        live_rot_t = {int(i): _quat_to_rot(quat[i]).T for i in live}
        for k in shooters:
            tgt = int(frame.fired_target[k])
            if tgt < 0 or tgt >= len(sc.units):
                continue
            rot = _quat_to_rot(quat[k])
            start = pos[k] + rot @ LASER_OFFSET
            vec = pos[tgt] - start
            dist = float(np.linalg.norm(vec))
            if dist < 1e-9:
                continue
            delta = vec * (float(sc.units[k]["attack_range"]) / dist)
            frac = 1.0
            if delta[2] < -1e-9 and start[2] > 0.0:  # Floor z = 0
                t_floor = -start[2] / delta[2]
                if 0.0 < t_floor < frac:
                    frac = t_floor
            for m in range(len(sc.obs_centers)):
                t_hit = _ray_obb_fraction(
                    start, delta, sc.obs_centers[m], sc.obs_rot_t[m], sc.obs_half_sizes[m]
                )
                if t_hit < frac:
                    frac = t_hit
            for j in live:
                t_hit = _ray_obb_fraction(
                    start, delta, pos[j], live_rot_t[int(j)], DRONE_HALF_EXTENTS
                )
                if t_hit < frac:
                    frac = t_hit
            stop = start + frac * delta
            color = ALLY_LASER_RGBA if k < sc.n_allies else ENEMY_LASER_RGBA
            self._active_lasers.append(
                (start.astype(np.float32), stop.astype(np.float32), color, self.laser_ttl_ticks)
            )


def replay_recording(
    source: Recording | Path | str,
    *,
    mode: str = "live",
    record: Path | str | None = None,
    addr: str | None = None,
    virtual_obstacles: bool = False,
    realtime: bool = False,
) -> Path | None:
    """Replay a recorded `.npz` log into a live Rerun viewer and/or an `.rrd` file.

    Args:
        source: A `Recording` object or path to a `.npz` archive written by `RunRecorder`.
        mode: Viewer mode (`live`, `connect`, `serve`, `off`).
        record: Optional `.rrd` output path.
        addr: Remote viewer address when `mode="connect"`.
        virtual_obstacles: Draw obstacles as translucent virtual wireframes.
        realtime: Pace playback at the recorded timestamps instead of streaming at max speed.

    Returns:
        The written `.rrd` path if `record` was provided, else None.
    """
    rec = source if isinstance(source, Recording) else load_recording(source)
    with RerunViewer(
        rec,
        mode=mode,
        record=record,
        addr=addr,
        virtual_obstacles=virtual_obstacles,
        block_when_full=True,
    ) as viewer:
        t_start = time.monotonic()
        t0 = float(rec.t[0]) if rec.n_ticks else 0.0
        for i in range(rec.n_ticks):
            if realtime and i > 0:
                due = t_start + (float(rec.t[i]) - t0)
                wait = due - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            viewer.log_frame(rec.frame_at(i))
    return viewer.record_path


def main() -> None:
    """CLI entry point to replay a `.npz` combat recording in Rerun."""
    parser = argparse.ArgumentParser(
        description="Replay a combat sim2real .npz recording in Rerun."
    )
    parser.add_argument("log", type=Path, help="Path to a .npz file recorded by RunRecorder")
    parser.add_argument("--viewer", choices=VIEWER_MODES, default="live")
    parser.add_argument("--record", type=Path, default=None, help="Optional output .rrd file")
    parser.add_argument("--addr", type=str, default=None, help="Remote viewer host:port")
    parser.add_argument("--virtual-obstacles", action="store_true")
    parser.add_argument("--realtime", action="store_true", help="Pace playback at real-time speed")
    args = parser.parse_args()
    replay_recording(
        args.log,
        mode=args.viewer,
        record=args.record,
        addr=args.addr,
        virtual_obstacles=args.virtual_obstacles,
        realtime=args.realtime,
    )


if __name__ == "__main__":
    main()
