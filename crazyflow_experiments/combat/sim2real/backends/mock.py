"""Ideal drones for testing the agent and the lifecycle without a simulator, with faults to inject.

Every drone is, after a tick, exactly where its setpoint asked, with the setpoint's velocity and
attitude. Faults change that for chosen drones: `stale` reports a drone's measurement invalid,
`stuck` keeps it where it is whatever it is told, and `push` moves it by an offset, as a gust or a
collision would. Plain numpy, so it runs wherever the package does.
"""

from __future__ import annotations

import numpy as np

from crazyflow_experiments.combat.game.contract import GAME_FREQ
from crazyflow_experiments.combat.sim2real.types import Snapshot


class MockBackend:
    """Ideal drones, see the module docstring."""

    def __init__(self, pads: np.ndarray, yaw: np.ndarray | None = None):
        """Drones resting on their pads.

        Args:
            pads: Pad positions, shape (n, 3), usually below the map's start poses at height 0.
            yaw: Yaw of every drone on its pad, rad, zero if None.
        """
        self.pos = np.asarray(pads, np.float64).copy()
        n = len(self.pos)
        yaw = np.zeros(n) if yaw is None else np.asarray(yaw, np.float64)
        self.quat = np.stack([np.zeros(n), np.zeros(n), np.sin(yaw / 2), np.cos(yaw / 2)], -1)
        self.vel = np.zeros((n, 3))
        self.stale = np.zeros(n, bool)
        self.stuck = np.zeros(n, bool)
        self.seq = 0

    def snapshot(self) -> Snapshot:
        """The drones now, the stale ones marked invalid."""
        return Snapshot(
            seq=self.seq,
            t=self.seq / GAME_FREQ,
            pos=self.pos.astype(np.float32),
            vel=self.vel.astype(np.float32),
            quat=self.quat.astype(np.float32),
            valid=~self.stale,
        )

    def fly(self, setpoint: np.ndarray, park: np.ndarray | None = None) -> Snapshot:
        """One tick: every drone that is not stuck goes where its setpoint asks."""
        setpoint = np.asarray(setpoint, np.float64)
        moves = ~self.stuck
        self.pos[moves] = setpoint[moves, 0:3]
        self.vel[moves] = setpoint[moves, 3:6]
        self.vel[~moves] = 0.0
        self.quat[moves] = setpoint[moves, 9:13]
        self.seq += 1
        return self.snapshot()

    def push(self, unit: int, offset: np.ndarray):
        """Move a drone by `offset`, m."""
        self.pos[unit] += np.asarray(offset, np.float64)
