"""Replay a recorded run's snapshots deterministically through an agent or mission.

`ReplayBackend` feeds the exact `Snapshot` stream stored by `RunRecorder` back into `CombatAgent`
or `Mission`, so any flight, simulated or real, can be re-evaluated offline without hardware or a
simulator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from crazyflow_experiments.combat.sim2real.recording import Recording, load_recording

if TYPE_CHECKING:
    from pathlib import Path

    from crazyflow_experiments.combat.sim2real.types import Snapshot


class ReplayBackend:
    """Backend that yields the snapshots of a `Recording` one tick at a time."""

    def __init__(self, recording: Recording):
        """Initialize the backend at the start of `recording`."""
        if recording.n_ticks == 0:
            raise ValueError("Cannot replay an empty recording")
        self.recording = recording
        self._cursor = 0

    @classmethod
    def from_file(cls, path: Path | str) -> ReplayBackend:
        """Load a `.npz` recording from disk and return a backend over it."""
        return cls(load_recording(path))

    @property
    def done(self) -> bool:
        """Whether the last recorded snapshot has been consumed."""
        return self._cursor >= self.recording.n_ticks - 1

    @property
    def index(self) -> int:
        """Index of the current snapshot."""
        return self._cursor

    def reset(self) -> Snapshot:
        """Rewind to tick 0 and return the initial snapshot."""
        self._cursor = 0
        return self.recording.snapshot_at(0)

    def snapshot(self) -> Snapshot:
        """Return the snapshot at the current cursor."""
        return self.recording.snapshot_at(self._cursor)

    def step(self, _: object = None) -> Snapshot:
        """Advance to the next recorded snapshot and return it."""
        if self.done:
            raise StopIteration("Replay reached the end of the recording")
        self._cursor += 1
        return self.recording.snapshot_at(self._cursor)

    fly = step
