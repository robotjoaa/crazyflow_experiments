"""The sim2real package in the lean `combat-deploy` environment: no Crazyflow, JaxMARL or MuJoCo.

This is what another researcher installs with the `combat-runtime` extra. The module runs only in
that environment and checks that the package imports there and drives a checkpoint end to end.
"""

from __future__ import annotations

import runpy
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from tests.combat_fixtures import write_checkpoint
from tests.conftest import PACKAGE_ROOT, module_requires_env

module_requires_env("combat-deploy")

if TYPE_CHECKING:
    from pathlib import Path


def test_the_package_imports_without_the_training_stack():
    """Importing sim2real loads neither a simulator, nor the learners, nor flax."""
    code = (
        "import sys; from crazyflow_experiments.combat import sim2real; "
        "heavy = {'crazyflow', 'jaxmarl', 'mujoco', 'flax', 'distrax', 'optax'} "
        "& {m.split('.')[0] for m in sys.modules}; assert not heavy, heavy"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_training_stack_is_absent():
    """The environment really is lean: the Crazyflow backend cannot be built here."""
    with pytest.raises(ImportError):
        import crazyflow  # noqa: F401


def test_the_own_loop_example_runs_an_episode(tmp_path: Path):
    """The example drives a checkpoint from plain arrays to the end of an episode."""
    run = write_checkpoint(tmp_path / "run")
    example = runpy.run_path(str(PACKAGE_ROOT / "combat" / "examples" / "own_loop.py"))
    out = example["run"](run, max_ticks=3000)
    assert out["outcome"] in ("won", "lost", "draw")
    assert out["decisions"] >= 1 and out["ticks"] >= out["decisions"]


def test_a_heuristic_agent_plays_an_episode():
    """`make` with the SMAX heuristic runs in the lean environment, no checkpoint needed."""
    from crazyflow_experiments.combat import sim2real

    example = runpy.run_path(str(PACKAGE_ROOT / "combat" / "examples" / "own_loop.py"))
    game = {"ticks_per_step": 6, "enemy_policy_mode": "smax", "smax_scan_range": 4.0}
    agent = sim2real.make("lab_1vs1", policy="smax", **game)
    snapshot = sim2real.Snapshot.from_arrays(*example["start_hover"](agent.spec))
    agent.reset(snapshot)
    for _ in range(3000):
        result = agent.step(snapshot)
        if result.done:
            break
        snapshot = sim2real.Snapshot.from_arrays(*example["ideal_drones"](result.setpoint))
    assert result.done and result.outcome in ("won", "lost", "draw")


def test_a_mission_runs_on_ideal_drones():
    """The lifecycle runs in the lean environment: takeoff, fight, retire, land on mock drones."""
    import numpy as np

    from crazyflow_experiments.combat import sim2real

    game = {"ticks_per_step": 6, "enemy_policy_mode": "smax", "smax_scan_range": 4.0}
    agent = sim2real.make("lab_1vs1", policy="smax", setpoint_anchor="reference", **game)
    pads = np.array([u.start_pos for u in agent.spec.units])
    pads[:, 2] = 0.0
    mock = sim2real.MockBackend(pads, np.array([u.start_yaw for u in agent.spec.units]))
    mission = sim2real.Mission(agent)
    snapshot = mock.snapshot()
    mission.start(snapshot)
    for _ in range(4000):
        out = mission.step(snapshot)
        if out.done:
            break
        snapshot = mock.fly(out.setpoint)
    assert out.done and out.aborted is None
    assert all(p == sim2real.Phase.LANDED for p in out.phases)
