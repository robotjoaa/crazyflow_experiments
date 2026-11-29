"""CombatEnv still reproduces the golden rollouts of `combat/golden_reference.py` bit for bit.

The fixture guards refactors of the game, milestone 1 of `combat/docs/Combat_Sim2Real_Plan.md`
first. Its digests hold only on the platform that recorded them, on the CPU, so the check runs in a
subprocess with `JAX_PLATFORMS=cpu` and skips on another platform. Two configurations run by
default, about a minute. `COMBAT_GOLDEN_FULL=1` checks all of them, about four minutes.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from tests.conftest import REPO_ROOT, module_requires_env

module_requires_env("combat")

SCRIPT = REPO_ROOT / "crazyflow_experiments" / "combat" / "golden_reference.py"
QUICK = ["level2_heuristic_t6", "test2vs3_smax_t1"]  # A track and a preset map, both tick rates


def test_env_reproduces_the_golden_rollouts():
    """Every recorded decision and tick has the same bits as in the fixture."""
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    only = [] if os.environ.get("COMBAT_GOLDEN_FULL") == "1" else ["--only", *QUICK]
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", *only],
        env=env,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode and "Fixture recorded on" in result.stderr:
        pytest.skip(result.stderr.strip().splitlines()[-1])
    assert result.returncode == 0, result.stderr[-4000:]
    assert "reproduce the golden fixture" in result.stderr
