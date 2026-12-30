"""Run a trained combat policy on drones: import, load a checkpoint, step it with measurements.

    from crazyflow_experiments.combat import sim2real

    agent = sim2real.load("saves/combat/<run>", seed=0)   # The run's game and actor, checked
    snapshot = sim2real.Snapshot.from_arrays(pos, vel, quat)  # (n, 3) m, (n, 3) m/s, (n, 4) xyzw
    agent.reset(snapshot)
    while True:
        result = agent.step(snapshot)    # Once per tick, 30 Hz; the actor acts every decision
        fly(result.setpoint)             # (n, 16) full state setpoints, see `agent.spec`
        if result.done:
            break
        snapshot = sim2real.Snapshot.from_arrays(*measure())

`make` builds the same agent without a checkpoint, the allies played by the SMAX heuristic, a
script of actions or a policy of your own (see `Policy`):

    agent = sim2real.make("lab_2vs2", policy="smax", ticks_per_step=6, enemy_policy_mode="smax")

`Mission` runs the drones' lifecycle around the agent: takeoff from pads, hold, hand-over, the
fight, and the dead drones retiring to exit zones along the walls, away from the others, before
landing; with the fault paths that abort it. `MockBackend` gives ideal drones to try it on.

`agent.spec` lists the units in game order (allies first), the frames and units of every array and
the setpoint layout. `load_actor` runs only the actor on observations built elsewhere, and
`CrazyflowBackend.from_run` flies the agent's setpoints in Crazyflow, which needs the `combat`
environment; everything else needs numpy, scipy, JAX and PyTorch only (`combat-runtime`).
See `docs/Sim2Real_Quickstart.md`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import numpy as np

from crazyflow_experiments.combat.game.core import CombatGame
from crazyflow_experiments.combat.sim2real.agent import CombatAgent, InvalidSnapshot
from crazyflow_experiments.combat.sim2real.backends.mock import MockBackend
from crazyflow_experiments.combat.sim2real.backends.replay import ReplayBackend
from crazyflow_experiments.combat.sim2real.contract import API_VERSION, game_for, manifest
from crazyflow_experiments.combat.sim2real.lifecycle import LifecycleConfig, Mission, Phase
from crazyflow_experiments.combat.sim2real.policies import (
    HeuristicPolicy,
    Policy,
    ScriptedPolicy,
    TorchActorPolicy,
)
from crazyflow_experiments.combat.sim2real.recording import Recording, RunRecorder, load_recording
from crazyflow_experiments.combat.sim2real.types import (
    AgentSpec,
    DecisionRecord,
    Snapshot,
    StartPoses,
    TickResult,
    UnitSpec,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

__version__ = API_VERSION
__all__ = [
    "AgentSpec",
    "CombatAgent",
    "CrazyflowBackend",
    "DecisionRecord",
    "HeuristicPolicy",
    "InvalidSnapshot",
    "LifecycleConfig",
    "Mission",
    "MockBackend",
    "Phase",
    "Policy",
    "Recording",
    "ReplayBackend",
    "RerunViewer",
    "RunRecorder",
    "ScriptedPolicy",
    "Snapshot",
    "StartPoses",
    "TickResult",
    "TorchActorPolicy",
    "UnitSpec",
    "load",
    "load_actor",
    "load_recording",
    "make",
    "replay_recording",
]
POLICIES = ("smax", "stop")  # The policies `make` builds by name


def load(
    run: Path | str,
    seed: int = 0,
    hardware: bool = False,
    ids: Sequence[str] | None = None,
    **game_overrides: object,
) -> CombatAgent:
    """The agent of a trained run: its game, its PyTorch actor, checked against each other.

    Args:
        run: The run directory, `saves/combat/<run>`, or its `actor.th`.
        seed: Seed of the episode's decisions (laser orders, the enemies' random choices).
        hardware: Also require what the real drones need, see `contract.HARDWARE`.
        ids: The caller's names of the drones in game order, allies first.
        **game_overrides: Game options outside the checkpoint's contract, e.g. `episode_limit`.

    Returns:
        The agent, with `spec` and the run's `manifest`.

    Raises:
        ValueError: The checkpoint does not fit the game, with every mismatch listed.
    """
    game = game_for(run, **game_overrides)
    policy = TorchActorPolicy(run, game, hardware)
    agent = CombatAgent(game, policy, jax.random.key(seed), ids=ids, api_version=API_VERSION)
    agent.manifest = manifest(run, game)
    return agent


def make(
    map_name: str,
    policy: str | np.ndarray | Policy = "smax",
    seed: int = 0,
    ids: Sequence[str] | None = None,
    **game_options: object,
) -> CombatAgent:
    """An agent without a checkpoint: the game of a map, the allies played by a given policy.

    Args:
        map_name: A map of `combat/maps`, e.g. `lab_2vs2`.
        policy: The allies' policy. `smax` is the SMAX heuristic, which reads the game's
            `smax_scan_range` and `smax_attack_mode` like the enemies of mode `smax`; `stop` holds
            every ally; an array of shape (decisions, allies) plays those actions, then `stop`;
            any other object is used as it is and must follow `Policy`.
        seed: Seed of the episode's decisions (laser orders, the heuristics' random choices).
        ids: The caller's names of the drones in game order, allies first.
        **game_options: Options of `CombatGame`, e.g. `ticks_per_step`, `enemy_policy_mode`,
            `smax_scan_range`, `setpoint_anchor`, `episode_limit`.

    Returns:
        The agent, with `spec` and a `manifest` that names the policy and the game options.
    """
    game = CombatGame(map_name, **game_options)
    if isinstance(policy, str):
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy {policy!r}: one of {POLICIES}, actions or a Policy")
        name = policy
        policy = HeuristicPolicy(game) if policy == "smax" else ScriptedPolicy(np.zeros((0,)), game)
    elif isinstance(policy, Policy):
        name = type(policy).__name__
    else:
        name, policy = "scripted", ScriptedPolicy(np.asarray(policy), game)
    agent = CombatAgent(game, policy, jax.random.key(seed), ids=ids, api_version=API_VERSION)
    agent.manifest = manifest(None, game, policy=name)
    return agent


def load_actor(run: Path | str) -> TorchActorPolicy:
    """Only the actor of a run, for observations built elsewhere.

    `actions, hidden = actor(obs, avail, hidden)`, see `game/contract.py` for the observation layout.
    """
    return TorchActorPolicy(run, game_for(run))


def __getattr__(name: str) -> object:
    """Lazy-load optional backends and the Rerun viewer on first use."""
    if name == "CrazyflowBackend":
        from crazyflow_experiments.combat.sim2real.backends.crazyflow import CrazyflowBackend

        return CrazyflowBackend
    if name in ("RerunViewer", "replay_recording"):
        from crazyflow_experiments.combat.sim2real import viewer

        return getattr(viewer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
