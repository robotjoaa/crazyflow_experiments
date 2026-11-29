"""Fly a trained combat policy in Crazyflow through the sim2real agent, as it would fly real drones.

The drones are those of the env the run trained in, optionally with the perturbations of the lab
(command delay, telemetry delay, tick jitter, measurement noise), so you can see a checkpoint's
behaviour on the deployment code path before any drone flies:

    pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat \
        python crazyflow_experiments/combat/examples/replay_in_crazyflow.py saves/combat/<run> \
        --cmd-delay 0.02 --episodes 5
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import jax

from crazyflow_experiments.combat import sim2real

logger = logging.getLogger(__name__)


def episode(agent: sim2real.CombatAgent, backend: object, key: jax.Array) -> dict:
    """One episode of the agent on the backend's drones."""
    start, snapshot = backend.reset(key)
    agent.reset(snapshot, start)  # The backend knows the exact start poses; drones would not
    decisions = 0
    while True:
        result = agent.step(snapshot)
        decisions += result.decision is not None
        if result.done:
            return {"outcome": result.outcome, "decisions": decisions}
        snapshot = backend.step(result)


def main(path: Path, episodes: int, physics: dict):
    """Run the episodes and log their outcomes."""
    agent = sim2real.load(path)
    backend = sim2real.CrazyflowBackend.from_run(path, **physics)
    logger.info(f"{agent.spec.map}, {agent.spec.ticks_per_step} ticks per decision, {physics}")
    for k in range(episodes):
        logger.info(f"episode {k}: {episode(agent, backend, jax.random.key(k))}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="Run directory with actor.th")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--cmd-delay", type=float, default=None, help="s, e.g. 0.02")
    parser.add_argument("--telemetry-delay", type=float, default=None, help="s, e.g. 0.01")
    parser.add_argument("--tick-jitter", type=float, default=None, help="share of a tick, e.g. 0.1")
    args = parser.parse_args()
    physics = {
        k: v
        for k, v in {
            "cmd_delay": args.cmd_delay,
            "telemetry_delay": args.telemetry_delay,
            "tick_jitter": args.tick_jitter,
        }.items()
        if v is not None
    }
    main(args.run, args.episodes, physics)
