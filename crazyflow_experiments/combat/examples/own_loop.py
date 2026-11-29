"""Drive a trained combat policy from your own loop: plain arrays in, setpoints out.

Stands in for real drones with ideal ones that reach every setpoint exactly by the next tick, so
the example runs anywhere the `combat-runtime` dependencies are installed, without a simulator:

    pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat-deploy \
        python crazyflow_experiments/combat/examples/own_loop.py saves/combat/<run>

Replace `ideal_drones` with your measurements (motion capture position, onboard velocity and
attitude) and send `result.setpoint` to your drones.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from crazyflow_experiments.combat import sim2real

logger = logging.getLogger(__name__)


def ideal_drones(setpoint: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drones that are where their setpoint asked them to be: position, velocity, attitude."""
    return setpoint[:, 0:3], setpoint[:, 3:6], setpoint[:, 9:13]


def start_hover(spec: sim2real.AgentSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every drone hovering at its map start pose, as after takeoff."""
    pos = np.array([u.start_pos for u in spec.units])
    yaw = np.array([u.start_yaw for u in spec.units])
    quat = np.stack([np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2), np.cos(yaw / 2)], -1)
    return pos, np.zeros_like(pos), quat


def run(path: Path, max_ticks: int = 3000, seed: int = 0) -> dict:
    """One episode on ideal drones. Returns the outcome, the decisions and the ticks."""
    agent = sim2real.load(path, seed=seed)
    logger.info(f"{agent.spec.map}: units {agent.spec.ids}, {agent.spec.game_freq} Hz ticks")
    snapshot = sim2real.Snapshot.from_arrays(*start_hover(agent.spec))
    agent.reset(snapshot)
    decisions, result = 0, None
    for _ in range(max_ticks):
        result = agent.step(snapshot)  # Call once per 1 / 30 s on real drones
        decisions += result.decision is not None
        if result.done:
            break
        snapshot = sim2real.Snapshot.from_arrays(*ideal_drones(result.setpoint))
    return {"outcome": result.outcome, "decisions": decisions, "ticks": agent.tick_index}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="Run directory with actor.th")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logger.info(run(args.run, seed=args.seed))
