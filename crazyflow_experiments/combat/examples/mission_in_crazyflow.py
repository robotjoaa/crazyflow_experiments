"""A whole lab mission in Crazyflow: takeoff from pads, the fight, retire to exit zones, landing.

The drones are the lab's cf2x_L250 with the LED ring, the controller told their flying mass and the
setpoints anchored to a reference (option C of the plan), and the allies play the SMAX heuristic;
or a checkpoint flies in the env it trained in, with its own drones, enemies and perturbations:

    pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat \
        python crazyflow_experiments/combat/examples/mission_in_crazyflow.py [saves/combat/<run>]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import jax

from crazyflow_experiments.combat import sim2real
from crazyflow_experiments.combat.env import CombatEnv

logger = logging.getLogger(__name__)

GAME = {"ticks_per_step": 6, "enemy_policy_mode": "smax", "smax_scan_range": 4.0}
PHYSICS = {"drone_model": "cf2x_L250", "led_ring": True, "controller_mass": "nominal"}


def main(run: Path | None, seed: int):
    """Fly one mission and log its transitions."""
    if run is None:  # SMAX allies on the lab drones
        game = {**GAME, "setpoint_anchor": "reference"}
        agent = sim2real.make("lab_2vs2", policy="smax", seed=seed, **game)
        env = CombatEnv(agent.spec.map, **game, **PHYSICS)
        backend = sim2real.CrazyflowBackend(env, jax.random.key(seed))
    else:  # The checkpoint in the env it trained in, its drones, enemies and perturbations
        agent = sim2real.load(run, seed=seed)
        backend = sim2real.CrazyflowBackend.from_run(run, seed=seed)
    mission = sim2real.Mission(agent)
    _, snapshot = backend.reset(jax.random.key(seed), on_pads=True)
    mission.start(snapshot)
    while True:
        out = mission.step(snapshot)
        for e in out.events:
            who = "mission" if e.unit is None else agent.spec.ids[e.unit]
            phase = "" if e.phase is None else e.phase.name
            logger.info(f"{e.tick / agent.spec.game_freq:6.2f} s  {who:>7}  {phase:<13} {e.reason}")
        if out.done:
            break
        snapshot = backend.fly(out.setpoint)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run", type=Path, nargs="?", default=None, help="Run directory with actor.th"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(args.run, args.seed)
