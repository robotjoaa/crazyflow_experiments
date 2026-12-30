"""A whole lab mission in Crazyflow: takeoff from pads, the fight, retire to exit zones, landing.

The drones are the lab's cf2x_L250 with the LED ring, the controller told their flying mass and the
setpoints anchored to a reference (option C of the plan), and the allies play the SMAX heuristic;
or a checkpoint flies in the env it trained in, with its own drones, enemies and perturbations:

    pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat \
        python crazyflow_experiments/combat/examples/mission_in_crazyflow.py [saves/combat/<run>]
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import time
from pathlib import Path

import jax

from crazyflow_experiments.combat import sim2real
from crazyflow_experiments.combat.env import CombatEnv

logger = logging.getLogger(__name__)

GAME = {"ticks_per_step": 6, "enemy_policy_mode": "smax", "smax_scan_range": 4.0}
PHYSICS = {"drone_model": "cf2x_L250", "led_ring": True, "controller_mass": "nominal"}


def main(
    run: Path | None,
    seed: int,
    map_name: str = "lab_2vs2",
    viewer_mode: str = "off",
    record: Path | None = None,
    raw_record: Path | None = None,
    addr: str | None = None,
    virtual_obstacles: bool = False,
    realtime: bool = False,
):
    """Fly one mission, log its transitions and optionally visualize/record it in Rerun."""
    if run is None:  # SMAX allies on the lab drones
        game = {**GAME, "setpoint_anchor": "reference", "accel_limit": 3.0}
        agent = sim2real.make(map_name, policy="smax", seed=seed, **game)
        env = CombatEnv(agent.spec.map, **game, **PHYSICS, power_cap=True)
        backend = sim2real.CrazyflowBackend(env, jax.random.key(seed))
    else:  # The checkpoint in the env it trained in, its drones, enemies and perturbations
        agent = sim2real.load(run, seed=seed)
        backend = sim2real.CrazyflowBackend.from_run(run, seed=seed)
    mission = sim2real.Mission(agent)
    _, snapshot = backend.reset(jax.random.key(seed), on_pads=True)
    mission.start(snapshot)
    use_viewer = viewer_mode != "off" or record is not None or raw_record is not None
    ctx = (
        sim2real.RerunViewer(
            mission,
            mode=viewer_mode,
            record=record,
            raw_record=raw_record,
            addr=addr,
            virtual_obstacles=virtual_obstacles,
            block_when_full=True,  # Offline sim: never drop frames
        )
        if use_viewer
        else contextlib.nullcontext()
    )
    period = 1.0 / agent.spec.game_freq
    next_tick = time.monotonic()
    with ctx as viewer:
        while True:
            out = mission.step(snapshot)
            if viewer is not None:
                viewer.log(snapshot, out)
            for e in out.events:
                who = "mission" if e.unit is None else agent.spec.ids[e.unit]
                phase = "" if e.phase is None else e.phase.name
                logger.info(
                    f"{e.tick / agent.spec.game_freq:6.2f} s  {who:>7}  {phase:<13} {e.reason}"
                )
            if out.done:
                break
            snapshot = backend.fly(out.setpoint)
            if realtime:
                next_tick += period
                wait = next_tick - time.monotonic()
                if wait > 0:
                    time.sleep(wait)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run", type=Path, nargs="?", default=None, help="Run directory with actor.th"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--map", default="lab_2vs2", help="Map when no checkpoint is given")
    parser.add_argument("--viewer", choices=("live", "connect", "serve", "off"), default="off")
    parser.add_argument("--record", type=Path, default=None, help="Save Rerun .rrd file")
    parser.add_argument("--raw-record", type=Path, default=None, help="Save raw .npz log")
    parser.add_argument("--addr", type=str, default=None, help="Remote Rerun viewer host:port")
    parser.add_argument("--virtual-obstacles", action="store_true")
    parser.add_argument("--realtime", action="store_true", help="Pace simulation at 30 Hz")
    args = parser.parse_args()
    main(
        args.run,
        args.seed,
        map_name=args.map,
        viewer_mode=args.viewer,
        record=args.record,
        raw_record=args.raw_record,
        addr=args.addr,
        virtual_obstacles=args.virtual_obstacles,
        realtime=args.realtime,
    )
