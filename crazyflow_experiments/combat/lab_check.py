"""Milestone 2 checks of the lab setup: how each drone model flies the game, and the lab maps.

Two tables, written to `results/combat/lab_check.md` and printed:

    1. Flight response of each drone model on `lab_1vs1`, the enemy passive: the drift while the
       ally stops, the vertical velocity it falls short of ORCA's command by on `stop`, `move_up` and
       `move_east`, its level speed, and the share of motors at their limit. The game sends every tick a setpoint at the measured position plus
       one tick of the commanded velocity, so a controller that misjudges the mass lets the drone
       drift instead of settling below the setpoint.
    2. SMAX heuristic allies (4 m scan) against the scripted `heuristic` and `smax` enemies on the
       three lab maps, at the hardware's 5 Hz decisions (6 ticks) and 20 s episodes.

    pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat \
        python crazyflow_experiments/combat/lab_check.py [--episodes 256]
"""

from __future__ import annotations

import argparse
import logging

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.combat import drone
from crazyflow_experiments.combat.env import CombatEnv
from crazyflow_experiments.combat.game import contract
from crazyflow_experiments.combat.sim2real.evaluate import AllyPolicy, evaluate, summary
from crazyflow_experiments.utils.paths import RESULTS_DIR

logger = logging.getLogger(__name__)

RING = {"drone_model": "cf2x_L250", "led_ring": True}
FLYING_MASS = 0.0328 + drone.LED_RING_MASS  # cf2x_L250 with the LED ring
MODELS = {
    "cf2_cs": {},
    "cf2x_L250": {"drone_model": "cf2x_L250"},
    "cf2x_L250 + LED ring": RING,
    "ring, A: controller mass": {**RING, "controller_mass": "nominal"},
    "ring, B: reference anchor": {**RING, "setpoint_anchor": "reference"},
    "ring, C: both": {**RING, "controller_mass": "nominal", "setpoint_anchor": "reference"},
    "ring, C, controller 5 % light": {
        **RING,
        "controller_mass": 0.95 * FLYING_MASS,
        "setpoint_anchor": "reference",
    },
}
TABLE_MODELS = ("cf2_cs", "cf2x_L250 + LED ring", "ring, C: both")
LAB_MAPS = ("lab_1vs1", "lab_2vs1", "lab_2vs2")
TICKS = 60  # 2 s of each manoeuvre at one tick per decision


def flight_response(kwargs: dict) -> dict[str, float]:
    """Drift, velocity shortfall and motor saturation of one drone model, from the map's start.

    Every manoeuvre starts from the reset hover at 1.5 m. The shortfall is the mean of the
    commanded (ORCA) minus the flown vertical velocity over the second second of the manoeuvre,
    once the drone has turned onto its course: ORCA's ceiling plane lowers the commanded climb rate
    as the drone rises, so the climb rate itself says little.
    """
    env = CombatEnv("lab_1vs1", enemy_policy_mode="passive", **kwargs)
    clip = env.sim.step_pipeline["clip_rotor_vel_cmd"]
    upper = clip.keywords["upper"] if hasattr(clip, "keywords") else drone.RPM_MAX
    step = jax.jit(env.step_record)
    out = {}
    for label, act in (
        ("hover", contract.STOP),
        ("climb", contract.MOVE_UP),
        ("east", contract.MOVE_EAST),
    ):
        _, state = env.reset(jax.random.key(0))
        z0 = float(state.sim.states.pos[0, 0, 2])
        cmd, vel, sat = [], [], []
        for k in range(TICKS):
            acts = {a: jnp.int32(act) for a in env.agents}
            _, state, _, _, _, _, outs = step(jax.random.key(k + 1), state, acts)
            cmd.append(np.asarray(outs.orca_vel[-1, 0]))
            vel.append(np.asarray(state.sim.states.vel[0, 0]))
            sat.append(np.mean(np.asarray(state.sim.states.rotor_vel[0, 0]) >= 0.99 * upper))
        cmd, vel = np.array(cmd), np.array(vel)
        dz = float(state.sim.states.pos[0, 0, 2]) - z0
        late = slice(TICKS // 2, None)
        if label == "hover":
            out["hover drift (m/s)"] = dz / (TICKS / contract.GAME_FREQ)
        elif label == "climb":
            out["climb cmd (m/s)"] = float(cmd[late, 2].mean())
            out["climb flown (m/s)"] = float(vel[late, 2].mean())
        else:
            out["level speed (m/s)"] = float(np.linalg.norm(vel[late, :2], axis=-1).mean())
            out["height lost east (m)"] = -dz
        out[f"vz shortfall {label} (m/s)"] = float((cmd[late, 2] - vel[late, 2]).mean())
        out[f"saturated {label} (%)"] = 100 * float(np.mean(sat))
    return out


def table(rows: dict[str, dict[str, float]], fmt: str = "{:.3g}") -> str:
    """A markdown table of rows of the same keys."""
    keys = list(next(iter(rows.values())))
    lines = ["| | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for name, row in rows.items():
        lines.append(f"| {name} | " + " | ".join(fmt.format(row[k]) for k in keys) + " |")
    return "\n".join(lines)


def main(episodes: int):
    """Write both tables, only the first without episodes."""
    flight = {name: flight_response(kw) for name, kw in MODELS.items()}
    if not episodes:
        print(table(flight))  # noqa: T201, the report
        return
    lines = ["# Lab checks (milestone 2)", "", "## Flight response on lab_1vs1", ""]
    lines += [table(flight), ""]
    lines += [
        f"## SMAX allies (4 m scan) on the lab maps, 6 ticks, 100 decisions, {episodes} episodes",
        "",
    ]
    for model in TABLE_MODELS:
        rows = {}
        for map_name in LAB_MAPS:
            for enemies in ("heuristic", "smax"):
                env = CombatEnv(
                    map_name,
                    ticks_per_step=6,
                    episode_limit=100,
                    enemy_policy_mode=enemies,
                    smax_scan_range=4.0,
                    **MODELS[model],
                )
                s = summary(evaluate(env, AllyPolicy(env), episodes))
                rows[f"{map_name} vs {enemies}"] = {
                    "won %": s["won"],
                    "lost %": s["lost"],
                    "draw %": s["draw"],
                    "ally crashes": s["ally_crashes"],
                    "enemy crashes": s["enemy_crashes"],
                    "min sep (m)": s["min_separation"],
                    "decisions": s["length"],
                }
                logger.info(f"{model} {map_name} {enemies}: {rows[f'{map_name} vs {enemies}']}")
        lines += [f"### {model}", "", table(rows), ""]
    text = "\n".join(lines)
    out = RESULTS_DIR / "combat" / "lab_check.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)  # noqa: T201, the report
    logger.info(f"Wrote {out}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=256)
    main(parser.parse_args().episodes)
