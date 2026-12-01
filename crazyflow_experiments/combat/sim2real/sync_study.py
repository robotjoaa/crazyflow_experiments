"""Does the step synchronization matter? Milestone 3 of the sim2real plan, its section 3.6.

Training runs a tick as one ordered transaction: measure, decide, fly exactly 1/30 s. On hardware
the setpoint arrives late, at any phase of the firmware's loops, the onboard estimate is older than
the motion capture pose, ticks jitter, and the sensors are noisy. This study replays a checkpoint
in its own env with each of these perturbations, one at a time and in a realistic combination, on
the same seeds as the synchronous baseline, and reports what changes:

    won / lost / draw (%)      the outcome
    ally / enemy crashes       contacts per episode
    min sep (m)                the smallest distance of two live drones over all episodes, and its
                               5th percentile over the episodes
    track err (m)              mean distance of a drone from where its setpoint asked it to be
    diverge                    median decision at which the allies first act differently than in
                               the baseline episode on the same seed
    matters                    whether the win rate or the ally crashes moved by more than twice
                               the standard error of their difference

Every setting replaces the perturbations the run trained with: the synchronous baseline has none
at all. The perturbations are those of `CombatEnv` (`cmd_delay`, `telemetry_delay`, `tick_jitter`,
`obs_noise`), the same physics the `CrazyflowBackend` of the agent flies with. The decision
latency of the policy adds nothing beyond `cmd_delay`: the agent runs the actor inline, in about a
millisecond, within the tick that measured its observation.

    pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat python
        crazyflow_experiments/combat/sim2real/sync_study.py saves/combat/<run> [<run> ...]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from crazyflow_experiments.combat.policy import run_env
from crazyflow_experiments.combat.sim2real.evaluate import (
    SYNCHRONOUS,
    AllyPolicy,
    divergence,
    evaluate,
    summary,
)
from crazyflow_experiments.utils.paths import RESULTS_DIR

logger = logging.getLogger(__name__)

NOISE = (0.001, 0.02, 0.005)  # Motion capture position (m), EKF velocity (m/s) and attitude (rad)
SETTINGS: dict[str, dict] = {
    "synchronous": {},
    "cmd 10 ms": {"cmd_delay": 0.010},
    "cmd 20 ms": {"cmd_delay": 0.020},
    "cmd 33 ms": {"cmd_delay": 0.033},
    "cmd 50 ms": {"cmd_delay": 0.050},
    "cmd 100 ms": {"cmd_delay": 0.100},
    "telemetry 10 ms": {"telemetry_delay": 0.010},
    "telemetry 20 ms": {"telemetry_delay": 0.020},
    "telemetry 33 ms": {"telemetry_delay": 0.033},
    "jitter 10 %": {"tick_jitter": 0.1},
    "jitter 20 %": {"tick_jitter": 0.2},
    "noise x1": {"obs_noise": NOISE},
    "noise x4": {"obs_noise": tuple(4 * x for x in NOISE)},
    "realistic": {
        "cmd_delay": 0.020,
        "telemetry_delay": 0.010,
        "tick_jitter": 0.1,
        "obs_noise": NOISE,
    },
}


def study(run: Path, episodes: int, seed: int) -> dict[str, dict]:
    """Every setting of `SETTINGS` for one checkpoint, against its synchronous baseline."""
    rows, base = {}, None
    for name, kwargs in SETTINGS.items():
        env = run_env(run, **{**SYNCHRONOUS, **kwargs})
        stats = evaluate(env, AllyPolicy(env, run), episodes, seed)
        row = summary(stats)
        if base is None:
            base = stats
        n = len(stats["won"])
        p0, p1 = base["won"].mean(), stats["won"].mean()
        se_win = np.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / n)
        c0, c1 = base["ally_crashes"], stats["ally_crashes"]
        se_crash = np.sqrt((c0.var() + c1.var()) / n)
        moved_win = abs(p1 - p0) > 2 * se_win + 1e-9
        moved_crash = (c1.mean() - c0.mean()) > 2 * se_crash + 1e-9
        row["diverge"] = (
            float(np.median(divergence(base, stats))) if name != "synchronous" else None
        )
        row["win_change"] = 100 * float(p1 - p0)
        row["win_change_2se"] = 200 * float(se_win)
        row["matters"] = bool(moved_win or moved_crash)
        rows[name] = row
        logger.info(f"{run.name} {name}: {row}")
    return rows


def markdown(run: Path, rows: dict[str, dict], episodes: int) -> str:
    """One checkpoint's table."""
    lines = [
        f"### {run.name} ({episodes} episodes per setting)",
        "",
        "| setting | won % | lost % | draw % | Δwon (±2se) | ally crashes | enemy crashes "
        "| min sep (m) | p5 sep (m) | track err (m) | diverge | matters |",
        "|---" * 12 + "|",
    ]
    for name, r in rows.items():
        diverge = "—" if r["diverge"] is None else f"{r['diverge']:.0f}"
        change = (
            "—" if name == "synchronous" else f"{r['win_change']:+.1f} (±{r['win_change_2se']:.1f})"
        )
        lines.append(
            f"| {name} | {r['won']:.1f} | {r['lost']:.1f} | {r['draw']:.1f} | {change} "
            f"| {r['ally_crashes']:.3f} | {r['enemy_crashes']:.3f} | {r['min_separation']:.3f} "
            f"| {r['min_separation_p5']:.3f} | {r['track_error']:.4f} | {diverge} "
            f"| {'**yes**' if r['matters'] else 'no'} |"
        )
    return "\n".join(lines)


def main(runs: list[Path], episodes: int, seed: int):
    """Run the study for every checkpoint and write `results/combat/sync_study.{md,json}`."""
    results, parts = {}, ["# Step synchronization study (milestone 3)", ""]
    for run in runs:
        rows = study(run, episodes, seed)
        results[run.name] = rows
        parts += [markdown(run, rows, episodes), ""]
    out = RESULTS_DIR / "combat"
    out.mkdir(parents=True, exist_ok=True)
    text = "\n".join(parts)
    (out / "sync_study.md").write_text(text)
    (out / "sync_study.json").write_text(json.dumps(results, indent=2))
    print(text)  # noqa: T201, the report
    logger.info(f"Wrote {out / 'sync_study.md'}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, help="Run directories of checkpoints")
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(args.runs, args.episodes, args.seed)
