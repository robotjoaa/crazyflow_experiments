"""Batched evaluation of an ally policy in a CombatEnv, the measure of what a perturbation costs.

`evaluate` rolls out episodes of an env in parallel with `jax.vmap`, without automatic reset, and
reduces each episode at its end (the first decision that is done) to

    won, lost, draw        the outcome
    ally_crashes,          drones lost to contacts, not to lasers
    enemy_crashes
    min_separation         the smallest distance between two live drones over all ticks, m
    track_error            mean distance between where a tick's setpoint asked a live drone to be
                           at the tick's end (pos + v / 30) and where it was, m
    length                 decisions until the end
    actions                every decision's ally actions, to pair two runs on the same seeds

`divergence` pairs two runs on the same seeds: the first decision at which the actions differ.
Runs on the same seeds draw the same spawns, laser orders and enemy choices, so up to that decision
the perturbation alone separates them.

Policies are `smax`, the SMAX heuristic of `heuristic.py` acting for the allies, or a trained
checkpoint through `policy.TrainedPolicy`.

From the command line, checkpoints are evaluated in the env they trained in (their map, enemies,
drones and perturbations), optionally against other enemies, without perturbations, and next to the
SMAX heuristic playing the allies in the same env:

    pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat python
        crazyflow_experiments/combat/sim2real/evaluate.py saves/combat/<run> [<run> ...]
        [--episodes 512] [--enemies heuristic smax weakest] [--synchronous] [--baseline]
        [--accel-limit 3.0] [--accel-mode clip|orca] [--power-cap]

`--accel-limit` and `--accel-mode` replace the run's setpoint acceleration limit, e.g. to fly a run
trained without it as the lab drones will.

The table goes to the console and, with a json of the same numbers, to `results/combat/`.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.combat.game.core import ACCEL_MODES
from crazyflow_experiments.combat.policy import TrainedPolicy, run_env
from crazyflow_experiments.utils.paths import RESULTS_DIR, new_recording_path

if TYPE_CHECKING:
    from jax import Array

    from crazyflow_experiments.combat.env import CombatEnv

logger = logging.getLogger(__name__)

# No perturbation at all, whatever a run trained with: what `--synchronous` and the synchronous
# baseline of `sync_study.py` evaluate in
SYNCHRONOUS = {"cmd_delay": 0.0, "telemetry_delay": 0.0, "tick_jitter": 0.0, "obs_noise": (0, 0, 0)}
STAT_NAMES = (
    "won",
    "lost",
    "draw",
    "ally_crashes",
    "enemy_crashes",
    "min_separation",
    "track_error",
    "length",
)


class AllyPolicy:
    """The allies' actions in a batched rollout: a carry and a pure act function."""

    def __init__(self, env: CombatEnv, checkpoint: Path | None = None):
        """The SMAX heuristic without a checkpoint, else the checkpoint's trained actor."""
        self.env = env
        self.trained = None if checkpoint is None else TrainedPolicy(Path(checkpoint), env)

    def init(self, state: object) -> object:
        """The carry at the start of an episode."""
        if self.trained is None:
            return self.env.heuristic_state(state, "ally")
        return self.trained.reset()

    def act(self, key: Array, carry: object, obs: dict, state: object) -> tuple[Array, object]:
        """Actions of the allies, shape (a,), and the next carry."""
        if self.trained is None:
            return self.env.heuristic_actions(key, carry, state, "ally")
        hidden, actions = self.trained(key, carry, obs, state.avail)
        return actions, hidden


def build(env: CombatEnv, policy: AllyPolicy, n_steps: int):  # noqa: ANN201, the jitted rollout
    """The jitted rollout of a batch of episodes from their keys, `n_steps` decisions each."""
    a = env.num_allies

    def episode(key: Array) -> dict[str, Array]:
        obs, state = env.reset(key)
        carry = policy.init(state)

        def decide(c: tuple, t: Array) -> tuple[tuple, dict]:
            state, obs, carry = c
            act_key, step_key = jax.random.split(jax.random.fold_in(key, t))
            act, carry = policy.act(act_key, carry, obs, state)
            act = jnp.asarray(act, jnp.int32).reshape(a)
            actions = {agent: act[i] for i, agent in enumerate(env.agents)}
            before = state
            obs, state, _, done, _, ticks, outs = env.step_record(step_key, state, actions)
            pos = ticks.sim.states.pos[:, 0]  # (k, n, 3), after each tick
            alive = ticks.alive  # (k, n)
            gap = jnp.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
            pair = alive[:, :, None] & alive[:, None] & ~jnp.eye(env.n_units, dtype=bool)
            min_sep = jnp.min(jnp.where(pair, gap, jnp.inf))
            start = jnp.concatenate([before.alive[None], alive[:-1]])
            live = start & alive  # Alive over the whole tick, not parked within it
            err = jnp.linalg.norm(outs.setpoint[..., :3] - pos, axis=-1)
            record = {
                "action": act,
                "done": done["__all__"],
                "alive": state.alive,
                "ally_collision": state.ally_collision,
                "enemy_collision": state.enemy_collision,
                "min_sep": min_sep,
                "err_sum": jnp.sum(jnp.where(live, err, 0.0)),
                "err_n": jnp.sum(live),
            }
            return (state, obs, carry), record

        _, records = jax.lax.scan(decide, (state, obs, carry), jnp.arange(n_steps))
        return records

    return jax.jit(jax.vmap(episode))


def evaluate(
    env: CombatEnv, policy: AllyPolicy, n_episodes: int, seed: int = 0, n_steps: int | None = None
) -> dict[str, np.ndarray]:
    """Per episode statistics of `STAT_NAMES` and the actions, see the module docstring.

    Args:
        env: The env to roll out in.
        policy: The allies' policy.
        n_episodes: Episodes, all in one batch.
        seed: Seed of the episode keys. Runs with the same seed draw the same episodes.
        n_steps: Decisions per episode, the env's `episode_limit` by default.

    Returns:
        Arrays with a leading axis of episodes.
    """
    n_steps = n_steps or env.episode_limit
    keys = jax.random.split(jax.random.key(seed), n_episodes)
    r = jax.tree.map(np.asarray, build(env, policy, n_steps)(keys))
    done = r["done"]
    end = np.where(done.any(axis=1), done.argmax(axis=1), n_steps - 1)  # First done decision
    rows = np.arange(n_episodes)
    alive = r["alive"][rows, end]
    a = env.num_allies
    won = ~alive[:, a:].any(axis=1)
    lost = ~alive[:, :a].any(axis=1)
    upto = np.arange(n_steps)[None] <= end[:, None]
    return {
        "won": won,
        "lost": lost,
        "draw": ~won & ~lost,
        "ally_crashes": r["ally_collision"][rows, end],
        "enemy_crashes": r["enemy_collision"][rows, end],
        "min_separation": np.where(upto, r["min_sep"], np.inf).min(axis=1),
        "track_error": (r["err_sum"] * upto).sum(axis=1)
        / np.maximum((r["err_n"] * upto).sum(1), 1),
        "length": end + 1,
        "actions": r["action"],
    }


def divergence(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> np.ndarray:
    """First decision of every episode at which two runs on the same seeds act differently.

    Episodes that never diverge before the shorter of the two ends count their length.
    """
    differ = (a["actions"] != b["actions"]).any(axis=-1)
    end = np.minimum(a["length"], b["length"])
    first = np.where(differ.any(axis=1), differ.argmax(axis=1), differ.shape[1])
    return np.minimum(first, end)


def summary(stats: dict[str, np.ndarray]) -> dict[str, float]:
    """Means over the episodes, the outcome rates in percent."""
    out = {k: float(100 * stats[k].mean()) for k in ("won", "lost", "draw")}
    out.update({k: float(stats[k].mean()) for k in ("ally_crashes", "enemy_crashes", "length")})
    out["min_separation"] = float(np.min(stats["min_separation"]))
    out["min_separation_p5"] = float(np.percentile(stats["min_separation"], 5))
    out["track_error"] = float(stats["track_error"].mean())
    return out


def evaluate_runs(
    runs: list[Path],
    episodes: int,
    seed: int,
    enemies: list[str | None],
    synchronous: bool,
    baseline: bool,
    overrides: dict | None = None,
) -> dict[str, dict[str, float]]:
    """The summary of every run against every enemy mode, and of the heuristic if asked.

    Args:
        runs: Run directories.
        episodes: Episodes per row, one batch.
        seed: Seed of the episodes; the same seed draws the same episodes for every row.
        enemies: Enemy modes, None for the run's own.
        synchronous: Evaluate without the perturbations the runs trained with.
        baseline: Add a row of the SMAX heuristic as the allies in each env.
        overrides: CombatEnv options that replace the run's in every row, None for none.

    Returns:
        The summaries, keyed by row label.
    """
    rows = {}
    for run in runs:
        for enemy in enemies:
            options = {"enemy_policy_mode": enemy, **(SYNCHRONOUS if synchronous else {})}
            env = run_env(run, **options, **(overrides or {}))
            label = f"{run.name} vs {env.enemy_policy_mode}"
            if env.accel_limit is not None:
                label += f", accel {env.accel_limit:g} m/s^2 {env.accel_mode}"
            if env.power_cap:
                label += ", firmware motor cap"
            rows[label] = summary(evaluate(env, AllyPolicy(env, run), episodes, seed))
            logger.info(f"{label}: {rows[label]}")
            if baseline:
                key = f"SMAX heuristic in {run.name}'s env vs {env.enemy_policy_mode}"
                rows[key] = summary(evaluate(env, AllyPolicy(env), episodes, seed))
                logger.info(f"{key}: {rows[key]}")
    return rows


def markdown(rows: dict[str, dict[str, float]], episodes: int, synchronous: bool) -> str:
    """The rows as a markdown table."""
    title = "without perturbations" if synchronous else "in the envs they trained in"
    lines = [
        f"# Evaluation {title}, {episodes} episodes per row",
        "",
        "| allies | won % | lost % | draw % | ally crashes | enemy crashes | min sep (m) "
        "| p5 sep (m) | track err (m) | decisions |",
        "|---" * 10 + "|",
    ]
    for label, r in rows.items():
        lines.append(
            f"| {label} | {r['won']:.1f} | {r['lost']:.1f} | {r['draw']:.1f} "
            f"| {r['ally_crashes']:.3f} | {r['enemy_crashes']:.3f} | {r['min_separation']:.3f} "
            f"| {r['min_separation_p5']:.3f} | {r['track_error']:.4f} | {r['length']:.1f} |"
        )
    return "\n".join(lines)


def main():
    """Evaluate the runs of the command line and write the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, help="Run directories of checkpoints")
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--enemies",
        nargs="+",
        default=[None],
        choices=["heuristic", "passive", "smax", "weakest"],
        help="Enemy modes to evaluate against, the run's own by default",
    )
    parser.add_argument(
        "--synchronous", action="store_true", help="Without the perturbations the run trained with"
    )
    parser.add_argument(
        "--baseline", action="store_true", help="Also the SMAX heuristic as the allies"
    )
    parser.add_argument(
        "--accel-limit", type=float, default=None, help="Setpoint acceleration limit, m/s^2"
    )
    parser.add_argument("--accel-mode", choices=ACCEL_MODES, default=None)
    parser.add_argument(
        "--power-cap", action="store_true", default=None, help="Motors capped as the firmware does"
    )
    args = parser.parse_args()
    overrides = {
        "accel_limit": args.accel_limit,
        "accel_mode": args.accel_mode,
        "power_cap": args.power_cap,
    }
    rows = evaluate_runs(
        args.runs,
        args.episodes,
        args.seed,
        args.enemies,
        args.synchronous,
        args.baseline,
        {k: v for k, v in overrides.items() if v is not None},
    )
    text = markdown(rows, args.episodes, args.synchronous)
    path = new_recording_path(RESULTS_DIR / "combat", "evaluation", ".md")
    path.write_text(text + "\n")
    path.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    print(text)  # noqa: T201, the report
    logger.info(f"Wrote {path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
