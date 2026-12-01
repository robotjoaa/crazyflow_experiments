"""Train MAPPO or GPAE on CombatEnv with the vendored JaxMARL training scripts.

The algorithms are the unchanged `make_train` of `baselines/`: MAPPO of JaxMARL v0.2.0 and GPAE
of the GPAE repository. Their configs live in `config/`, and any entry can be overridden on the
command line. The whole training is one jitted function, logged to wandb (offline by default, in
`results/wandb`) and to the console. The run directory in `saves/combat/` holds the actor as the
PyTorch `actor.th` of `torch_actor.py`, which `weights.py` converts back for JAX, the critic as flax
`critic.msgpack` and the config.

Run with
    pixi run --manifest-path crazyflow_experiments/combat/pixi.toml train --algo gpae SEED=1

`--preset NAME` (repeatable) merges `config/presets/NAME.yaml` over the algorithm's config, in the
order given, and the `KEY=VALUE` overrides over the presets: `--preset lab` holds the lab's drones
and game, `--preset strong_1vs1` a scenario on top of it.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import jax
import numpy as np
import wandb
from flax import serialization
from omegaconf import OmegaConf

from crazyflow_experiments.combat import weights
from crazyflow_experiments.combat.baselines import gpae_rnn, mappo_rnn
from crazyflow_experiments.combat.torch_actor import save_actor
from crazyflow_experiments.utils.paths import RESULTS_DIR, SAVES_DIR, new_recording_path

logger = logging.getLogger(__name__)

ALGORITHMS: dict[str, tuple[ModuleType, str]] = {
    "mappo": (mappo_rnn, "mappo_rnn.yaml"),
    "gpae": (gpae_rnn, "gpae_rnn.yaml"),
}
CONFIG_DIR = Path(__file__).parent / "config"
PRESET_DIR = CONFIG_DIR / "presets"
SAVE_DIR = SAVES_DIR / "combat"


def load_config(algo: str, overrides: list[str], presets: list[str] | None = None) -> dict:
    """The config of an algorithm with the presets and then the command line overrides applied.

    Args:
        algo: `mappo` or `gpae`.
        overrides: Entries as `KEY=VALUE`, e.g. `SEED=1` or `ENV_KWARGS.init_vel_noise=0.1`.
        presets: Names of files in `config/presets/`, merged in this order.

    Returns:
        The config as a plain dict, with the presets it was built from under `PRESETS`.
    """
    config = OmegaConf.load(CONFIG_DIR / ALGORITHMS[algo][1])
    for name in presets or []:
        path = PRESET_DIR / f"{name}.yaml"
        if not path.exists():
            known = sorted(p.stem for p in PRESET_DIR.glob("*.yaml"))
            raise ValueError(f"Unknown preset {name!r}, the presets are {known}")
        config = OmegaConf.merge(config, OmegaConf.load(path))
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides))
    config.PRESETS = list(presets or [])
    config = OmegaConf.to_container(config, resolve=True)
    config["TOTAL_TIMESTEPS"] = int(float(config["TOTAL_TIMESTEPS"]))
    return config


EPISODE_METRICS = ("returns", "win_rate", "episode_length", "allies_alive")


def log_metrics(metrics: dict) -> None:
    """Forward the metrics of one update to wandb and summarize them on the console.

    The episode metrics average the episodes that end in the update's rollout, NaN if none does. The
    first update counts as zero instead, so that every curve starts at step 0. Later updates
    without a finished episode stay NaN, a gap in wandb.
    """
    metrics = dict(metrics)
    if int(metrics["env_step"]) == 0:
        for key in EPISODE_METRICS:
            metrics[key] = np.nan_to_num(np.asarray(metrics[key]), nan=0.0)
    wandb.log(metrics)
    logger.info(
        f"step {int(metrics['env_step']):>10d}  return {float(metrics['returns']):7.3f}  "
        f"win rate {float(metrics['win_rate']):.3f}  "
        f"length {float(metrics['episode_length']):5.1f}  allies alive "
        f"{float(metrics['allies_alive']):.2f}"
    )


def train(algo: str, config: dict) -> Path:
    """Train one run and save the actor and critic.

    Args:
        algo: `mappo` or `gpae`.
        config: The config of the algorithm.

    Returns:
        The directory the run is saved to.
    """
    module = ALGORITHMS[algo][0]
    module.wandb = SimpleNamespace(log=log_metrics)  # The scripts log through their wandb global
    wandb.init(
        entity=config["ENTITY"] or None,
        project=config["PROJECT"],
        tags=[algo, "RNN", config["MAP_NAME"]],
        config=config,
        mode=config["WANDB_MODE"],
        dir=RESULTS_DIR,
    )
    run_config = dict(config)  # make_train adds the derived sizes to the dict it is given
    start = time.time()
    train_fn = jax.jit(module.make_train(run_config))
    out = jax.block_until_ready(train_fn(jax.random.PRNGKey(config["SEED"])))
    duration = time.time() - start
    steps = run_config["NUM_UPDATES"] * run_config["NUM_STEPS"] * run_config["NUM_ENVS"]
    logger.info(f"Trained {steps} steps in {duration:.0f} s ({steps / duration:.0f} steps/s)")

    actor_state, critic_state = out["runner_state"][0][0]
    folder = new_recording_path(SAVE_DIR, f"{algo}_{config['MAP_NAME']}_seed{config['SEED']}", "")
    folder.mkdir(parents=True)
    actor_params = jax.tree.map(np.asarray, actor_state.params)
    spec = weights.actor_spec(algo, config, actor_params)
    save_actor(folder / "actor.th", spec, weights.flax_to_torch(actor_params, spec))
    (folder / "critic.msgpack").write_bytes(serialization.to_bytes(critic_state.params))
    OmegaConf.save(OmegaConf.create({"ALGO": algo, **config}), folder / "config.yaml")
    wandb.finish()
    if not all(np.all(np.isfinite(x)) for x in jax.tree.leaves(actor_state.params)):
        raise RuntimeError(f"Training {algo} diverged, the actor saved to {folder} is not finite")
    logger.info(f"Saved the actor and critic to {folder}")
    return folder


def main() -> None:
    """Parse the command line and train."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--algo", choices=sorted(ALGORITHMS), required=True)
    parser.add_argument(
        "--preset",
        action="append",
        default=[],
        help="A file of config/presets/, merged before the overrides; repeat to stack presets",
    )
    parser.add_argument("overrides", nargs="*", help="Config entries as KEY=VALUE")
    args = parser.parse_args()
    train(args.algo, load_config(args.algo, args.overrides, args.preset))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("jax").setLevel(logging.WARNING)
    main()
