"""Both training scripts run end to end on CombatEnv and save a finite actor."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from tests.conftest import module_requires_env

module_requires_env("combat")

if TYPE_CHECKING:
    from pathlib import Path

import jax  # noqa: E402

from crazyflow_experiments.combat import train  # noqa: E402
from crazyflow_experiments.combat.policy import TrainedPolicy, run_env  # noqa: E402

TINY = ["NUM_ENVS=8", "NUM_STEPS=16", "TOTAL_TIMESTEPS=256", "WANDB_MODE=disabled"]


@pytest.mark.parametrize("algo", sorted(train.ALGORITHMS))
def test_training_saves_the_actor(algo: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Two updates train, and the actor, the critic and the config are saved."""
    monkeypatch.setattr(train, "SAVE_DIR", tmp_path)
    folder = train.train(algo, train.load_config(algo, TINY))
    assert {p.name for p in folder.iterdir()} == {"actor.th", "critic.msgpack", "config.yaml"}


def test_training_against_smax_enemies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """MAPPO trains against the SMAX heuristic chosen through the environment's arguments."""
    monkeypatch.setattr(train, "SAVE_DIR", tmp_path)
    config = train.load_config("mappo", [*TINY, "ENV_KWARGS.enemy_policy_mode=smax"])
    assert (train.train("mappo", config) / "actor.th").exists()


def test_overrides_reach_the_environment():
    """Command line entries override the config, nested ones the CombatEnv keyword arguments."""
    config = train.load_config("gpae", ["SEED=3", "ENV_KWARGS.init_vel_noise=0.1"])
    assert config["SEED"] == 3 and config["ENV_KWARGS"] == {"init_vel_noise": 0.1}
    assert config["TOTAL_TIMESTEPS"] == 5_000_000


def test_replay_runs_in_the_environment_of_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A saved run replays on its map with its `ENV_KWARGS`, where given options replace them."""
    monkeypatch.setattr(train, "SAVE_DIR", tmp_path)
    kwargs = [
        "ENV_KWARGS.spawn_mode=reflect",
        "ENV_KWARGS.enemy_policy_mode=smax",
        "ENV_KWARGS.ticks_per_step=6",
    ]
    config = train.load_config("gpae", [*TINY, "MAP_NAME=level2_2vs3", *kwargs])
    folder = train.train("gpae", config)
    env = run_env(folder)
    assert (env.map.name, env.spawn_mode, env.enemy_policy_mode) == (
        "level2_2vs3",
        "reflect",
        "smax",
    )
    assert env.orca_fallback == "least_violation"
    assert env.ticks_per_step == 6
    assert run_env(folder, spawn_mode="map", enemy_policy_mode=None).spawn_mode == "map"
    policy = TrainedPolicy(folder, env)
    obs, state = env.reset(jax.random.key(0))
    _, acts = policy(jax.random.key(1), policy.reset(), obs, state.avail)
    assert acts.shape == (env.num_allies,)


@pytest.mark.parametrize("algo", sorted(train.ALGORITHMS))
def test_logs_episode_statistics_from_zero(
    algo: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Every update logs the episode statistics, and the first one starts them at zero."""
    logged = []
    monkeypatch.setattr(train, "SAVE_DIR", tmp_path)
    fake = SimpleNamespace(init=lambda **_: None, finish=lambda: None, log=logged.append)
    monkeypatch.setattr(train, "wandb", fake)
    train.train(algo, train.load_config(algo, TINY))
    assert len(logged) == 2
    for key in train.EPISODE_METRICS:
        assert all(key in m for m in logged)
        assert float(logged[0][key]) == 0.0  # No episode of 600 steps ends in 16 steps
    assert np.isnan(float(logged[1]["episode_length"]))  # Later updates keep their gaps
