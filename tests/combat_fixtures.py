"""A small trained-looking combat checkpoint for the sim2real tests, without any training.

The actor has random weights. The tests only need a valid `actor.th` whose contract matches its
game, so that `sim2real.load` builds a real agent in any environment with PyTorch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

MAP = "lab_2vs2"
ENV_KWARGS = {"ticks_per_step": 6, "enemy_policy_mode": "heuristic", "episode_limit": 100}


def write_checkpoint(folder: Path, env_kwargs: dict | None = None, seed: int = 0) -> Path:
    """Write `actor.th` of a random MAPPO actor for `MAP` into folder and return the folder."""
    import torch

    from crazyflow_experiments.combat.game import contract
    from crazyflow_experiments.combat.maps import load_map
    from crazyflow_experiments.combat.torch_actor import build_actor, save_actor

    m = load_map(MAP)
    config = {
        "MAP_NAME": MAP,
        "GRU_HIDDEN_DIM": 32,
        "FC_DIM_SIZE": 32,
        "OBS_WITH_AGENT_ID": True,
        "ENV_KWARGS": dict(ENV_KWARGS if env_kwargs is None else env_kwargs),
    }
    spec = {
        "algo": "mappo",
        "map_name": MAP,
        "obs_size": contract.obs_size(m.n_allies, m.n_enemies),
        "n_actions": contract.n_actions(m.n_enemies),
        "n_agents": m.n_allies,
        "hidden_size": 32,
        "config": config,
    }
    torch.manual_seed(seed)
    folder.mkdir(parents=True, exist_ok=True)
    save_actor(folder / "actor.th", spec, build_actor(spec).state_dict())
    return folder
