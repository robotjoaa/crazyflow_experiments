"""Exact conversion of trained actors between flax parameters and the PyTorch `actor.th`.

The `.th` file of `torch_actor.py` is the stored format, the flax parameters the form the JAX
training scripts and `policy.py` run. Dense kernels transpose into `nn.Linear` weights, layer norms
keep their scale and bias, and the flax GRU cell maps onto `nn.GRUCell`: both compute

    r = sigmoid(W_ir x + b_ir + W_hr h + b_hr),  z = sigmoid(W_iz x + b_iz + W_hz h + b_hz),
    n = tanh(W_in x + b_in + r * (W_hn h + b_hn)),  h' = (1 - z) * n + z * h,

where flax has no `b_hr` and `b_hz`. Exporting writes zeros there, importing folds them into `b_ir`
and `b_iz`, which is the same function, so actors fine-tuned in PyTorch convert exactly as well.

A run saved before `actor.th` existed is converted with `python -m
crazyflow_experiments.combat.weights saves/combat/<run>` in the combat environment.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch
from flax import serialization
from omegaconf import OmegaConf

from crazyflow_experiments.combat.baselines import gpae_rnn, mappo_rnn
from crazyflow_experiments.combat.maps import load_map
from crazyflow_experiments.combat.torch_actor import build_actor, save_actor

logger = logging.getLogger(__name__)

MODULES = {"mappo": mappo_rnn, "gpae": gpae_rnn}


def actor_spec(algo: str, config: dict, params: dict) -> dict:
    """The architecture of a trained flax actor, as `actor.th` stores it.

    Args:
        algo: `mappo` or `gpae`.
        config: The config of the run.
        params: The flax parameters of the actor.

    Returns:
        The spec of `torch_actor.CombatActor`.
    """
    p = params["params"]
    dense = sorted((k for k in p if k.startswith("Dense_")), key=lambda k: int(k.split("_")[1]))
    n_agents = load_map(config["MAP_NAME"]).n_allies
    input_size = p[dense[0]]["kernel"].shape[0]
    with_id = algo == "gpae" and config["OBS_WITH_AGENT_ID"]
    hidden_size = config["FC_DIM_SIZE"] if algo == "mappo" else config["HIDDEN_SIZE"]
    return {
        "algo": algo,
        "map_name": config["MAP_NAME"],
        "obs_size": int(input_size - (n_agents if with_id else 0)),
        "n_actions": int(p[dense[-1]]["kernel"].shape[1]),
        "n_agents": int(n_agents),
        "hidden_size": int(hidden_size),
        "config": config,
    }


def flax_template(spec: dict) -> dict:
    """Freshly initialized flax parameters of an architecture, for their names and shapes."""
    module, n = MODULES[spec["algo"]], spec["n_agents"]
    network = module.ActorRNN(spec["n_actions"], config=spec["config"])
    with_id = spec["algo"] == "gpae" and spec["config"]["OBS_WITH_AGENT_ID"]
    size = spec["obs_size"] + (n if with_id else 0)
    if spec["algo"] == "mappo":  # Inputs (time, actor, ...)
        hidden = module.ScannedRNN.initialize_carry(n, spec["hidden_size"])
        x = (jnp.zeros((1, n, size)), jnp.zeros((1, n), bool), jnp.ones((1, n, spec["n_actions"])))
    else:  # Inputs (time, agent, env, ...)
        hidden = module.ScannedRNN.initialize_carry(spec["hidden_size"], n, 1)
        x = (
            jnp.zeros((1, n, 1, size)),
            jnp.zeros((1, n, 1), bool),
            jnp.ones((1, n, 1, spec["n_actions"])),
        )
    return jax.tree.map(np.asarray, network.init(jax.random.PRNGKey(0), hidden, x))


def _module_names(spec: dict, p: dict) -> tuple[dict[str, str], dict[str, str], str]:
    """Torch names of the flax dense layers and layer norms, and the flax name of the GRU cell."""
    dense = sorted((k for k in p if k.startswith("Dense_")), key=lambda k: int(k.split("_")[1]))
    norms = sorted((k for k in p if k.startswith("LayerNorm_")), key=lambda k: int(k.split("_")[1]))
    if spec["algo"] == "mappo":
        dense_names = dict(zip(dense, ["encoder", "hidden_layer", "head"], strict=True))
        norm_names = {}
    else:
        dense_names = {k: f"layers.{i}" for i, k in enumerate(dense[:-1])} | {dense[-1]: "head"}
        norm_names = {norms[0]: "input_norm"} | {k: f"norms.{i}" for i, k in enumerate(norms[1:])}
    (rnn,) = [k for k in p if k.startswith("ScannedRNN_")]
    (cell,) = list(p[rnn])
    return dense_names, norm_names, f"{rnn}/{cell}"


def flax_to_torch(params: dict, spec: dict) -> dict[str, torch.Tensor]:
    """The `state_dict` of the PyTorch actor with the weights of the flax actor."""
    p = params["params"]
    dense_names, norm_names, gru = _module_names(spec, p)
    rnn, cell = gru.split("/")
    g = {k: {n: np.asarray(v) for n, v in d.items()} for k, d in p[rnn][cell].items()}
    zeros = np.zeros_like(g["hn"]["bias"])
    arrays = {
        "gru.weight_ih": np.concatenate([g[k]["kernel"].T for k in ("ir", "iz", "in")]),
        "gru.weight_hh": np.concatenate([g[k]["kernel"].T for k in ("hr", "hz", "hn")]),
        "gru.bias_ih": np.concatenate([g[k]["bias"] for k in ("ir", "iz", "in")]),
        "gru.bias_hh": np.concatenate([zeros, zeros, g["hn"]["bias"]]),
    }
    for flax_name, name in dense_names.items():
        arrays[f"{name}.weight"] = np.asarray(p[flax_name]["kernel"]).T
        arrays[f"{name}.bias"] = np.asarray(p[flax_name]["bias"])
    for flax_name, name in norm_names.items():
        arrays[f"{name}.weight"] = np.asarray(p[flax_name]["scale"])
        arrays[f"{name}.bias"] = np.asarray(p[flax_name]["bias"])
    state_dict = {k: torch.from_numpy(np.array(v, np.float32)) for k, v in arrays.items()}
    expected = build_actor(spec).state_dict()
    if set(state_dict) != set(expected):
        raise ValueError(f"Converted {sorted(state_dict)}, the actor has {sorted(expected)}")
    return state_dict


def torch_to_flax(state_dict: dict[str, torch.Tensor], spec: dict) -> dict:
    """The flax parameters with the weights of the PyTorch actor."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in state_dict.items()}
    template = flax_template(spec)
    p = template["params"]
    dense_names, norm_names, gru = _module_names(spec, p)
    out = {}
    for flax_name, name in dense_names.items():
        out[flax_name] = {"kernel": sd[f"{name}.weight"].T, "bias": sd[f"{name}.bias"]}
    for flax_name, name in norm_names.items():
        out[flax_name] = {"scale": sd[f"{name}.weight"], "bias": sd[f"{name}.bias"]}
    w_i = np.split(sd["gru.weight_ih"], 3)
    w_h = np.split(sd["gru.weight_hh"], 3)
    b_i, b_h = np.split(sd["gru.bias_ih"], 3), np.split(sd["gru.bias_hh"], 3)
    rnn, cell = gru.split("/")
    out[rnn] = {
        cell: {
            "ir": {"kernel": w_i[0].T, "bias": b_i[0] + b_h[0]},  # Fold b_hr, which flax lacks
            "iz": {"kernel": w_i[1].T, "bias": b_i[1] + b_h[1]},
            "in": {"kernel": w_i[2].T, "bias": b_i[2]},
            "hr": {"kernel": w_h[0].T},
            "hz": {"kernel": w_h[1].T},
            "hn": {"kernel": w_h[2].T, "bias": b_h[2]},
        }
    }
    params = {"params": out}
    shapes = jax.tree.map(np.shape, template)
    if jax.tree.map(np.shape, params) != shapes:
        raise ValueError(f"The weights do not fit the flax actor {shapes}")
    return params


def export_run(folder: Path):
    """Write `actor.th` of a run that stored its actor as flax `actor.msgpack`."""
    config = OmegaConf.to_container(OmegaConf.load(folder / "config.yaml"), resolve=True)
    algo = config.pop("ALGO", folder.name.split("_")[0])
    params = serialization.msgpack_restore((folder / "actor.msgpack").read_bytes())
    spec = actor_spec(algo, config, params)
    save_actor(folder / "actor.th", spec, flax_to_torch(params, spec))
    restored = torch_to_flax(flax_to_torch(params, spec), spec)
    if not all(jax.tree.leaves(jax.tree.map(np.array_equal, params, restored))):
        raise RuntimeError(f"The actor of {folder} does not survive the round trip")
    logger.info(f"Wrote {folder / 'actor.th'}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Convert the flax actor of runs to actor.th")
    parser.add_argument("runs", nargs="+", type=Path)
    for run in parser.parse_args().runs:
        export_run(run)
