"""The PyTorch actor computes what the flax actor computes, and the weights convert exactly."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from tests.conftest import module_requires_env

module_requires_env("combat")

if TYPE_CHECKING:
    from pathlib import Path

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import torch  # noqa: E402

from crazyflow_experiments.combat import torch_actor, weights  # noqa: E402
from crazyflow_experiments.combat.train import load_config  # noqa: E402

N_AGENTS, OBS_SIZE, N_ACTIONS, STEPS = 2, 37, 13, 6  # test_2vs3


def spec_of(algo: str, overrides: tuple[str, ...] = ()) -> dict:
    """The architecture of a run of the shipped config."""
    config = load_config(algo, list(overrides))
    hidden = config["FC_DIM_SIZE"] if algo == "mappo" else config["HIDDEN_SIZE"]
    return {
        "algo": algo,
        "map_name": config["MAP_NAME"],
        "obs_size": OBS_SIZE,
        "n_actions": N_ACTIONS,
        "n_agents": N_AGENTS,
        "hidden_size": hidden,
        "config": config,
    }


def random_params(spec: dict, seed: int) -> dict:
    """Flax parameters with every leaf random, layer norms included."""
    template = weights.flax_template(spec)
    leaves, tree = jax.tree.flatten(template)
    rng = np.random.default_rng(seed)
    noise = [rng.normal(0.0, 0.3, x.shape).astype(np.float32) for x in leaves]
    return jax.tree.unflatten(tree, noise)


def episode(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Observations and action masks of a few steps, each mask allowing some actions."""
    rng = np.random.default_rng(seed)
    obs = rng.uniform(-1, 1, (STEPS, N_AGENTS, OBS_SIZE)).astype(np.float32)
    avail = rng.random((STEPS, N_AGENTS, N_ACTIONS)) < 0.6
    avail[..., 1] = True
    return obs, avail


def flax_logits(spec: dict, params: dict, obs: np.ndarray, avail: np.ndarray) -> np.ndarray:
    """Masked logits of the flax actor along the episode, the recurrent state carried.

    In full float32, where GPUs otherwise multiply in TF32 and differ from PyTorch's CPU by 1e-3.
    """
    with jax.default_matmul_precision("float32"):
        return _flax_logits(spec, params, obs, avail)


def _flax_logits(spec: dict, params: dict, obs: np.ndarray, avail: np.ndarray) -> np.ndarray:
    module = weights.MODULES[spec["algo"]]
    network = module.ActorRNN(N_ACTIONS, config=spec["config"])
    x = jnp.asarray(obs)
    if spec["algo"] == "gpae" and spec["config"]["OBS_WITH_AGENT_ID"]:
        x = jnp.concatenate(
            [x, jnp.broadcast_to(jnp.eye(N_AGENTS), (STEPS, N_AGENTS, N_AGENTS))], -1
        )
    mask = jnp.asarray(avail, jnp.float32)
    done = jnp.zeros((STEPS, N_AGENTS), bool)
    if spec["algo"] == "mappo":
        hidden = module.ScannedRNN.initialize_carry(N_AGENTS, spec["hidden_size"])
        _, pi = network.apply(params, hidden, (x, done, mask))
        return np.asarray(pi.logits)
    hidden = module.ScannedRNN.initialize_carry(spec["hidden_size"], N_AGENTS, 1)
    _, pi = network.apply(params, hidden, (x[:, :, None], done[..., None], mask[:, :, None]))
    return np.asarray(pi.logits)[:, :, 0]


def torch_logits(actor: torch_actor.CombatActor, obs: np.ndarray, avail: np.ndarray) -> np.ndarray:
    """Masked logits of the PyTorch actor along the episode, normalized as distrax's are."""
    hidden, out = actor.initial_hidden(), []
    with torch.no_grad():
        for o, a in zip(obs, avail):
            logits, hidden = actor(torch.from_numpy(o), hidden, torch.from_numpy(a))
            out.append(torch.log_softmax(logits, dim=-1).numpy())
    return np.stack(out)


CASES = [
    ("mappo", ()),
    ("gpae", ()),
    ("gpae", ("OBS_WITH_AGENT_ID=true", "NORM_INPUT=false", "LAYER_NORM=false")),
    ("gpae", ("NUM_LAYERS=3", "ACTIVATION=tanh")),
]


@pytest.mark.parametrize(("algo", "overrides"), CASES)
def test_torch_actor_matches_flax(algo: str, overrides: tuple[str, ...]):
    """Same masked logits over several steps, so the GRU and its state agree as well."""
    spec = spec_of(algo, overrides)
    params = random_params(spec, seed=0)
    actor = torch_actor.build_actor(spec)
    actor.load_state_dict(weights.flax_to_torch(params, spec))
    obs, avail = episode(seed=1)
    expected = flax_logits(spec, params, obs, avail)
    allowed = np.broadcast_to(avail, expected.shape)
    np.testing.assert_allclose(
        torch_logits(actor, obs, avail)[allowed], expected[allowed], atol=1e-4
    )


@pytest.mark.parametrize(("algo", "overrides"), CASES)
def test_round_trip_is_exact(algo: str, overrides: tuple[str, ...]):
    """Converting to PyTorch and back returns every flax parameter bit for bit."""
    spec = spec_of(algo, overrides)
    params = random_params(spec, seed=2)
    restored = weights.torch_to_flax(weights.flax_to_torch(params, spec), spec)
    assert all(jax.tree.leaves(jax.tree.map(np.array_equal, params, restored)))


def test_torch_hidden_biases_fold_into_flax():
    """A PyTorch GRU with reset and update biases on the hidden side converts to the same function."""
    spec = spec_of("gpae")
    actor = torch_actor.build_actor(spec)
    with torch.no_grad():
        actor.gru.bias_hh.normal_(0.0, 0.5)
    obs, avail = episode(seed=3)
    expected = torch_logits(actor, obs, avail)
    got = flax_logits(spec, weights.torch_to_flax(actor.state_dict(), spec), obs, avail)
    np.testing.assert_allclose(got[avail], expected[avail], atol=1e-4)
    assert float(np.abs(actor.gru.bias_hh[:256].detach().numpy()).max()) > 0.1  # Really folded


def test_th_file_round_trip(tmp_path: Path):
    """`save_actor` and `load_actor` keep the architecture and the weights."""
    spec = spec_of("mappo")
    state_dict = weights.flax_to_torch(random_params(spec, seed=4), spec)
    torch_actor.save_actor(tmp_path / "actor.th", spec, state_dict)
    loaded_spec, loaded = torch_actor.load_checkpoint(tmp_path / "actor.th")
    assert loaded_spec == spec
    assert all(torch.equal(loaded[k], v) for k, v in state_dict.items())
    actor = torch_actor.load_actor(tmp_path / "actor.th")
    assert not actor.training and isinstance(actor, torch_actor.MAPPOActor)
