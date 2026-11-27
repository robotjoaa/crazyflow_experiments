"""Trained ally policies saved by `train.py`, for rollouts outside the training loop."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from crazyflow_experiments.combat.baselines import gpae_rnn, mappo_rnn
from crazyflow_experiments.combat.env import CombatEnv
from crazyflow_experiments.combat.torch_actor import load_checkpoint
from crazyflow_experiments.combat.weights import torch_to_flax

if TYPE_CHECKING:
    from pathlib import Path

    from jax import Array


def run_env(path: Path, **overrides: object) -> CombatEnv:
    """The environment a run trained in: its map and its `ENV_KWARGS`.

    Args:
        path: The `actor.th` of a run, or the run directory that holds it.
        **overrides: CombatEnv keyword arguments that replace the run's, None keeps the run's.

    Returns:
        The environment, with the run's spawn mode, enemy policy and ORCA fallback, if not replaced.
    """
    spec, _ = load_checkpoint(path / "actor.th" if path.is_dir() else path)
    kwargs = dict(spec["config"].get("ENV_KWARGS") or {})
    kwargs.update({k: v for k, v in overrides.items() if v is not None})
    return CombatEnv(spec["map_name"], **kwargs)


class TrainedPolicy:
    """The recurrent actor of a MAPPO or GPAE run, acting for all allies of one environment.

    The actor sees exactly what it saw in training: the observation of every ally and its action
    mask. GPAE appends the one-hot ally id with `OBS_WITH_AGENT_ID`, while MAPPO adds it to the
    critic's world state only.
    """

    def __init__(self, path: Path, env: CombatEnv, sample: bool = False):
        """Load the actor of a run, converted from its PyTorch `actor.th`.

        Args:
            path: The `actor.th` of a run, or the run directory that holds it.
            env: The environment the actor acts in, built for the run's map.
            sample: Sample the actions, as in training, rather than take the most likely one.
        """
        path = path / "actor.th" if path.is_dir() else path
        spec, state_dict = load_checkpoint(path)
        if (spec["map_name"], spec["obs_size"], spec["n_actions"]) != (
            env.map.name,
            env.obs_size,
            env.n_actions,
        ):
            raise ValueError(
                f"The actor of {path} trained on {spec['map_name']}, not {env.map.name}"
            )
        self.algo, self.config = spec["algo"], spec["config"]
        self.env, self.sample = env, sample
        module = mappo_rnn if self.algo == "mappo" else gpae_rnn
        self.network = module.ActorRNN(env.n_actions, config=self.config)
        self.params = torch_to_flax(state_dict, spec)
        self._rnn = module.ScannedRNN
        self._act = jax.jit(self._act_fn)

    def reset(self) -> Array:
        """The recurrent state at the start of an episode."""
        n = self.env.num_allies
        if self.algo == "mappo":  # One row per agent, the size of the embedding
            return self._rnn.initialize_carry(n, self.config["FC_DIM_SIZE"])
        return self._rnn.initialize_carry(self.config["HIDDEN_SIZE"], n, 1)

    def __call__(self, key: Array, hidden: Array, obs: dict, avail: Array) -> tuple[Array, Array]:
        """Actions of the allies for one step.

        Args:
            key: Random key, used when sampling.
            hidden: Recurrent state from `reset` or the previous call.
            obs: The observation dict of the environment.
            avail: Action masks of the allies, shape (a, n_actions).

        Returns:
            The new recurrent state and the actions, shape (a,).
        """
        x = jnp.stack([obs[agent] for agent in self.env.agents])
        return self._act(key, hidden, x, avail)

    def _act_fn(self, key: Array, hidden: Array, x: Array, avail: Array) -> tuple[Array, Array]:
        n = self.env.num_allies
        if self.algo == "gpae" and self.config["OBS_WITH_AGENT_ID"]:
            x = jnp.concatenate([x, jnp.eye(n)], axis=-1)
        avail = avail.astype(jnp.float32)
        if self.algo == "mappo":  # Inputs (time, actor, ...)
            inputs = (x[None], jnp.zeros((1, n), bool), avail[None])
        else:  # Inputs (time, agent, env, ...)
            inputs = (x[None, :, None], jnp.zeros((1, n, 1), bool), avail[None, :, None])
        hidden, pi = self.network.apply(self.params, hidden, inputs)
        actions = pi.sample(seed=key) if self.sample else pi.mode()
        return hidden, actions.reshape(n)
