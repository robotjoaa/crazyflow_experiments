"""Trained combat actors in PyTorch, for CrazySim and other consumers without JAX.

`train.py` stores the actor of every run as `actor.th`, a `torch.save` dict with the architecture
and the `state_dict` of one of the modules below, and `weights.py` converts it to and from the flax
parameters the JAX training scripts use. The module depends on PyTorch alone, so it can be copied
next to a non JAX environment:

    actor = load_actor("saves/combat/<run>/actor.th")
    hidden = actor.initial_hidden()
    logits, hidden = actor(obs, hidden, avail)  # obs (allies, obs_size), avail (allies, n_actions)
    actions = logits.argmax(-1)  # Or torch.distributions.Categorical(logits=logits).sample()

One call acts for all allies of one environment for one control step at 30 Hz. The observations and
action masks are those of CombatEnv and SimpleCAAviary. The actor appends the one-hot ally id itself
when it was trained with it, and the recurrent state starts from `initial_hidden` every episode.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from pathlib import Path

FORMAT = "crazyflow-combat-actor"
VERSION = 1
UNAVAILABLE = 1e10  # Subtracted from the logits of masked actions, as in the training scripts
FLAX_LAYER_NORM_EPS = 1e-6  # flax.linen.LayerNorm's default epsilon


class CombatActor(nn.Module):
    """Recurrent actor shared by all allies: encoder, GRU cell and action head."""

    def __init__(self, spec: dict):
        """Build the actor of a training run.

        Args:
            spec: The architecture saved in `actor.th`: `algo`, `obs_size`, `n_actions`,
                `n_agents`, `hidden_size` and the training `config`.
        """
        super().__init__()
        self.spec = spec
        self.n_agents, self.hidden_size = spec["n_agents"], spec["hidden_size"]
        self.gru = nn.GRUCell(self.hidden_size, self.hidden_size)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Features fed to the GRU."""
        raise NotImplementedError

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        """Action logits from the GRU output, before masking."""
        raise NotImplementedError

    def actor_input(self, obs: torch.Tensor) -> torch.Tensor:
        """The observations as the actor saw them in training."""
        return obs

    def initial_hidden(self) -> torch.Tensor:
        """Recurrent state at the start of an episode, one row per ally."""
        return torch.zeros(self.n_agents, self.hidden_size)

    def forward(
        self, obs: torch.Tensor, hidden: torch.Tensor, avail: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Masked action logits of every ally for one step.

        Args:
            obs: Observations of the allies, shape (n_agents, obs_size).
            hidden: Recurrent state from `initial_hidden` or the previous step.
            avail: Action masks of the allies, shape (n_agents, n_actions), true where allowed.

        Returns:
            The logits, shape (n_agents, n_actions), and the new recurrent state.
        """
        hidden = self.gru(self.encode(self.actor_input(obs)), hidden)
        logits = self.decode(hidden) - (1.0 - avail.to(hidden.dtype)) * UNAVAILABLE
        return logits, hidden


class MAPPOActor(CombatActor):
    """`ActorRNN` of JaxMARL's MAPPO: dense layer, GRU, dense layer and head, all ReLU."""

    def __init__(self, spec: dict):
        """Build the actor, see `CombatActor`."""
        super().__init__(spec)
        config = spec["config"]
        self.encoder = nn.Linear(spec["obs_size"], self.hidden_size)
        self.hidden_layer = nn.Linear(self.hidden_size, config["GRU_HIDDEN_DIM"])
        self.head = nn.Linear(config["GRU_HIDDEN_DIM"], spec["n_actions"])

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Features fed to the GRU."""
        return torch.relu(self.encoder(x))

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        """Action logits from the GRU output, before masking."""
        return self.head(torch.relu(self.hidden_layer(x)))


class GPAEActor(CombatActor):
    """`ActorRNN` of GPAE: optional input layer norm, dense layers with layer norm, GRU and head."""

    def __init__(self, spec: dict):
        """Build the actor, see `CombatActor`."""
        super().__init__(spec)
        config = spec["config"]
        size = spec["obs_size"] + (self.n_agents if config["OBS_WITH_AGENT_ID"] else 0)
        # The original builds the input norm also when it does not use it
        self.input_norm = nn.LayerNorm(size, eps=FLAX_LAYER_NORM_EPS)
        sizes = [size] + [self.hidden_size] * config["NUM_LAYERS"]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.norms = nn.ModuleList(
            nn.LayerNorm(self.hidden_size, eps=FLAX_LAYER_NORM_EPS)
            for _ in range(config["NUM_LAYERS"] if config["LAYER_NORM"] else 0)
        )
        self.head = nn.Linear(self.hidden_size, spec["n_actions"])
        activations = {"relu": torch.relu, "tanh": torch.tanh}
        self.activation = activations.get(config["ACTIVATION"], torch.sigmoid)

    def actor_input(self, obs: torch.Tensor) -> torch.Tensor:
        """The observations with the one-hot ally id appended, if trained with it."""
        if not self.spec["config"]["OBS_WITH_AGENT_ID"]:
            return obs
        return torch.cat([obs, torch.eye(self.n_agents, dtype=obs.dtype)], dim=-1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Features fed to the GRU."""
        if self.spec["config"]["NORM_INPUT"]:
            x = self.input_norm(x)
        for k, layer in enumerate(self.layers):
            x = layer(x)
            x = self.norms[k](x) if len(self.norms) else x
            x = self.activation(x)
        return x

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        """Action logits from the GRU output."""
        return self.head(x)


ACTORS: dict[str, type[CombatActor]] = {"mappo": MAPPOActor, "gpae": GPAEActor}


def build_actor(spec: dict) -> CombatActor:
    """The untrained actor of an architecture."""
    if spec["algo"] not in ACTORS:
        raise ValueError(f"Unknown algorithm {spec['algo']}, expected one of {sorted(ACTORS)}")
    return ACTORS[spec["algo"]](spec)


def save_actor(path: Path | str, spec: dict, state_dict: dict[str, torch.Tensor]):
    """Write an actor as `.th`: the architecture and its weights.

    Args:
        path: The file to write.
        spec: The architecture, see `CombatActor`.
        state_dict: The weights, as `build_actor(spec).state_dict()` names them.
    """
    build_actor(spec).load_state_dict(state_dict)  # Refuse weights that do not fit
    torch.save({"format": FORMAT, "version": VERSION, **spec, "state_dict": state_dict}, path)


def load_checkpoint(path: Path | str) -> tuple[dict, dict[str, torch.Tensor]]:
    """The architecture and the weights stored in an `actor.th`."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT or data.get("version") != VERSION:
        raise ValueError(f"{path} is no {FORMAT} file of version {VERSION}")
    state_dict = data.pop("state_dict")
    return {k: v for k, v in data.items() if k not in ("format", "version")}, state_dict


def load_actor(path: Path | str) -> CombatActor:
    """The trained actor of an `actor.th`, in evaluation mode."""
    spec, state_dict = load_checkpoint(path)
    actor = build_actor(spec)
    actor.load_state_dict(state_dict)
    return actor.eval()
