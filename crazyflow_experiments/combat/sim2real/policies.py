"""The allies' policies a `CombatAgent` can run: a trained actor, the SMAX heuristic, a script.

A policy is called once per decision with the allies' observations and action masks, numpy, and
keeps a carry between decisions (the recurrent state of an actor, the memory of the heuristic). Any
object with these two methods is a policy, see `Policy`:

    carry = policy.reset(game_state)
    actions, carry = policy.act(key, obs, avail, carry, game_state, quat)

`HeuristicPolicy` plays the SMAX heuristic for the allies, the scripted baseline, and
`ScriptedPolicy` a fixed sequence of actions.

`TorchActorPolicy` runs a checkpoint's `actor.th` with PyTorch alone, the way a deployment does.
`FlaxActorPolicy` runs the same checkpoint through the flax network it was trained with, which
`CombatEnv` rollouts use, so the two can be compared on the same inputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.combat.sim2real.contract import actor_path, check

if TYPE_CHECKING:
    from crazyflow_experiments.combat.game.core import CombatGame, GameState


@runtime_checkable
class Policy(Protocol):
    """What the agent needs of the allies' policy: a carry and an act function.

    The agent calls `reset` at the start of an episode and `act` at every decision. `obs` has the
    layout of `game/contract.py`, shape (allies, obs_size), and `avail` is the action mask, shape
    (allies, n_actions). The returned actions must be available ones, shape (allies,), ints. The
    game state and the attitudes are passed on for policies that need more than the observation,
    as the SMAX heuristic does; a policy is free to ignore them.
    """

    def reset(self, state: GameState) -> object:
        """The carry at the start of an episode: recurrent state, memory, or None."""
        ...

    def act(
        self,
        key: jax.Array,
        obs: np.ndarray,
        avail: np.ndarray,
        carry: object,
        state: GameState,
        quat: jax.Array,
    ) -> tuple[np.ndarray, object]:
        """The allies' actions at a decision and the carry for the next one."""
        ...


class TorchActorPolicy:
    """The recurrent actor of a checkpoint in PyTorch, acting greedily on the masked logits."""

    def __init__(self, path: Path | str, game: CombatGame, hardware: bool = False):
        """Load `actor.th` and check it against the game it is to act in.

        Args:
            path: The `actor.th` or its run directory.
            game: The game the allies play.
            hardware: Also require the checkpoint to fit the real drones, see `contract.check`.
        """
        import torch

        from crazyflow_experiments.combat.torch_actor import load_actor

        self._torch = torch
        self.actor = load_actor(actor_path(path))
        check(self.actor.spec, game, hardware)

    def reset(self, state: GameState | None = None) -> object:
        """The recurrent state at the start of an episode, zeros."""
        return self.actor.initial_hidden()

    def __call__(
        self, obs: np.ndarray, avail: np.ndarray, hidden: object | None = None
    ) -> tuple[np.ndarray, object]:
        """Actions of the allies from observations you built yourself, see `game/contract.py`.

        Args:
            obs: Observations of the allies, shape (a, obs_size).
            avail: Their action masks, shape (a, n_actions).
            hidden: The recurrent state from the previous call, None at the start of an episode.

        Returns:
            The actions, shape (a,), and the recurrent state for the next call.
        """
        hidden = self.reset() if hidden is None else hidden
        return self.act(None, obs, avail, hidden)

    def act(
        self,
        key: object,
        obs: np.ndarray,
        avail: np.ndarray,
        carry: object,
        state: GameState | None = None,
        quat: np.ndarray | None = None,
    ) -> tuple[np.ndarray, object]:
        """The most likely available action of every ally, and the next recurrent state."""
        torch = self._torch
        with torch.no_grad():
            logits, carry = self.actor(
                torch.tensor(np.asarray(obs), dtype=torch.float32),
                carry,
                torch.tensor(np.asarray(avail)),
            )
        return logits.argmax(-1).numpy().astype(np.int32), carry


class FlaxActorPolicy:
    """The checkpoint's actor through the flax network of its training script, as `policy.py`."""

    def __init__(self, path: Path | str, game: CombatGame):
        """Load the checkpoint as `TrainedPolicy` does, for an env-like owner of the game."""
        from crazyflow_experiments.combat.policy import TrainedPolicy

        class _Owner:  # The attributes TrainedPolicy reads from its env
            map, obs_size, n_actions = game.map, game.obs_size, game.n_actions
            num_allies, agents = game.num_allies, game.agents

        self.trained = TrainedPolicy(Path(path), _Owner())
        self.agents = game.agents

    def reset(self, state: GameState | None = None) -> object:
        """The recurrent state at the start of an episode."""
        return self.trained.reset()

    def act(
        self,
        key: object,
        obs: np.ndarray,
        avail: np.ndarray,
        carry: object,
        state: GameState | None = None,
        quat: np.ndarray | None = None,
    ) -> tuple[np.ndarray, object]:
        """The most likely action of every ally, as in training's evaluation."""
        obs = {agent: jnp.asarray(obs[i]) for i, agent in enumerate(self.agents)}
        carry, actions = self.trained(key, carry, obs, jnp.asarray(avail))
        return np.asarray(actions, np.int32), carry


class HeuristicPolicy:
    """The SMAX heuristic acting for the allies, the scripted baseline of `render.py --policy smax`."""

    def __init__(self, game: CombatGame):
        """The heuristic of the game's rules."""
        self.game = game
        self._act = jax.jit(game.heuristic_actions, static_argnums=(3,))

    def reset(self, state: GameState) -> object:
        """The heuristic's memory, from the allies' start positions."""
        return self.game.heuristic_state(state, "ally")

    def act(
        self,
        key: object,
        obs: np.ndarray,
        avail: np.ndarray,
        carry: object,
        state: GameState,
        quat: np.ndarray,
    ) -> tuple[np.ndarray, object]:
        """The heuristic's actions, from the game state as the env's heuristic reads it."""
        actions, carry = self._act(key, carry, state, "ally", jnp.asarray(quat))
        return np.asarray(actions, np.int32), carry


class ScriptedPolicy:
    """A fixed sequence of ally actions, one row per decision, then `stop`."""

    def __init__(self, actions: np.ndarray, game: CombatGame | None = None):
        """The script, shape (decisions, allies), checked against the game if given.

        The actions are played as given, as `CombatEnv.step` plays them, also unavailable ones.
        """
        self.actions = np.asarray(actions, np.int32)
        if game is not None:
            self.actions = self.actions.reshape(-1, game.num_allies)
        if (
            game is not None
            and len(self.actions)
            and (self.actions.min() < 0 or self.actions.max() >= game.n_actions)
        ):
            raise ValueError(f"Scripted actions must lie in [0, {game.n_actions})")

    def reset(self, state: GameState | None = None) -> int:
        """The index of the next decision."""
        return 0

    def act(
        self,
        key: object,
        obs: np.ndarray,
        avail: np.ndarray,
        carry: int,
        state: GameState | None = None,
        quat: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int]:
        """The script's row for this decision, `stop` after its end."""
        if carry < len(self.actions):
            return self.actions[carry], carry + 1
        return np.ones(np.asarray(avail).shape[0], np.int32), carry + 1
