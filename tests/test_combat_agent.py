"""The sim2real agent on Crazyflow reproduces CombatEnv, and the checkpoint contract holds."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from tests.conftest import REPO_ROOT, module_requires_env

module_requires_env("combat")

if TYPE_CHECKING:
    from pathlib import Path

import jax  # noqa: E402

from crazyflow_experiments.combat.env import CombatEnv  # noqa: E402
from crazyflow_experiments.combat.game.core import CombatGame  # noqa: E402
from crazyflow_experiments.combat.sim2real import contract  # noqa: E402
from crazyflow_experiments.combat.sim2real.agent import CombatAgent, decision_keys  # noqa: E402
from crazyflow_experiments.combat.sim2real.backends.crazyflow import (  # noqa: E402
    CrazyflowBackend,
)
from crazyflow_experiments.combat.sim2real.policies import (  # noqa: E402
    HeuristicPolicy,
    TorchActorPolicy,
)

CHECKPOINT = REPO_ROOT / "saves" / "combat" / "mappo_level2_2vs2_seed0_2026-11-18_20-00-07"
DECISIONS = 40
HARDWARE_SIM = {
    "drone_model": "cf2x_L250",
    "led_ring": True,
    "dr_mass": 0.05,
    "dr_thrust": 0.05,
    "obs_noise": (0.002, 0.05, 0.01),
    "telemetry_delay": 0.01,
    "cmd_delay": 0.02,
}


def env_rollout(env: CombatEnv, act: object, root: jax.Array, reset_key: jax.Array) -> dict:
    """The env stepped decision by decision, the allies acting by `act(key, obs, state)`."""
    obs, state = env.reset(reset_key)
    step = jax.jit(env.step_env)
    out = {"actions": [], "pos": [], "reward": []}
    for d in range(DECISIONS):
        act_key, step_key = decision_keys(root, d)
        actions = act(act_key, obs, state)
        obs, state, reward, done, _ = step(
            step_key, state, {a: actions[i] for i, a in enumerate(env.agents)}
        )
        out["actions"].append(np.asarray(actions))
        out["pos"].append(np.asarray(state.sim.states.pos[0]))
        out["reward"].append(float(reward[env.agents[0]]))
        if bool(done["__all__"]):
            break
    return out


def agent_rollout(
    env: CombatEnv, game: CombatGame, policy: object, root: jax.Array, reset_key: jax.Array
) -> dict:
    """The agent on the env's drones, recorded at the decision boundaries like `env_rollout`."""
    backend = CrazyflowBackend(env, jax.random.key(99))
    agent = CombatAgent(game, policy, root)
    start, snapshot = backend.reset(reset_key)
    agent.reset(snapshot, start)
    out = {"actions": [], "pos": [], "reward": []}
    while True:
        result = agent.step(snapshot)
        if result.reward is not None:
            out["reward"].append(result.reward)
        if result.done or len(out["reward"]) == DECISIONS:
            break
        if result.decision is not None:
            out["actions"].append(result.decision.actions)
        snapshot = backend.step(result)
        if agent.tick_index % game.ticks_per_step == 0:  # The true states, not the measurement
            out["pos"].append(np.asarray(backend.world.sim.states.pos[0]))
    return out


def assert_same(ref: dict, got: dict):
    """Identical actions and rewards, positions bit for bit, at every decision both reached."""
    n = len(ref["reward"])
    assert len(got["reward"]) == n
    for d in range(n):
        np.testing.assert_array_equal(got["actions"][d], ref["actions"][d], err_msg=f"decision {d}")
        np.testing.assert_array_equal(got["pos"][d], ref["pos"][d], err_msg=f"decision {d}")
    np.testing.assert_array_equal(got["reward"], ref["reward"])


@pytest.mark.parametrize("perturbed", [False, True], ids=["plain", "hardware_sim"])
def test_agent_on_crazyflow_reproduces_the_env(perturbed: bool):
    """SMAX allies through the agent fly exactly as through the env, also with the perturbations.

    Every perturbation but the tick jitter is deterministic in the sim's state, so the backend,
    which flies with the env's own physics, reproduces it.
    """
    kwargs = dict(ticks_per_step=6, enemy_policy_mode="smax", smax_scan_range=4.0)
    env = CombatEnv("lab_2vs2", **kwargs, **(HARDWARE_SIM if perturbed else {}))
    root, reset_key = jax.random.key(1), jax.random.key(2)
    _, first = env.reset(reset_key)
    memory = {"m": env.heuristic_state(first, "ally")}

    def heuristic(key: jax.Array, obs: dict, state: object) -> np.ndarray:
        actions, memory["m"] = env.heuristic_actions(key, memory["m"], state, "ally")
        return actions

    ref = env_rollout(env, heuristic, root, reset_key)
    got = agent_rollout(env, env.game, HeuristicPolicy(env.game), root, reset_key)
    assert_same(ref, got)


@pytest.mark.skipif(not CHECKPOINT.exists(), reason="needs the local MAPPO level2 checkpoint")
def test_torch_actor_on_crazyflow_reproduces_the_trained_policy():
    """The deployment's PyTorch actor acts as the flax policy of training, decision for decision."""
    from crazyflow_experiments.combat.policy import TrainedPolicy, run_env

    env = run_env(CHECKPOINT)
    trained = TrainedPolicy(CHECKPOINT, env)
    root, reset_key = jax.random.key(1), jax.random.key(2)
    hidden = {"h": trained.reset()}

    def flax_policy(key: jax.Array, obs: dict, state: object) -> np.ndarray:
        hidden["h"], actions = trained(key, hidden["h"], obs, state.avail)
        return actions

    game = contract.game_for(CHECKPOINT)
    ref = env_rollout(env, flax_policy, root, reset_key)
    got = agent_rollout(env, game, TorchActorPolicy(CHECKPOINT, game), root, reset_key)
    assert_same(ref, got)


def spec(**env_kwargs: object) -> dict:
    """A checkpoint spec for lab_2vs2 with the given ENV_KWARGS."""
    game = CombatGame("lab_2vs2")
    return {
        "map_name": "lab_2vs2",
        "n_agents": game.num_allies,
        "obs_size": game.obs_size,
        "n_actions": game.n_actions,
        "config": {"ENV_KWARGS": env_kwargs},
    }


def test_the_contract_accepts_a_matching_checkpoint():
    """A checkpoint of the same map and decision rate fits, also the hardware with its options."""
    contract.check(spec(ticks_per_step=6), CombatGame("lab_2vs2", ticks_per_step=6))
    hardware = spec(**contract.HARDWARE)
    game = CombatGame("lab_2vs2", ticks_per_step=6, setpoint_anchor="reference")
    contract.check(hardware, game, hardware=True)


@pytest.mark.parametrize(
    "kwargs, game, hardware, message",
    [
        ({}, CombatGame("lab_2vs1"), False, "map"),
        ({"ticks_per_step": 1}, CombatGame("lab_2vs2", ticks_per_step=6), False, "ticks"),
        ({"enemy_policy_mode": "smax"}, CombatGame("lab_2vs2"), False, "enemy policy"),
        ({"ticks_per_step": 6}, CombatGame("lab_2vs2", ticks_per_step=6), True, "cf2x_L250"),
        ({}, CombatGame("lab_2vs2", setpoint_anchor="reference"), False, "setpoint anchor"),
        (
            {**contract.HARDWARE, "controller_mass": None},
            CombatGame("lab_2vs2", ticks_per_step=6, setpoint_anchor="reference"),
            True,
            "controller_mass",
        ),
    ],
)
def test_the_contract_refuses_a_mismatch(
    kwargs: dict, game: CombatGame, hardware: bool, message: str
):
    """A checkpoint of another map, decision rate, enemy or drone is refused, not adapted."""
    with pytest.raises(ValueError, match=message):
        contract.check(spec(**kwargs), game, hardware)


def test_the_manifest_identifies_the_run(tmp_path: Path):
    """The manifest holds the code revision, the policy and the checkpoint and map hashes."""
    from tests.combat_fixtures import write_checkpoint

    path = write_checkpoint(tmp_path / "run") / "actor.th"
    m = contract.manifest(path, CombatGame("lab_2vs2"))
    assert m["checkpoint_sha256"] == contract.sha256(path) and len(m["map_sha256"]) == 64
    assert m["policy"] == "mappo" and m["code"] and "jax" in m["packages"]
