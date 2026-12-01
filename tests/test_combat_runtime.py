"""The importable sim2real API (milestone P): load, spec, snapshots, validation, the Crazyflow loop."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from tests.combat_fixtures import write_checkpoint
from tests.conftest import module_requires_env

module_requires_env("combat")

import jax  # noqa: E402

from crazyflow_experiments.combat import sim2real  # noqa: E402
from crazyflow_experiments.combat.policy import run_env  # noqa: E402
from crazyflow_experiments.combat.sim2real.agent import decision_keys  # noqa: E402
from crazyflow_experiments.combat.sim2real.policies import TorchActorPolicy  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

IDS = ["ally_a", "ally_b", "enemy_a", "enemy_b"]


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A run directory with a random actor for lab_2vs2 at 5 Hz decisions."""
    return write_checkpoint(tmp_path_factory.mktemp("run"))


def test_load_builds_the_runs_agent_with_its_spec(run: Path):
    """`load` gives the run's game and actor, the spec in game order, and the manifest."""
    agent = sim2real.load(run, ids=IDS)
    spec = agent.spec
    assert spec.map == "lab_2vs2" and spec.ticks_per_step == 6 and spec.game_freq == 30
    assert spec.ids == tuple(IDS)
    assert [u.faction for u in spec.units] == ["ally", "ally", "enemy", "enemy"]
    assert spec.arena == ((-2.5, -2.0, 0.0), (2.5, 2.0, 3.0))
    assert spec.api_version == sim2real.__version__ == agent.manifest["api_version"]
    assert len(agent.manifest["checkpoint_sha256"]) == 64


def test_load_refuses_a_checkpoint_for_another_game(run: Path):
    """A game option that contradicts the checkpoint is refused, not adapted."""
    with pytest.raises(ValueError, match="ticks per decision"):
        sim2real.load(run, ticks_per_step=1)


def test_the_loop_of_the_quick_start_reproduces_the_env(run: Path):
    """`load` + `CrazyflowBackend.from_run` + `step` flies exactly as CombatEnv with the actor."""
    root, reset_key = jax.random.key(0), jax.random.key(5)
    # The env with the same PyTorch actor, decision by decision
    env = run_env(run)
    actor = TorchActorPolicy(run, env.game)
    obs, state = env.reset(reset_key)
    hidden, step = actor.reset(), jax.jit(env.step_env)
    ref_actions, ref_pos = [], []
    for d in range(30):
        _, step_key = decision_keys(root, d)
        x = np.stack([np.asarray(obs[a]) for a in env.agents])
        actions, hidden = actor(x, np.asarray(state.avail), hidden)
        obs, state, _, done, _ = step(
            step_key, state, {a: actions[i] for i, a in enumerate(env.agents)}
        )
        ref_actions.append(actions)
        ref_pos.append(np.asarray(state.sim.states.pos[0]))
        if bool(done["__all__"]):
            break
    # The quick start's loop
    agent = sim2real.load(run, seed=0)
    backend = sim2real.CrazyflowBackend.from_run(run)
    start, snapshot = backend.reset(reset_key)
    agent.reset(snapshot, start)
    actions, pos = [], []
    while len(actions) < len(ref_actions) or agent.tick_index % agent.spec.ticks_per_step:
        result = agent.step(snapshot)
        if result.decision is not None:
            actions.append(result.decision.actions)
        if result.done:
            break
        snapshot = backend.step(result)
        if agent.tick_index % agent.spec.ticks_per_step == 0:
            pos.append(np.asarray(backend.world.sim.states.pos[0]))
    for d in range(len(ref_actions)):
        np.testing.assert_array_equal(actions[d], ref_actions[d], err_msg=f"decision {d}")
        np.testing.assert_array_equal(pos[d], ref_pos[d], err_msg=f"decision {d}")


def test_start_poses_from_the_snapshot_match_the_backends(run: Path):
    """Without explicit start poses, the agent takes them from the first snapshot."""
    agent = sim2real.load(run)
    start, snapshot = sim2real.CrazyflowBackend.from_run(run).reset(jax.random.key(1))
    derived = agent.start_poses(snapshot)
    np.testing.assert_allclose(derived.unit_pos, start.unit_pos, atol=1e-6)
    np.testing.assert_allclose(derived.unit_heading, start.unit_heading, atol=1e-5)
    np.testing.assert_allclose(derived.attack_point, start.attack_point)
    agent.reset(snapshot)
    assert agent.step(snapshot).decision is not None


def hover(agent: sim2real.CombatAgent) -> sim2real.Snapshot:
    """Every drone hovering at its map start pose."""
    pos = np.array([u.start_pos for u in agent.spec.units])
    yaw = np.array([u.start_yaw for u in agent.spec.units])
    quat = np.stack([0 * yaw, 0 * yaw, np.sin(yaw / 2), np.cos(yaw / 2)], -1)
    return sim2real.Snapshot.from_arrays(pos, np.zeros_like(pos), quat)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("pos", np.zeros((3, 3)), "shape"),
        ("pos", "nan", "ally_b"),
        ("quat", "half", "enemy_a"),
        ("valid", "one", "enemy_b"),
    ],
)
def test_invalid_snapshots_are_refused_without_acting(
    run: Path, field: str, value: object, message: str
):
    """A bad snapshot raises, names the drone, and leaves the agent where it was."""
    agent = sim2real.load(run, ids=IDS)
    good = hover(agent)
    agent.reset(good)
    agent.step(good)
    arrays = {k: np.array(getattr(good, k)) for k in ("pos", "vel", "quat", "valid")}
    if isinstance(value, np.ndarray):
        arrays[field] = value
    elif value == "nan":
        arrays["pos"][1, 0] = np.nan
    elif value == "half":
        arrays["quat"][2] *= 0.5
    else:  # "one": a drone reported stale
        arrays["valid"][3] = False
    bad = sim2real.Snapshot.from_arrays(**arrays)
    before = agent.tick_index
    with pytest.raises(sim2real.InvalidSnapshot, match=message):
        agent.step(bad)
    assert agent.tick_index == before
    agent.step(good)  # The agent goes on from the same state


def test_snapshots_by_id_and_sequence_numbers(run: Path):
    """Measurements keyed by drone id, a missing drone refused, snapshots must move forward."""
    agent = sim2real.load(run, ids=IDS)
    good = hover(agent)
    by_id = {name: (good.pos[i], good.vel[i], good.quat[i]) for i, name in enumerate(IDS)}
    snapshot = agent.snapshot_from(by_id)
    np.testing.assert_array_equal(snapshot.pos, good.pos)
    agent.reset(snapshot)
    agent.step(snapshot)
    missing = {k: v for k, v in by_id.items() if k != "enemy_a"}
    with pytest.raises(sim2real.InvalidSnapshot, match="enemy_a"):
        agent.step(agent.snapshot_from(missing))
    numbered = sim2real.Snapshot.from_arrays(good.pos, good.vel, good.quat, seq=5)
    agent.step(numbered)
    with pytest.raises(sim2real.InvalidSnapshot, match="does not follow"):
        agent.step(numbered)


def test_load_actor_acts_on_observations_built_elsewhere(run: Path):
    """The actor alone maps observations and masks to available actions."""
    actor = sim2real.load_actor(run)
    agent = sim2real.load(run)
    snapshot = hover(agent)
    agent.reset(snapshot)
    obs, avail = np.asarray(agent.obs), np.asarray(agent.state.avail)
    actions, hidden = actor(obs, avail)
    assert actions.shape == (2,) and all(avail[i, a] for i, a in enumerate(actions))
    again, _ = actor(obs, avail, hidden)
    assert again.shape == (2,)


SMAX_GAME = {"ticks_per_step": 6, "enemy_policy_mode": "smax", "smax_scan_range": 4.0}


def test_make_with_the_heuristic_reproduces_the_env():
    """`make(policy="smax")` on Crazyflow flies exactly as CombatEnv with SMAX allies."""
    from crazyflow_experiments.combat.env import CombatEnv

    env = CombatEnv("lab_2vs2", **SMAX_GAME)
    root, reset_key = jax.random.key(0), jax.random.key(3)
    obs, state = env.reset(reset_key)
    memory, step = env.heuristic_state(state, "ally"), jax.jit(env.step_env)
    ref = []
    for d in range(25):
        act_key, step_key = decision_keys(root, d)
        actions, memory = env.heuristic_actions(act_key, memory, state, "ally")
        obs, state, _, done, _ = step(
            step_key, state, {a: actions[i] for i, a in enumerate(env.agents)}
        )
        ref.append((np.asarray(actions), np.asarray(state.sim.states.pos[0])))
        if bool(done["__all__"]):
            break
    agent = sim2real.make("lab_2vs2", policy="smax", seed=0, **SMAX_GAME)
    backend = sim2real.CrazyflowBackend(env, jax.random.key(9))
    start, snapshot = backend.reset(reset_key)
    agent.reset(snapshot, start)
    got = []
    while len(got) < len(ref):
        result = agent.step(snapshot)
        if result.decision is not None:
            actions = result.decision.actions
        if result.done:
            break
        snapshot = backend.step(result)
        if agent.tick_index % 6 == 0:
            got.append((actions, np.asarray(backend.world.sim.states.pos[0])))
    assert len(got) == len(ref)
    for d, ((a0, p0), (a1, p1)) in enumerate(zip(ref, got)):
        np.testing.assert_array_equal(a1, a0, err_msg=f"decision {d}")
        np.testing.assert_array_equal(p1, p0, err_msg=f"decision {d}")


def test_make_records_its_policy_and_game():
    """A checkpoint-free agent has a full spec and a manifest naming its policy and options."""
    agent = sim2real.make("lab_2vs1", policy="smax", ids=["a", "b", "e"], **SMAX_GAME)
    m = agent.manifest
    assert m["policy"] == "smax" and m["checkpoint"] is None and m["map"] == "lab_2vs1"
    assert m["game_options"]["enemy_policy_mode"] == "smax"
    assert m["game_options"]["smax_scan_range"] == 4.0
    assert agent.spec.api_version == sim2real.__version__ and agent.spec.ids == ("a", "b", "e")


def run_decisions(agent: sim2real.CombatAgent, n: int) -> list[np.ndarray]:
    """The allies' actions of the first n decisions, the drones hovering in place."""
    snapshot = hover(agent)
    agent.reset(snapshot)
    actions = []
    while len(actions) < n:
        result = agent.step(snapshot)
        if result.decision is not None:
            actions.append(result.decision.actions)
    return actions


def test_a_script_plays_its_actions_then_stops():
    """An array of actions is played decision by decision, then every ally stops."""
    script = np.array([[2, 3], [8, 9]])
    agent = sim2real.make("lab_2vs2", policy=script, ticks_per_step=6)
    actions = run_decisions(agent, 3)
    np.testing.assert_array_equal(np.stack(actions[:2]), script)
    np.testing.assert_array_equal(actions[2], [1, 1])
    assert agent.manifest["policy"] == "scripted"


def test_a_policy_of_your_own_is_used_as_it_is():
    """Any object with `reset` and `act` plays the allies; here one that always stops."""

    class AlwaysStop:
        def reset(self, state: object) -> int:
            return 0

        def act(self, key, obs, avail, carry, state, quat) -> tuple[np.ndarray, int]:  # noqa: ANN001
            assert obs.shape == (2, agent.spec.obs_size) and avail.shape == (
                2,
                agent.spec.n_actions,
            )
            return np.ones(2, np.int32), carry + 1

    policy = AlwaysStop()
    assert isinstance(policy, sim2real.Policy)
    agent = sim2real.make("lab_2vs2", policy=policy, ticks_per_step=6)
    assert all((a == 1).all() for a in run_decisions(agent, 3))
    assert agent.manifest["policy"] == "AlwaysStop"


@pytest.mark.parametrize(
    "policy, message", [("greedy", "Unknown policy"), (np.array([[0, 99]]), "must lie in")]
)
def test_make_refuses_a_bad_policy(policy: object, message: str):
    """An unknown policy name or actions outside the action space are refused."""
    with pytest.raises(ValueError, match=message):
        sim2real.make("lab_2vs2", policy=policy)


def test_the_evaluation_command_evaluates_runs_and_the_heuristic(run: Path):
    """Rows for the run against its own and other enemies, and the heuristic in the same env."""
    from crazyflow_experiments.combat.sim2real.evaluate import evaluate_runs, markdown

    rows = evaluate_runs([run], 8, 0, [None, "smax"], synchronous=True, baseline=True)
    assert len(rows) == 4
    assert any(k.endswith("vs heuristic") for k in rows) and any(
        k.endswith("vs smax") for k in rows
    )
    for r in rows.values():
        assert r["won"] + r["lost"] + r["draw"] == pytest.approx(100.0)
    assert markdown(rows, 8, True).count("\n| ") == 5  # Header and four rows


def test_the_synchronous_baseline_drops_the_runs_perturbations(tmp_path: Path):
    """A run trained with delays and noise is evaluated without any under `SYNCHRONOUS`."""
    from crazyflow_experiments.combat.sim2real.evaluate import SYNCHRONOUS

    perturbed = write_checkpoint(
        tmp_path / "perturbed",
        {"ticks_per_step": 6, "cmd_delay": 0.02, "tick_jitter": 0.1, "obs_noise": [0.001, 0.02, 0]},
    )
    assert run_env(perturbed).cmd_delay == 0.02
    env = run_env(perturbed, **SYNCHRONOUS)
    assert (env.delay_steps, env.jitter_steps, env.telemetry_steps) == (0, 0, 0)
    assert not env.measured
