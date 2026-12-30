"""The combat agent: the game core and the allies' policy, one snapshot of the drones per tick.

`CombatAgent` plays the game of `game/core.py` on measured drones. It owns the game state, the
policy's carry and the decision clock, and nothing else: it neither talks to drones nor keeps time,
so the same agent runs against Crazyflow (`backends/crazyflow.py`), a recorded log or real drones,
driven by whatever loop delivers the snapshots. Every call of `tick` takes the snapshot of the
drones at the start of a tick and returns the setpoints they fly until the next one:

    agent.reset(snapshot)                  # or reset(snapshot, start) with explicit start poses
    while not result.done:
        result = agent.step(snapshot)
        snapshot = <the drones fly result.setpoint for 1 / 30 s, then are measured>

Every snapshot is checked before the agent acts on it: shapes, finite values, unit quaternions and
the validity flags. An invalid snapshot raises `InvalidSnapshot` naming the drones, and the state of
the agent is left as it was, so a runtime can stop the drones safely and decide what comes next.

A step does what one tick of `CombatEnv._step` does, with the same game functions in the same
order and the same keys:

    - the snapshot commits the previous tick: the live units take its poses;
    - at a decision boundary (every `ticks_per_step` ticks) the previous decision ends (reward,
      termination), the allies observe and act, and the game decides;
    - in a later tick of a decision the units re-target, or the tick is frozen once a faction is
      gone, as in the env;
    - the game's tick computes ORCA, lasers, contacts and the setpoints from the snapshot.

The decision keys come from the agent's root key: decision d uses `split(fold_in(root, d))` into
the policy's key and the step key, the step key as `CombatEnv.step_env` takes it. The game runs
jitted on the default JAX device, the CPU on a deployment machine.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow_experiments.combat import geometry
from crazyflow_experiments.combat.game.contract import GAME_FREQ
from crazyflow_experiments.combat.game.core import STEP_STREAMS
from crazyflow_experiments.combat.sim2real.types import (
    AgentSpec,
    DecisionRecord,
    Snapshot,
    StartPoses,
    TickResult,
    UnitSpec,
)

QUAT_TOLERANCE = 1e-3  # Largest deviation of a quaternion's norm from one that is renormalized

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from crazyflow_experiments.combat.game.core import CombatGame


class InvalidSnapshot(ValueError):
    """A snapshot the agent refuses to act on."""


def decision_keys(root: jax.Array, index: int) -> tuple[jax.Array, jax.Array]:
    """The policy key and the step key of decision `index`."""
    act_key, step_key = jax.random.split(jax.random.fold_in(root, index))
    return act_key, step_key


class CombatAgent:
    """The game and the allies' policy on a stream of snapshots."""

    def __init__(
        self,
        game: CombatGame,
        policy: object,
        key: jax.Array,
        ids: Sequence[str] | None = None,
        api_version: str = "",
    ):
        """An agent for one game.

        Args:
            game: The rules, e.g. from `contract.game_for(checkpoint)`.
            policy: The allies' policy, see `policies.py`.
            key: Root key of the episode's decisions.
            ids: The caller's names of the drones in game order, allies first. Their indices if
                None.
            api_version: Version of the interface, recorded in the spec.
        """
        self.game, self.policy, self.root = game, policy, key
        n = game.n_units
        ids = [str(i) for i in range(n)] if ids is None else [str(i) for i in ids]
        if len(ids) != n or len(set(ids)) != n:
            raise ValueError(f"Need {n} distinct drone ids in game order, got {ids}")
        m = game.map
        low, high = m.arena_box
        self.spec = AgentSpec(
            map=m.name,
            arena=(tuple(float(x) for x in low), tuple(float(x) for x in high)),
            units=tuple(
                UnitSpec(
                    index=i,
                    id=ids[i],
                    faction="ally" if m.is_ally[i] else "enemy",
                    hp=float(m.hp[i]),
                    attack_range=float(m.attack_range[i]),
                    speed=float(m.speed[i]),
                    start_pos=tuple(float(x) for x in m.start_pos[i]),
                    start_yaw=float(m.start_rpy[i, 2]),
                )
                for i in range(n)
            ),
            game_freq=GAME_FREQ,
            ticks_per_step=game.ticks_per_step,
            obs_size=game.obs_size,
            n_actions=game.n_actions,
            api_version=api_version,
        )
        self.k = game.ticks_per_step
        self._decide = jax.jit(game.decide)
        self._tick = jax.jit(game.tick)
        self._commit = jax.jit(game.commit)
        self._retarget = jax.jit(game.retarget)
        self._observe = jax.jit(game.observe)
        self._end = jax.jit(game.end_decision)
        self._outcome = jax.jit(game.outcome)
        self._over = jax.jit(game.over)
        self._initial = jax.jit(game.initial_state)
        self.state = None

    def snapshot_from(self, measurements: Mapping[str, tuple], t: float | None = None) -> Snapshot:
        """A snapshot from measurements keyed by the drones' ids: `{id: (pos, vel, quat)}`.

        A drone missing from `measurements` is marked invalid, which the next step refuses.
        """
        n = self.game.n_units
        pos, vel = np.zeros((n, 3), np.float32), np.zeros((n, 3), np.float32)
        quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0], np.float32), (n, 1))
        valid = np.zeros(n, bool)
        for i, name in enumerate(self.spec.ids):
            if name in measurements:
                pos[i], vel[i], quat[i] = measurements[name]
                valid[i] = True
        unknown = set(measurements) - set(self.spec.ids)
        if unknown:
            raise InvalidSnapshot(f"Measurements of unknown drones {sorted(unknown)}")
        return Snapshot.from_arrays(pos, vel, quat, valid, t)

    def start_poses(self, snapshot: Snapshot) -> StartPoses:
        """The start poses of an episode from the drones as they hover at its start.

        smaclike's units start at the drones' positions with `[roll, pitch]` as their heading (a
        quirk of the original), and the enemies attack-move to the map's attack points.
        """
        rpy = np.asarray(geometry.quat_to_rpy(jnp.asarray(snapshot.quat)))
        return StartPoses(
            unit_pos=np.asarray(snapshot.pos, np.float32),
            unit_heading=rpy[:, :2].astype(np.float32),
            attack_point=np.asarray(self.game.map.attack_point, np.float32),
        )

    def reset(self, snapshot: Snapshot, start: StartPoses | None = None):
        """Start an episode from the first snapshot, and the start poses if given.

        Args:
            snapshot: The drones at the start, hovering at their start poses. The first `step`
                takes this snapshot again, as `CombatEnv` steps from its reset state.
            start: The units' start poses, as a simulated backend reports them. None derives them
                from the snapshot, see `start_poses`.
        """
        snapshot = self._checked(snapshot, first=True)
        self._last_seq = snapshot.seq - 1  # The first step acts on this same snapshot
        start = self.start_poses(snapshot) if start is None else start
        state = self._initial(
            jnp.asarray(start.unit_pos, jnp.float32),
            jnp.asarray(start.unit_heading, jnp.float32),
            jnp.asarray(start.attack_point, jnp.float32),
        )
        self.obs, _, avail = self._observe(state, jnp.asarray(snapshot.quat))
        self.state = state.replace(avail=avail)
        self.carry = self.policy.reset(self.state)
        self.tick_index = 0
        self.decision = None
        self.done = False

    def _checked(self, snapshot: Snapshot, first: bool = False) -> Snapshot:
        """The snapshot, numbered and with renormalized quaternions, or `InvalidSnapshot`."""
        n = self.game.n_units
        shapes = {"pos": (n, 3), "vel": (n, 3), "quat": (n, 4), "valid": (n,)}
        for name, shape in shapes.items():
            got = np.shape(getattr(snapshot, name))
            if got != shape:
                raise InvalidSnapshot(f"{name} has shape {got}, the game needs {shape}")
        ids = self.spec.ids
        invalid = ~np.asarray(snapshot.valid, bool)
        values = np.concatenate([snapshot.pos, snapshot.vel, snapshot.quat], axis=1)
        invalid |= ~np.isfinite(values).all(axis=1)
        norm = np.linalg.norm(snapshot.quat, axis=1)
        invalid |= np.abs(norm - 1.0) > QUAT_TOLERANCE
        if invalid.any():
            bad = [ids[i] for i in np.flatnonzero(invalid)]
            raise InvalidSnapshot(f"Invalid measurements of drones {bad}")
        quat = np.asarray(snapshot.quat, np.float32)
        if np.abs(norm - 1.0).max() > 1e-5:  # Leave exact quaternions bit for bit as they are
            quat = (quat / norm[:, None]).astype(np.float32)
        seq = snapshot.seq
        last = None if first else self._last_seq
        if seq is None:
            seq = 0 if last is None else last + 1
        elif last is not None and seq <= last:
            raise InvalidSnapshot(f"Snapshot {seq} does not follow snapshot {last}")
        self._last_seq = seq
        return Snapshot(seq, snapshot.t, snapshot.pos, snapshot.vel, quat, snapshot.valid)

    def step(self, snapshot: Snapshot, avoid: np.ndarray | None = None) -> TickResult:
        """One tick on the snapshot of the drones at its start, see the module docstring.

        Args:
            snapshot: The drones at the start of the tick.
            avoid: Drones in the air that collision avoidance must keep clear of, shape (n,). None
                for the live units only, as in training. On real drones a dead drone stays in the
                air until it has landed, so the lifecycle passes every airborne drone.

        Raises:
            InvalidSnapshot: On a snapshot the agent must not act on. The agent is unchanged.
            RuntimeError: After the episode ended, until the next `reset`.
        """
        if self.done:
            raise RuntimeError("The episode is over, reset the agent")
        snapshot = self._checked(snapshot)
        pos, vel, quat = (jnp.asarray(x) for x in (snapshot.pos, snapshot.vel, snapshot.quat))
        state = self.state
        if self.tick_index > 0:
            state = self._commit(state, pos, quat)
        phase = self.tick_index % self.k
        reward = record = None
        if phase == 0:
            if self.tick_index > 0:  # The previous decision ends
                state = self._end(state, self.act, self.decision.enemy_policy)
                obs, _, avail = self._observe(state, quat)
                state = state.replace(avail=avail)
                r, done, _, _ = self._outcome(state, self.hit_reward, self.ally_crashed)
                reward, self.obs = float(r), obs
                if bool(done):
                    self.state, self.done = state, True
                    return self._done_result(snapshot, state, reward)
            index = self.tick_index // self.k
            act_key, step_key = decision_keys(self.root, index)
            act, self.carry = self.policy.act(
                act_key, np.asarray(self.obs), np.asarray(state.avail), self.carry, state, quat
            )
            self.act = jnp.asarray(act, jnp.int32)
            record = DecisionRecord(
                index, np.asarray(self.obs), np.asarray(state.avail), np.asarray(act)
            )
            self.decision = self._decide(step_key, state, self.act, quat)
            target, collision = self.decision.target, self.decision.collision
            tick_key = step_key
            self.later_keys = jax.random.split(
                jax.random.fold_in(step_key, STEP_STREAMS["ticks"]), max(self.k - 1, 1)
            )
            self.hit_reward = jnp.float32(0.0)
            self.ally_crashed = jnp.int32(0)
        else:
            if bool(self._over(state)):  # The env freezes the rest of the decision
                self.state = state
                self.tick_index += 1
                return self._hold(snapshot, state)
            target, collision = self._retarget(state)
            tick_key = self.later_keys[phase - 1]
        alive_before = np.asarray(state.alive)
        cd_before = np.asarray(state.cooldown)
        avoid = None if avoid is None else jnp.asarray(avoid, bool)
        state, out = self._tick(
            tick_key, state, self.decision.unit_act, target, collision, pos, vel, quat, avoid
        )
        cd_after = np.asarray(state.cooldown)
        target_np = np.asarray(target)
        fired = (
            (cd_after > np.maximum(cd_before - self.game.dt, 0.0) + 1e-6)
            & alive_before
            & (target_np >= 0)
        )
        self.hit_reward = self.hit_reward + out.hit_reward
        self.ally_crashed = self.ally_crashed + out.ally_crashed
        self.state = state
        self.tick_index += 1
        return TickResult(
            seq=snapshot.seq,
            setpoint=np.asarray(out.setpoint),
            alive=np.asarray(state.alive),
            reward=reward,
            decision=record,
            orca_vel=np.asarray(out.orca_vel),
            shots=np.asarray(out.attacking),
            info={
                "pref_vel": np.asarray(out.pref_vel),
                "crashed": np.asarray(out.crashed),
                "hp": np.asarray(state.hp),
                "cooldown": cd_after,
                "target": np.asarray(state.target),
                "fired": fired,
                "fired_target": np.where(fired, target_np, -1),
            },
        )

    def _hold(self, snapshot: Snapshot, state: object) -> TickResult:
        """A frozen tick: every drone holds its measured pose."""
        return TickResult(
            seq=snapshot.seq,
            setpoint=self._hold_setpoint(snapshot),
            alive=np.asarray(state.alive),
            frozen=True,
            info={
                "hp": np.asarray(state.hp),
                "cooldown": np.asarray(state.cooldown),
                "target": np.asarray(state.target),
            },
        )

    def _done_result(self, snapshot: Snapshot, state: object, reward: float) -> TickResult:
        """The end of the episode: the outcome, and every drone holding its pose."""
        a = self.game.num_allies
        alive = np.asarray(state.alive)
        outcome = "won" if not alive[a:].any() else "lost" if not alive[:a].any() else "draw"
        return TickResult(
            seq=snapshot.seq,
            setpoint=self._hold_setpoint(snapshot),
            alive=alive,
            frozen=True,
            done=True,
            outcome=outcome,
            reward=reward,
            info={
                "hp": np.asarray(state.hp),
                "cooldown": np.asarray(state.cooldown),
                "target": np.asarray(state.target),
            },
        )

    @staticmethod
    def _hold_setpoint(snapshot: Snapshot) -> np.ndarray:
        """Setpoints that hold every drone at its measured position and yaw."""
        from scipy.spatial.transform import Rotation

        yaw = Rotation.from_quat(np.asarray(snapshot.quat)).as_euler("xyz")[:, 2]
        n = len(yaw)
        quat = np.stack([np.zeros(n), np.zeros(n), np.sin(yaw / 2), np.cos(yaw / 2)], -1)
        zeros = np.zeros((n, 3))
        return np.concatenate([snapshot.pos, zeros, zeros, quat, zeros], -1).astype(np.float32)

    tick = step  # The name of milestone 3
