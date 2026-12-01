"""Crazyflow as the agent's drones: the physics of `CombatEnv`, with its perturbations, and no game.

`CrazyflowBackend` holds the Crazyflow world of a `CombatEnv` (the drones' states, the setpoints in
flight and the last measurement) and flies the setpoints a `CombatAgent` returns, tick by tick. It
reuses the env's own physics, `CombatEnv._fly`, its parking of the dead and its measurement, so
every option the env trains with, the drone model, the LED ring, the randomization, measurement
noise, telemetry and command delays and tick jitter, applies here unchanged. With none of them the
agent on this backend reproduces `CombatEnv` rollouts.

The game state stays with the agent. The backend reports what the drones' sensors see as a
`Snapshot`, parks the drones the agent reports dead, as the env does, and freezes while the agent
holds a finished fight.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.spatial.transform import Rotation as R

from crazyflow_experiments.combat import drone
from crazyflow_experiments.combat.game import pytree
from crazyflow_experiments.combat.sim2real.types import Snapshot, StartPoses

if TYPE_CHECKING:
    from crazyflow.sim.data import SimData
    from jax import Array

    from crazyflow_experiments.combat.env import CombatEnv, Measurement
    from crazyflow_experiments.combat.sim2real.types import TickResult


@pytree.dataclass
class World:
    """The simulated drones between two ticks."""

    sim: SimData
    setpoints: Array | None
    meas: Measurement | None


class CrazyflowBackend:
    """The drones of a `CombatEnv`, flown by the setpoints of an agent."""

    def __init__(self, env: CombatEnv, key: Array):
        """A backend on the env's sim and perturbations.

        Args:
            env: The env whose drones, physics and perturbations to use. Its game is not used.
            key: Root key of the tick keys, which only `tick_jitter` draws from.
        """
        self.env, self.root = env, key
        self._fly = jax.jit(self._fly_fn)

    @classmethod
    def from_run(cls, run: Path | str, seed: int = 0, **physics: object) -> CrazyflowBackend:
        """The drones of the env a checkpoint trained in, with physics options replaced.

        Args:
            run: The run directory or its `actor.th`.
            seed: Seed of the tick keys.
            **physics: CombatEnv options that replace the run's, e.g. `cmd_delay=0.02`.
        """
        from crazyflow_experiments.combat.policy import run_env

        return cls(run_env(Path(run), **physics), jax.random.key(seed))

    def reset(self, key: Array, on_pads: bool = False) -> tuple[StartPoses, Snapshot]:
        """Start an episode as `env.reset(key)` does: the start poses and the first snapshot.

        Args:
            key: The env's reset key.
            on_pads: Put the drones on the floor below their start poses, level, at rest, to take
                off from there as real drones do, instead of hovering at the start poses.
        """
        _, state = self.env.reset(key)
        sim, setpoints = state.sim, state.setpoints
        if on_pads:
            s = sim.states
            yaw = R.from_quat(s.quat[0]).as_euler("xyz")[:, 2]
            zeros = jnp.zeros_like(yaw)
            level = R.from_euler("xyz", jnp.stack([zeros, zeros, yaw], -1)).as_quat()
            level = level.astype(s.quat.dtype)
            pads = s.pos.at[..., 2].set(0.0)
            sim = sim.replace(
                states=s.replace(
                    pos=pads,
                    vel=jnp.zeros_like(s.vel),
                    quat=level[None],
                    ang_vel=jnp.zeros_like(s.ang_vel),
                )
            )
            if setpoints is not None:  # The setpoints in flight hold the drones on their pads
                hold = jnp.concatenate(
                    [pads[0], jnp.zeros((pads.shape[1], 6)), level, jnp.zeros((pads.shape[1], 3))],
                    -1,
                )
                setpoints = jnp.broadcast_to(hold.astype(setpoints.dtype), setpoints.shape)
        meas = self.env._measure(sim, None) if self.env.measured else None
        self.world = World(sim=sim, setpoints=setpoints, meas=meas)
        self.seq = 0
        start = StartPoses(
            np.asarray(state.unit_pos),
            np.asarray(state.unit_heading),
            np.asarray(state.attack_point),
        )
        return start, self._snapshot()

    def step(self, result: TickResult) -> Snapshot:
        """Fly one tick of the agent's setpoints, park the dead, and measure the drones."""
        if result.frozen:
            self.seq += 1
            return self._snapshot()
        return self.fly(result.setpoint, park=~np.asarray(result.alive))

    def fly(self, setpoint: np.ndarray, park: np.ndarray | None = None) -> Snapshot:
        """Fly one tick of setpoints, park the given drones out of the world, measure the drones.

        Args:
            setpoint: Full state setpoint of every drone, shape (n, 16).
            park: Drones to move out of the world, as training does with the dead. None parks none,
                which is what a lifecycle that retires and lands the dead wants.
        """
        n = self.env.n_units
        park = np.zeros(n, bool) if park is None else np.asarray(park, bool)
        key = jax.random.fold_in(self.root, self.seq)
        self.world = self._fly(self.world, jnp.asarray(setpoint), jnp.asarray(~park), key)
        self.seq += 1
        return self._snapshot()

    def _fly_fn(self, world: World, setpoint: Array, alive: Array, key: Array) -> World:
        env = self.env
        sim, setpoints, telemetry = env._fly(world.sim, world.setpoints, setpoint, key)
        hover = drone.hover_rotor_vel(sim.params) if env.own_physics else env.hover
        sim = drone.park(sim, ~alive, hover)
        meas = env._measure(sim, telemetry) if env.measured else None
        return World(sim=sim, setpoints=setpoints, meas=meas)

    def _snapshot(self) -> Snapshot:
        world = self.world
        if world.meas is not None:
            pos, vel, quat = world.meas.pos, world.meas.vel, world.meas.quat
        else:
            s = world.sim.states
            pos, vel, quat = s.pos[0], s.vel[0], s.quat[0]
        n = pos.shape[0]
        return Snapshot(
            seq=self.seq,
            t=self.seq / drone.CTRL_FREQ,
            pos=np.asarray(pos),
            vel=np.asarray(vel),
            quat=np.asarray(quat),
            valid=np.ones(n, bool),
        )
