"""Record reference steps of the smaclike ORCA3D for the parity test of the JAX port.

Runs the original `MACAEnv.step` on random scenes and stores inputs and outputs in
`tests/data/orca3d_reference.npz`. It needs the smaclike package of maddpg_drone and its
dependencies (numpy, pandas, scipy), not JAX, so it runs in the maddpg_drone environment:

    ~/anaconda3/envs/pyb_rec/bin/python crazyflow_experiments/combat/orca_reference.py \
        --maddpg-drone ~/pjw/drone_stable/maddpg_drone

Scenes cover the empty, box, corridor and box v2 obstacle presets, with overlapping drones, drones
inside obstacles, standing drones, goals within reach and agents that MACAEnv skips. Every scene is
stepped twice, as the original and with ties broken toward the current velocity
(`tie_to_velocity`).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

OUTPUT = Path(__file__).parents[2] / "tests" / "data" / "orca3d_reference.npz"
PRESETS = ("EMPTY", "BOX", "CORRIDOR", "BOX_V2")
N_SCENES = 150
DT = 1 / 30  # SimpleCAAviary runs the MACA env at ctrl_freq
RADIUS = np.full(6, 0.15)  # All drone unit types have size 0.3
PREF_SPEED = np.array([0.8, 0.8, 0.8, 0.8, 0.6, 0.8])  # DRONE / WEAK_DRONE 0.8, STRONG_DRONE 0.6


def random_unit(rng: np.random.Generator, n: int) -> np.ndarray:
    """Random unit vectors of shape (n, 3)."""
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def random_scene(rng: np.random.Generator, low: np.ndarray, high: np.ndarray) -> dict:
    """Random agent states inside the box [low, high]."""
    n = len(RADIUS)
    pos = rng.uniform(low, high, size=(n, 3))
    if rng.random() < 0.4:  # Overlapping pair, inside the drone radii or only the padded ones
        pos[1] = pos[0] + random_unit(rng, 1)[0] * rng.uniform(0.05, 0.4)
    vel = random_unit(rng, n) * rng.uniform(0.0, 1.0, size=(n, 1))
    vel[rng.random(n) < 0.15] = 0.0
    vel[rng.random(n) < 0.05] *= 3e-6
    goal = pos + random_unit(rng, n) * rng.uniform(0.0, 2.0, size=(n, 1))
    near = rng.random(n) < 0.1
    goal[near] = pos[near] + random_unit(rng, int(near.sum())) * 0.15
    active = rng.random(n) < 0.85
    active[rng.integers(n)] = True
    return {
        "pos": pos,
        "vel": vel,
        "goal": goal,
        "heading": np.c_[rng.uniform(-np.pi, np.pi, (n, 2)) * [1, 0.25], np.zeros(n)],
        "active": active,
        "at_goal": active & (rng.random(n) < 0.05),
        "collision": active & (rng.random(n) < 0.08),
    }


def run_original(
    scene: dict, obstacles: list, tie_to_velocity: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One MACAEnv.step on the scene, returning velocities and the at goal and collision flags."""
    from smaclike.mamp.agents.agent import Agent
    from smaclike.mamp.envs.mampenv import MACAEnv
    from smaclike.mamp.policies.orca3dPolicy import ORCA3DPolicy
    from smaclike.util.faction import Faction

    slots = np.flatnonzero(scene["active"])
    agents = []
    for agent_id, k in enumerate(slots):
        agent = Agent(
            start_pos=np.r_[scene["pos"][k], scene["heading"][k]],
            goal_pos=np.r_[scene["goal"][k], scene["heading"][k]],
            vel=scene["vel"][k].copy(),
            radius=RADIUS[k],
            pref_speed=PREF_SPEED[k],
            policy=ORCA3DPolicy,
            id=agent_id,
            faction=Faction.ALLY,
            dt=DT,
        )
        agent.is_at_goal = bool(scene["at_goal"][k])
        agent.is_collision = bool(scene["collision"][k])
        agent.tie_to_velocity = tie_to_velocity
        agents.append(agent)
    env = MACAEnv()
    env.set_agents(agents, obstacles=obstacles)
    env.step()

    vel = np.zeros_like(scene["vel"])
    at_goal, collision = scene["at_goal"].copy(), scene["collision"].copy()
    for agent, k in zip(agents, slots):
        vel[k] = agent.vel_global_frame
        at_goal[k] = agent.is_at_goal
        collision[k] = agent.is_collision
    return vel, at_goal, collision


def main(maddpg_drone: Path, seed: int = 0):
    """Record the reference steps of every preset."""
    sys.path.insert(0, str(maddpg_drone))
    from smaclike.obstacle.obstacle import ObstaclePreset

    rng = np.random.default_rng(seed)
    data = {"dt": DT, "radius": RADIUS, "pref_speed": PREF_SPEED}
    for preset in PRESETS:
        map_size, obstacles, _ = ObstaclePreset[preset].value
        obstacle_pos = np.array([o.pos_global_frame for o in obstacles]).reshape(-1, 3)
        obstacle_radius = np.array([o.radius for o in obstacles])
        if obstacles:
            low, high = obstacle_pos.min(0) - 0.5, obstacle_pos.max(0) + 0.5
            low[2] = 0.05
        else:
            half = np.array(map_size, dtype=float) / 2
            low, high = (
                np.array([-half[0], -half[1], 0.05]),
                np.array([half[0], half[1], 2 * half[2]]),
            )
        scenes = [random_scene(rng, low, high) for _ in range(N_SCENES)]
        outputs = [run_original(scene, obstacles) for scene in scenes]
        for key in scenes[0]:
            data[f"{preset}/{key}"] = np.stack([s[key] for s in scenes])
        tie_outputs = [run_original(scene, obstacles, tie_to_velocity=True) for scene in scenes]
        for i, key in enumerate(("vel_out", "at_goal_out", "collision_out")):
            data[f"{preset}/{key}"] = np.stack([o[i] for o in outputs])
            data[f"{preset}/{key}_tie"] = np.stack([o[i] for o in tie_outputs])
        data[f"{preset}/obstacle_pos"] = obstacle_pos
        data[f"{preset}/obstacle_radius"] = obstacle_radius
        logger.info(f"{preset}: {len(obstacles)} obstacles, {N_SCENES} scenes")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, **data)
    logger.info(f"Saved {OUTPUT}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--maddpg-drone", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(args.maddpg_drone.expanduser(), args.seed)
