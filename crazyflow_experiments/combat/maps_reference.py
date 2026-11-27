"""Record the maps as the pybullet SimpleCAAviary builds them, for the tests of `maps.py`.

Builds the original environment for every map with enemies and stores its units, unit stats,
obstacles, attack points and sizes. Each map is built in a fresh process, since smaclike writes the
enemy scan range into the unit type it shares across environments, as a training run would build
it. Runs in a Python environment with gym-pybullet-drones and smaclike, not in a Pixi environment:

    python crazyflow_experiments/combat/maps_reference.py --maddpg-drone ~/pjw/drone_stable/maddpg_drone
"""

from __future__ import annotations

import argparse
import contextlib
import io
import logging
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

OUTPUT = Path(__file__).parents[2] / "tests" / "data" / "maps_reference.npz"
MAP_DIR = Path(__file__).parent / "maps"


def record_map(name: str, data: dict):
    """Build SimpleCAAviary on the map and store what the environment reads from it."""
    from gym_pybullet_drones.envs.SimpleCAAviary import SimpleCAAviary
    from gym_pybullet_drones.utils.enums import ActionType, ObservationType

    with contextlib.redirect_stdout(io.StringIO()):  # The original prints on every reset
        env = SimpleCAAviary(
            map_name=name, act=ActionType.VEL, obs=ObservationType.CTDE, random_init=False
        )
    units = [env.all_units[k] for k in sorted(env.all_units)]
    record = {
        "start_pos": env.initial_xyzs,
        "start_rpy": env.initial_rpys,
        "attack_point": np.array(env.map_info.attack_point, dtype=float)[: env.n_enemies],
        "is_ally": np.array([k < env.n_agents for k in sorted(env.all_units)]),
        "hp": np.array([u.max_hp for u in units], dtype=float),
        "damage": np.array([u.damage for u in units], dtype=float),
        "cooldown": np.array([u.max_cooldown for u in units], dtype=float),
        "speed": np.array([u.pref_speed for u in units], dtype=float),
        "ang_speed": np.array([u.max_ang_vel for u in units], dtype=float),
        "attack_range": np.array([u.attack_range for u in units], dtype=float),
        "radius": np.array([u.radius for u in units], dtype=float),
        "scan_range": np.array([u.minimum_scan_range for u in units], dtype=float),
        "map_size": np.array(
            [env.map_info.width, env.map_info.length, env.map_info.height], dtype=float
        ),
        "obstacle_pos": np.array([o.pos_global_frame for o in env.map_info.maca_obs]).reshape(
            -1, 3
        ),
        "obstacle_radius": np.array([o.radius for o in env.map_info.maca_obs], dtype=float),
        "boxes": np.array(
            [[*b["pos"], *b["ori"], *b["size"]] for b in env.map_info.render_obs], dtype=float
        ).reshape(-1, 10),
        "sizes": np.array([env.obs_size, env.state_size, env.n_actions]),
    }
    env.close()
    for key, value in record.items():
        data[f"{name}/{key}"] = value


def main(maddpg_drone: Path):
    """Record every map with enemies, each in a fresh process."""
    names = sorted(p.stem for p in MAP_DIR.glob("*.json") if p.stem != "test_1vs1_medium_empty_1")
    data = {"names": np.array(names)}  # test_1vs1_medium_empty_1 has no enemies to fight
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            out = Path(tmp) / f"{name}.npz"
            cmd = [sys.executable, __file__, "--maddpg-drone", str(maddpg_drone), "--map", name]
            subprocess.run([*cmd, "--out", str(out)], check=True, capture_output=True)
            data.update(np.load(out))
            logger.info(f"Map {name} done")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, **data)
    logger.info(f"Saved {OUTPUT}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--maddpg-drone", type=Path, required=True)
    parser.add_argument("--map", help="Record only this map, into --out")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.map is None:
        main(args.maddpg_drone.expanduser())
    else:
        sys.path.insert(0, str(args.maddpg_drone.expanduser()))
        single = {}
        record_map(args.map, single)
        np.savez(args.out, **single)
