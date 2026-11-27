"""Record reference results of the SimpleCAAviary geometry for the parity test of `geometry.py`.

Calls the original methods of SimpleCAAviary (`_calc_laser`, `__can_move`, `__find_neighbor`,
`rpy_to_global`), smaclike's `point_inside_sphere` and `point_inside_cone`, and pybullet's
`rayTest`, `getContactPoints` and `getEulerFromQuaternion` on random inputs, and stores them in
`tests/data/geometry_reference.npz`. It needs pybullet and the maddpg_drone sources, not JAX:

    ~/anaconda3/envs/pyb_rec/bin/python crazyflow_experiments/combat/geometry_reference.py \
        --maddpg-drone ~/pjw/drone_stable/maddpg_drone
"""

from __future__ import annotations

import argparse
import logging
import sys
import types
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

OUTPUT = Path(__file__).parents[2] / "tests" / "data" / "geometry_reference.npz"
LASER_PRESETS = ("BOX_V2", "BOX_SIMPLE", "EMPTY")
MOVE_PRESETS = ("BOX_V2", "CORRIDOR", "EMPTY")
N_DRONES = 5
RADIUS = np.full(N_DRONES, 0.15)
PREF_SPEED = np.array([0.8, 0.8, 0.8, 0.6, 0.8])
SCAN_RANGE = np.array([2.0, 2.0, 8.0, 8.0, 8.0])  # Allies keep the default, enemies get 4 * sight
IS_ALLY = np.array([True, True, False, False, False])
MIN_DRONE_GAP = 0.13  # Two hull radii and margins, so laser scenes have no interpenetrating hulls
CONTACT_PRESET = "BOX_V2"
CONTACT_SCENES = 1000


def random_quat(rng: np.random.Generator, n: int, max_tilt: float) -> np.ndarray:
    """Random xyzw quaternions with any yaw and a tilt up to max_tilt."""
    from scipy.spatial.transform import Rotation

    yaw = rng.uniform(-np.pi, np.pi, n)
    tilt = Rotation.from_rotvec(random_unit(rng, n) * rng.uniform(0, max_tilt, (n, 1)))
    return (tilt * Rotation.from_euler("z", yaw)).as_quat()


def random_unit(rng: np.random.Generator, n: int) -> np.ndarray:
    """Random unit vectors of shape (n, 3)."""
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def record_attitude(rng: np.random.Generator, data: dict):
    """getEulerFromQuaternion, getMatrixFromQuaternion and rpy_to_global."""
    import pybullet as p
    from gym_pybullet_drones.envs.SimpleCAAviary import SimpleCAAviary

    quat = np.concatenate([random_quat(rng, 2000, np.pi), random_quat(rng, 200, 0.3)])
    # Near the pitch singularity, where pybullet switches formulas
    gimbal = [
        p.getQuaternionFromEuler([r, s * (np.pi / 2 - e), y])
        for r, s, e, y in zip(
            rng.uniform(-np.pi, np.pi, 200),
            rng.choice([-1, 1], 200),
            rng.choice([0, 1e-6, 1e-3, 1e-2], 200),
            rng.uniform(-np.pi, np.pi, 200),
        )
    ]
    quat = np.concatenate([quat, gimbal])
    rpy = np.array([p.getEulerFromQuaternion(q) for q in quat])
    data["attitude/quat"] = quat
    data["attitude/rpy"] = rpy
    data["attitude/matrix"] = np.array([p.getMatrixFromQuaternion(q) for q in quat]).reshape(
        -1, 3, 3
    )
    data["attitude/heading"] = np.array([SimpleCAAviary.rpy_to_global(None, r) for r in rpy])


def record_targeting(rng: np.random.Generator, data: dict):
    """point_inside_sphere and point_inside_cone."""
    from smaclike.util import point_inside_cone, point_inside_sphere

    n = 5000
    center = rng.uniform(-2, 2, (n, 3))
    point = center + random_unit(rng, n) * rng.uniform(0, 1.5, (n, 1))
    heading = np.c_[rng.uniform(-np.pi, np.pi, n), rng.uniform(-0.6, 0.6, n), np.zeros(n)]
    fov = np.where(rng.random((n, 1)) < 0.7, np.pi / 3, rng.uniform(0.2, 2.0, (n, 2)))
    max_range = rng.choice([0.8, 1.0], n)
    cone = [
        point_inside_cone(c, q, h, f, [0.15, r])
        for c, q, h, f, r in zip(center, point, heading, fov, max_range)
    ]
    data["cone/center"], data["cone/point"], data["cone/heading"] = center, point, heading
    data["cone/fov"], data["cone/max_range"] = fov, max_range
    data["cone/inside"] = np.array([c[0] for c in cone])
    data["cone/azimuth_sign"] = np.array([c[1] for c in cone])
    data["cone/elevation_sign"] = np.array([0 if c[2] is None else c[2] for c in cone])
    data["cone/in_band"] = np.array([c[2] is not None for c in cone])
    data["sphere/inside"] = np.array(
        [point_inside_sphere(q, c, r) for c, q, r in zip(center, point, max_range)]
    )


def outside_boxes(pos: np.ndarray, boxes: list[dict], clearance: float) -> bool:
    """Whether every position keeps the clearance to every box."""
    from scipy.spatial.transform import Rotation

    for box in boxes:
        local = Rotation.from_quat(box["ori"]).inv().apply(pos - np.array(box["pos"]))
        if np.any(np.all(np.abs(local) < np.array(box["size"]) / 2 + clearance, axis=-1)):
            return False
    return True


def laser_scene(rng: np.random.Generator, boxes: list[dict]) -> np.ndarray:
    """Drone positions above the ground and outside the boxes, with hulls that do not interpenetrate.

    Live drones die on contact at 0.3 m, long before their hulls of radius 0.06 touch, and pybullet
    keeps them out of the boxes.
    """
    while True:
        pos = rng.uniform([-1.8, -1.8, 0.05], [1.8, 1.8, 3.0], (N_DRONES, 3))
        if rng.random() < 0.5:  # Cluster the drones, so lasers pass other drones and boxes
            pos = pos[0] + rng.uniform(-0.6, 0.6, (N_DRONES, 3))
        if rng.random() < 0.3:  # A drone right on the line between two others
            pos[2] = 0.5 * (pos[0] + pos[1]) + rng.normal(0, 0.03, 3)
        gaps = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(N_DRONES)
        if (
            pos[:, 2].min() >= 0.05
            and gaps.min() > MIN_DRONE_GAP
            and outside_boxes(pos, boxes, MIN_DRONE_GAP / 2)
        ):
            return pos


def record_laser(rng: np.random.Generator, data: dict, preset: str):
    """_calc_laser and p.rayTest between every ordered pair of drones."""
    import pybullet as p
    from gym_pybullet_drones.envs.SimpleCAAviary import SimpleCAAviary
    from smaclike.obstacle.obstacle import ObstaclePreset

    assets = Path(sys.modules["gym_pybullet_drones"].__file__).parent / "assets"
    client = p.connect(p.DIRECT)
    p.loadURDF(str(assets / "plane.urdf"), physicsClientId=client)  # Body 0, as in BaseAviary
    drone_ids = [
        p.loadURDF(str(assets / "cf2_cs.urdf"), [0, 0, -50 - i], physicsClientId=client)
        for i in range(N_DRONES)
    ]
    render_obs = ObstaclePreset[preset].value[2]
    for box in render_obs[6:]:  # As SimpleCAAviary._createObstacle
        shape = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[s / 2 for s in box["size"]], physicsClientId=client
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=shape,
            basePosition=box["pos"],
            baseOrientation=box["ori"],
            physicsClientId=client,
        )
    fake = types.SimpleNamespace(LASER_OFFSET=np.array([0.1, 0, 0]))
    scenes, pos_all, quat_all, rng_all, hits, fractions = 300, [], [], [], [], []
    for _ in range(scenes):
        pos = laser_scene(rng, render_obs[6:])
        quat = random_quat(rng, N_DRONES, rng.choice([0.3, np.pi]))
        for i, body in enumerate(drone_ids):
            p.resetBasePositionAndOrientation(body, pos[i], quat[i], physicsClientId=client)
        p.performCollisionDetection(physicsClientId=client)
        length = rng.choice([0.8, 1.0, 3.0], (N_DRONES, N_DRONES))
        hit = np.full((N_DRONES, N_DRONES), -2)
        fraction = np.ones((N_DRONES, N_DRONES))
        for i in range(N_DRONES):
            for j in range(N_DRONES):
                if i == j:
                    continue
                start, end = SimpleCAAviary._calc_laser(fake, pos[i], quat[i], pos[j], length[i, j])
                uid, _, frac, *_ = p.rayTest(start, end, physicsClientId=client)[0]
                hit[i, j] = drone_ids.index(uid) if uid in drone_ids else -1
                fraction[i, j] = frac
        pos_all.append(pos), quat_all.append(quat), rng_all.append(length)
        hits.append(hit), fractions.append(fraction)
    p.disconnect(client)
    for key, value in (
        ("pos", pos_all),
        ("quat", quat_all),
        ("length", rng_all),
        ("hit", hits),
        ("fraction", fractions),
    ):
        data[f"laser/{preset}/{key}"] = np.stack(value)
    data[f"laser/{preset}/render_obs"] = np.array(
        [list(b["pos"]) + list(b["ori"]) + list(b["size"]) for b in render_obs]
    )


def place_at_distance(
    client: int,
    body: int,
    anchor: int,
    center: np.ndarray,
    quat: np.ndarray,
    direction: np.ndarray,
    distance: float,
):
    """Move the body out from center along direction until pybullet's distance to anchor is reached.

    The distance is the one `p.getClosestPoints` and `p.getContactPoints` report, margins included.
    """
    import pybullet as p

    def closest(t: float) -> float:
        p.resetBasePositionAndOrientation(
            body, center + t * direction, quat, physicsClientId=client
        )
        points = p.getClosestPoints(body, anchor, 1.0, physicsClientId=client)
        return min(point[8] for point in points) if points else 1.0

    low, high = 0.0, 2.0
    for _ in range(40):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if closest(mid) < distance else (low, mid)
    closest(high)


def record_contacts(rng: np.random.Generator, data: dict):
    """p.getContactPoints of drones placed around the contact distance of drones, boxes and ground.

    Each scene places the first drone near the ground, a box or nowhere, and every further drone at
    a random distance around the contact threshold from the ground, a box or an earlier drone.
    """
    import pybullet as p
    from smaclike.obstacle.obstacle import ObstaclePreset

    assets = Path(sys.modules["gym_pybullet_drones"].__file__).parent / "assets"
    client = p.connect(p.DIRECT)
    plane = p.loadURDF(str(assets / "plane.urdf"), physicsClientId=client)
    drone_ids = [
        p.loadURDF(str(assets / "cf2_cs.urdf"), [0, 0, -50 - i], physicsClientId=client)
        for i in range(N_DRONES)
    ]
    render_obs = ObstaclePreset[CONTACT_PRESET].value[2]
    box_ids = []
    for box in render_obs[6:]:  # As SimpleCAAviary._createObstacle
        shape = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[s / 2 for s in box["size"]], physicsClientId=client
        )
        box_ids.append(
            p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=shape,
                basePosition=box["pos"],
                baseOrientation=box["ori"],
                physicsClientId=client,
            )
        )
    obstacle_ids = [plane, *box_ids]  # The order of geometry.laser_obstacles
    n_obstacles = len(obstacle_ids)
    keys = ("pos", "quat", "drone_contact", "obstacle_contact", "drone_dist", "obstacle_dist")
    record = {key: [] for key in keys}
    for _ in range(CONTACT_SCENES):
        quat = random_quat(rng, N_DRONES, 0.4)
        for body in drone_ids:
            p.resetBasePositionAndOrientation(
                body, [0, 0, -50], [0, 0, 0, 1], physicsClientId=client
            )
        for i, body in enumerate(drone_ids):
            distance = rng.uniform(-0.001, 0.005)
            anchor = rng.choice(["drone", "box", "ground"] if i else ["free", "box", "ground"])
            if anchor == "drone":
                j = rng.integers(i)
                center = np.array(p.getBasePositionAndOrientation(drone_ids[j], client)[0])
                place_at_distance(
                    client, body, drone_ids[j], center, quat[i], random_unit(rng, 1)[0], distance
                )
            elif anchor == "box":
                k = rng.integers(len(box_ids))
                center = np.array(render_obs[6 + k]["pos"])
                place_at_distance(
                    client, body, box_ids[k], center, quat[i], random_unit(rng, 1)[0], distance
                )
            elif anchor == "ground":
                center = np.append(rng.uniform(-1.8, 1.8, 2), 0.0)
                direction = np.append(rng.normal(0, 0.3, 2), 1.0)
                direction /= np.linalg.norm(direction)
                place_at_distance(client, body, plane, center, quat[i], direction, distance)
            else:
                pos = rng.uniform([-1.8, -1.8, 0.5], [1.8, 1.8, 3.0])
                p.resetBasePositionAndOrientation(body, pos, quat[i], physicsClientId=client)
        p.performCollisionDetection(physicsClientId=client)
        drone_contact = np.zeros((N_DRONES, N_DRONES), dtype=bool)
        obstacle_contact = np.zeros((N_DRONES, n_obstacles), dtype=bool)
        drone_dist = np.ones((N_DRONES, N_DRONES))
        obstacle_dist = np.ones((N_DRONES, n_obstacles))
        for i, body in enumerate(drone_ids):
            for point in p.getContactPoints(body, physicsClientId=client):
                other = point[2]
                if other in drone_ids:
                    drone_contact[i, drone_ids.index(other)] = True
                else:
                    obstacle_contact[i, obstacle_ids.index(other)] = True
            for others, dist in ((drone_ids, drone_dist), (obstacle_ids, obstacle_dist)):
                for k, other in enumerate(others):
                    if other == body:
                        continue
                    points = p.getClosestPoints(body, other, 0.05, physicsClientId=client)
                    dist[i, k] = min((point[8] for point in points), default=1.0)
        pos = [p.getBasePositionAndOrientation(body, client)[0] for body in drone_ids]
        for key, value in zip(
            keys, (pos, quat, drone_contact, obstacle_contact, drone_dist, obstacle_dist)
        ):
            record[key].append(np.asarray(value))
    p.disconnect(client)
    for key, value in record.items():
        data[f"contacts/{key}"] = np.stack(value)
    data["contacts/render_obs"] = np.array(
        [list(b["pos"]) + list(b["ori"]) + list(b["size"]) for b in render_obs]
    )


def maca_world(scene: dict, obstacles: list) -> tuple:
    """The smaclike agents of the active slots and a fake env exposing the original methods."""
    from gym_pybullet_drones.envs.SimpleCAAviary import SimpleCAAviary
    from smaclike.mamp.agents.agent import Agent
    from smaclike.mamp.envs.mampenv import MACAEnv
    from smaclike.mamp.policies.orca3dPolicy import ORCA3DPolicy
    from smaclike.util.faction import Faction

    slots = np.flatnonzero(scene["active"])
    agents = {}
    for agent_id, k in enumerate(slots):
        heading = [scene["yaw"][k], 0.0, 0.0]
        agents[k] = Agent(
            start_pos=np.r_[scene["pos"][k], heading],
            goal_pos=np.r_[scene["pos"][k], heading],
            vel=np.zeros(3),
            radius=RADIUS[k],
            pref_speed=PREF_SPEED[k],
            policy=ORCA3DPolicy,
            id=agent_id,
            faction=Faction.ALLY if IS_ALLY[k] else Faction.ENEMY,
            dt=1 / 30,
        )
    env = MACAEnv()
    env.set_agents(list(agents.values()), obstacles=obstacles)
    env.updateAgents(list(agents.values()))
    fake = types.SimpleNamespace(MACA_env=env, map_info=scene["map_info"])
    for name in ("_SimpleCAAviary__find_neighbor", "_SimpleCAAviary__agent_check_collision"):
        setattr(fake, name, types.MethodType(getattr(SimpleCAAviary, name), fake))
    return agents, fake, SimpleCAAviary


def record_moves(rng: np.random.Generator, data: dict, preset: str):
    """__can_move of every unit, and __find_neighbor for allies and enemies within sight."""
    from smaclike.obstacle.obstacle import ObstaclePreset

    map_size, obstacles, _ = ObstaclePreset[preset].value
    width, length, height = map_size
    map_info = types.SimpleNamespace(width=width, length=length, height=height)
    out = {
        k: []
        for k in (
            "pos",
            "yaw",
            "active",
            "collision",
            "can_move",
            "visible_allies",
            "visible_enemies",
            "dist_allies",
            "dist_enemies",
            "collision_allies",
            "collision_enemies",
        )
    }
    for _ in range(200):
        pos = rng.uniform(
            [-length / 2, -width / 2, 0.0], [length / 2, width / 2, height], (N_DRONES, 3)
        )
        if rng.random() < 0.6:  # Crowd the drones, so probes and sight overlap other drones
            pos = pos[0] + rng.uniform(-0.5, 0.5, (N_DRONES, 3))
        scene = {
            "pos": pos,
            "yaw": rng.uniform(-np.pi, np.pi, N_DRONES),
            "map_info": map_info,
            "active": rng.random(N_DRONES) < 0.85,
            "collision": rng.random(N_DRONES) < 0.15,
        }
        scene["active"][rng.integers(N_DRONES)] = True
        agents, fake, env_cls = maca_world(scene, obstacles)
        can_move = np.zeros((N_DRONES, 6), dtype=bool)
        visible = {
            True: np.zeros((N_DRONES, N_DRONES), bool),
            False: np.zeros((N_DRONES, N_DRONES), bool),
        }
        dist = {True: np.zeros((N_DRONES, N_DRONES)), False: np.zeros((N_DRONES, N_DRONES))}
        flags = {True: scene["collision"].copy(), False: scene["collision"].copy()}
        slot_of = {agent.id: k for k, agent in agents.items()}
        for k, agent in agents.items():
            unit = types.SimpleNamespace(
                MACA_agent=agent,
                pref_speed=PREF_SPEED[k],
                minimum_scan_range=SCAN_RANGE[k],
                type=types.SimpleNamespace(radius=RADIUS[k]),
                get_heading=lambda a=agent: a.heading_global_frame,
                get_pos=lambda a=agent: a.pos_global_frame,
            )
            can_move[k] = env_cls._SimpleCAAviary__can_move(fake, unit)
            for option in (True, False):
                agent.is_collision = bool(scene["collision"][k])
                fake._SimpleCAAviary__find_neighbor(
                    agent, 4.0, isAgent=True, reset=True, option=option
                )
                for other, dist_sq in agent.neighbors:
                    visible[option][k, slot_of[other.id]] = True
                    dist[option][k, slot_of[other.id]] = dist_sq
                flags[option][k] = agent.is_collision
            agent.is_collision = bool(scene["collision"][k])
        for key, value in (
            ("pos", pos),
            ("yaw", scene["yaw"]),
            ("active", scene["active"]),
            ("collision", scene["collision"]),
            ("can_move", can_move),
            ("visible_allies", visible[True]),
            ("visible_enemies", visible[False]),
            ("dist_allies", dist[True]),
            ("dist_enemies", dist[False]),
            ("collision_allies", flags[True]),
            ("collision_enemies", flags[False]),
        ):
            out[key].append(value)
    for key, value in out.items():
        data[f"moves/{preset}/{key}"] = np.stack(value)
    data[f"moves/{preset}/map_size"] = np.array(map_size, dtype=float)
    data[f"moves/{preset}/obstacle_pos"] = np.array(
        [o.pos_global_frame for o in obstacles]
    ).reshape(-1, 3)
    data[f"moves/{preset}/obstacle_radius"] = np.array([o.radius for o in obstacles])


def main(maddpg_drone: Path, seed: int = 0):
    """Record every reference."""
    sys.path.insert(0, str(maddpg_drone))
    rng = np.random.default_rng(seed)
    data = {
        "radius": RADIUS,
        "pref_speed": PREF_SPEED,
        "scan_range": SCAN_RANGE,
        "is_ally": IS_ALLY,
    }
    record_attitude(rng, data)
    record_targeting(rng, data)
    for preset in LASER_PRESETS:
        record_laser(rng, data, preset)
        logger.info(f"Laser {preset} done")
    for preset in MOVE_PRESETS:
        record_moves(rng, data, preset)
        logger.info(f"Moves {preset} done")
    record_contacts(rng, data)
    logger.info("Contacts done")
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
