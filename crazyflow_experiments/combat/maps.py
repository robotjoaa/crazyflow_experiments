"""Maps, obstacle presets and unit types of SimpleCAAviary, read without smaclike.

The json files under `maps/` are unmodified copies of smaclike's `maps/smaclike_maps`,
`obstacle/preset` and `units/unit_config` from the maddpg_drone `dr` branch, so the maps are the
ones the EPyMARL runs trained on. `load_map` reproduces what `get_standard_map` and
`SimpleCAAviary._reset_units` make of them:

    - One unit per group, of the first unit type of the group.
    - The enemy type's `minimum_scan_range` is set to four times the sight range. smaclike stores
      the stats on the shared unit type, so allies of the enemy type scan that far as well.
    - Every obstacle box is cut into cubes of 0.4 m, which ORCA3D and the move check see as spheres
      around the cubes, as `obstacle.from_file` does. The first six boxes of a preset are the arena
      walls, which exist only as such spheres. The others are boxes in pybullet as well.

A map names either an obstacle preset (`obstacle_preset`), a race track of lsy_drone_racing
(`track`, with `track_scale`), or an arena (`arena`, its extents along x, y, z, centred on the
origin horizontally, from the floor up, walls as planes as on the tracks, with the boxes of
`obstacles` inside, see `arena_obstacles`), and may name the `orca_fallback` of ORCA3D, `rvo` as the
original by default. `maps/tracks/` holds unmodified copies of the track configs and of
the gate and obstacle models of lsy_drone_racing (commit 295e8dc, MIT licence). `load_track` builds
the same structure as a preset from them, see its docstring.

Additions of this repository, not in smaclike: the `level2_*` maps on the track, the `lab_*` maps
of the 5 x 4 x 3 m lab arena for the real drones, and the unit type `WEAKER_DRONE`, `WEAK_DRONE`
with 30 instead of 24 hit points.
"""

from __future__ import annotations

import json
import tomllib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from crazyflow_experiments.combat.game.contract import SIGHT_RANGE

MAP_DIR = Path(__file__).parent / "maps"
ENEMY_SCAN_RANGE = 4 * SIGHT_RANGE
DEFAULT_SCAN_RANGE = 2.0  # UnitStats.minimum_scan_range
CUBE_SIZE = 0.4  # Edge of the cubes from_file cuts the obstacles into
EMPTY_MAP_SIZE = (4.0, 4.0, 4.0)  # from_file("empty")
TRACK_DIR = MAP_DIR / "tracks"
TRACK_CELL = 0.2  # Edge the ORCA sphere cover of the track obstacles aims for
WALL_THICKNESS = CUBE_SIZE  # Arena walls of a track, one cube thick as those of the presets
GATE_RGBA, STAND_RGBA = (0.5, 0.5, 0.5, 1.0), (0.7, 0.58, 0.45, 1.0)  # Materials of gate.xml


@dataclass(frozen=True)
class CombatMap:
    """Everything SimpleCAAviary reads from a map, one entry per unit, allies first.

    Attributes:
        name: Map name.
        n_allies: Number of allied units, the learning agents.
        n_enemies: Number of scripted enemy units.
        start_pos: Group positions, shape (n, 3).
        start_rpy: Group attitudes, shape (n, 3).
        attack_point: Point each enemy attack-moves to, shape (n_enemies, 3).
        hp: Hit points.
        damage: Damage of one laser hit.
        cooldown: Seconds between two shots.
        speed: Preferred and maximum speed in m/s.
        ang_speed: Turn rate in rad/s.
        attack_range: Laser length and attack distance in m.
        radius: Radius of the unit for ORCA3D and the move check.
        scan_range: `minimum_scan_range`.
        map_size: Extents of the arena along x, y and z, smaclike's `[width, length, height]`.
        obstacle_pos: Centres of the ORCA obstacle spheres, shape (m, 3).
        obstacle_radius: Their radii, shape (m,).
        wall_planes: Whether ORCA3D and the move check see the arena walls as the planes of the
            arena box, `arena_box`, rather than as spheres among the obstacle spheres. The tracks
            do, the presets keep their spheres.
        orca_fallback: How ORCA3D picks a velocity when none is admissible, see `orca.py`.
        render_obs: The boxes of the preset, dicts with `pos`, `ori` (xyzw), `size` and, for the
            tracks, `rgba`.
    """

    name: str
    n_allies: int
    n_enemies: int
    start_pos: np.ndarray
    start_rpy: np.ndarray
    attack_point: np.ndarray
    hp: np.ndarray
    damage: np.ndarray
    cooldown: np.ndarray
    speed: np.ndarray
    ang_speed: np.ndarray
    attack_range: np.ndarray
    radius: np.ndarray
    scan_range: np.ndarray
    map_size: tuple[float, float, float]
    obstacle_pos: np.ndarray
    obstacle_radius: np.ndarray
    wall_planes: bool
    orca_fallback: str
    render_obs: list[dict]

    @property
    def n_units(self) -> int:
        """Allies and enemies."""
        return self.n_allies + self.n_enemies

    @property
    def arena_box(self) -> tuple[np.ndarray, np.ndarray]:
        """Corners of the arena, centred on the origin horizontally and above the floor."""
        x, y, z = self.map_size
        return np.array([-x / 2, -y / 2, 0.0]), np.array([x / 2, y / 2, z])

    @property
    def is_ally(self) -> np.ndarray:
        """Faction of every unit."""
        return np.arange(self.n_units) < self.n_allies


def load_obstacles(preset: str) -> tuple[tuple[float, float, float], np.ndarray, np.ndarray, list]:
    """Map size, ORCA obstacle spheres and boxes of an obstacle preset, as `obstacle.from_file`.

    Args:
        preset: Name of the preset, e.g. `BOX_V2`.

    Returns:
        The map size, the extents along x, y and z, the sphere centres (m, 3), their radii (m,) and
        the boxes of the preset.
    """
    if preset == "EMPTY":
        return EMPTY_MAP_SIZE, np.zeros((0, 3)), np.zeros(0), []
    with open(MAP_DIR / "obstacles" / f"{preset.lower()}.json") as f:
        data = json.load(f)
    centers = [cube_spheres(box) for box in data["obstacle_dict"]]
    centers = np.concatenate(centers) if centers else np.zeros((0, 3))
    radius = np.full(len(centers), np.sqrt(3 * CUBE_SIZE**2) / 2)
    map_size = tuple(float(s) for s in data["map_size"])
    return map_size, centers, radius, data["obstacle_dict"]


def cube_spheres(box: dict) -> np.ndarray:
    """Centres of the 0.4 m cubes `obstacle.from_file` cuts a box into, shape (c, 3).

    `int()` truncates the cube counts as the original does, so 2.5 cubes become 2 and boxes
    thinner than a cube vanish.
    """
    counts = np.array([int(size * (1 / CUBE_SIZE)) for size in box["size"]])
    grid = np.stack(np.meshgrid(*[np.arange(c) for c in counts], indexing="ij"), -1)
    local = (grid.reshape(-1, 3) + (1 - counts) * 0.5) * CUBE_SIZE
    return local @ R.from_quat(box["ori"]).as_matrix().T + np.array(box["pos"])


def cover_spheres(box: dict, cell: float = TRACK_CELL) -> tuple[np.ndarray, np.ndarray]:
    """Spheres that cover a box, around the cells of a grid of about `cell` edge.

    Every axis gets at least one cell, so thin boxes keep a row of spheres, and each sphere
    circumscribes its cell. A sphere reaches past the box faces by its radius less half its cell.

    Returns:
        The sphere centres (c, 3) and their radii (c,).
    """
    size = np.asarray(box["size"], dtype=np.float64)
    counts = np.maximum(1, np.ceil(size / cell - 1e-9)).astype(int)
    step = size / counts
    grid = np.stack(np.meshgrid(*[np.arange(c) for c in counts], indexing="ij"), -1).reshape(-1, 3)
    local = (grid + 0.5) * step - size / 2
    centers = local @ R.from_quat(box["ori"]).as_matrix().T + np.asarray(box["pos"])
    return centers, np.full(len(centers), np.linalg.norm(step) / 2)


def model_boxes(xml_name: str) -> list[tuple[np.ndarray, np.ndarray, tuple]]:
    """The collision geoms of a lsy_drone_racing model as boxes: centre, half extents and colour.

    Geoms with `contype="0"` are visual only. Capsules along z become the box around them without
    the caps, as the poles of the obstacle model are.
    """
    root = ET.parse(TRACK_DIR / xml_name).getroot()
    boxes = []
    for geom in root.iter("geom"):
        if geom.get("contype", "1") == "0":
            continue
        if any(geom.get(k) for k in ("euler", "quat", "fromto", "axisangle")):
            raise ValueError(f"Collision geom {geom.get('name')} of {xml_name} is rotated")
        pos = np.array([float(v) for v in geom.get("pos", "0 0 0").split()])
        size = [float(v) for v in geom.get("size").split()]
        if geom.get("type") == "box":  # The bars around the gate opening, or the stand
            half = np.array(size)
            rgba = GATE_RGBA if geom.get("name", "").startswith("col_") else STAND_RGBA
        elif geom.get("type") == "capsule":
            half = np.array([size[0], size[0], size[1]])
            rgba = tuple(float(v) for v in geom.get("rgba").split())
        else:
            raise ValueError(
                f"Collision geom {geom.get('name')} of {xml_name} is no box or capsule"
            )
        boxes.append((pos, half, rgba))
    return boxes


def arena_walls(width: float, length: float, height: float) -> list[dict]:
    """The six walls around an arena centred on the origin above the floor, as the presets'."""
    t, ori = WALL_THICKNESS, [0.0, 0.0, 0.0, 1.0]
    return [
        {"pos": [length / 2 + t / 2, 0, height / 2], "ori": ori, "size": [t, width, height]},
        {"pos": [0, width / 2 + t / 2, height / 2], "ori": ori, "size": [length, t, height]},
        {"pos": [-length / 2 - t / 2, 0, height / 2], "ori": ori, "size": [t, width, height]},
        {"pos": [0, -width / 2 - t / 2, height / 2], "ori": ori, "size": [length, t, height]},
        {"pos": [0, 0, height + t / 2], "ori": ori, "size": [length, width, t]},
        {"pos": [0, 0, -t / 2], "ori": ori, "size": [length, width, t]},
    ]


def arena_obstacles(
    obstacles: list[dict], map_size: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """ORCA spheres and boxes of the obstacles of an arena map, as the track obstacles are.

    Every obstacle is a box, `{"pos": [x, y, z], "size": [sx, sy, sz]}` with an optional `ori`
    (xyzw) and `rgba`, that blocks lasers and kills on contact. ORCA3D sees it through
    `cover_spheres`, so a pillar on the floor of the lab is a box from the floor up.

    Args:
        obstacles: The `obstacles` of the map.
        map_size: Extents of the arena along x, y and z; every box must lie inside.

    Returns:
        The sphere centres (m, 3) and radii (m,), and the boxes.
    """
    boxes = []
    high = np.array([map_size[0] / 2, map_size[1] / 2, map_size[2]])
    low = high * [-1, -1, 0]
    for obstacle in obstacles:
        unknown = set(obstacle) - {"pos", "size", "ori", "rgba"}
        if unknown:
            raise ValueError(f"Unknown keys {sorted(unknown)} of an arena obstacle")
        box = {
            "pos": [float(v) for v in obstacle["pos"]],
            "ori": [float(v) for v in obstacle.get("ori", [0.0, 0.0, 0.0, 1.0])],
            "size": [float(v) for v in obstacle["size"]],
            "rgba": tuple(obstacle.get("rgba", STAND_RGBA)),
        }
        corners = np.array(
            [[sx, sy, sz] for sx in (-0.5, 0.5) for sy in (-0.5, 0.5) for sz in (-0.5, 0.5)]
        ) * np.asarray(box["size"])
        corners = corners @ R.from_quat(box["ori"]).as_matrix().T + np.asarray(box["pos"])
        if np.any(corners < low - 1e-9) or np.any(corners > high + 1e-9):
            raise ValueError(f"Arena obstacle {obstacle} reaches outside the arena {map_size}")
        boxes.append(box)
    spheres = [cover_spheres(box) for box in boxes]
    centers = np.concatenate([c for c, _ in spheres]) if spheres else np.zeros((0, 3))
    radius = np.concatenate([r for _, r in spheres]) if spheres else np.zeros(0)
    return centers, radius, boxes


def load_track(
    name: str, scale: float = 1.0
) -> tuple[tuple[float, float, float], np.ndarray, np.ndarray, list[dict]]:
    """Map size, ORCA obstacle spheres and boxes of a lsy_drone_racing track, scaled uniformly.

    The arena is the track's safety box from the floor up, which must be centred on the origin
    horizontally, closed by six walls as the presets are. The gates are the four collision bars
    around their opening and their stand from `gate.xml`, the obstacles the pole of
    `obstacle.xml`, all as boxes that block lasers and kill on contact. `scale` scales positions
    and sizes alike, which keeps the layout and widens the gates for the combat drones. ORCA3D sees
    the track obstacles through `cover_spheres` and the walls as planes, so the walls add no
    spheres. They lead the boxes all the same, where the presets keep theirs.

    Args:
        name: A track config in `maps/tracks/`, e.g. `level2`.
        scale: Factor on every length of the track.

    Returns:
        The map size, the extents along x, y and z, the sphere centres (m, 3) and radii (m,) of the
        track obstacles, and the boxes, the six walls first.
    """
    if scale <= 0:
        raise ValueError(f"Track scale {scale} must be positive")
    with open(TRACK_DIR / f"{name}.toml", "rb") as f:
        track = tomllib.load(f)["env"]["track"]
    low = scale * np.asarray(track["safety_limits"]["pos_limit_low"], dtype=np.float64)
    high = scale * np.asarray(track["safety_limits"]["pos_limit_high"], dtype=np.float64)
    if not np.allclose(low[:2], -high[:2]):
        raise ValueError(
            f"Track {name} must be centred on the origin, its limits are {low}, {high}"
        )
    length, width, height = 2 * high[0], 2 * high[1], high[2]
    walls = arena_walls(width, length, height)
    bodies = [(g["pos"], g["rpy"], "gate.xml") for g in track["gates"]]
    bodies += [(o["pos"], [0.0, 0.0, 0.0], "obstacle.xml") for o in track["obstacles"]]
    boxes = []
    for pos, rpy, model in bodies:
        rotation = R.from_euler("xyz", rpy)
        for local, half, rgba in model_boxes(model):
            boxes.append(
                {
                    "pos": list(scale * (np.asarray(pos) + rotation.apply(local))),
                    "ori": list(rotation.as_quat()),
                    "size": list(2 * scale * half),
                    "rgba": rgba,
                }
            )
    spheres = [cover_spheres(box) for box in boxes]
    centers = np.concatenate([c for c, _ in spheres]) if spheres else np.zeros((0, 3))
    radius = np.concatenate([r for _, r in spheres]) if spheres else np.zeros(0)
    return (length, width, height), centers, radius, walls + boxes


def load_unit_type(name: str) -> dict:
    """Stats of a unit type, e.g. `WEAK_DRONE`, with smaclike's default scan range."""
    with open(MAP_DIR / "units" / f"{name.lower()}.json") as f:
        stats = json.load(f)
    stats.setdefault("minimum_scan_range", DEFAULT_SCAN_RANGE)
    return stats


def load_map(name: str) -> CombatMap:
    """Read a SimpleCAAviary map.

    Args:
        name: Map name, a file in `maps/` such as `test_2vs3`.

    Returns:
        The map with its units, obstacles and attack points.
    """
    with open(MAP_DIR / f"{name}.json") as f:
        data = json.load(f)
    groups = data["groups"]
    is_ally = np.array([g["faction"] == "ALLY" for g in groups])
    n_allies, n_enemies = int(is_ally.sum()), int((~is_ally).sum())
    if not np.all(is_ally[:n_allies]):
        raise ValueError(f"Map {name} must list its ally groups before its enemy groups")
    if (n_allies, n_enemies) != (data["num_allied_units"], data["num_enemy_units"]):
        raise ValueError(f"Map {name} must have one unit per group")
    if n_allies == 0 or n_enemies == 0:
        raise ValueError(f"Map {name} needs allies and enemies")
    types = [next(iter(g["units"])) for g in groups]
    if len(set(types[:n_allies])) != 1 or len(set(types[n_allies:])) != 1:
        raise ValueError(f"All units of a faction in map {name} must share one type")
    stats = [load_unit_type(t) for t in types]
    enemy_type = types[n_allies]
    scan = [
        ENEMY_SCAN_RANGE if t == enemy_type else s["minimum_scan_range"]
        for t, s in zip(types, stats)
    ]
    if "track" in data:
        map_size, obstacle_pos, obstacle_radius, render_obs = load_track(
            data["track"], data.get("track_scale", 1.0)
        )
        wall_planes = True
    elif "arena" in data:
        length, width, height = (float(x) for x in data["arena"])
        map_size = (length, width, height)
        obstacle_pos, obstacle_radius, boxes = arena_obstacles(data.get("obstacles", []), map_size)
        render_obs = arena_walls(width, length, height) + boxes
        wall_planes = True
    else:
        map_size, obstacle_pos, obstacle_radius, render_obs = load_obstacles(
            data.get("obstacle_preset", "EMPTY")
        )
        wall_planes = False

    def column(key: str) -> np.ndarray:
        return np.array([s[key] for s in stats], dtype=np.float64)

    return CombatMap(
        name=name,
        n_allies=n_allies,
        n_enemies=n_enemies,
        start_pos=np.array([[g["x"], g["y"], g["z"]] for g in groups], dtype=np.float64),
        start_rpy=np.array([[g["roll"], g["pitch"], g["yaw"]] for g in groups], dtype=np.float64),
        attack_point=np.array(data["attack_point"], dtype=np.float64)[:n_enemies],
        hp=column("hp"),
        damage=column("damage"),
        cooldown=column("cooldown"),
        speed=column("speed"),
        ang_speed=column("ang_speed"),
        attack_range=column("attack_range"),
        radius=column("size") / 2,
        scan_range=np.array(scan, dtype=np.float64),
        map_size=map_size,
        obstacle_pos=obstacle_pos,
        obstacle_radius=obstacle_radius,
        wall_planes=wall_planes,
        orca_fallback=data.get("orca_fallback", "rvo"),
        render_obs=render_obs,
    )
