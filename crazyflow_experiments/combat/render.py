"""Render CombatEnv episodes to video with MuJoCo, with scripted or trained allies.

    pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat python
        crazyflow_experiments/combat/render.py --policy stop
    pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat python
        crazyflow_experiments/combat/render.py --checkpoint saves/combat/<run>

Every frame is one game tick at 30 Hz, also when a step, one decision, lasts several ticks, so the
video plays in real time. The scene shows

    - allies in blue tones and enemies in red tones, each inside a translucent sphere of its ORCA
      radius, and dead drones grey and see-through,
    - a health bar above every drone and a short line along its yaw,
    - a thin line from every unit to the unit it targets,
    - every laser cast in the step, from the muzzle to what it hit, cyan for allies and pink for
      enemies as in the pybullet GUI, held for 0.6 s like `LASER_TTL`,
    - the attack point of every enemy as a small sphere of its colour,

and a panel with the step, the reward and every unit's health, cooldown, target and action.
After the episode the video holds its last frame for `HOLD` seconds with the outcome, who won and
who is left.

Every episode is recorded once and drawn from each view of `--views`: `overall`, the arena from
above, and `fpv`, one first person video per ally. The rollout is deterministic, so this matches
SimpleCAAviary_render's replays of the same seed once per camera. A first person view looks
along the ally's yaw from its centre, with its own drone left out, and marks where the others are:
    - a bracket of its colour on every unit in the picture, thick within sight range, with name,
      health and distance, and a red cross on the ally's target,
    - an arrow on the border towards every unit outside the picture,
    - a radar, heading up, with rings at the sight and attack range and the field of view.
A dead ally's view stays at its wreck, darkened. The videos of an episode share their stem and
end in `_overall`, `_A0`, `_A1`, ...

The allies follow one of four scripted policies: `stop` holds them in place, so the enemies'
attack-move can be watched on its own, `random` samples the action masks, `greedy` attacks the
first attackable enemy and otherwise moves at random, and `smax` is the heuristic of SMAX, see
`heuristic.py`. `--enemies` picks the enemy policy of CombatEnv, `smax` for the same heuristic,
and `--orca-fallback` how ORCA3D steers units that no admissible velocity is left for, the map's
choice by default, `--spawn-mode` where the units start and `--ticks-per-step` how many game ticks a
decision lasts. With `--checkpoint` the actor of a run
saved by `train.py` acts instead, taking its most likely action unless `--sample` is given, in the
environment of its run: its map, enemy policy, spawn mode and every other `ENV_KWARGS` entry, of
which only the options given replace the run's. Videos go to `results/combat/`.
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

os.environ.setdefault("MUJOCO_GL", "egl")  # Offscreen rendering, before MuJoCo is imported
# imageio starts ffmpeg with preexec_fn=os.setpgrp, which makes subprocess fork the multithreaded
# JAX process. Without it ffmpeg starts without a fork, at the cost of sharing Ctrl+C with this one
os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")

import imageio.v2 as imageio  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from jax import Array  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from crazyflow_experiments.combat import drone, geometry, mujoco_scene  # noqa: E402
from crazyflow_experiments.combat.env import (  # noqa: E402
    ENEMY_POLICY_MODES,
    CombatEnv,
    CombatState,
)
from crazyflow_experiments.combat.game.core import ACCEL_MODES  # noqa: E402
from crazyflow_experiments.combat.maps import SIGHT_RANGE  # noqa: E402
from crazyflow_experiments.combat.orca import FALLBACKS  # noqa: E402
from crazyflow_experiments.combat.policy import TrainedPolicy, run_env  # noqa: E402
from crazyflow_experiments.combat.spawn import SPAWN_MODES  # noqa: E402
from crazyflow_experiments.utils.paths import RESULTS_DIR, new_recording_path  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

ALLY_COLORS = np.array([[0.25, 0.41, 0.88], [0.0, 0.75, 1.0], [0.45, 0.3, 0.9]])
ENEMY_COLORS = np.array([[0.9, 0.1, 0.1], [1.0, 0.55, 0.0], [0.85, 0.2, 0.6]])
ALLY_LASER = np.array([0.0, 1.0, 1.0, 1.0])  # laserHitColor of SimpleCAAviary
ENEMY_LASER = np.array([0.99, 0.75, 0.79, 1.0])  # laserMissColor
DEAD = np.array([0.5, 0.5, 0.5, 0.25])
LASER_TTL = 0.6  # Seconds a laser stays drawn
HOLD = 2.0  # Seconds the end of an episode is held with its outcome
FPV_FOVY = 70.0  # Vertical field of view of the first person views in degrees
RADAR_RANGE = 2 * SIGHT_RANGE  # Radius of the radar of the first person views in m
VIEWS = ("overall", "fpv")
ACTION_NAMES = ["noop", "stop", "north", "south", "east", "west", "up", "down", "left", "right"]


def unit_names(env: CombatEnv) -> list[str]:
    """A0, A1, ... for allies, E0, E1, ... for enemies."""
    return [f"A{i}" for i in range(env.num_allies)] + [f"E{i}" for i in range(env.num_enemies)]


def unit_colors(env: CombatEnv) -> np.ndarray:
    """RGB colour of every unit."""
    ally = ALLY_COLORS[np.arange(env.num_allies) % len(ALLY_COLORS)]
    enemy = ENEMY_COLORS[np.arange(env.num_enemies) % len(ENEMY_COLORS)]
    return np.concatenate([ally, enemy])


def choose_actions(policy: str, avail: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Actions of the allies under one of the scripted ally policies."""
    acts = np.zeros(len(avail), dtype=np.int32)
    for i, mask in enumerate(avail):
        allowed = np.flatnonzero(mask)
        attacks = allowed[allowed >= geometry.N_BASE_ACTIONS]
        moves = allowed[(allowed >= 2) & (allowed < geometry.N_BASE_ACTIONS)]
        if policy == "stop" or len(allowed) == 1:
            acts[i] = 1 if mask[1] else allowed[0]
        elif policy == "greedy" and len(attacks):
            acts[i] = attacks[0]
        elif policy == "greedy" and len(moves):
            acts[i] = rng.choice(moves)
        else:
            acts[i] = rng.choice(allowed)
    return acts


@dataclass
class Frame:
    """What one video frame shows, recorded once and drawn from every view.

    Attributes:
        state: The state of the tick, on the host.
        acts: The actions of the allies' current decision.
        header: The first line of the panel.
        events: The damage and deaths so far, one line each.
        lasers: Muzzle, end and colour of every laser still drawn.
        banner: The outcome, on the frames after the fight.
    """

    state: CombatState
    acts: np.ndarray
    header: str
    events: list[str]
    lasers: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    banner: str | None = None


def shots(
    env: CombatEnv, before: CombatState, after: CombatState, acts: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The lasers cast in a tick, one by every unit that restarted its cooldown."""
    a = env.num_allies
    cd0, cd1 = np.asarray(before.cooldown), np.asarray(after.cooldown)
    decayed = np.maximum(cd0 - env.dt, 0.0)  # Without a shot
    restarted = (cd1 > decayed + 1e-6) & np.asarray(before.alive)
    target = np.asarray(after.target).copy()
    target[:a] = np.where(acts >= geometry.N_BASE_ACTIONS, a + acts - geometry.N_BASE_ACTIONS, -1)
    alive = np.asarray(before.alive)
    pos, quat = jnp.asarray(before.sim.states.pos[0]), jnp.asarray(before.sim.states.quat[0])
    bodies = jnp.where(jnp.asarray(alive)[:, None], pos, jnp.asarray(env.park_spots, pos.dtype))
    lasers = []
    for k in np.flatnonzero(restarted & (target >= 0)):
        start, end = geometry.laser_segment(
            bodies[k], quat[k], bodies[target[k]], jnp.float32(env.map.attack_range[k])
        )
        _, fraction = geometry.laser_hit(start, end, bodies, quat, env.obstacles)
        stop = start + min(float(fraction), 1.0) * (end - start)
        color = ALLY_LASER if env.is_ally[k] else ENEMY_LASER
        lasers.append((np.asarray(start), np.asarray(stop), color))
    return lasers


def record_episode(
    env: CombatEnv, decide: Callable, key: Array, label: str
) -> tuple[list[Frame], str, int, float]:
    """Roll out one episode and record a frame per game tick, then hold the end with its outcome.

    Args:
        env: The environment.
        decide: Maps a key, the observations and the state to the allies' actions.
        key: Key of the episode, its reset and every step.
        label: The map and ally policy, for the panel header.

    Returns:
        The frames, the outcome (won, lost or draw), the steps taken and the return.
    """
    names, a = unit_names(env), env.num_allies
    laser_frames = round(LASER_TTL * drone.CTRL_FREQ)  # One frame per tick
    key, reset_key = jax.random.split(key)
    obs, state = env.reset(reset_key)
    acts = np.ones(a, dtype=np.int32)
    frames = [Frame(jax.device_get(state), acts, f"{label}  reset", [], [])]
    active: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    events, total = [], 0.0

    def draw_lasers() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        nonlocal active
        drawn = [(s, e, c) for s, e, c, _ in active]
        active = [(s, e, c, n - 1) for s, e, c, n in active if n > 1]
        return drawn

    for t in range(env.episode_limit):
        key, step_key, act_key = jax.random.split(key, 3)
        acts = np.asarray(decide(act_key, obs, state), dtype=np.int32)
        actions = {agent: jnp.int32(acts[i]) for i, agent in enumerate(env.agents)}
        obs, new_state, reward, done, info, ticks = env.step_ticks(step_key, state, actions)
        total += float(reward[env.agents[0]])
        before = state
        for k in range(env.ticks_per_step):  # One frame per tick, all with the step's actions
            tick = jax.device_get(jax.tree.map(lambda x, k=k: x[k], ticks))
            active += [(*shot, laser_frames) for shot in shots(env, before, tick, acts)]
            hp0, hp1 = np.asarray(before.hp), np.asarray(tick.hp)
            alive0, alive1 = np.asarray(before.alive), np.asarray(tick.alive)
            seconds = (t * env.ticks_per_step + k + 1) / drone.CTRL_FREQ
            for u in np.flatnonzero(hp1 < hp0):
                events.append(f"{seconds:5.1f}s  {names[u]} -{hp0[u] - hp1[u]:.0f} hp")
            for u in np.flatnonzero(alive0 & ~alive1):
                events.append(f"{seconds:5.1f}s  {names[u]} died")
            header = (
                f"{label}  step {t + 1}  {seconds:.1f}s  "
                f"reward {float(reward[env.agents[0]]):+.2f}  return {total:+.2f}  "
                f"crashes {int(tick.ally_collision)}/{int(tick.enemy_collision)}"
            )
            frames.append(Frame(tick, acts, header, list(events), draw_lasers()))
            before = tick
            if not (np.any(alive1[:a]) and np.any(alive1[a:])):
                break  # The fight is over, the remaining ticks change nothing
        state = new_state
        if bool(done["__all__"]):
            break
    alive = np.asarray(frames[-1].state.alive)
    if bool(info["battle_won"][0]):
        outcome, title = "won", "ALLIES WIN"
    elif not np.any(alive[:a]):
        outcome, title = "lost", "ENEMIES WIN"
    else:
        outcome, title = "draw", "DRAW, TIME LIMIT"
    left = ", ".join(names[u] for u in np.flatnonzero(alive)) or "nobody"
    banner = f"{title}\n{left} left after {frames[-1].header.split('  ')[2]}"
    last = frames[-1]
    for _ in range(round(HOLD * drone.CTRL_FREQ)):  # The winners stay in the picture
        frames.append(Frame(last.state, last.acts, last.header, last.events, draw_lasers(), banner))
    return frames, outcome, t + 1, total


class CombatRenderer:
    """Draws CombatEnv states with MuJoCo's offscreen renderer, from above or from an ally."""

    def __init__(self, env: CombatEnv, width: int, height: int, azimuth: float, elevation: float):
        """Build the MuJoCo scene of the map: drones, boxes and floor.

        Args:
            env: The environment whose states are drawn.
            width: Frame width in pixels.
            height: Frame height in pixels.
            azimuth: Camera azimuth of the overall view in degrees.
            elevation: Camera elevation of the overall view in degrees.
        """
        self.env = env
        sim = drone.build_sim(1, env.n_units)
        mujoco_scene.add_obstacles(sim, env.map.render_obs, collision=False)  # Boxes only
        self.model, self.data = sim.mj_model, sim.mj_data
        self.mocap_ids = np.asarray(sim.data.core.drone_mocap_ids)
        self.colors = unit_colors(env)
        self.body_geoms = [
            [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == body]
            for body in (self.model.body(f"drone:{i}").id for i in range(env.n_units))
        ]
        roots = [self.model.body(f"drone:{i}").rootid[0] for i in range(env.n_units)]
        self.drone_geoms = [  # Body, rotors and every other geom of a drone, hidden from its eye
            set(np.flatnonzero(self.model.body_rootid[self.model.geom_bodyid] == root))
            for root in roots
        ]
        self.model.mat_reflectance[:] = 0.0  # A mirroring floor doubles every drone and laser
        self.model.vis.global_.offwidth = max(width, self.model.vis.global_.offwidth)
        self.model.vis.global_.offheight = max(height, self.model.vis.global_.offheight)
        self.overall_znear = float(self.model.vis.map.znear)
        self.fpv_znear = 0.02 / self.model.stat.extent  # Drones close to the eye
        self.overall_fovy = float(self.model.vis.global_.fovy)
        self.renderer = mujoco.Renderer(self.model, height, width, max_geom=4000)
        x_m, y_m, height_m = env.map.map_size
        self.overall = mujoco.MjvCamera()
        self.overall.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.overall.lookat[:] = [0.0, 0.0, 0.45 * height_m]
        self.overall.distance = 1.6 * max(x_m, y_m, height_m)
        self.overall.azimuth, self.overall.elevation = azimuth, elevation
        self.fpv = mujoco.MjvCamera()
        self.fpv.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.fpv.distance, self.fpv.elevation = 1.0, 0.0
        self.fpv_yaw = np.zeros(env.n_units)  # Kept from the last frame alive
        corners = np.array(np.meshgrid([-1, 1], [-1, 1], [0, 1], indexing="ij")).reshape(3, -1).T
        self.corners = corners * [x_m / 2, y_m / 2, height_m]
        self.eye = np.zeros(3)  # Pose of the camera of the last frame, for the overlays
        self.forward, self.up = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
        self.fovy = self.overall_fovy

    def _geom(self, kind: int, size: list, pos: np.ndarray, rgba: np.ndarray):
        scene = self.renderer.scene
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            kind,
            np.resize(np.asarray(size, float), 3),  # MuJoCo takes three sizes
            np.asarray(pos, float),
            np.eye(3).ravel(),
            np.asarray(rgba, np.float32),
        )
        scene.ngeom += 1

    def _line(self, start: np.ndarray, end: np.ndarray, width: float, rgba: np.ndarray):
        scene = self.renderer.scene
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.asarray(rgba, np.float32),
        )
        mujoco.mjv_connector(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            width,
            np.asarray(start, float),
            np.asarray(end, float),
        )
        scene.ngeom += 1

    def frame(self, frame: Frame, view: int | None = None) -> np.ndarray:
        """Render the drones of a frame with the overlays, as an RGB image.

        Dead drones are parked below the arena, so their wrecks are drawn where they died instead.

        Args:
            frame: The recorded frame.
            view: None for the overall view, else the unit whose first person view is drawn. Its
                own body and overlays are left out, and a dead unit looks on from its wreck.
        """
        env, state = self.env, frame.state
        alive = np.asarray(state.alive)
        pos = np.where(alive[:, None], state.sim.states.pos[0], state.unit_pos).astype(float)
        quat = np.asarray(state.sim.states.quat[0], float)
        rpy = np.asarray(geometry.quat_to_rpy(jnp.asarray(quat)))
        self.data.mocap_pos[self.mocap_ids] = pos
        self.data.mocap_quat[self.mocap_ids] = np.roll(quat, 1, axis=-1)  # MuJoCo is wxyz
        for k, (geoms, color, live) in enumerate(zip(self.body_geoms, self.colors, alive)):
            rgba = [*color, 1.0] if live else DEAD
            for g in geoms:
                if self.model.geom_group[g] == 2:  # The visual meshes of the body
                    self.model.geom_matid[g] = -1
                    self.model.geom_rgba[g] = rgba
        if view is None:
            camera, self.fovy = self.overall, self.overall_fovy
            self.model.vis.map.znear = self.overall_znear
        else:
            if alive[view]:
                self.fpv_yaw[view] = rpy[view, 2]
            yaw = self.fpv_yaw[view]
            self.fpv.lookat[:] = pos[view] + [np.cos(yaw), np.sin(yaw), 0.0]  # One m ahead
            self.fpv.azimuth = np.rad2deg(yaw)
            camera, self.fovy = self.fpv, FPV_FOVY
            self.model.vis.map.znear = self.fpv_znear
        self.model.vis.global_.fovy = self.fovy
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        self.renderer.update_scene(self.data, camera)
        if view is not None:  # The eye's own drone stays out of the picture
            hidden = self.drone_geoms[view]
            for geom in self.renderer.scene.geoms[: self.renderer.scene.ngeom]:
                if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid in hidden:
                    geom.rgba[3] = 0.0
        gl = self.renderer.scene.camera
        self.eye = (np.asarray(gl[0].pos) + np.asarray(gl[1].pos)) / 2
        self.forward, self.up = np.asarray(gl[0].forward), np.asarray(gl[0].up)
        right = np.cross(self.forward, self.up)
        right = right / np.linalg.norm(right)  # Screen right, for the health bars

        for i, j in [(i, j) for i in range(8) for j in range(i + 1, 8)]:
            if np.sum(self.corners[i] != self.corners[j]) == 1:  # The 12 edges of the arena
                self._line(self.corners[i], self.corners[j], 0.004, np.array([0.3, 0.3, 0.3, 0.6]))
        for k, point in enumerate(np.asarray(state.attack_point)):  # Those of the map or the spawn
            self._geom(
                mujoco.mjtGeom.mjGEOM_SPHERE, [0.04], point, [*self.colors[env.num_allies + k], 0.6]
            )
        health = np.asarray(state.hp) / env.map.hp
        target = np.asarray(state.target)
        for k in range(env.n_units):
            if not alive[k] or k == view:
                continue
            color = self.colors[k]
            self._geom(mujoco.mjtGeom.mjGEOM_SPHERE, [env.radius[k]], pos[k], [*color, 0.15])
            heading = np.array([np.cos(rpy[k, 2]), np.sin(rpy[k, 2]), 0.0])
            self._line(pos[k], pos[k] + 0.25 * heading, 0.006, [*color, 1.0])
            bar = pos[k] + [0.0, 0.0, 0.22]
            left, right_end = bar - 0.15 * right, bar + 0.15 * right
            split = left + health[k] * (right_end - left)
            self._line(left, split, 0.012, [0.1, 0.9, 0.3, 1.0])
            if health[k] < 1:
                self._line(split, right_end, 0.012, [0.1, 0.1, 0.1, 1.0])
            if target[k] >= 0:
                self._line(pos[k], pos[target[k]], 0.002, [*color, 0.5])
        for start, stop, color in frame.lasers:
            self._line(start, stop, 0.008, color)
        return self.renderer.render()

    def project(self, point: np.ndarray, width: int, height: int) -> tuple[float, float, float]:
        """Pixel column and row of a point in the last frame, and its depth along the view."""
        offset = point - self.eye
        right = np.cross(self.forward, self.up)
        depth = float(offset @ self.forward)
        focal = height / 2 / np.tan(np.deg2rad(self.fovy) / 2)
        safe = max(depth, 1e-6)
        column = width / 2 + focal * float(offset @ right) / safe
        row = height / 2 - focal * float(offset @ self.up) / safe
        return column, row, depth


def font(size: int) -> ImageFont.FreeTypeFont:
    """Pillow's default font at a size."""
    return ImageFont.load_default(size=size)


def panel(
    image: np.ndarray, env: CombatEnv, frame: Frame, units: list[int] | None = None
) -> np.ndarray:
    """Draw the text panel onto a frame, with the rows of the given units, all by default."""
    names, a = unit_names(env), env.num_allies
    units = list(range(env.n_units)) if units is None else units
    state, acts = frame.state, frame.acts
    picture = Image.fromarray(image)
    draw = ImageDraw.Draw(picture)
    lines, colors = [frame.header], [(0, 0, 0)]
    hp, cooldown = np.asarray(state.hp), np.asarray(state.cooldown)
    target, alive = np.asarray(state.target), np.asarray(state.alive)
    for k in units:
        status = f"hp {hp[k]:4.0f}/{env.map.hp[k]:.0f}  cd {cooldown[k]:.2f}"
        status += f"  target {names[target[k]] if target[k] >= 0 else '-'}"
        if k < a:
            act = acts[k]
            label = (
                ACTION_NAMES[act]
                if act < geometry.N_BASE_ACTIONS
                else f"attack {names[a + act - geometry.N_BASE_ACTIONS]}"
            )
            status += f"  action {label}"
        lines.append(f"{names[k]}  {status if alive[k] else 'dead'}")
        colors.append(tuple(int(255 * c) for c in unit_colors(env)[k]))
    lines += frame.events[-6:]
    colors += [(0, 0, 0)] * len(frame.events[-6:])
    right = max(470, 20 + max(int(draw.textlength(line)) for line in lines))
    draw.rectangle([8, 8, right, 16 + 14 * len(lines)], fill=(255, 255, 255))
    for row, (line, color) in enumerate(zip(lines, colors)):
        draw.text((14, 12 + 14 * row), line, fill=color)
    return np.asarray(picture)


def banner(image: np.ndarray, text: str) -> np.ndarray:
    """Draw the outcome of the episode across the middle of a frame."""
    picture = Image.fromarray(image)
    draw = ImageDraw.Draw(picture)
    title, _, detail = text.partition("\n")
    w, h = picture.size
    big, small = font(max(24, h // 12)), font(max(14, h // 32))
    box = draw.textbbox((w / 2, h / 2), title, font=big, anchor="mm")
    draw.rectangle([0, box[1] - 24, w, box[3] + 24 + 1.6 * small.size], fill=(20, 20, 20))
    color = {"A": (90, 160, 255), "E": (255, 90, 90)}.get(title[0], (230, 230, 230))
    draw.text((w / 2, h / 2), title, font=big, fill=color, anchor="mm")
    draw.text((w / 2, box[3] + 16), detail, font=small, fill=(230, 230, 230), anchor="mt")
    return np.asarray(picture)


def cues(image: np.ndarray, renderer: CombatRenderer, frame: Frame, view: int) -> np.ndarray:
    """Draw where the other units are into a first person view.

    A unit in the picture gets a bracket of its colour, thick within sight range, with its name,
    health and distance, and the target of the view a cross. A unit outside the picture gets an
    arrow on the border that points towards it. A radar in the lower left corner shows every unit
    around, heading up, with rings at the sight and the attack range and the field of view.
    """
    env, state = renderer.env, frame.state
    names, colors = unit_names(env), unit_colors(env)
    alive, hp = np.asarray(state.alive), np.asarray(state.hp)
    pos = np.where(alive[:, None], state.sim.states.pos[0], state.unit_pos).astype(float)
    target = int(np.asarray(state.target)[view])
    picture = Image.fromarray(image)
    draw = ImageDraw.Draw(picture)
    w, h = picture.size
    label_font = font(max(12, h // 48))
    margin = 28
    for u in np.flatnonzero(alive):
        if u == view:
            continue
        rgb = tuple(int(255 * c) for c in colors[u])
        distance = float(np.linalg.norm(pos[u] - pos[view]))
        label = f"{names[u]} {hp[u]:.0f}hp {distance:.1f}m"
        column, row, depth = renderer.project(pos[u], w, h)
        if depth > 0.05 and margin < column < w - margin and margin < row < h - margin:
            focal = h / 2 / np.tan(np.deg2rad(renderer.fovy) / 2)
            r = max(12.0, focal * env.radius[u] / depth)
            thick = 4 if distance <= SIGHT_RANGE else 2
            for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:  # The corners of a bracket
                cx, cy = column + sx * r, row + sy * r
                draw.line([(cx, cy), (cx - sx * r / 2, cy)], fill=rgb, width=thick)
                draw.line([(cx, cy), (cx, cy - sy * r / 2)], fill=rgb, width=thick)
            if u == target:
                for dx, dy in [(1, 0), (0, 1)]:
                    draw.line(
                        [
                            (column - dx * 1.6 * r, row - dy * 1.6 * r),
                            (column - dx * 0.5 * r, row - dy * 0.5 * r),
                        ],
                        fill=(255, 40, 40),
                        width=3,
                    )
                    draw.line(
                        [
                            (column + dx * 0.5 * r, row + dy * 0.5 * r),
                            (column + dx * 1.6 * r, row + dy * 1.6 * r),
                        ],
                        fill=(255, 40, 40),
                        width=3,
                    )
                label += "  TARGET"
            draw.text(
                (column, row + r + 4),
                label,
                font=label_font,
                fill=rgb,
                anchor="mt",
                stroke_width=2,
                stroke_fill=(0, 0, 0),
            )
            continue
        # Outside the picture: an arrow on the border, along the direction on the image plane
        dx, dy = column - w / 2, row - h / 2
        if depth <= 0.05:  # Behind: the direction of the point mirrored through the eye
            offset = pos[u] - renderer.eye
            right = np.cross(renderer.forward, renderer.up)
            dx, dy = float(offset @ right), -float(offset @ renderer.up)
            if abs(dx) < 1e-6 and abs(dy) < 1e-6:
                dx, dy = 0.0, 1.0
        scale = min((w / 2 - margin) / max(abs(dx), 1e-6), (h / 2 - margin) / max(abs(dy), 1e-6))
        tip = np.array([w / 2 + dx * scale, h / 2 + dy * scale])
        direction = np.array([dx, dy]) / np.hypot(dx, dy)
        normal = np.array([-direction[1], direction[0]])
        base = tip - 22 * direction
        draw.polygon(
            [tuple(tip), tuple(base + 10 * normal), tuple(base - 10 * normal)],
            fill=rgb,
            outline=(0, 0, 0),
        )
        anchor = base - 14 * direction
        draw.text(
            tuple(anchor),
            label + ("  TARGET" if u == target else ""),
            font=label_font,
            fill=rgb,
            anchor="mm",
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )

    # Radar, heading up
    radius_px = max(60, h // 8)
    center = np.array([16 + radius_px, h - 16 - radius_px])
    scale = radius_px / RADAR_RANGE
    draw.ellipse([*(center - radius_px), *(center + radius_px)], fill=(0, 0, 0), outline=(200,) * 3)
    for ring in (SIGHT_RANGE, float(env.map.attack_range[view])):
        draw.ellipse([*(center - ring * scale), *(center + ring * scale)], outline=(110,) * 3)
    half_fov = np.arctan(np.tan(np.deg2rad(renderer.fovy) / 2) * w / h)
    for side in (-1, 1):
        edge = center + radius_px * np.array([side * np.sin(half_fov), -np.cos(half_fov)])
        draw.line([tuple(center), tuple(edge)], fill=(80,) * 3)
    yaw = renderer.fpv_yaw[view]
    ahead, leftward = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    for u in np.flatnonzero(alive):
        offset = (pos[u] - pos[view])[:2]
        local = np.array([-(offset @ leftward), -(offset @ ahead)]) * scale  # Right, down
        far = np.linalg.norm(local) > radius_px
        if far:
            local *= radius_px / np.linalg.norm(local)
        dot = center + local
        rgb = tuple(int(255 * c) for c in colors[u])
        size = 6 if u == view else 4
        draw.ellipse([*(dot - size), *(dot + size)], fill=None if far else rgb, outline=rgb)
    if not alive[view]:
        picture = Image.fromarray((np.asarray(picture) * 0.5).astype(np.uint8))
        draw = ImageDraw.Draw(picture)
        draw.text(
            (w / 2, h / 4),
            f"{names[view]} DOWN",
            font=font(max(20, h // 16)),
            fill=(200, 200, 200),
            anchor="mm",
        )
    return np.asarray(picture)


def draw_view(renderer: CombatRenderer, frame: Frame, view: int | None) -> np.ndarray:
    """One video frame of a view: the scene, the cues of a first person view, panel and outcome."""
    image = renderer.frame(frame, view)
    if view is not None:
        image = cues(image, renderer, frame, view)
    image = panel(image, renderer.env, frame, None if view is None else [view])
    return image if frame.banner is None else banner(image, frame.banner)


def main(
    map_name: str | None,
    policy: str,
    seed: int,
    episodes: int,
    width: int,
    height: int,
    azimuth: float,
    elevation: float,
    checkpoint: Path | None = None,
    sample: bool = False,
    enemies: str | None = None,
    orca_fallback: str | None = None,
    spawn_mode: str | None = None,
    ticks_per_step: int | None = None,
    views: list[str] | None = None,
    accel_limit: float | None = None,
    accel_mode: str | None = None,
):
    """Roll out episodes with a scripted or trained ally policy and write videos of every episode.

    A checkpoint's episodes run in the environment of its run, its map and `ENV_KWARGS`, where only
    the options given here replace the run's. Without one, None takes CombatEnv's defaults. Every
    episode is recorded once and drawn from each view: `overall` from above, `fpv` from every ally.
    """
    views = list(VIEWS) if views is None else views
    overrides = dict(
        enemy_policy_mode=enemies,
        orca_fallback=orca_fallback,
        spawn_mode=spawn_mode,
        ticks_per_step=ticks_per_step,
        accel_limit=accel_limit,
        accel_mode=accel_mode,
    )
    if checkpoint is None:
        env = CombatEnv(map_name or "test_2vs3", **{k: v for k, v in overrides.items() if v})
    else:
        env = run_env(checkpoint, **overrides)
        if map_name not in (None, env.map.name):
            raise ValueError(f"{checkpoint} trained on {env.map.name}, not {map_name}")
    map_name, enemies = env.map.name, env.enemy_policy_mode
    trained = None if checkpoint is None else TrainedPolicy(checkpoint, env, sample)
    if trained is not None:
        policy = checkpoint.name
    renderer = CombatRenderer(env, width, height, azimuth, elevation)
    rng = np.random.default_rng(seed)
    key = jax.random.key(seed)
    cameras: list[tuple[str, int | None]] = []
    if "overall" in views:
        cameras.append(("overall", None))
    if "fpv" in views:
        cameras += [(name, k) for k, name in enumerate(unit_names(env)[: env.num_allies])]
    name = f"render_{map_name}_{policy}" + ("" if enemies == "heuristic" else f"_vs_{enemies}")
    name += "" if orca_fallback is None else f"_{orca_fallback}"
    name += "" if env.spawn is None else f"_{env.spawn_mode}"
    name += "" if env.accel_limit is None else f"_accel{env.accel_limit:g}_{env.accel_mode}"
    for episode in range(episodes):
        hidden = None if trained is None else trained.reset()
        memory = None

        def decide(act_key: Array, obs: dict, state: CombatState) -> np.ndarray:
            nonlocal hidden, memory
            if trained is None and policy == "smax":
                memory = env.heuristic_state(state, "ally") if memory is None else memory
                acts, memory = env.heuristic_actions(act_key, memory, state, "ally")
                return np.asarray(acts)
            if trained is None:
                return choose_actions(policy, np.asarray(state.avail), rng)
            hidden, acts = trained(act_key, hidden, obs, state.avail)
            return np.asarray(acts)

        key, episode_key = jax.random.split(key)
        frames, outcome, steps, total = record_episode(
            env, decide, episode_key, f"{map_name}  policy {policy}"
        )
        stem = new_recording_path(RESULTS_DIR / "combat", name, ".mp4").stem
        stem += "" if episodes == 1 else f"_ep{episode}"
        paths = []
        for view_name, view in cameras:
            path = RESULTS_DIR / "combat" / f"{stem}_{view_name}.mp4"
            with imageio.get_writer(
                path, fps=drone.CTRL_FREQ, quality=8, macro_block_size=8
            ) as writer:
                for frame in frames:
                    writer.append_data(draw_view(renderer, frame, view))
            paths.append(path)
        logger.info(
            f"Episode {episode}: {outcome} after {steps} steps, return {total:+.2f}, "
            + ", ".join(str(p) for p in paths)
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--map", dest="map_name", help="test_2vs3, or the checkpoint's map")
    parser.add_argument("--policy", choices=["stop", "random", "greedy", "smax"], default="stop")
    parser.add_argument("--enemies", choices=ENEMY_POLICY_MODES, default=None)
    parser.add_argument("--spawn-mode", choices=SPAWN_MODES, default=None)
    parser.add_argument("--ticks-per-step", type=int, default=None, help="Game ticks per decision")
    parser.add_argument(
        "--accel-limit", type=float, default=None, help="Largest setpoint acceleration, m/s^2"
    )
    parser.add_argument("--accel-mode", choices=ACCEL_MODES, default=None)
    parser.add_argument("--orca-fallback", choices=FALLBACKS, default=None)
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=None, help="Videos to write")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--azimuth", type=float, default=135.0)
    parser.add_argument("--elevation", type=float, default=-55.0)
    parser.add_argument("--checkpoint", type=Path, help="A run directory saved by train.py")
    parser.add_argument("--sample", action="store_true", help="Sample the trained actor")
    main(**vars(parser.parse_args()))
