"""Recordings of rendered episodes: the held outcome and the views drawn from one recording."""

from __future__ import annotations

import numpy as np

from tests.conftest import module_requires_env

module_requires_env("combat")

import jax  # noqa: E402
import mujoco  # noqa: E402

from crazyflow_experiments.combat import drone, render  # noqa: E402
from crazyflow_experiments.combat.env import CombatEnv  # noqa: E402


def stop(key: jax.Array, obs: dict, state: render.CombatState) -> np.ndarray:
    """Allies that hold their place."""
    return render.choose_actions("stop", np.asarray(state.avail), np.random.default_rng(0))


def test_the_end_is_held_with_the_outcome():
    """Frames go on for `HOLD` seconds after the episode, frozen, with who won and who is left."""
    env = CombatEnv("test_2vs3", episode_limit=4, ticks_per_step=3, enemy_policy_mode="passive")
    frames, outcome, steps, _ = render.record_episode(env, stop, jax.random.key(0), "test")
    held = round(render.HOLD * drone.CTRL_FREQ)
    assert outcome == "draw" and steps == 4
    assert len(frames) == 1 + 4 * 3 + held  # Reset, one frame per tick, the hold
    assert all(f.banner is None for f in frames[:-held])
    assert frames[-1].banner.startswith("DRAW") and "A0, A1, E0, E1, E2 left" in frames[-1].banner
    np.testing.assert_array_equal(frames[-1].state.unit_pos, frames[-held - 1].state.unit_pos)


def test_every_view_draws_the_same_frame():
    """The overall and the first person views of a frame render at the frame size."""
    env = CombatEnv("level2_2vs2")
    frames, _, _, _ = render.record_episode(
        CombatEnv("level2_2vs2", episode_limit=1), stop, jax.random.key(0), "test"
    )
    renderer = render.CombatRenderer(env, 160, 90, 135.0, -55.0)
    for view in (None, 0, 1):
        image = render.draw_view(renderer, frames[-1], view)
        assert image.shape == (90, 160, 3)


def test_cues_sit_on_the_drones_they_mark():
    """`project` puts a drone on the pixel where MuJoCo renders it, in a first person view."""
    env = CombatEnv("level2_2vs2")
    _, state = env.reset(jax.random.key(0))
    frame = render.Frame(jax.device_get(state), np.ones(2, np.int32), "", [], [])
    renderer = render.CombatRenderer(env, 320, 180, 135.0, -55.0)
    pos = np.asarray(state.sim.states.pos[0])
    checked = 0
    for view in (None, 0):
        renderer.frame(frame, view)
        for u in range(env.n_units):
            column, row, depth = renderer.project(pos[u], 320, 180)
            if u == view or depth <= 0 or not (0 < column < 320 and 0 < row < 180):
                continue
            renderer.renderer.scene.ngeom = 0  # A lone marker on an empty scene
            renderer._geom(mujoco.mjtGeom.mjGEOM_SPHERE, [0.15], pos[u], [1, 0, 1, 1])
            image = renderer.renderer.render().astype(int)
            rows, columns = np.nonzero(
                (image[..., 0] > 200) & (image[..., 1] < 60) & (image[..., 2] > 200)
            )
            if len(rows):
                assert abs(columns.mean() - column) < 2 and abs(rows.mean() - row) < 2
                checked += 1
    assert checked >= 2
