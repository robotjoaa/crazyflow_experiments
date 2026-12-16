"""load_map reads every map as the pybullet SimpleCAAviary builds it."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import REPO_ROOT, module_requires_env

module_requires_env("combat")

from crazyflow_experiments.combat.maps import load_map  # noqa: E402

REFERENCE = np.load(REPO_ROOT / "tests" / "data" / "maps_reference.npz")
FIELDS = (
    "start_pos",
    "start_rpy",
    "attack_point",
    "is_ally",
    "hp",
    "damage",
    "cooldown",
    "speed",
    "ang_speed",
    "attack_range",
    "radius",
    "scan_range",
    "map_size",
    "obstacle_pos",
    "obstacle_radius",
)


@pytest.mark.parametrize("name", list(REFERENCE["names"]))
def test_map_matches_simplecaaviary(name: str):
    """Units, stats, attack points and ORCA obstacles equal those of the original environment."""
    combat_map = load_map(name)
    for field in FIELDS:
        expected = REFERENCE[f"{name}/{field}"]
        actual = np.asarray(getattr(combat_map, field)).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=1e-12, err_msg=field)
    boxes = np.array(
        [[*b["pos"], *b["ori"], *b["size"]] for b in combat_map.render_obs], dtype=float
    ).reshape(-1, 10)
    np.testing.assert_array_equal(boxes, REFERENCE[f"{name}/boxes"])


def test_lab_obstacle_maps_have_their_pillars():
    """The obstacle lab maps add floor-to-ceiling pillars, as ORCA spheres and as boxes."""
    for name, pillars in (("lab_1vs1_obstacles", 1), ("lab_2vs2_obstacles", 2)):
        m = load_map(name)
        assert len(m.render_obs) == 6 + pillars  # The six walls first
        assert len(m.obstacle_pos) == 60 * pillars  # 2 x 2 x 15 covering spheres each
        assert m.wall_planes and m.orca_fallback == "least_violation"
    assert len(load_map("lab_2vs2").obstacle_pos) == 0


def test_arena_obstacles_must_fit_and_be_boxes():
    """A box that reaches outside the arena, or an unknown key, is refused."""
    from crazyflow_experiments.combat.maps import arena_obstacles

    size = (5.0, 4.0, 3.0)
    with pytest.raises(ValueError, match="outside"):
        arena_obstacles([{"pos": [2.4, 0, 1.5], "size": [0.3, 0.3, 3.0]}], size)
    with pytest.raises(ValueError, match="Unknown keys"):
        arena_obstacles([{"pos": [0, 0, 1.5], "size": [0.3, 0.3, 3.0], "radius": 1}], size)
