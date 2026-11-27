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
