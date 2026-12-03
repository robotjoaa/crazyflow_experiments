"""Training presets of `combat/config/presets/` and the scenarios they set up."""

from __future__ import annotations

import pytest

from tests.conftest import module_requires_env

module_requires_env("combat")

from crazyflow_experiments.combat.maps import load_map  # noqa: E402
from crazyflow_experiments.combat.sim2real.contract import HARDWARE  # noqa: E402
from crazyflow_experiments.combat.train import PRESET_DIR, load_config  # noqa: E402


@pytest.mark.parametrize("algo", ["mappo", "gpae"])
def test_the_lab_preset_trains_what_the_hardware_needs(algo: str):
    """A run of `--preset lab` meets every requirement of `sim2real.load(run, hardware=True)`."""
    config = load_config(algo, [], ["lab"])
    kwargs = config["ENV_KWARGS"]
    assert all(kwargs.get(key) == value for key, value in HARDWARE.items())
    assert config["MAP_NAME"].startswith("lab_") and config["PRESETS"] == ["lab"]


def test_presets_stack_and_the_command_line_wins():
    """Later presets override earlier ones, and KEY=VALUE overrides both."""
    config = load_config("mappo", ["ENV_KWARGS.cmd_delay=0.03", "SEED=4"], ["lab", "strong_1vs1"])
    assert config["MAP_NAME"] == "lab_1vs1_strong"
    assert config["ENV_KWARGS"]["episode_limit"] == 150  # strong_1vs1 over lab's 100
    assert config["ENV_KWARGS"]["cmd_delay"] == 0.03 and config["SEED"] == 4
    assert config["ENV_KWARGS"]["drone_model"] == "cf2x_L250"  # Kept from lab
    assert config["TOTAL_TIMESTEPS"] == 20_000_000


def test_an_unknown_preset_is_refused():
    """A misspelt preset fails and lists the existing ones."""
    with pytest.raises(ValueError, match="strong_1vs1"):
        load_config("mappo", [], ["strong_1v1"])


def test_every_preset_names_an_existing_map():
    """The scenario presets point at maps that load."""
    for path in PRESET_DIR.glob("*.yaml"):
        config = load_config("mappo", [], [path.stem])
        assert load_map(config["MAP_NAME"]).name == config["MAP_NAME"]


def test_the_strong_1vs1_map():
    """One STRONG_DRONE a side in the lab arena."""
    m = load_map("lab_1vs1_strong")
    assert (m.n_allies, m.n_enemies) == (1, 1)
    assert list(m.hp) == [70.0, 70.0] and list(m.speed) == [0.6, 0.6]
    assert m.map_size == (5.0, 4.0, 3.0)
