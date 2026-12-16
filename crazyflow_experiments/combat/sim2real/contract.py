"""The checkpoint contract: build the game a checkpoint trained in, refuse what does not fit it.

`game_for` builds the `CombatGame` of a run from its `actor.th`, with the map and the game options
of its `ENV_KWARGS`. `check` compares a checkpoint with a game and raises on every mismatch rather
than padding, truncating or reordering anything. With `hardware=True` it also requires what the real
drones need: the brushed `cf2x_L250` with the LED ring and a calibrated controller mass,
the reference-anchored setpoint and 5 Hz decisions. `manifest` records the
versions and hashes that a run on that checkpoint must store.
"""

from __future__ import annotations

import hashlib
import inspect
import subprocess
from importlib import metadata
from pathlib import Path

from crazyflow_experiments.combat.game import contract
from crazyflow_experiments.combat.game.core import CombatGame
from crazyflow_experiments.combat.maps import MAP_DIR
from crazyflow_experiments.combat.torch_actor import load_checkpoint

API_VERSION = "1.0"  # Version of the sim2real interface: Snapshot, TickResult, AgentSpec, load
HARDWARE = {
    "drone_model": "cf2x_L250",
    "led_ring": True,
    "ticks_per_step": 6,
    "controller_mass": "nominal",
    "setpoint_anchor": "reference",
}
GAME_OPTIONS = tuple(inspect.signature(CombatGame.__init__).parameters)[2:]  # After self, map_name


def actor_path(path: Path | str) -> Path:
    """The `actor.th` of a run directory, or the path itself."""
    path = Path(path)
    return path / "actor.th" if path.is_dir() else path


def env_kwargs(spec: dict) -> dict:
    """The CombatEnv options the checkpoint trained with."""
    return dict(spec["config"].get("ENV_KWARGS") or {})


def game_for(path: Path | str, **overrides: object) -> CombatGame:
    """The game a checkpoint trained in: its map and the game options of its `ENV_KWARGS`.

    Args:
        path: The `actor.th` or the run directory.
        **overrides: Game options that replace the run's, for options outside the contract such as
            `episode_limit`.
    """
    spec, _ = load_checkpoint(actor_path(path))
    kwargs = {k: v for k, v in env_kwargs(spec).items() if k in GAME_OPTIONS}
    kwargs.update(overrides)
    return CombatGame(spec["map_name"], **kwargs)


def check(spec: dict, game: CombatGame, hardware: bool = False):
    """Raise if the checkpoint cannot act in the game as it trained.

    Args:
        spec: The spec of `actor.th`.
        game: The game it is to act in.
        hardware: Also require the drone, payload and decision rate of the real drones.
    """
    kwargs = env_kwargs(spec)
    errors = []
    expected = {
        "map": (spec["map_name"], game.map.name),
        "allies": (spec["n_agents"], game.num_allies),
        "observation size": (spec["obs_size"], game.obs_size),
        "actions": (spec["n_actions"], game.n_actions),
        "ticks per decision": (kwargs.get("ticks_per_step", 1), game.ticks_per_step),
        "enemy policy": (kwargs.get("enemy_policy_mode", "heuristic"), game.enemy_policy_mode),
        "setpoint anchor": (kwargs.get("setpoint_anchor", "measured"), game.setpoint_anchor),
    }
    for name, (trained, here) in expected.items():
        if trained != here:
            errors.append(f"{name}: trained with {trained!r}, the game has {here!r}")
    if game.obs_size != contract.obs_size(game.num_allies, game.num_enemies):
        errors.append("the game's observation size breaks the contract formula")
    if hardware:
        for key, value in HARDWARE.items():
            if kwargs.get(key) != value:
                errors.append(
                    f"hardware needs {key}={value!r}, the checkpoint has {kwargs.get(key)!r}"
                )
    if errors:
        raise ValueError("Checkpoint does not fit the game:\n  " + "\n  ".join(errors))


def sha256(path: Path) -> str:
    """Hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(path: Path | str | None, game: CombatGame, policy: str | None = None) -> dict:
    """Versions and hashes that identify a run, on a checkpoint or on a scripted policy.

    The code revision is `git describe` of the repository, `-dirty` with local changes.

    Args:
        path: The checkpoint's `actor.th` or run directory, None for a policy without one.
        game: The game of the run.
        policy: Name of the allies' policy, the checkpoint's algorithm if None.
    """
    git = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=False,
    )
    if path is not None:
        path = actor_path(path)
        spec, _ = load_checkpoint(path)
        policy = policy or spec["algo"]
    return {
        "code": git.stdout.strip() or "unknown",
        "policy": policy,
        "checkpoint": None if path is None else str(path),
        "checkpoint_sha256": None if path is None else sha256(path),
        "game_options": {
            "enemy_policy_mode": game.enemy_policy_mode,
            "smax_attack_mode": game.smax_attack_mode,
            "smax_shoot": game.smax_shoot,
            "smax_scan_range": game.smax_scan_range,
            "setpoint_anchor": game.setpoint_anchor,
            "anchor_bound": game.anchor_bound,
            "accel_limit": game.accel_limit,
            "accel_mode": game.accel_mode,
            "episode_limit": game.episode_limit,
        },
        "map": game.map.name,
        "map_sha256": sha256(MAP_DIR / f"{game.map.name}.json"),
        "ticks_per_step": game.ticks_per_step,
        "game_freq": contract.GAME_FREQ,
        "api_version": API_VERSION,
        "packages": {
            d.metadata["Name"]: d.version
            for d in metadata.distributions()
            if d.metadata["Name"] in ("jax", "torch", "numpy", "crazyflow", "flax", "cflib")
        },
    }
