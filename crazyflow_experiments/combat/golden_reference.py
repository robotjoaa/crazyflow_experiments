"""Record the golden rollouts of `CombatEnv`, the fixture that refactors of the game must reproduce.

Milestone 0 of `docs/Combat_Sim2Real_Plan.md`. Every configuration of `CONFIGS` rolls out
`EPISODES` episodes from fixed seeds and records, every game tick, the drone states, the game state
and what the tick commanded (`TickOutput`: setpoints, preferred and ORCA velocities, turn rates
and attacks), and every decision the actions, observations, masks, world state, reward and
termination. The allies act by a mix of the SMAX heuristic and random available actions, so the
episodes fight and also take every kind of action. Episodes run their full length without automatic
reset, so the record also covers the steps after an episode ended.

`tests/data/combat_golden.npz` stores, per configuration, a digest of every decision of every
episode (all fields of the decision and its ticks), a digest per field of every episode, and the
full arrays of episode 0 for diagnosis. Digests compare bit for bit. They are only meaningful on
the platform that recorded them, so the file also stores the JAX version and the platform, and the
check refuses to compare across them. Recording runs on the CPU:

    JAX_PLATFORMS=cpu pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat \
        python crazyflow_experiments/combat/golden_reference.py            # record
    ... golden_reference.py --check                                         # compare
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import zlib
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

OUTPUT = Path(__file__).parents[2] / "tests" / "data" / "combat_golden.npz"
SEED = 0
EPISODES = 20
TICKS = 900  # Game ticks per episode, 30 s at 30 Hz, long enough for most fights to end
RANDOM_SHARE = 0.25  # Chance per ally and decision of a random available action
# name: map and CombatEnv options. The level2 2 vs 2 map is the closest to the lab maps
CONFIGS: dict[str, tuple[str, dict]] = {
    "level2_heuristic_t1": ("level2_2vs2", dict(enemy_policy_mode="heuristic")),
    "level2_heuristic_t6": ("level2_2vs2", dict(enemy_policy_mode="heuristic", ticks_per_step=6)),
    "level2_smax_t1": ("level2_2vs2", dict(enemy_policy_mode="smax", smax_scan_range=4.0)),
    "level2_smax_t6": (
        "level2_2vs2",
        dict(enemy_policy_mode="smax", smax_scan_range=4.0, ticks_per_step=6),
    ),
    "level2_weakest_t6": ("level2_2vs2", dict(enemy_policy_mode="weakest", ticks_per_step=6)),
    "level2_passive_t6": ("level2_2vs2", dict(enemy_policy_mode="passive", ticks_per_step=6)),
    "level2_surround_t6": (
        "level2_2vs2",
        dict(enemy_policy_mode="heuristic", ticks_per_step=6, spawn_mode="surround_and_reflect"),
    ),
    "test2vs3_heuristic_t1": ("test_2vs3", dict(enemy_policy_mode="heuristic")),
    "test2vs3_smax_t1": ("test_2vs3", dict(enemy_policy_mode="smax")),
    # The lab setup of the real drones: every physics option and the reference-anchored setpoint
    "lab_hardware_t6": (
        "lab_2vs2",
        dict(
            enemy_policy_mode="heuristic",
            ticks_per_step=6,
            drone_model="cf2x_L250",
            led_ring=True,
            controller_mass="nominal",
            setpoint_anchor="reference",
            dr_mass=0.05,
            dr_inertia=0.05,
            dr_thrust=0.05,
            dr_rotor=0.1,
            obs_noise=(0.001, 0.02, 0.005),
            telemetry_delay=0.01,
            cmd_delay=0.02,
            tick_jitter=0.1,
        ),
    ),
}
TICK_FIELDS = (  # Recorded after every tick, (episodes, decisions, ticks_per_step, ...)
    "pos",
    "vel",
    "quat",
    "ang_vel",
    "rotor_vel",
    "hp",
    "cooldown",
    "alive",
    "target",
    "unit_pos",
    "unit_heading",
    "obs_pos",
    "obs_heading",
    "obs_collision",
)
OUTPUT_FIELDS = (  # What every tick commanded, `TickOutput`, (episodes, decisions, ticks, ...)
    "setpoint",
    "pref_vel",
    "pref_yaw_rate",
    "orca_vel",
    "attacking",
)
STEP_FIELDS = ("action", "obs", "avail", "world_state", "reward", "done", "step")


def episode_key(name: str, episode: int) -> object:
    """The root key of an episode: stable under reordering or adding configurations."""
    import jax

    config = jax.random.fold_in(jax.random.key(SEED), zlib.crc32(name.encode()))
    return jax.random.fold_in(config, episode)


def build_rollout(env: object, n_steps: int):  # noqa: ANN201, the jitted rollout of one episode
    """The rollout of one episode, `n_steps` decisions from its root key, to vmap over episodes.

    Every decision folds the step index into the root key and splits the result into the key of
    the ally actions and the key that `step_record` gets.
    """
    import jax
    import jax.numpy as jnp

    def rollout(key: jax.Array) -> tuple[dict, dict]:
        obs, state = env.reset(key)
        memory = env.heuristic_state(state, "ally")

        def decide(carry: tuple, t: jax.Array) -> tuple[tuple, tuple[dict, dict]]:
            state, obs, memory = carry
            act_key, mix_key, rand_key, step_key = jax.random.split(jax.random.fold_in(key, t), 4)
            heuristic, memory = env.heuristic_actions(act_key, memory, state, "ally")
            logits = jnp.where(state.avail, 0.0, -jnp.inf)
            random = jax.random.categorical(rand_key, logits, axis=-1)
            mixed = jax.random.uniform(mix_key, (env.num_allies,)) < RANDOM_SHARE
            act = jnp.where(mixed, random, heuristic).astype(jnp.int32)
            actions = {agent: act[i] for i, agent in enumerate(env.agents)}
            ally_obs = jnp.stack([obs[agent] for agent in env.agents])
            step = {
                "action": act,
                "obs": ally_obs,
                "avail": state.avail,
                "world_state": obs["world_state"],
                "step": state.step,
            }
            obs, state, reward, done, _, ticks, outs = env.step_record(step_key, state, actions)
            step["reward"] = reward[env.agents[0]]
            step["done"] = done["__all__"]
            s = ticks.sim.states
            tick = {
                "pos": s.pos[:, 0],
                "vel": s.vel[:, 0],
                "quat": s.quat[:, 0],
                "ang_vel": s.ang_vel[:, 0],
                "rotor_vel": s.rotor_vel[:, 0],
                **{f: getattr(ticks, f) for f in TICK_FIELDS[5:]},
                **{f: getattr(outs, f) for f in OUTPUT_FIELDS},
            }
            return (state, obs, memory), (step, tick)

        _, (steps, ticks) = jax.lax.scan(decide, (state, obs, memory), jnp.arange(n_steps))
        return steps, ticks

    return jax.jit(jax.vmap(rollout))


def record(name: str) -> dict[str, np.ndarray]:
    """Roll out one configuration and return its fields, `step` and `tick` keyed."""
    import jax

    from crazyflow_experiments.combat.env import CombatEnv

    map_name, kwargs = CONFIGS[name]
    ticks_per_step = kwargs.get("ticks_per_step", 1)
    n_steps = TICKS // ticks_per_step
    env = CombatEnv(map_name, episode_limit=n_steps, **kwargs)
    keys = jax.numpy.stack([episode_key(name, e) for e in range(EPISODES)])
    steps, ticks = build_rollout(env, n_steps)(keys)
    out = {f"step/{k}": np.asarray(v) for k, v in steps.items()}
    out.update({f"tick/{k}": np.asarray(v) for k, v in ticks.items()})
    return out


def digests(fields: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Bitwise digests of the fields: per episode and decision, and per episode and field.

    Returns:
        (episodes, decisions) uint64 digests over all fields of a decision and its ticks,
        (episodes, fields) uint64 digests over a field's whole episode, and the field names.
    """
    names = sorted(fields)
    episodes, decisions = fields[names[0]].shape[:2]

    def digest(*arrays: np.ndarray) -> int:
        h = hashlib.blake2b(digest_size=8)
        for a in arrays:
            h.update(str(a.dtype).encode())
            h.update(np.ascontiguousarray(a).tobytes())
        return int.from_bytes(h.digest(), "little")

    per_step = np.array(
        [
            [digest(*(fields[n][e, t] for n in names)) for t in range(decisions)]
            for e in range(episodes)
        ],
        dtype=np.uint64,
    )
    per_field = np.array(
        [[digest(fields[n][e]) for n in names] for e in range(episodes)], dtype=np.uint64
    )
    return per_step, per_field, names


def coverage(fields: dict[str, np.ndarray], n_allies: int) -> dict[str, float]:
    """What the episodes of one configuration exercise, to show the fixture covers the game."""
    act, alive, hp = fields["step/action"], fields["tick/alive"], fields["tick/hp"]
    last_alive = alive[:, -1, -1]
    won = ~last_alive[:, n_allies:].any(axis=-1)
    lost = ~last_alive[:, :n_allies].any(axis=-1)
    hits = (np.diff(hp.reshape(hp.shape[0], -1, hp.shape[-1]), axis=1) < 0).sum()
    return {
        "actions_used": int(len(np.unique(act))),
        "turns": int(((act == 8) | (act == 9)).sum()),
        "attacks": int((act >= 10).sum()),
        "hits": int(hits),
        "deaths_per_episode": float((~last_alive).sum(axis=-1).mean()),
        "won": int(won.sum()),
        "lost": int(lost.sum()),
        "draw": int((~won & ~lost).sum()),
    }


def platform_info() -> dict[str, str]:
    """The platform the digests are valid on."""
    import jax

    return {
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }


def main(check: bool, only: list[str] | None):
    """Record the fixture, or regenerate it and compare with the stored one.

    Recording with `only` replaces those configurations in the stored fixture and keeps the others.
    """
    from crazyflow_experiments.combat.maps import load_map

    if os.environ.get("JAX_PLATFORMS") != "cpu":
        raise RuntimeError("Record and check the golden fixture with JAX_PLATFORMS=cpu")
    info = platform_info()
    stored = dict(np.load(OUTPUT)) if OUTPUT.exists() else {}
    meta = json.loads(str(stored["meta"])) if stored else {}
    if (check or only) and meta.get("platform") != info:
        raise RuntimeError(f"Fixture recorded on {meta.get('platform')}, this is {info}")
    names = only or list(CONFIGS)
    if unknown := set(names) - set(CONFIGS):
        raise ValueError(f"Unknown configurations {sorted(unknown)}")
    out, report, failures = {}, meta.get("coverage", {}) if only else {}, []
    for name in names:
        fields = record(name)
        per_step, per_field, field_names = digests(fields)
        out[f"{name}/digest_step"] = per_step
        out[f"{name}/digest_field"] = per_field
        out.update({f"{name}/ep0/{k}": v[0] for k, v in fields.items()})
        report[name] = coverage(fields, load_map(CONFIGS[name][0]).n_allies)
        logger.info(f"{name}: {report[name]}")
        if check:
            failures += compare(name, stored, per_step, per_field, field_names)
    if check:
        if failures:
            raise SystemExit("Golden fixture differs:\n" + "\n".join(failures))
        logger.info(f"All {len(names)} configurations reproduce the golden fixture")
        return
    if only:  # Keep the configurations not recorded now
        kept = {k: v for k, v in stored.items() if k != "meta" and k.split("/")[0] not in names}
        out = {**kept, **out}
    meta = {
        "platform": info,
        "seed": SEED,
        "episodes": EPISODES,
        "ticks": TICKS,
        "random_share": RANDOM_SHARE,
        "configs": {k: [m, kw] for k, (m, kw) in CONFIGS.items()},
        "fields": field_names,
        "coverage": report,
    }
    np.savez_compressed(OUTPUT, meta=json.dumps(meta), **out)
    logger.info(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size / 1e6:.1f} MB)")


def compare(
    name: str,
    stored: dict[str, np.ndarray],
    per_step: np.ndarray,
    per_field: np.ndarray,
    field_names: list[str],
) -> list[str]:
    """Differences of one configuration to the fixture: first diverging decision and fields."""
    if f"{name}/digest_step" not in stored:
        return [f"{name}: not in the fixture"]
    failures = []
    differs = per_step != stored[f"{name}/digest_step"]
    for e in np.flatnonzero(differs.any(axis=1)):
        t = int(np.flatnonzero(differs[e])[0])
        changed = per_field[e] != stored[f"{name}/digest_field"][e]
        fields = [n for n, d in zip(field_names, changed) if d]
        failures.append(f"{name}: episode {e} first differs at decision {t}, in {fields}")
    return failures


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Compare with the stored fixture")
    parser.add_argument("--only", nargs="*", help="Configurations to record or check")
    args = parser.parse_args()
    main(args.check, args.only)
