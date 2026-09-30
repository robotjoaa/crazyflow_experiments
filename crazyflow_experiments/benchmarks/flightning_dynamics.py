"""Benchmark rpg_flightning dynamics.

Run with
    pixi run -e flightning python crazyflow_experiments/benchmarks/flightning_dynamics.py
"""

import logging
from functools import partial
from pathlib import Path

import fire
import jax
import jax.numpy as jnp
import polars as pl
from flightning.envs.hovering_state_env import HoveringStateEnv
from numpy.typing import NDArray

from crazyflow_experiments.benchmarks.common import (
    CONTROL_FREQ,
    NUMBER,
    REPEAT,
    RESULTS_DIR,
    WORLD_RANGE,
    benchmark_function,
    check_parameters,
    checkpoint,
    load_result_keys,
    run_isolated,
    run_sweep,
    save_results,
)

logger = logging.getLogger(__name__)


def benchmark_flightning(
    n_worlds: int, device: str, repeat: int = REPEAT, number: int = NUMBER
) -> NDArray:
    """Benchmark rpg_flightning on the given device with n_worlds parallel environments."""
    logger.info(f"Benchmarking flightning on {device} with {n_worlds} worlds")
    jax_device = jax.devices(device)[0]
    with jax.default_device(jax_device):
        env = HoveringStateEnv(dt=1 / CONTROL_FREQ)
        v_reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
        v_step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0)))

        reset_keys = jax.random.split(jax.random.PRNGKey(0), n_worlds)
        step_keys = jax.random.split(jax.random.PRNGKey(1), n_worlds)

        hover_thrust = float(9.81 * env.quadrotor._mass)
        action = jnp.zeros((n_worlds, 4), dtype=jnp.float32)
        action = action.at[:, 0].set(hover_thrust)

        state = None

        @jax.jit
        def fori_loop(
            state: object, action: jnp.ndarray, step_keys: jnp.ndarray, num_steps: int
        ) -> object:
            def single_step(i: int, state: object) -> object:
                transition = v_step(state, action, step_keys)
                return transition.state

            return jax.lax.fori_loop(0, num_steps, single_step, state)

        def loop_fn(steps: int):
            jax.block_until_ready(fori_loop(state, action, step_keys, steps))

        def warmup():
            nonlocal state
            state, _ = v_reset(reset_keys, None)
            loop_fn(1)  # JIT warmup

        return benchmark_function(warmup, loop_fn, repeat, number)


def run_benchmarks(
    devices: list[str],
    world_range: list[int],
    results_dir: Path = RESULTS_DIR,
    repeat: int = REPEAT,
    number: int = NUMBER,
):
    """Run full benchmark suite for the given devices and world range."""
    existing_keys = load_result_keys("flightning", results_dir)
    configs = [
        cfg
        for cfg in (
            {"n_worlds": w, "n_drones": 1, "device": dev} for dev in devices for w in world_range
        )
        if frozenset(cfg.items()) not in existing_keys
        and not check_parameters(cfg["n_worlds"], 1, "flightning")
    ]
    data = run_sweep(
        configs,
        lambda cfg: run_isolated(
            benchmark_flightning,
            {
                "n_worlds": cfg["n_worlds"],
                "device": cfg["device"],
                "repeat": repeat,
                "number": number,
            },
        ),
        on_result=partial(checkpoint, "flightning", results_dir),
    )
    if not data:
        logger.info("No new benchmark data collected.")
        return
    save_results(pl.DataFrame(data), "flightning", results_dir)
    logger.info("Saved results.")


def main(
    device: str | None = None,
    n_worlds: int | None = None,
    results_dir: str | Path = RESULTS_DIR,
    repeat: int = REPEAT,
    number: int = NUMBER,
):
    """Run flightning benchmark.

    Args:
        device: JAX device to benchmark ("cpu" or "gpu"), or None to sweep both.
        n_worlds: Single world count to benchmark, or None to sweep all of WORLD_RANGE.
        results_dir: Directory the parquet results are read from and written to.
        repeat: Number of timing repetitions.
        number: Number of steps executed per repetition.
    """
    devices = [device] if device is not None else ["cpu", "gpu"]
    world_range = [n_worlds] if n_worlds is not None else WORLD_RANGE
    run_benchmarks(
        devices=devices,
        world_range=world_range,
        results_dir=Path(results_dir),
        repeat=repeat,
        number=number,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    logger.setLevel(logging.INFO)
    fire.Fire(main)
