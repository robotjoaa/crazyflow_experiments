"""Benchmark rpg_flightning gradient computation throughput.

Run with
    pixi run -e flightning python crazyflow_experiments/benchmarks/flightning_gradients.py
"""

from __future__ import annotations

import logging
import os
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import fire
import jax
import jax.numpy as jnp
import polars as pl
from flightning.envs.hovering_state_env import HoveringStateEnv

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

if TYPE_CHECKING:
    from jax import Array
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def benchmark_flightning_grad(
    n_worlds: int, device: str, repeat: int = REPEAT, number: int = NUMBER
) -> NDArray:
    """Benchmark gradient throughput through 10 simulation steps of the distance to [0, 0, 1].

    Args:
        n_worlds: Number of parallel worlds.
        device: JAX device string ("cpu" or "gpu").
        n_drones: Unused, flightning always uses a single drone per environment.
        repeat: Number of timing repetitions.
        number: Number of gradient computations per repetition.

    Returns:
        Array of timing measurements (seconds per gradient computation).
    """
    logger.info(f"Benchmarking flightning_grad on {device} with {n_worlds} worlds")

    jax_device = jax.devices(device)[0]
    with jax.default_device(jax_device):
        env = HoveringStateEnv(dt=1 / CONTROL_FREQ, delay=1 / CONTROL_FREQ)
        # Vmap reset over keys. None state is broadcast (empty pytree, no leaves to map).
        v_reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
        reset_keys = jax.random.split(jax.random.PRNGKey(0), n_worlds)
        state, _ = v_reset(reset_keys, None)
        # Vmap step over (state, action). Broadcast key (not differentiable).
        v_step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, None)))
        step_key = jax.random.PRNGKey(1)

        # Hovering action: [total_thrust, omega_x, omega_y, omega_z]
        hover_thrust = float(9.81 * env.quadrotor._mass)
        action = jnp.zeros((n_worlds, 4), dtype=jnp.float32)
        action = action.at[:, 0].set(hover_thrust * 1.5)
        target = jnp.array([0.0, 0.0, 1.0])

        def loss_fn(act: jax.Array, env_state: jax.Array) -> jax.Array:
            key = step_key
            for i in range(10):
                transition = v_step(env_state, act, key)
                env_state = transition.state
                key = jax.random.fold_in(key, i)
            pos = env_state.quadrotor_state.p  # (n_worlds, 3)
            return jnp.mean(jnp.sqrt(jnp.sum((pos - target) ** 2, axis=-1)))

        @jax.jit
        def fori_loop(num_steps: int) -> Array:

            def single_step(_: int, grad: Array) -> Array:
                return jax.grad(loss_fn, argnums=0)(action - 0.01 * grad, state)

            return jax.lax.fori_loop(0, num_steps, single_step, jnp.zeros_like(action))

        def loop_fn(steps: int):
            jax.block_until_ready(fori_loop(steps))

        def warmup():
            grad = jax.block_until_ready(fori_loop(1))  # JIT warmup
            assert not jnp.any(jnp.isnan(grad)), f"Gradient contains NaN on warmup: {grad}"
            assert not jnp.all(grad == 0), f"Gradient is all zeros on warmup: {grad}"

        return benchmark_function(warmup, loop_fn, repeat, number)


def run_benchmarks(
    devices: list[str],
    world_range: list[int],
    results_dir: Path = RESULTS_DIR,
    repeat: int = REPEAT,
    number: int = NUMBER,
):
    """Run full gradient benchmark suite for the given devices and world range.

    Args:
        devices: List of JAX device strings to benchmark (e.g. ["cpu", "gpu"]).
        world_range: List of world counts to sweep.
        results_dir: Directory the parquet results are read from and written to.
        repeat: Number of timing repetitions.
        number: Number of steps executed per repetition.
    """
    existing_keys = load_result_keys("flightning_grad", results_dir)
    configs = [
        cfg
        for cfg in (
            {"n_worlds": w, "n_drones": 1, "device": dev} for dev in devices for w in world_range
        )
        if frozenset(cfg.items()) not in existing_keys
        and not check_parameters(cfg["n_worlds"], 1, "flightning_grad")
    ]
    data = run_sweep(
        configs,
        lambda cfg: run_isolated(
            benchmark_flightning_grad,
            {
                "n_worlds": cfg["n_worlds"],
                "device": cfg["device"],
                "repeat": repeat,
                "number": number,
            },
        ),
        on_result=partial(checkpoint, "flightning_grad", results_dir),
    )
    if not data:
        logger.info("No new benchmark data collected.")
        return
    save_results(pl.DataFrame(data), "flightning_grad", results_dir)
    logger.info("Saved results.")


def main(
    device: str | None = "gpu",
    n_worlds: int | None = None,
    results_dir: str | Path = RESULTS_DIR,
    repeat: int = REPEAT,
    number: int = NUMBER,
):
    """Run flightning gradient benchmark.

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
