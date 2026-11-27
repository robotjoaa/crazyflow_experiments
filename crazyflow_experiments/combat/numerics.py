"""Numerics shared by the smaclike ports: Python's rounding, vector helpers and safe divisors.

smaclike rounds distances to five decimals with `round(x, 5)` and truncates velocities with
`int(x * 1e5) / 1e5`, sometimes twice in a row. These helpers reproduce both bit for bit in float64.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import jax.numpy as jnp

if TYPE_CHECKING:
    from jax import Array

DECIMALS = 5  # smaclike rounds distances and truncates velocities to five decimals


def _product_error(a: Array, b: float) -> Array:
    """Rounding error of a * b, exact through Dekker's splitting (Error-free transformation)."""
    split = 2.0 ** math.ceil((jnp.finfo(a.dtype).nmant + 1) / 2) + 1.0

    def halves(x: Array | float) -> tuple[Array, Array]:
        t = split * x
        hi = t - (t - x)
        return hi, x - hi

    (a_hi, a_lo), (b_hi, b_lo) = halves(a), halves(jnp.asarray(b, dtype=a.dtype))
    p = a * b
    return ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo


def _scale_down(q: Array) -> Array:
    """Correctly rounded q / 10**DECIMALS.

    XLA divides by multiplying with the reciprocal, on GPU for constant divisors, which leaves the
    quotient one ulp off Python's. smaclike truncates already truncated velocities, so one ulp below
    turns into a full step of 1e-5. Pick the neighbour of the quotient with the smallest residual.
    """
    scale = float(10**DECIMALS)
    q0 = q / scale
    # q0 first, so ties keep it. They occur at zero, whose neighbours are flushed denormals on CPU
    cands = jnp.stack([q0, jnp.nextafter(q0, -jnp.inf), jnp.nextafter(q0, jnp.inf)])
    residual = jnp.abs((cands * scale - q) + _product_error(cands, scale))
    return jnp.take_along_axis(cands, jnp.argmin(residual, axis=0)[None], axis=0)[0]


def round5(x: Array) -> Array:
    """Python's `round(x, 5)`."""
    return _scale_down(jnp.round(x * 10**DECIMALS))


def trunc5(x: Array) -> Array:
    """Python's `int(x * 10**5) / 10**5`."""
    return _scale_down(jnp.trunc(x * 10**DECIMALS))


def dot(a: Array, b: Array) -> Array:
    """Dot product over the last axis of size 3, summed in the order of the Python original."""
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def norm(a: Array) -> Array:
    """Euclidean norm over the last axis of size 3."""
    return jnp.sqrt(dot(a, a))


def safe(x: Array, valid: Array) -> Array:
    """Replace x by one where it is not valid, so unselected branches stay finite."""
    return jnp.where(valid, x, 1.0)
