"""Frozen dataclasses that are JAX pytrees, without flax.

`flax.struct.dataclass` would do, but flax pulls optax, orbax and tensorstore into every
environment that runs the game. The game only needs what `jax.tree_util.register_dataclass` gives: every field a
pytree node, and `replace` to copy with some fields changed.
"""

from __future__ import annotations

import dataclasses
from typing import TypeVar

import jax

T = TypeVar("T")


def _replace(self: T, **changes: object) -> T:
    """A copy with the given fields replaced."""
    return dataclasses.replace(self, **changes)


def dataclass(cls: type[T]) -> type[T]:
    """Make `cls` a frozen dataclass whose fields are all pytree nodes, with `replace`."""
    cls = dataclasses.dataclass(frozen=True)(cls)
    fields = [f.name for f in dataclasses.fields(cls)]
    jax.tree_util.register_dataclass(cls, data_fields=fields, meta_fields=[])
    cls.replace = _replace
    return cls
