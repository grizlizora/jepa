"""Orthogonal component registry (CleanJepa pattern, K6)."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


class Registry:
    """Simple name-to-callable registry with duplicate guard."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._items: dict[str, Callable[..., object]] = {}

    def register(self, key: str) -> Callable[[T], T]:
        def decorator(fn: T) -> T:
            if key in self._items:
                raise KeyError(f"{self.name}: duplicate registration for {key!r}")
            self._items[key] = fn  # type: ignore[assignment]
            return fn

        return decorator

    def get(self, key: str) -> Callable[..., object]:
        if key not in self._items:
            avail = ", ".join(sorted(self._items))
            raise KeyError(f"{self.name}: unknown key {key!r} (available: [{avail}])")
        return self._items[key]

    def build(self, key: str, *args: object, **kwargs: object) -> object:
        return self.get(key)(*args, **kwargs)

    def keys(self) -> list[str]:
        return sorted(self._items)


ENCODERS = Registry("encoders")
PREDICTORS = Registry("predictors")
OBJECTIVES = Registry("objectives")
PLANNERS = Registry("planners")
