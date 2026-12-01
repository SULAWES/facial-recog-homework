from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


class Registry:
    """Small explicit registry used by configuration-driven model builders."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._entries: dict[str, Callable[..., Any]] = {}

    def register(self, name: str) -> Callable[[T], T]:
        key = name.strip().lower()

        def decorator(factory: T) -> T:
            if key in self._entries:
                raise KeyError(f"{key!r} is already registered in {self.name}")
            if not callable(factory):
                raise TypeError("Registered objects must be callable")
            self._entries[key] = factory
            return factory

        return decorator

    def build(self, name: str, **kwargs: Any) -> Any:
        key = name.strip().lower()
        try:
            factory = self._entries[key]
        except KeyError as exc:
            available = ", ".join(sorted(self._entries)) or "<empty>"
            raise KeyError(f"Unknown {self.name} {name!r}; available: {available}") from exc
        return factory(**kwargs)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))


ANONYMIZERS = Registry("anonymizer")
IDENTITY_MODELS = Registry("identity model")
EXPRESSION_MODELS = Registry("expression model")
