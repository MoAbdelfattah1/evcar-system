"""Callback registry for engine observability.

Engine code calls `emit(event)` at well-defined boundaries. Observers are
plain callables `(event: dict) -> None`. Default registry is empty so
engine behaviour is unchanged unless someone subscribes.
"""
from __future__ import annotations

import logging
from typing import Callable, List

LOGGER = logging.getLogger(__name__)

Observer = Callable[[dict], None]
_observers: List[Observer] = []


def register_observer(callback: Observer) -> None:
    if callback not in _observers:
        _observers.append(callback)


def unregister_observer(callback: Observer) -> None:
    if callback in _observers:
        _observers.remove(callback)


def clear_observers() -> None:
    _observers.clear()


def list_observers() -> List[Observer]:
    return list(_observers)


def emit(event: dict) -> None:
    """Notify all registered observers. Exceptions in one observer must NOT
    affect the engine or other observers."""
    if not _observers:
        return
    for cb in list(_observers):
        try:
            cb(event)
        except Exception as exc:
            LOGGER.warning("Observer %r raised %s; continuing.", cb, exc)
