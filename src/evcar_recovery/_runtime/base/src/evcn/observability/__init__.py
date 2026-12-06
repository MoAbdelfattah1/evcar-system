"""Observability layer for EVCN-Simulator.

Adds a non-invasive callback registry that the simulation engine fires at
well-defined boundaries (start of run, end of day, end of run). Default
registry is empty, so engine behaviour is bit-identical when no observer is
attached.

Public API:
    register_observer(callback)        # add a callback
    unregister_observer(callback)      # remove
    clear_observers()
    emit(event)                        # called by the engine; not user-facing
    JSONLinesObserver                  # writes ndjson to disk for replay

See `evcn.observability.schema` for the event schema (versioned).
"""
from .registry import (
    clear_observers,
    emit,
    list_observers,
    register_observer,
    unregister_observer,
)
from .schema import SCHEMA_VERSION, build_tick_event
from .jsonl_observer import JSONLinesObserver

__all__ = [
    "SCHEMA_VERSION",
    "build_tick_event",
    "register_observer",
    "unregister_observer",
    "clear_observers",
    "list_observers",
    "emit",
    "JSONLinesObserver",
]
