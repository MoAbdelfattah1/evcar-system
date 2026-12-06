"""Boundary for a separately distributed recovery-control extension.

The simulator-only distribution intentionally excludes controller implementations.
Disabled configurations retain the baseline path. An explicitly enabled extension
must be installed and is never silently ignored.
"""
from importlib import import_module
from functools import lru_cache

@lru_cache(maxsize=1)
def _extension():
    try:
        return import_module("evcn.recovery")
    except ModuleNotFoundError as exc:
        if exc.name != "evcn.recovery":
            raise
        raise RuntimeError(
            "This simulator-only distribution does not include recovery controllers. "
            "Set evcar.enabled=false, or use the separately distributed, version-matched "
            "recovery extension and its documented environment."
        ) from exc

def is_evcar_enabled(config):
    enabled = bool((config.get("evcar") or {}).get("enabled", False))
    if enabled:
        _extension()
    return enabled

def validate_optional_control(config):
    is_evcar_enabled(config)

def build_recovery_decision(**kwargs):
    if not is_evcar_enabled(kwargs["config"]):
        return None
    return _extension().build_recovery_decision(**kwargs)

def decorate_payload_with_recovery(payload, decision):
    if decision is None or not decision.active:
        return payload
    return _extension().decorate_payload_with_recovery(payload, decision)

def redistribution_applies_before_station_search(config, decision):
    if decision is None or not decision.active or decision.target_district is None:
        return False
    return _extension().redistribution_applies_before_station_search(config, decision)

def redistribution_applies_after_failure(config, decision):
    if decision is None or not decision.active or decision.target_district is None:
        return False
    return _extension().redistribution_applies_after_failure(config, decision)

def service_alpha(service_tier):
    return _extension().service_alpha(service_tier)

def update_service_for_district(*args, **kwargs):
    return _extension().update_service_for_district(*args, **kwargs)
