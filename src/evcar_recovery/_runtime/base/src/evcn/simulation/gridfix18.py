"""gridfix18: output mode and record storage switches (memory and speed; no simulation behaviour change).

audit_outputs (configuration observability.audit_outputs, else the environment variable EVCN_AUDIT_OUTPUTS, else
'results'):
  'results' (default): every file the results analysis reads is written byte-identical to gridfix17; the files that only
             the dashboard and the verification checkers read are not written (DASHBOARD_AUDIT_FILES), and the per-run
             configuration read tracking (observability.track_consumed_keys, config_provenance.json consumed_keys) is off
             unless the configuration switches it on.
  'full':    every output file of gridfix17, and consumed-key tracking on unless the configuration switches it off.
low_memory_records (configuration observability.low_memory_records, else EVCN_LOW_MEMORY_RECORDS, default true):
  finished event records are kept in temporary files in the run folder (_gf18_spill/) instead of memory; they are removed
  before the run ends. Off automatically when per-timestep agent states are requested (those read every record at once).
garbage collector thresholds (environment variable EVCN_GC_THRESHOLDS, default 50000,20,100; 'default' = Python's
  700,10,10): fewer full collector passes over the live records; collection timing never changes results.
"""
from __future__ import annotations

import os

DASHBOARD_AUDIT_FILES = (
    "charging_service_segments.csv", "activity_intervals.csv", "charging_requests.csv", "battery_adjustments.csv",
    "driver_decision_timeline.csv", "station_queue_history.csv", "routes.jsonl",
)
MODES = ("results", "full")


def _obs(config) -> dict:
    """The observability block read without recording a configuration read (dict.get bypasses gridfix7.TrackedDict, so
    the consumed-key report of config_provenance.json is the one gridfix17 writes)."""
    obs = dict.get(config, "observability") if isinstance(config, dict) else None
    return obs if isinstance(obs, dict) else {}


def audit_outputs(config) -> str:
    obs = _obs(config)
    value = dict.get(obs, "audit_outputs", os.environ.get("EVCN_AUDIT_OUTPUTS", "results"))
    if value is None or value == "":
        value = "results"
    if not isinstance(value, str) or value not in MODES:
        raise ValueError(f"gridfix18: observability.audit_outputs must be one of {MODES} (got {value!r})")
    return value


def full_outputs(config) -> bool:
    return audit_outputs(config) == "full"


def writes(config, filename: str) -> bool:
    """True when the run writes this output file."""
    return full_outputs(config) or filename not in DASHBOARD_AUDIT_FILES


def track_consumed_keys_default(config) -> bool:
    return full_outputs(config)


def low_memory_records(config) -> bool:
    obs = _obs(config)
    if bool(dict.get(obs, "emit_agent_timestep_states", False)):
        return False
    value = dict.get(obs, "low_memory_records")
    if value is None:
        env = os.environ.get("EVCN_LOW_MEMORY_RECORDS", "1").strip().lower()
        if env not in ("0", "1", "true", "false"):
            raise ValueError(f"gridfix18: EVCN_LOW_MEMORY_RECORDS must be 0 or 1 (got {env!r})")
        return env in ("1", "true")
    if not isinstance(value, bool):
        raise ValueError(f"gridfix18: observability.low_memory_records must be a boolean (got {value!r})")
    return value


GC_THRESHOLDS = (50000, 20, 100)


def gc_thresholds():
    """gridfix18: the garbage collector thresholds of a run (EVCN_GC_THRESHOLDS: 'default' keeps Python's, or three
    integers 'g0,g1,g2'); None = leave them unchanged."""
    env = os.environ.get("EVCN_GC_THRESHOLDS", "").strip().lower()
    if env == "default":
        return None
    if env:
        parts = [int(x) for x in env.split(",")]
        if len(parts) != 3 or any(p < 0 for p in parts):
            raise ValueError(f"gridfix18: EVCN_GC_THRESHOLDS must be 'default' or three integers (got {env!r})")
        return tuple(parts)
    return GC_THRESHOLDS


# gridfix19 (check P13): temporary run files (the record spill folder, streamed routes in 'results' mode) are removed when
# the run ends, also when it fails; master.run_simulation calls cleanup_temporary() in its finally clause.
_CLEANUP: list = []


def register_cleanup(fn) -> None:
    _CLEANUP.append(fn)


def cleanup_temporary() -> list:
    """Runs the registered clean-up steps (in reverse order) and forgets them; returns the errors (none expected)."""
    errors = []
    while _CLEANUP:
        fn = _CLEANUP.pop()
        try:
            fn()
        except Exception as exc:  # a clean-up step never hides the run's own outcome
            errors.append(f"{type(exc).__name__}: {exc}")
    return errors


def remove_tree(path) -> None:
    import shutil
    shutil.rmtree(str(path), ignore_errors=True)
