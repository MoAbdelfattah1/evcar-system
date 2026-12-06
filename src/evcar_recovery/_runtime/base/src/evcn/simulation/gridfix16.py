"""gridfix16 (check S68): the one finite-number parser of every checker and validator, engine and FIX report scripts.

finite(x) is the only entry for a number: it accepts int / float / numeric strings, refuses booleans, NaN, +inf and -inf
(math.isfinite) and returns None for anything that is not a finite number. check_value(x, kind) adds the physical
range of the kind:

  soc          [0, 100] percent              energy, power, distance, duration, pp, tariff   >= 0
  time         [0, horizon] absolute hours    deadline                                         >= 0 (may pass the horizon)
  fraction     [0, 1]                         efficiency                                       (0, 1]
  count, id    whole numbers >= 0             day                                              whole, 1 .. days
  coord, any   finite

TABLE_SPECS lists, for every run table a checker reads, the numeric columns it reads with their kind and whether a
missing value (an empty cell) is legitimate there; audit_table() / audit_run() check every value of those columns
(missing column, empty cell where not allowed, a cell that is not a number, non-finite, out of range, not whole) and
report counts per column. The FIX report scripts call audit_run() on the tables they read and include its verdict."""
from __future__ import annotations

import math
from pathlib import Path

KIND_RANGE = {
    "soc": (0.0, 100.0), "energy": (0.0, None), "power": (0.0, None), "distance": (0.0, None), "duration": (0.0, None),
    "pp": (0.0, None), "tariff": (0.0, None), "deadline": (0.0, None), "fraction": (0.0, 1.0), "efficiency": (0.0, 1.0),
    "count": (0.0, None), "id": (0.0, None), "coord": (None, None), "any": (None, None), "time": (0.0, "horizon"),
    "day": (1.0, "days"),
}
WHOLE = {"count", "id", "day"}


def finite(x):
    """The finite number x, or None (booleans, None, NaN, +inf, -inf, non-numeric strings)."""
    if x is None or isinstance(x, bool) or isinstance(x, str):  # gridfix17 (S70): a string is not a number either
        return None
    try:
        import numpy as _np
        if isinstance(x, _np.bool_):
            return None
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if math.isfinite(v) else None


def is_nonfinite_number(x) -> bool:
    """True for NaN / +inf / -inf given as a number or a numeric string."""
    if x is None or isinstance(x, bool):
        return False
    try:
        return not math.isfinite(float(x))
    except (TypeError, ValueError, OverflowError):
        return False


def check_value(x, kind, *, horizon=None, days=None, tol=1e-9):
    """None when x is a finite number in the range of `kind`, else the problem: 'not_finite' (missing, NaN, inf, not a
    number), 'below', 'above', 'not_whole'."""
    v = finite(x)
    if v is None:
        return "not_finite"
    lo, hi = KIND_RANGE[kind]
    if hi == "horizon":
        hi = horizon
    elif hi == "days":
        hi = days
    if lo is not None and (v < lo - tol or (kind == "efficiency" and v <= 0.0)):
        return "below"
    if hi is not None and v > float(hi) + tol:
        return "above"
    if kind in WHOLE and abs(v - round(v)) > 1e-9:
        return "not_whole"
    return None


# (kind, missing allowed) per numeric column a checker reads -- gridfix17: kept for reference; the audit uses
# gridfix17.SCHEMA (the one typed schema, which also types the string, enum and bool columns)
_T, _TO = ("time", False), ("time", True)
TABLE_SPECS = {
    "movement_events.csv": {"agent_id": ("id", False), "day": ("day", False), "origin_node": ("id", False),
                            "destination_node": ("id", False), "origin_district": ("id", False),
                            "destination_district": ("id", False), "distance_km": ("distance", False),
                            "soc_start_percent": ("soc", False), "soc_end_percent": ("soc", False), "absolute_start_h": _T,
                            "absolute_end_h": _T, "energy_kwh": ("energy", False), "route_fraction_end": ("fraction", False)},
    "charging_service_segments.csv": {"agent_id": ("id", False), "day": ("day", False), "node": ("id", False),
                                      "district_id": ("id", False), "absolute_start_h": _T, "absolute_end_h": _T,
                                      "grid_power_kw": ("power", False), "energy_kwh": ("energy", False),
                                      "soc_before_charge_percent": ("soc", False), "soc_after_charge_percent": ("soc", False)},
    "battery_adjustments.csv": {"agent_id": ("id", False), "day": ("day", False), "absolute_time_h": _T,
                                "soc_before_percent": ("soc", False), "soc_after_percent": ("soc", False),
                                "absolute_start_h": _TO, "absolute_end_h": _TO},
    "charging_requests.csv": {"agent_id": ("id", False), "absolute_request_h": _T, "node_id": ("id", False),
                              "district_id": ("id", False), "station_id": ("id", True), "requested_energy_kwh": ("energy", False),
                              "grid_power_kw": ("power", False), "efficiency": ("efficiency", False),
                              "parking_deadline_h": ("deadline", False), "soc_at_request_percent": ("soc", True),
                              "target_soc_percent": ("soc", True), "soc_at_service_start_percent": ("soc", True),
                              "service_energy_needed_kwh": ("energy", True), "idle_loss_before_service_pp": ("pp", True),
                              "battery_capacity_kwh": ("energy", True), "service_power_kw": ("power", True),
                              "service_planned_duration_h": ("duration", True), "actual_service_start_h": _T,
                              "actual_end_h": _T, "delivered_energy_kwh": ("energy", False),
                              "unserved_energy_kwh": ("energy", False),
                              # gridfix24 (vehicles): the DC curve inputs of public DC requests
                              "charger_power_kw": ("power", True), "usable_power_kw": ("power", True),
                              "dc_power_cap_kw": ("power", True), "curve_planned_duration_h": ("duration", True),
                              "curve_end_soc_percent": ("soc", True)},
    "charging_events.csv": {"agent_id": ("id", False), "day": ("day", False), "district_id": ("id", False),
                            "node": ("id", False), "station_id": ("id", True), "start_time_h": _T, "end_time_h": _T,
                            "service_start_time_h": _T, "requested_start_time_h": _T, "energy_kwh": ("energy", False),
                            "power_kw": ("power", False), "grid_power_kw": ("power", False),
                            "soc_before_charge_percent": ("soc", False), "soc_after_charge_percent": ("soc", False),
                            "station_arrival_time_h": _TO, "queue_wait_h": ("duration", False),
                            "tariff_eur_per_kwh": ("tariff", False)},
    "agent_day_traces.csv": {"agent_id": ("id", False), "day": ("day", False), "start_soc_percent": ("soc", False),
                             "end_soc_percent": ("soc", False), "min_soc_percent_during_day": ("soc", False),
                             "distance_km": ("distance", False), "driving_energy_kwh": ("energy", False),
                             "charged_energy_kwh": ("energy", False), "idle_depletion_pp": ("pp", False),
                             "state_start_absolute_h": _T, "state_end_absolute_h": _T},
    "driver_decision_timeline.csv": {"time_h": _T, "agent_id": ("id", False), "station_id": ("id", True),
                                     "soc_percent": ("soc", False), "requested_energy_kwh": ("energy", True),
                                     "delivered_energy_kwh": ("energy", True)},
    "stranded_events.csv": {"agent_id": ("id", False), "day": ("day", False), "node_id": ("id", False),
                            "soc_percent": ("soc", False), "absolute_time_h": _T},
    "activity_intervals.csv": {"agent_id": ("id", False), "node_id": ("id", False), "district_id": ("id", False),
                               "absolute_start_h": _T, "absolute_end_h": _T},
}


def audit_table(df, table, *, horizon, days, columns=None):
    """gridfix17 (S70): delegates to the typed field schema (gridfix17.audit_table), which detects boolean columns and
    cells before any numeric coercion and covers the string / enum / bool columns as well."""
    from evcn.simulation import gridfix17
    return gridfix17.audit_table(df, table, horizon=horizon, days=days, columns=columns)


def audit_run(run_dir, tables, *, read=None):
    """audit_table() for each table of a run folder, with the horizon and days of its causal_execution_manifest.json
    (non-finite or missing horizon / days fail). Returns {'ok', 'values_checked', 'problems'}."""
    import json
    import pandas as pd
    run_dir = Path(run_dir)
    problems, n = {}, 0
    try:
        man = json.loads((run_dir / "causal_execution_manifest.json").read_text())
        days = finite(man.get("requested_days"))
    except (OSError, ValueError):
        days = None
    if days is None or days < 1 or abs(days - round(days)) > 1e-9:
        return {"ok": False, "values_checked": 0, "problems": {"causal_execution_manifest.json": {"requested_days": "not a whole number >= 1"}}}
    horizon = 24.0 * days
    for t in tables:
        try:  # gridfix17: a missing or unreadable table is a problem, not an exception
            df = read(run_dir / t) if read else pd.read_csv(run_dir / t, low_memory=False)
        except Exception as exc:  # noqa: BLE001 -- reported, the verdict fails
            problems[t] = {"unreadable": f"{type(exc).__name__}: {exc}"}
            continue
        from evcn.simulation.gridfix17 import SCHEMA as _SCHEMA  # gridfix17: the one typed schema
        cols = [c for c in _SCHEMA[t] if c in df.columns]
        n += int(len(df)) * len(cols)
        p = audit_table(df, t, horizon=horizon, days=int(round(days)))
        if p:
            problems[t] = p
    return {"ok": not problems, "values_checked": n, "problems": problems}


def nonfinite_leaves(obj, path="", skip_private=True):
    """Dotted paths of every non-finite float in a configuration (keys starting with '_' are engine-internal)."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if skip_private and str(k).startswith("_"):
                continue
            out += nonfinite_leaves(v, f"{path}.{k}" if path else str(k), skip_private)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out += nonfinite_leaves(v, f"{path}[{i}]", skip_private)
    elif isinstance(obj, float) and not math.isfinite(obj):
        out.append(path)
    return out
