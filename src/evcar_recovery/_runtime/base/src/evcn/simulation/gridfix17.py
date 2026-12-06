"""gridfix17 (check S70, S71): ONE typed field schema for every checker, validator and FIX report script.

A Field states the kind of a value (id, count, day, soc, energy, power, time, deadline, duration, distance, fraction,
efficiency, pp, tariff, coord, number, bool, string, enum), whether it is required, whether it must be positive, optional
bounds and enum choices. Two entry points use the same rules:

* parse(value, field) -- one value of an in-memory record (strict types): a missing value is only None, NaN or the empty
  string; a present value must be of the kind's type (numbers are int / float / numpy numbers, never bool and never str;
  bool fields take only bool; string / enum fields take only non-empty str) and pass its range (finite, bounds, whole for
  id / count / day, positive where required, a choice for enum). It returns (value, None) or (None, problem); it never
  raises.
* audit_series(series, field) -- a column read from CSV (CSV carries no types, so a cell that reads as a number is a
  number): a boolean column or boolean cell is a problem for every non-bool kind (S70: pandas turns True into 1), a cell
  that does not read as the kind is a problem, and the numeric range rules are the same as parse(). It never raises.

SCHEMA lists, per run table, every column a checker reads with its Field (gridfix16.TABLE_SPECS now delegates here).
check_types_against_defaults() is the typed schema of configuration blocks: a scenario value must have the type class of
the engine default it overrides (bool / number / string / mapping / list; None defaults accept any value)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

NUMERIC_KINDS = {"id", "count", "day", "soc", "energy", "power", "time", "deadline", "duration", "distance", "fraction",
                 "efficiency", "pp", "tariff", "coord", "number"}
WHOLE_KINDS = {"id", "count", "day"}
BOUNDS = {"id": (0.0, None), "count": (0.0, None), "day": (1.0, "days"), "soc": (0.0, 100.0), "energy": (0.0, None),
          "power": (0.0, None), "time": (0.0, "horizon"), "deadline": (0.0, None), "duration": (0.0, None),
          "distance": (0.0, None), "fraction": (0.0, 1.0), "efficiency": (0.0, 1.0), "pp": (0.0, None),
          "tariff": (0.0, None), "coord": (None, None), "number": (None, None)}


@dataclass(frozen=True)
class Field:
    kind: str
    required: bool = True
    positive: bool = False
    lo: float | None = None
    hi: float | None = None
    choices: tuple | None = None


def is_missing(v) -> bool:
    """Only None, NaN (a float or numpy float) and the empty string are missing (S71)."""
    if v is None:
        return True
    if isinstance(v, str):
        return v == ""
    if isinstance(v, (float, np.floating)) and not isinstance(v, (bool, np.bool_)):
        return bool(np.isnan(v))
    try:
        import pandas as pd
        return v is pd.NA or v is pd.NaT
    except ImportError:  # pragma: no cover
        return False


def _is_bool(v) -> bool:
    return isinstance(v, (bool, np.bool_))


def _is_number(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not _is_bool(v)


def _bounds(field, horizon, days):
    lo, hi = BOUNDS.get(field.kind, (None, None))
    hi = horizon if hi == "horizon" else (days if hi == "days" else hi)
    if field.lo is not None:
        lo = field.lo
    if field.hi is not None:
        hi = field.hi
    return lo, hi


def number_problem(x: float, field: Field, horizon=None, days=None, tol=1e-9):
    """The range problem of a parsed number (None when valid)."""
    if not math.isfinite(x):
        return "non_finite"
    lo, hi = _bounds(field, horizon, days)
    if lo is not None and x < lo - tol:
        return "below"
    if hi is not None and x > float(hi) + tol:
        return "above"
    if (field.positive or field.kind == "efficiency") and x <= 0.0:
        return "not_positive"
    if field.kind in WHOLE_KINDS and abs(x - round(x)) > 1e-9:
        return "not_whole"
    return None


def parse(value, field: Field, *, horizon=None, days=None):
    """(value, None) or (None, problem) for one in-memory value; never raises (see the module text)."""
    if is_missing(value):
        return (None, "missing") if field.required else (None, None)
    k = field.kind
    if k in NUMERIC_KINDS:
        if _is_bool(value):
            return None, "boolean_not_number"
        if isinstance(value, str):
            return None, "string_not_number"
        if not _is_number(value):
            return None, "not_a_number"
        x = float(value)
        p = number_problem(x, field, horizon, days)
        if p:
            return None, p
        return (int(round(x)) if k in WHOLE_KINDS else x), None
    if k == "bool":
        return (bool(value), None) if _is_bool(value) else (None, "not_boolean")
    if k in ("string", "enum"):
        if not isinstance(value, str):
            return None, "not_a_string"
        if k == "enum" and field.choices is not None and value not in field.choices:
            return None, "not_a_choice"
        return value, None
    return None, f"unknown_kind_{k}"


def audit_series(series, field: Field, *, horizon=None, days=None) -> dict:
    """Problem counts of one CSV column (see the module text); never raises."""
    import pandas as pd
    probs: dict = {}

    def add(p, n=1):
        if n:
            probs[p] = probs.get(p, 0) + int(n)

    s = series
    miss = s.isna().to_numpy() | (s.astype(str).to_numpy() == "") if s.dtype == object else s.isna().to_numpy()
    if field.required:
        add("missing", miss.sum())
    k = field.kind
    present = s[~miss]
    if not len(present):
        return probs
    if k == "bool":
        if present.dtype == bool:
            return probs
        add("not_boolean", sum(1 for v in present if not _is_bool(v)))
        return probs
    if present.dtype == bool:  # S70: a boolean column is not a number nor a string
        add("boolean_not_" + ("number" if k in NUMERIC_KINDS else "string"), len(present))
        return probs
    if k in ("string", "enum"):
        for v in present:
            if _is_bool(v):
                add("boolean_not_string")
            elif k == "enum" and field.choices is not None and str(v) not in field.choices:
                add("not_a_choice")
        return probs
    if present.dtype == object:  # per cell: booleans and text are problems; numeric text is a number (CSV)
        vals = []
        for v in present:
            if _is_bool(v):
                add("boolean_not_number"); continue
            if _is_number(v):
                vals.append(float(v)); continue
            try:
                vals.append(float(str(v)))
            except ValueError:
                add("not_a_number")
        arr = np.asarray(vals, dtype=float)
    else:
        arr = pd.to_numeric(present, errors="coerce").to_numpy(dtype=float)
    fin = np.isfinite(arr)
    add("non_finite", (~fin).sum())
    v = arr[fin]
    lo, hi = _bounds(field, horizon, days)
    if lo is not None:
        add("below", (v < lo - 1e-9).sum())
    if hi is not None:
        add("above", (v > float(hi) + 1e-9).sum())
    if field.positive or k == "efficiency":
        add("not_positive", (v <= 0.0).sum())
    if k in WHOLE_KINDS:
        add("not_whole", (np.abs(v - np.round(v)) > 1e-9).sum())
    return probs


F = Field
_ID, _IDO = F("id"), F("id", required=False)
_T, _TO = F("time"), F("time", required=False)
LOCATION_KINDS = ("public", "home", "work", "recovery", "recovery_mobile")
SCHEMA = {
    "movement_events.csv": {"agent_id": _ID, "day": F("day"), "origin_node": _ID, "destination_node": _ID,
                            "origin_district": _ID, "destination_district": _ID, "distance_km": F("distance"),
                            "soc_start_percent": F("soc"), "soc_end_percent": F("soc"), "absolute_start_h": _T,
                            "absolute_end_h": _T, "energy_kwh": F("energy"), "route_fraction_end": F("fraction"),
                            "reason": F("string"), "movement_outcome": F("string", required=False),
                            "destination_label": F("string", required=False), "start_time_h": _T, "end_time_h": _T,
                            "planned_arrival_absolute_h": F("deadline", required=False)},
    "charging_service_segments.csv": {"agent_id": _ID, "day": F("day"), "node": _ID, "district_id": _ID, "station_id": _IDO,
                                      "request_id": F("string"), "absolute_start_h": _T, "absolute_end_h": _T,
                                      "grid_power_kw": F("power"), "energy_kwh": F("energy"),
                                      "soc_before_charge_percent": F("soc"), "soc_after_charge_percent": F("soc"),
                                      "location_kind": F("enum", choices=LOCATION_KINDS), "start_time_h": _T,
                                      "end_time_h": _T},
    "battery_adjustments.csv": {"agent_id": _ID, "day": F("day"), "absolute_time_h": _T, "soc_before_percent": F("soc"),
                                "soc_after_percent": F("soc"), "absolute_start_h": _TO, "absolute_end_h": _TO,
                                "reason": F("string"), "energy_removed_kwh": F("number"),
                                "idle_depletion_pp": F("pp", required=False)},
    "charging_requests.csv": {"request_id": F("string"), "agent_id": _ID, "absolute_request_h": _T, "node_id": _ID,
                              "district_id": _ID, "station_id": _IDO, "requested_energy_kwh": F("energy"),
                              "grid_power_kw": F("power", positive=True), "efficiency": F("efficiency"),
                              "parking_deadline_h": F("deadline"), "soc_at_request_percent": F("soc", required=False),
                              "target_soc_percent": F("soc", required=False),
                              "soc_at_service_start_percent": F("soc", required=False),
                              "service_energy_needed_kwh": F("energy", required=False),
                              "idle_loss_before_service_pp": F("pp", required=False),
                              "battery_capacity_kwh": F("energy", required=False, positive=True),
                              "service_power_kw": F("power", required=False, positive=True),
                              "service_planned_duration_h": F("duration", required=False),
                              # gridfix24 (vehicles): the DC curve inputs of a public DC request (replace cv_tail_*)
                              "vehicle_model": F("string", required=False),
                              "charger_power_kw": F("power", required=False, positive=True),
                              "usable_power_kw": F("power", required=False, positive=True),
                              "dc_power_cap_kw": F("power", required=False, positive=True),
                              "curve_planned_duration_h": F("duration", required=False),
                              "curve_end_soc_percent": F("soc", required=False),
                              "request_revised": F("bool", required=False), "actual_service_start_h": _T,
                              "actual_end_h": _T, "delivered_energy_kwh": F("energy"), "unserved_energy_kwh": F("energy"),
                              "outcome": F("string"), "location_kind": F("enum", choices=LOCATION_KINDS), "layer": F("string"),
                              "num_chargers_at_station": F("count", positive=True)},
    "charging_events.csv": {"agent_id": _ID, "day": F("day"), "district_id": _ID, "node": _ID, "station_id": _IDO,
                            "request_id": F("string", required=False), "start_time_h": _T, "end_time_h": _T,
                            "service_start_time_h": _T, "requested_start_time_h": _T, "energy_kwh": F("energy"),
                            "power_kw": F("power"), "grid_power_kw": F("power"),
                            "soc_before_charge_percent": F("soc"), "soc_after_charge_percent": F("soc"),
                            "station_arrival_time_h": _TO, "queue_wait_h": F("duration"), "tariff_eur_per_kwh": F("tariff"),
                            "location_kind": F("enum", choices=LOCATION_KINDS), "layer": F("string"),
                            "absolute_start_h": _TO, "absolute_end_h": _TO, "idle_loss_before_service_pp": F("pp", required=False),
                            "service_energy_needed_kwh": F("energy", required=False),
                            "interruption_reason": F("string", required=False),
                            "num_chargers_at_station": F("count", required=False, positive=True),
                            "parking_deadline_h": F("deadline", required=False), "return_leg_start_h": _TO,
                            "return_leg_end_h": _TO, "return_leg_h": F("duration", required=False),
                            "return_leg_outcome": F("string", required=False)},
    "agent_day_traces.csv": {"agent_id": _ID, "day": F("day"), "start_soc_percent": F("soc"), "end_soc_percent": F("soc"),
                             "min_soc_percent_during_day": F("soc"), "distance_km": F("distance"),
                             "driving_energy_kwh": F("energy"), "charged_energy_kwh": F("energy"), "idle_depletion_pp": F("pp"),
                             "state_start_absolute_h": _T, "state_end_absolute_h": _T},
    "driver_decision_timeline.csv": {"time_h": _T, "agent_id": _ID, "station_id": _IDO, "soc_percent": F("soc"),
                                     "requested_energy_kwh": F("energy", required=False),
                                     "delivered_energy_kwh": F("energy", required=False),
                                     "kind": F("enum", choices=("charging_request", "charging_finished")),
                                     "reason": F("string", required=False)},
    "stranded_events.csv": {"agent_id": _ID, "day": F("day"), "node_id": _ID, "soc_percent": F("soc"), "absolute_time_h": _T,
                            "reason": F("string"), "time_h": _T},
    "activity_intervals.csv": {"agent_id": _ID, "node_id": _ID, "district_id": _ID, "absolute_start_h": _T, "absolute_end_h": _T,
                               "day": F("day"), "end_time_h": _T},
    "deferred_events.csv": {"agent_id": _ID, "day": F("day"), "node_id": _IDO, "district_id": _IDO, "station_id": _IDO,
                            "reason": F("string"), "retry_failure_reason": F("string", required=False),
                            "return_leg_outcome": F("string", required=False),
                            "num_chargers_at_station": F("count", required=False, positive=True),
                            "requested_start_time_h": _TO, "service_start_time_h": _TO, "station_arrival_time_h": _TO,
                            "return_leg_start_h": _TO, "return_leg_end_h": _TO, "return_leg_h": F("duration", required=False)},
    "vehicle_recoveries.csv": {"agent_id": _ID, "energy_credited_kwh": F("energy"), "reason": F("string")},
}


def audit_table(df, table, *, horizon, days, columns=None) -> dict:
    """{column: {problem: count}} for the columns of SCHEMA[table] (or the given subset) with problems; a column the
    schema lists that the table lacks is {'missing_column': 1} when the table has rows and the field is required (an
    optional field may be absent from every row, e.g. the return-leg columns of a run without return legs). Never raises."""
    spec = SCHEMA[table]
    out = {}
    for col in (columns or spec):
        if col not in df.columns:
            if len(df) and spec[col].required:
                out[col] = {"missing_column": 1}
            continue
        p = audit_series(df[col], spec[col], horizon=horizon, days=days)
        if p:
            out[col] = p
    return out


def row_problems(row, table, columns, *, horizon=None, days=None) -> list:
    """[(column, problem)] of one in-memory record for the given columns of SCHEMA[table] (strict types)."""
    spec = SCHEMA[table]
    out = []
    for c in columns:
        _v, p = parse(row.get(c) if hasattr(row, "get") else None, spec[c], horizon=horizon, days=days)
        if p:
            out.append((c, p))
    return out


def type_class(v) -> str:
    if v is None:
        return "none"
    if _is_bool(v):
        return "bool"
    if _is_number(v):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, dict):
        return "mapping"
    if isinstance(v, (list, tuple)):
        return "list"
    return type(v).__name__


def check_types_against_defaults(defaults, values, path="") -> list:
    """Dotted paths of `values` whose type class differs from the engine default they override (recursing into mappings);
    a None default, a key without default and private '_' keys are not typed here."""
    out = []
    if not isinstance(defaults, dict) or not isinstance(values, dict):
        return out
    for k, v in values.items():
        if str(k).startswith("_") or k not in defaults or defaults[k] is None:
            continue
        d = defaults[k]
        p = f"{path}.{k}" if path else str(k)
        if isinstance(d, dict) and isinstance(v, dict):
            out += check_types_against_defaults(d, v, p)
        elif type_class(v) != type_class(d) and v is not None:
            out.append(f"{p} must be a {type_class(d)} like the engine default (got {v!r})")
    return out
