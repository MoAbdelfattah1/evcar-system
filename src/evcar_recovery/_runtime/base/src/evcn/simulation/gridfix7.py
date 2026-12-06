"""gridfix7 helpers: legacy reproduction recipe, configuration contract and provenance, one time grid, route consistent
look-ahead distances, supply reason at a charger.

Legacy reproduction recipe (requirement A of the gridfix7 brief). Every behaviour change of gridfix7 is the new default;
its gridfix5 value is reachable through ``simulation.legacy_reproduction: gridfix5`` (sets every switch below), or one
by one through ``simulation.legacy_behaviour: {<switch>: true}``. With the recipe, gridfix7 reproduces the gridfix5
behaviour files byte for byte (FIX_gridfix7/REPORT.md, section A).
"""
from __future__ import annotations

import math
from collections.abc import Mapping

# switch name -> what it restores (gridfix5 behaviour)
LEGACY_SWITCHES: dict[str, str] = {
    "free_means_free_legacy": "causal_access_mode 'free' runs the gridfix5 rule ('free_legacy': charger treated as if at "
                              "the activity) instead of the gridfix6 drive there and back rule",
    "charging_merge_ignores_plain_block": "S17: effective charging_parameters = config/charging.yaml + "
                                          "charging_parameters_override; the plain charging_parameters block is ignored",
    "retries_round_trip_from_activity": "fix 1: secondary search retries and the panic redirect start from the activity "
                                        "(gridfix6 judgment call 6) instead of the charger where the car is",
    "retry_state_refreshed_once": "S9: station_selection.secondary_search_refresh_each_retry defaults to false",
    "time_gate_masks_supply_reason": "S11: a time or parking gate reason is recorded at a dark charger",
    "presubmit_diag_clamped": "S12: pre submit rejections binned by generation day, time clamped to its last bin",
    "home_intent_unbounded_alpha": "S22: home/work intent may have a target below the current SOC (negative alpha)",
    "energy_balance_session_start": "S23: energy_balance_per_bin.csv puts a session's energy in its start bin",
    "lookahead_independent_minima": "S25: look-ahead distance = shortest distance, time = fastest time (two routes)",
    "power_flow_catch_all": "S29: every exception of a power flow attempt is treated as non-convergence",
    "network_cache_trusted_by_presence": "S26: a complete network cache is loaded without checking its inputs, the graph "
                                         "metadata come from config/base.yaml and a cache miss sites stations with metadata.seed",
    "station_inventory_from_base_yaml": "S19: station tariffs read from config/charging.yaml's tariff_source and the "
                                        "override's charger mix; missing tariff classes get hard-coded prices (Berlin)",
    # gridfix8 (check S31 to S49): every gridfix8 behaviour change; the recipe 'gridfix5' sets these too
    "population_unvalidated_truthiness": "S31: population CSV loaded without the canonical schema validation; booleans "
                                         "by Python truthiness, occupation labels unnormalised",
    "fleet_multiplier_applied_twice": "S32: fleet_multiplier applied to the already sampled population_sample_size again",
    "ac_power_ignores_vehicle_limit": "S33: home and overnight AC charging at the site power without the car's AC limit; "
                                      "public AC chargers capped by the car's DC limit unless public_ac_onboard_cap is set",
    "event_metrics_by_generation_day": "S34: event based per bin / per day metrics grouped by the generation day, times "
                                       "at or after 24 h clamped into its last bin; no absolute / calendar columns",
    "home_charge_counted_at_request": "S35: an overnight home request counts in home_charges also when it delivered 0 kWh",
    "reliability_omits_deadline_and_private_outage": "S35: parking_deadline, home_power_outage and work_power_outage "
                                                     "deferrals are not counted in the all-location reliability columns",
    "overnight_request_fields_from_midnight": "S35: overnight home rows record requested_start_time_h 0 and the whole "
                                              "pre-departure interval as available_charge_window_h",
    "pretrip_trigger_accumulates": "S36: the pre-trip distance raise is written into the agent's home trigger and "
                                   "accumulates day after day",
    "day_boundary_recovery_instant": "S37: a horizon cut drive counts as immobilised; recovery to home recorded at the "
                                     "nominal day boundary with zero duration",
    "substitution_marker_erased": "S38: chronological destination substitution erases the O* marker (no-op)",
    "recovery_charge_instant": "S39: the optional roadside recovery charge adds its energy at zero power and zero time",
    "idle_loss_lumped_at_day_end": "S40: idle battery loss of a whole plan day subtracted once after its last trip; "
                                   "idle critical failures stamped at 24 h at the day's first stop",
    "decision_fallbacks_silent": "S44: the three decision handlers swallow every exception (emergency night charging "
                                 "dropped, terminal look-ahead 0 km, rescued stranding retraction skipped)",
    "drive_counted_in_destination_district": "S45: a drive counts in its destination district for its whole duration; "
                                             "the timestep export reports the destination node while driving",
    "recovery_detector_nan_healthy": "S46: back-to-normal detector treats missing indicators as healthy and records the "
                                     "start of the completing bin",
    "rule_files_unmaterialized": "S48: trip_chain / fis_rules / queuing rules read from process cached engine files; "
                                 "scenario 'queuing' block and unknown keys in those blocks ignored",
    "warmup_snapshot_failure_ignored": "S49: a declared warm-up SOC snapshot that cannot be read is skipped with a warning",
    "charging_merge_shallow": "S50: nested charging mappings replaced whole by the plain block / override (gridfix7 merge)",
}
LEGACY_RECIPES: dict[str, tuple[str, ...]] = {"gridfix5": tuple(LEGACY_SWITCHES)}


def resolve_legacy(config: dict) -> dict[str, bool]:
    """Resolve simulation.legacy_reproduction / simulation.legacy_behaviour into {switch: bool}; stored in
    config['_gf7_legacy']. Unknown recipe or switch names are errors (the keys are new in gridfix7, so no production
    config carries them).

    gridfix9 (check S55): values are validated, not coerced. legacy_reproduction, when the key is present, must
    be exactly one of the recipe names (a string); every legacy_behaviour value must be a real boolean (YAML / JSON
    true or false). The string "false", numbers and null are refused with the key and the value in the error; gridfix7
    and gridfix8 used bool(value), so the string "false" switched a legacy rule on."""
    sim = config.get("simulation") or {}
    flags = {name: False for name in LEGACY_SWITCHES}
    if "legacy_reproduction" in sim:
        recipe = sim.get("legacy_reproduction")
        if not isinstance(recipe, str) or recipe not in LEGACY_RECIPES:
            raise ValueError(f"simulation.legacy_reproduction must be exactly one of {sorted(LEGACY_RECIPES)} (a string) "
                             f"or absent (got {recipe!r} of type {type(recipe).__name__})")
        for name in LEGACY_RECIPES[recipe]:
            flags[name] = True
    individual = sim.get("legacy_behaviour") if "legacy_behaviour" in sim else {}
    if not isinstance(individual, Mapping):
        raise ValueError(f"simulation.legacy_behaviour must be a mapping {{switch: true/false}} (got {individual!r})")
    for name, value in individual.items():
        if name not in LEGACY_SWITCHES:
            raise ValueError(f"simulation.legacy_behaviour: unknown switch {name!r} (known: {sorted(LEGACY_SWITCHES)})")
        if not isinstance(value, bool):
            raise ValueError(f"simulation.legacy_behaviour.{name} must be true or false (a boolean), got {value!r} of type "
                             f"{type(value).__name__}")
        flags[name] = value
    config["_gf7_legacy"] = dict(flags)
    return flags


def legacy(config: Mapping | None, name: str) -> bool:
    """True when the gridfix5 behaviour of ``name`` is requested. Direct calls without a resolved config (unit tests of
    single functions) get the gridfix7 default (False)."""
    if name not in LEGACY_SWITCHES:
        raise KeyError(name)
    flags = (config or {}).get("_gf7_legacy") if config is not None else None
    return bool(flags.get(name, False)) if flags else False


# ---------------------------------------------------------------------------------------------------------- S27
def bins_per_day(time_step_minutes) -> int:
    """S27: the one bin count of the engine: a positive whole number of minutes that divides 1,440 exactly."""
    import numpy as _np
    if isinstance(time_step_minutes, (bool, _np.bool_, str)):  # gridfix17 (S70): not numbers
        raise ValueError(f"simulation.time_step_minutes must be a number (got {time_step_minutes!r})")
    try:
        step_f = float(time_step_minutes)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"simulation.time_step_minutes must be a number (got {time_step_minutes!r})") from None
    if not math.isfinite(step_f) or step_f <= 0 or abs(step_f - round(step_f)) > 1e-9 or 1440 % int(round(step_f)) != 0:
        raise ValueError(f"simulation.time_step_minutes must be a positive whole number of minutes that divides 1,440 "
                         f"(one day) exactly, e.g. 5, 10, 15, 30, 60 (got {time_step_minutes!r})")
    return 1440 // int(round(step_f))


def validate_time_grid(config: dict) -> None:
    """S27: positive step that partitions the day; 0 <= warmup_days < num_days."""
    sim = config.get("simulation") or {}
    bins_per_day(sim.get("time_step_minutes", 30))
    num_days = sim.get("num_days")
    warmup = sim.get("warmup_days", 0)
    from evcn.simulation.gridfix16 import finite as _finite  # gridfix16 (S68): the shared finite-number parser
    if _finite(num_days) is None or _finite(warmup) is None:  # booleans, None, NaN, +-inf, non-numbers
        raise ValueError(f"simulation.num_days and warmup_days must be whole numbers (got {num_days!r}, {warmup!r})")
    try:
        nd = int(num_days); wu = int(warmup)
    except (TypeError, ValueError):
        raise ValueError(f"simulation.num_days and warmup_days must be whole numbers (got {num_days!r}, {warmup!r})") from None
    if float(num_days) != nd or float(warmup) != wu:
        raise ValueError(f"simulation.num_days and warmup_days must be whole numbers (got {num_days!r}, {warmup!r})")
    if nd < 1:
        raise ValueError(f"simulation.num_days must be at least 1 (got {nd})")
    if not 0 <= wu < nd:
        raise ValueError(f"simulation.warmup_days must satisfy 0 <= warmup_days < num_days (got warmup_days={wu}, "
                         f"num_days={nd}); otherwise no day would be a headline day")


# ---------------------------------------------------------------------------------------------------------- S28
def validate_outage_structure(config: dict) -> None:
    """S28: an enabled outage needs a positive duration, an injection day within the horizon, a start hour in [0, 24)
    and a non-empty set of unique districts (membership in the active network: validate_outage_membership)."""
    out = config.get("outage") or {}
    if not bool(out.get("enabled", False)):
        return
    sid = config.get("scenario_id", "unknown")
    num_days = int((config.get("simulation") or {}).get("num_days", 0))
    for k in ("injection_day", "outage_start_hour", "outage_duration_h"):
        if k not in out:
            raise ValueError(f"Scenario {sid}: enabled outage lacks {k!r}")
    # gridfix17 (S70, S71): every outage field through the typed field schema before any conversion; a boolean, text,
    # null or out-of-range value is a validation failure (ValueError), never a TypeError
    from evcn.simulation import gridfix17 as _g17
    for k, f, what in (("injection_day", _g17.Field("day"), f"a whole day in [1, num_days={num_days}]"),
                       ("outage_start_hour", _g17.Field("number", lo=0.0, hi=24.0), "in [0, 24)"),
                       ("outage_duration_h", _g17.Field("duration", positive=True), "> 0")):
        _v, p = _g17.parse(out[k], f, days=num_days)
        if p:
            lead = ("an enabled outage needs outage.outage_duration_h > 0" if k == "outage_duration_h"
                    else f"outage.{k} must be {what}")
            raise ValueError(f"Scenario {sid}: {lead}; booleans, text and null are not numbers (got {out[k]!r}: {p})")
    day, start = int(out["injection_day"]), float(out["outage_start_hour"])
    if not 1 <= day <= num_days:
        raise ValueError(f"Scenario {sid}: outage.injection_day must be a whole day in [1, num_days={num_days}] (got {day!r})")
    if not start < 24.0:
        raise ValueError(f"Scenario {sid}: outage.outage_start_hour must be in [0, 24) (got {start!r})")
    raw = out.get("outage_districts")
    if raw is not None and not isinstance(raw, (list, tuple)):
        raise ValueError(f"Scenario {sid}: outage.outage_districts must be a list of district ids (got {raw!r})")
    districts = list(raw or [])
    if not districts:
        raise ValueError(f"Scenario {sid}: an enabled outage needs a non-empty outage.outage_districts")
    ints = []
    for d in districts:
        _v, p = _g17.parse(d, _g17.Field("id"))  # gridfix17 (S71): a present id must be a whole number >= 0
        if p:
            raise ValueError(f"Scenario {sid}: outage.outage_districts must hold whole district ids >= 0 (got {d!r}: {p})")
        ints.append(int(_v))
    if len(set(ints)) != len(ints):
        raise ValueError(f"Scenario {sid}: outage.outage_districts holds duplicates {districts!r}")


def validate_outage_membership(config: dict, district_ids) -> None:
    """S28: every outage district exists in the active power/network district map."""
    out = config.get("outage") or {}
    if not bool(out.get("enabled", False)):
        return
    known = {int(d) for d in district_ids}
    missing = sorted({int(d) for d in out.get("outage_districts") or []} - known)
    if missing:
        raise ValueError(f"Scenario {config.get('scenario_id', 'unknown')}: outage districts {missing} do not exist in the "
                         f"active network (districts {sorted(known)})")


# ---------------------------------------------------------------------------------------------------------- S17
def merge_charging_parameters(base: Mapping, plain: Mapping | None, override: Mapping | None, *,
                              ignore_plain: bool = False, recursive: bool = True) -> tuple[dict, dict]:
    """S17: effective charging parameters = config/charging.yaml < plain charging_parameters < charging_parameters_override.
    Returns (effective, provenance). With ignore_plain (legacy switch charging_merge_ignores_plain_block) the plain block
    is skipped and its keys are recorded as ignored.

    gridfix8 (check S50): nested mappings are merged recursively, leaf by leaf (base < plain < override at every
    level); gridfix7 replaced a nested mapping wholesale, so a plain block naming only public_cost_normalization
    .min_eur_per_kwh dropped max_eur_per_kwh and the first normalisation raised KeyError. Provenance is recorded per
    leaf (source_by_leaf, dotted paths) and per top-level key (source_by_key: the highest source that wrote any of its
    leaves, as before for scalar keys). recursive=False (legacy switch charging_merge_shallow) is the gridfix7 rule."""
    import copy as _copy
    effective: dict = {}
    sources: dict = {}
    leaves: dict = {}

    def _leaf_paths(prefix, value, src):
        if isinstance(value, Mapping) and value:
            for kk, vv in value.items():
                _leaf_paths(prefix + (str(kk),), vv, src)
        else:
            leaves[".".join(prefix)] = src

    def _put(k, v, src):
        if recursive and isinstance(v, Mapping) and isinstance(effective.get(k), Mapping):
            def _rmerge(a, b, prefix):
                out = dict(a)
                for kk, vv in b.items():
                    if isinstance(vv, Mapping) and isinstance(out.get(kk), Mapping):
                        out[kk] = _rmerge(out[kk], vv, prefix + (str(kk),))
                    else:
                        for lk in [x for x in leaves if x == ".".join(prefix + (str(kk),)) or x.startswith(".".join(prefix + (str(kk),)) + ".")]:
                            leaves.pop(lk)
                        out[kk] = _copy.deepcopy(vv)
                        _leaf_paths(prefix + (str(kk),), vv, src)
                return out
            effective[k] = _rmerge(effective[k], v, (str(k),))
        else:
            for lk in [x for x in leaves if x == str(k) or x.startswith(str(k) + ".")]:
                leaves.pop(lk)
            effective[k] = v
            _leaf_paths((str(k),), v, src)
        sources[k] = src

    for k, v in (base or {}).items():
        _put(k, v, "config/charging.yaml")
    ignored = []
    if plain:
        if ignore_plain:
            ignored = sorted(str(k) for k in plain)
        else:
            for k, v in plain.items():
                _put(k, v, "charging_parameters")
    for k, v in (override or {}).items():
        _put(k, v, "charging_parameters_override")
    order = ("config/charging.yaml < charging_parameters_override (legacy: plain charging_parameters ignored)"
             if ignore_plain else "config/charging.yaml < charging_parameters < charging_parameters_override")
    prov = {"order": order + ("; nested mappings merged leaf by leaf (gridfix8, S50)" if recursive
                              else "; nested mappings replaced whole (legacy charging_merge_shallow)"),
            "source_by_key": {str(k): sources[k] for k in effective},
            "source_by_leaf": dict(sorted(leaves.items())),
            "plain_block_keys_ignored": ignored}
    return effective, prov


def validate_effective_charging(cp: Mapping) -> None:
    """gridfix8 (check S50): nested charging blocks the engine reads with required keys must be complete after the merge
    (also in the dry validation): public_cost_normalization needs numeric min_eur_per_kwh < max_eur_per_kwh;
    public_dc_share_by_power_kw needs whole kW classes with non-negative shares summing to 1."""
    pcn = cp.get("public_cost_normalization")
    if pcn is not None:
        if not isinstance(pcn, Mapping) or not {"min_eur_per_kwh", "max_eur_per_kwh"} <= set(pcn):
            raise ValueError("charging_parameters.public_cost_normalization needs min_eur_per_kwh and max_eur_per_kwh "
                             f"(effective value {dict(pcn) if isinstance(pcn, Mapping) else pcn!r})")
        from evcn.simulation import gridfix17 as _g17  # gridfix17 (S70): typed tariffs (finite, >= 0, not booleans)
        for _k in ("min_eur_per_kwh", "max_eur_per_kwh"):
            if _g17.parse(pcn[_k], _g17.Field("tariff"))[1]:
                raise ValueError(f"charging_parameters.public_cost_normalization.{_k} must be a finite tariff >= 0 "
                                 f"(got {pcn[_k]!r})")
        lo, hi = float(pcn["min_eur_per_kwh"]), float(pcn["max_eur_per_kwh"])
        if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
            raise ValueError(f"charging_parameters.public_cost_normalization: max_eur_per_kwh must exceed min (got {lo}, {hi})")
    shares = cp.get("public_dc_share_by_power_kw")
    if shares is not None:
        if not isinstance(shares, Mapping) or not shares:
            raise ValueError("charging_parameters.public_dc_share_by_power_kw must be a non-empty mapping {kW: share}")
        vals = []
        for k, v in shares.items():
            from evcn.simulation.gridfix16 import finite as _finite  # gridfix16 (S68): keys and values finite
            # gridfix17: a class key is a whole number of kW (a YAML / JSON key may be its digits as text)
            kk = k if not isinstance(k, str) else (int(k) if k.strip().isdigit() else None)
            if _finite(v) is None or _finite(kk) is None or float(kk) != int(float(kk)) or float(v) < 0.0:
                raise ValueError(f"charging_parameters.public_dc_share_by_power_kw: bad class {k!r}: {v!r}")
            vals.append(float(v))
        if abs(sum(vals) - 1.0) > 1e-6:
            raise ValueError(f"charging_parameters.public_dc_share_by_power_kw shares must sum to 1 (got {sum(vals)!r})")


# ---------------------------------------------------------------------------------------------------------- S21
class TrackedDict(dict):
    """S21: a dict that records which keys the engine reads (get, [], in, setdefault, pop; iteration, keys, items and
    values count as reading every key). Values and behaviour are those of a dict. Recording stops when the tracker is
    frozen (before outputs are written, so serialisation is not counted)."""
    __slots__ = ("_gf7_path", "_gf7_tracker")

    def _mark(self, key):
        t = self._gf7_tracker
        if t is not None and t.active:
            # gridfix18: each (path, key) is recorded once; the set of recorded keys per path skips repeated reads (the
            # tracker's reads are the same set as before)
            k = key if type(key) is str else str(key)
            seen = t.seen.get(self._gf7_path)
            if seen is None:
                seen = t.seen[self._gf7_path] = set()
            if k not in seen:
                seen.add(k)
                t.reads.add(self._gf7_path + (k,))

    def _mark_all(self):
        t = self._gf7_tracker
        if t is not None and t.active:
            t.reads.add(self._gf7_path + ("*",))

    def __getitem__(self, key):
        t = self._gf7_tracker  # gridfix18: _mark inlined for the hot read paths (same recording)
        if t is not None and t.active:
            k = key if type(key) is str else str(key)
            seen = t.seen.get(self._gf7_path)
            if seen is None or k not in seen:
                self._mark(key)
        return dict.__getitem__(self, key)

    def get(self, key, default=None):
        t = self._gf7_tracker
        if t is not None and t.active:
            k = key if type(key) is str else str(key)
            seen = t.seen.get(self._gf7_path)
            if seen is None or k not in seen:
                self._mark(key)
        return dict.get(self, key, default)

    def __contains__(self, key):
        self._mark(key); return dict.__contains__(self, key)

    def setdefault(self, key, default=None):
        self._mark(key); return dict.setdefault(self, key, default)

    def pop(self, key, *default):
        self._mark(key); return dict.pop(self, key, *default)

    def __iter__(self):
        self._mark_all(); return dict.__iter__(self)

    def keys(self):
        self._mark_all(); return dict.keys(self)

    def items(self):
        self._mark_all(); return dict.items(self)

    def values(self):
        self._mark_all(); return dict.values(self)

    def __deepcopy__(self, memo):
        import copy as _copy
        out = TrackedDict()
        out._gf7_path = self._gf7_path; out._gf7_tracker = self._gf7_tracker
        memo[id(self)] = out
        for k, v in dict.items(self):
            dict.__setitem__(out, _copy.deepcopy(k, memo), _copy.deepcopy(v, memo))
        return out

    def __reduce__(self):
        return (dict, (dict(dict.items(self)),))


class KeyTracker:
    def __init__(self):
        self.reads: set = set()
        self.seen: dict = {}  # gridfix18: path -> keys already recorded under it
        self.active = True
        self.input_paths: set = set()


def _wrap(value, path: tuple, tracker: KeyTracker, record_paths: bool):
    if isinstance(value, dict):
        out = TrackedDict()
        out._gf7_path = path; out._gf7_tracker = tracker
        for k, v in dict.items(value):
            sub = path + (str(k),)
            if record_paths and not (len(path) == 0 and str(k).startswith("_")):
                tracker.input_paths.add(sub)
            if len(path) == 0 and str(k).startswith("_"):
                dict.__setitem__(out, k, v)  # engine private runtime keys stay untouched
            else:
                dict.__setitem__(out, k, _wrap(v, sub, tracker, record_paths))
        return out
    if isinstance(value, list) and any(isinstance(v, dict) for v in value):
        return [(_wrap(v, path + ("[]",), tracker, record_paths) if isinstance(v, dict) else v) for v in value]
    return value


def track_config(config: dict, tracker: KeyTracker | None = None) -> tuple[TrackedDict, KeyTracker]:
    tracker = tracker or KeyTracker()
    return _wrap(config, (), tracker, True), tracker


def tracked_copy(config: dict) -> dict:
    """Top-level shallow copy that keeps tracking (causal_driver's per agent-day scenario view)."""
    if isinstance(config, TrackedDict):
        out = TrackedDict()
        out._gf7_path = config._gf7_path; out._gf7_tracker = config._gf7_tracker
        dict.update(out, dict.copy(config))
        return out
    return dict(config)


def consumed_key_report(tracker: KeyTracker, *, consumed_in_preparation=(), documented_unused: Mapping | None = None) -> dict:
    """S21: input keys (dotted paths) the engine never read. A key counts as read when the engine read it (get, [], in),
    read a key below it, or iterated the dict that holds it, during the run, or when the configuration preparation
    consumed it (merges, overrides, validation: consumed_in_preparation). Only the highest unread key of a branch is
    listed. Keys whose name starts with '_' are documentation strings and listed separately."""
    reads = set(tracker.reads)
    iterated = {r[:-1] for r in reads if r and r[-1] == "*"}
    touched = set()
    for r in reads:
        clean = r[:-1] if (r and r[-1] == "*") else r
        for i in range(1, len(clean) + 1):
            touched.add(clean[:i])
    prep = [tuple(str(p).split(".")) for p in consumed_in_preparation]

    def is_read(p):
        if p in touched or p[:-1] in iterated:
            return True
        return any(p[:len(q)] == q for q in prep)

    never, docs = [], []
    for p in sorted(tracker.input_paths):
        if "[]" in p or is_read(p):
            continue
        if len(p) > 1 and not is_read(p[:-1]):
            continue  # listed through its unread parent
        (docs if p[-1].startswith("_") else never).append(".".join(p))
    return {"never_read": never, "documentation_keys_not_read": docs,
            "documented_unused": dict(documented_unused or {}),
            "consumed_in_preparation": sorted(".".join(q) for q in prep),
            "rule": "a key counts as read when the engine read it (get, [], in), a key below it, or iterated the dict "
                    "holding it during the run, or consumed it while preparing the configuration; only the highest "
                    "unread key of a branch is listed"}


# ---------------------------------------------------------------------------------------------------------- S25
class RouteConsistentDistance(Mapping):
    """S25: look-ahead distance between two nodes measured along the route the car drives: the directed shortest free
    flow time path (networkx.shortest_path(weight='free_flow_time_h'), the route RouteRegistry.between registers), so
    distance and time describe one route. Pairs without a path fall back to the stored lookup's value."""

    def __init__(self, graph, fallback: Mapping | None = None):
        self.graph = graph; self.fallback = fallback or {}; self._cache: dict = {}

    def _compute(self, key):
        import networkx as nx
        o, d = int(key[0]), int(key[1])
        if o == d or o not in self.graph or d not in self.graph:
            return None
        try:
            path = nx.shortest_path(self.graph, o, d, weight="free_flow_time_h")
        except nx.NetworkXNoPath:
            return None
        return float(sum(float(self.graph.edges[a, b]["length_km"]) for a, b in zip(path[:-1], path[1:])))

    def __getitem__(self, key):
        key = (int(key[0]), int(key[1]))
        if key not in self._cache:
            self._cache[key] = self._compute(key)
        v = self._cache[key]
        if v is None:
            return self.fallback[key]
        return v

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key):
        try:
            self[key]; return True
        except (KeyError, TypeError, IndexError):
            return False

    def __iter__(self):
        return iter(self.fallback)

    def __len__(self):
        return len(self.fallback)


# ---------------------------------------------------------------------------------------------------------- S11
def supply_reason_at_charger(scenario_config: dict, district_id, station_id=None, node_id=None):
    """S11: the runtime's supply reason for a charger right now (scheduled outage, load shedding, relay isolation,
    island without supply, voltage collapse, undervoltage, or a shed feeder in stepwise mode); None when supplied."""
    rt = scenario_config.get("_causal_runtime")
    if rt is None or district_id is None:
        return None
    d = int(district_id)
    grid = getattr(rt, "grid", None)
    if d in getattr(rt, "blocked", set()) and grid is not None:
        return grid.block_reason(d)
    if (grid is not None and getattr(grid, "stepwise", False) and station_id is not None
            and (d, "public", int(station_id)) in getattr(grid, "feeder_map", {})):
        from types import SimpleNamespace
        return grid.feeder_dark_reason(SimpleNamespace(district_id=d, station_id=int(station_id), node_id=node_id,
                                                       location_kind="public", agent=None))
    return None


# ---------------------------------------------------------------------------------------------------------- S29
PF_FAILURES: list = []   # one row per failed power flow attempt of the current run (power_flow_failures.csv)
PF_CONTEXT: dict = {}    # the time of the grid evaluation being solved (set by CausalGrid.resolve)
PF_COUNTER = [0]


def convergence_errors() -> tuple:
    """S29: the documented non-convergence failures of a power flow: pandapower's LoadflowNotConverged (Newton-Raphson
    did not converge within max_iteration, or the DC solve failed) and a singular system matrix (numpy LinAlgError)."""
    from numpy.linalg import LinAlgError
    from pandapower.auxiliary import LoadflowNotConverged
    return (LoadflowNotConverged, LinAlgError)


def record_pf_failure(call: int, attempt: int, method: str, settings: dict, exc: BaseException, *, unexpected: bool) -> None:
    PF_FAILURES.append({"solve_call": int(call), "attempt": int(attempt), "method": method,
                        "settings": ";".join(f"{k}={v}" for k, v in settings.items()),
                        "absolute_time_h": PF_CONTEXT.get("absolute_time_h"),
                        "exception_type": f"{type(exc).__module__}.{type(exc).__name__}",
                        "message": str(exc).replace("\n", " ")[:500],
                        "classified": "unexpected (caught under legacy power_flow_catch_all)" if unexpected else "non_convergence"})
