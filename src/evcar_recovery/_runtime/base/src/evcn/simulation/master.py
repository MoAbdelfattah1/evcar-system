from __future__ import annotations
from evcn.simulation.outage import available_service_window
from evcn.case_studies.road_context import get_access

from collections import defaultdict
from collections.abc import Mapping
import heapq
import hashlib
import json
import logging
import math
import platform
import subprocess
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import os
import time

from evcn.agents.ev_agent import EVAgentState
from evcn.analysis.aggregator import aggregate_station_reports
from evcn.config import (
    load_config,
    load_config_like,
    merge_dicts,
    project_root,
    resolve_path,
    sha256_file,
)
from evcn.network.build_network import build_or_load_district_network
from evcn.network.operations import LoadSheddingState
from evcn.network.power_flow import (
    apply_bus_outage,
    create_rbts_power_network,
    set_proportional_dispatch,
)
from evcn.case_studies.power_case import PowerCase
from evcn.network.protection_aware import evaluate_relay_serviceability
from evcn.qos.basic_metrics import calculate_nvd_both
from evcn.qos.energy_balance import compute_energy_balance
from evcn.simulation.optional_control import validate_optional_control
from evcn.simulation import gridfix7 as _gf7
from evcn.simulation import gridfix8 as _gf8
from evcn.simulation import gridfix18 as _gf18
from evcn.qos.enhanced_metrics import build_state_count_frame, calculate_station_waiting_metrics
from evcn.qos.tipping_point import compute_district_tipping_flags, extract_system_tipping_points
from evcn.queuing.station_queue import StationQueue
from evcn.simulation.agent_day import (
    _empty_reroute_fields,
    _physical_reroute_fields,
    _public_power_kw,
    process_agent_day,
)
from evcn.simulation.outage import build_day_type_calendar, hour_to_time_bin, outage_districts_at
from evcn.network.relay_state import RelayState
from evcn.observability import emit as _emit_event
from evcn.observability.schema import (
    build_run_end_event as _build_run_end_event,
    build_run_start_event as _build_run_start_event,
    build_tick_event as _build_tick_event,
)

LOGGER = logging.getLogger(__name__)
_MIN_RECOMMENDED_SAMPLE = 3500


def _uses_global_chronological_scheduler(evcar_config: Mapping | None) -> bool:
    """Select scheduling independently from whether recovery agents are enabled."""
    config = evcar_config or {}
    if not isinstance(config, Mapping):
        raise TypeError("evcar configuration must be a mapping")
    mode = config.get("execution_mode")
    if mode is None:
        return bool(config.get("enabled", False))
    return str(mode) == "global_ordered_slots"

# Layer-3 acceleration: optional numba JIT on the bin-overlap inner kernel.
# Falls back transparently if numba is unavailable.
try:
    from numba import njit as _njit
    _HAVE_NUMBA = True
except ImportError:
    _HAVE_NUMBA = False
    def _njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        def _wrap(fn):
            return fn
        return _wrap

@_njit(cache=True)
def _iter_bin_overlap_arrays(
    start_time_h: float,
    end_time_h: float,
    time_step_minutes: int,
):
    """Numba-friendly variant of `_iter_bin_overlap_fractions`.

    Returns (bins_array, fractions_array) instead of being a generator,
    so it can be JIT-compiled. The outer Python helper
    `_iter_bin_overlap_fractions` wraps this for backward compatibility.
    """
    bin_duration_h = float(time_step_minutes) / 60.0
    if end_time_h <= start_time_h or bin_duration_h <= 0.0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    start_bin = int(start_time_h / bin_duration_h)
    end_hour = end_time_h - 1e-9
    if end_hour < start_time_h:
        end_hour = start_time_h
    end_bin = int(end_hour / bin_duration_h)
    n = end_bin - start_bin + 1
    bins_out = np.empty(n, dtype=np.int64)
    fracs_out = np.empty(n, dtype=np.float64)
    j = 0
    for k in range(n):
        time_bin = start_bin + k
        bin_start_h = float(time_bin) * bin_duration_h
        bin_end_h = bin_start_h + bin_duration_h
        a = end_time_h if end_time_h < bin_end_h else bin_end_h
        b = start_time_h if start_time_h > bin_start_h else bin_start_h
        overlap_h = a - b
        if overlap_h > 0.0:
            bins_out[j] = time_bin
            fracs_out[j] = overlap_h / bin_duration_h
            j += 1
    return bins_out[:j], fracs_out[:j]

# anti-fabrication constants (SELF_HEAL_PROTOCOL §3 immutables).
PUBLICATION_SAMPLE_SIZE = 35000
SMOKE_FLOOR = 3500
BUS_TO_DISTRICT_25 = {
    1: 1, 2: 1, 3: 1,
    4: 2, 5: 2, 6: 2, 7: 2,
    8: 3, 9: 3, 10: 3, 11: 3, 12: 3,
    13: 4, 14: 4, 15: 4,
    16: 5, 17: 5, 18: 5, 19: 5,
    20: 6, 21: 6, 22: 6, 23: 6, 24: 6, 25: 6,
}

def _bus_to_district_map(n_buses: int) -> dict[int, int]:
    if int(n_buses) <= 6:
        return {bus_id: bus_id for bus_id in range(1, int(n_buses) + 1)}
    return BUS_TO_DISTRICT_25

def run_simulation(
    config: dict | str | Path,
    *,
    _checkpoint_dir: Path | None = None,
    _resume_from_checkpoint: bool = False,
    _hot_swap_config_path: Path | None = None,
    _workers_within: int = 1,
) -> dict[str, str]:
    """Run an EVCN simulation end-to-end.

    Optional checkpoint / resume / hot-swap kwargs (used by the resumable
    runner under ``scripts/run_resumable.py``):

    - ``_checkpoint_dir``: if set, the simulator writes ``day_NNN.pkl`` into
      this directory after every simulated day, and checks for the sentinel
      files ``PAUSE`` (graceful exit, partial CSVs) and ``STOP`` (abort).
    - ``_resume_from_checkpoint``: if true, the simulator looks for the
      latest ``day_NNN.pkl`` in ``_checkpoint_dir`` and resumes from day
      N+1. Otherwise it starts fresh.
    - ``_hot_swap_config_path``: if set, before each day starts the
      simulator reads the JSON file at this path (if present) and merges
      its contents into the runtime ``config_data`` for *hot-swappable*
      keys only. Hot-swappable keys are listed in ``HOT_SWAPPABLE_KEYS``
      below; structural keys (population, network, simulation horizon,
      seed) are rejected.
    - ``_workers_within``: Layer-2 parallelism. When > 1, the per-day agent
      loop is split into K=_workers_within chunks; each chunk runs in a
      child process against a deep-copy snapshot of station state. Carries
      a documented snapshot-semantics bias (~2-5 % deviation in station
      occupancy at K=4, growing with K) — bounded by chunk size, far
      smaller than seed variance. Default 1 = serial, byte-identical to
      historical behaviour.

    All four kwargs default to no-op, so existing call sites are unaffected.
    """
    from evcn import config_effective as _cfg_eff
    import gc as _gc
    _gc_old = _gc.get_threshold()
    _gc_new = _gf18.gc_thresholds()
    if _gc_new is not None:
        # gridfix18: the cyclic garbage collector's full passes traverse every live record; with the default thresholds
        # (700, 10, 10) they took about 20 % of a run. Collection timing never changes results (it only frees
        # unreachable cycles). EVCN_GC_THRESHOLDS=default keeps Python's thresholds.
        _gc.set_threshold(*_gc_new)
    try:
        return _run_simulation_impl(
            config,
            _checkpoint_dir=_checkpoint_dir,
            _resume_from_checkpoint=_resume_from_checkpoint,
            _hot_swap_config_path=_hot_swap_config_path,
            _workers_within=int(_workers_within),
        )
    finally:
        _cfg_eff.activate(None)  # gridfix8 (S48): the run's rule set ends with the run (no process wide leftover)
        _gc.set_threshold(*_gc_old)  # gridfix18: the caller's collector settings
        _gf18.cleanup_temporary()  # gridfix19 (check P13): the run's temporary files, also after a failure

# Hot-swappable keys: keys in this list can be safely changed mid-simulation
# (between days). Any other key in the live JSON is rejected with a
# warning. Structural keys (population, network topology, fleet size,
# simulation horizon, seed) are NOT in this list.
HOT_SWAPPABLE_KEY_PREFIXES = (
    "charging_parameters_override",
    "charging_policy",
    "dynamic_pricing",
    "grid_reactive",
    "outage_behaviour",
    "station_selection",
    "night_activity",
    "trip_chain",
    # Outage timing knobs are hot-swappable too — the user might want to
    # extend the outage or trigger a second one mid-run.
    "outage",
)

def _checkpoint_state(
    *,
    day_completed: int,
    agents: list,
    station_queues: dict,
    station_end_times: dict,
    node_queue_view: dict,
    relay_state,
    shed_state,
    accumulated_frames: dict,
    config_data_excerpt: dict,
    checkpoint_dir: Path,
) -> Path:
    """Pickle the simulator state at end of `day_completed` and return path."""
    import pickle as _pickle
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "day_completed": int(day_completed),
        "agents": agents,
        "station_queues": station_queues,
        "station_end_times": station_end_times,
        "node_queue_view": node_queue_view,
        "relay_state": relay_state,
        "shed_state": shed_state,
        "accumulated_frames": accumulated_frames,
        "config_data_excerpt": config_data_excerpt,
        "checkpoint_format_version": 1,
    }
    out = checkpoint_dir / f"day_{int(day_completed):03d}.pkl"
    tmp = out.with_suffix(".pkl.tmp")
    try:
        with tmp.open("wb") as fh:
            _pickle.dump(payload, fh, protocol=_pickle.HIGHEST_PROTOCOL)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)  # gridfix20: no partial checkpoint is left when writing fails (renamed otherwise)
    # Latest-pointer for convenience
    latest = checkpoint_dir / "latest.pkl"
    if latest.exists() or latest.is_symlink():
        try:
            latest.unlink()
        except OSError:
            pass
    try:
        latest.symlink_to(out.name)
    except OSError:
        # Symlinks may fail on some filesystems; fall back to a copy of the path
        latest.write_text(out.name)
    return out

def _load_latest_checkpoint(checkpoint_dir: Path) -> dict | None:
    import pickle as _pickle
    if not checkpoint_dir.exists():
        return None
    cands = sorted(checkpoint_dir.glob("day_*.pkl"))
    if not cands:
        return None
    latest = cands[-1]
    with latest.open("rb") as fh:
        return _pickle.load(fh)

def _apply_hot_swap(config_data: dict, hot_swap_path: Path) -> list[str]:
    """Read a JSON delta file and merge hot-swappable keys into ``config_data``.
    Returns a list of human-readable change descriptions."""
    if not hot_swap_path or not hot_swap_path.exists():
        return []
    if _gf7.legacy(config_data, "decision_fallbacks_silent"):
        try:
            delta = json.loads(hot_swap_path.read_text())
        except Exception as exc:
            LOGGER.warning("Hot-swap config %s could not be parsed: %s", hot_swap_path, exc)
            return []
    else:
        # gridfix8 (check S44): a requested hot swap that cannot be parsed fails the run (it was skipped silently; the
        # run then continued with settings other than the requested ones). legacy_daily only (chronological runs refuse
        # hot swaps).
        delta = json.loads(hot_swap_path.read_text())
    changes: list[str] = []
    for key, value in delta.items():
        if not any(key.startswith(p) for p in HOT_SWAPPABLE_KEY_PREFIXES) and key not in (
            list(HOT_SWAPPABLE_KEY_PREFIXES)
        ):
            LOGGER.warning("Hot-swap rejected key %r — not in HOT_SWAPPABLE_KEY_PREFIXES.", key)
            continue
        if isinstance(value, dict) and isinstance(config_data.get(key), dict):
            old = dict(config_data[key])
            config_data[key] = {**config_data[key], **value}
            changes.append(f"merged {key}: keys updated = {sorted(value.keys())}")
        else:
            old = config_data.get(key)
            config_data[key] = value
            changes.append(f"set {key}: {old!r} -> {value!r}")
    if changes:
        # Audit log
        audit = hot_swap_path.parent / "hotswap.audit.log"
        with audit.open("a") as fh:
            for line in changes:
                fh.write(f"{datetime.now().isoformat()} {line}\n")
    return changes

def _run_simulation_impl(
    config: dict | str | Path,
    *,
    _checkpoint_dir: Path | None = None,
    _resume_from_checkpoint: bool = False,
    _hot_swap_config_path: Path | None = None,
    _workers_within: int = 1,
) -> dict[str, str]:
    # gridfix7: configuration loading, merging and validation live in _prepare_runtime_config (shared with the dry
    # validation dry_validate_config, requirement B); the run then adds its engine source manifest.
    config_data = _prepare_runtime_config(config)
    _PF_CATCH_ALL[0] = _gf7.legacy(config_data, "power_flow_catch_all")  # gridfix7 (S29)
    from evcn.charging import station_selection as _ss_mod
    _ss_mod.ROUTE_CONSISTENT_FALLBACK = not _gf7.legacy(config_data, "lookahead_independent_minima")  # gridfix7 (S25)
    _gf7.PF_FAILURES.clear(); _gf7.PF_CONTEXT.clear(); _gf7.PF_COUNTER[0] = 0
    engine_source_bytes = {
        str(p.relative_to(project_root())): p.read_bytes()
        for p in sorted((project_root()/"src"/"evcn").rglob("*.py"))
        if not p.name.startswith("._")
    }
    config_data["_engine_source_manifest"] = {name: hashlib.sha256(data).hexdigest() for name,data in engine_source_bytes.items()}
    from evcn import config_effective as _cfg_eff
    _cfg_eff.activate(config_data["_gf8_effective_rules"])  # gridfix8 (S48): the run's effective rule set
    from evcn.charging import station_selection as _ss_mod8
    _ss_mod8.GF8_SILENT_FALLBACKS = _gf7.legacy(config_data, "decision_fallbacks_silent")  # gridfix8 (S44)
    for _k in _ss_mod8.PATH_CACHE_EVENTS: _ss_mod8.PATH_CACHE_EVENTS[_k] = 0
    for _k in _ss_mod8.GF23_ROUTE_EVENTS: _ss_mod8.GF23_ROUTE_EVENTS[_k] = 0  # gridfix23 (D)
    scenario_id = str(config_data["scenario_id"])
    seed = int(config_data["seed"])
    simulation_cfg = config_data["simulation"]
    num_days = int(simulation_cfg["num_days"])
    time_step_minutes = int(simulation_cfg.get("time_step_minutes", 30))
    time_bins_per_day = _gf7.bins_per_day(time_step_minutes)  # gridfix7 (S27): one bin count function
    _base_charging = load_config(resolve_path("config/charging.yaml", project_root()))["charging"]
    # hierarchical._charging_config() reads charging.yaml directly via lru_cache, so scenario
    # overrides need env-var plumbing to reach the decision layer. Workers spawned below
    # inherit this env at spawn time on Windows.
    import os as _os
    if config_data["_gf7_charging_provenance"]["source_by_key"].get("safety_alpha", "config/charging.yaml") != "config/charging.yaml":
        _os.environ["EVCN_SAFETY_ALPHA"] = str(float(config_data["charging_parameters"]["safety_alpha"]))
    else:
        _os.environ.pop("EVCN_SAFETY_ALPHA", None)
    observability_cfg = dict(config_data.get("observability", {}))

    results_root = resolve_path(config_data["results_dir"], project_root()) / scenario_id
    results_root.mkdir(parents=True, exist_ok=True)
    if config_data.get("simulation", {}).get("execution_mode") == "chronological":
        import zipfile
        with zipfile.ZipFile(results_root / "engine_source_at_start.zip", "w", zipfile.ZIP_DEFLATED) as source_zip:
            for name,data in engine_source_bytes.items():source_zip.writestr(name,data)
            source_zip.writestr("SOURCE_MANIFEST.json", json.dumps(config_data["_engine_source_manifest"], indent=2))
        (results_root / "input_config_at_start.json").write_text(json.dumps(config_data, indent=2, default=str)+"\n", encoding="utf-8")
        # gridfix8 (check S48): every rule file and source table of the effective rule set, archived as opened at start
        with zipfile.ZipFile(results_root / "rule_files_at_start.zip", "w", zipfile.ZIP_DEFLATED) as rule_zip:
            _rec = config_data["_gf8_effective_rules"]
            for _rel in list(_rec["engine_files_sha256"]) + list(_rec["tables_sha256"]):
                rule_zip.writestr(_rel, resolve_path(_rel, project_root()).read_bytes())
            rule_zip.writestr("EFFECTIVE_RULES.json", json.dumps({k: _rec[k] for k in ("key", "blocks", "engine_files_sha256",
                                                                                        "tables_sha256", "scenario_blocks_merged")},
                                                                   indent=2, sort_keys=True, default=str))

    # Observability run_start event. Default registry is empty, so this is a
    # no-op for runs with no subscribers; the dashboard subscribes when launched.
    _run_id = str(config_data.get("run_id") or scenario_id)
    _gf8_obs_failures: list = []  # gridfix8 (S44): observability is not simulation state; failures are logged and counted
    try:
        _emit_event(_build_run_start_event(
            run_id=_run_id, scenario_id=scenario_id, config_data=config_data,
        ))
    except Exception as _exc:
        LOGGER.warning("observability run_start failed: %s", _exc)
        _gf8_obs_failures.append(f"run_start: {type(_exc).__name__}: {_exc}")

    # gridfix7 (check S21): from here on every read of a configuration key is recorded (TrackedDict); the keys of the
    # input configuration that the run never reads are written to config_provenance.json. Switch
    # observability.track_consumed_keys (default true); recording only, no behaviour depends on it.
    _gf7_tracker = None
    # gridfix18: the default is on with observability.audit_outputs 'full' and off in the default 'results' mode (the
    # report is a per-run audit of the configuration; recording only)
    if bool((config_data.get("observability") or {}).get("track_consumed_keys", _gf18.track_consumed_keys_default(config_data))):
        config_data, _gf7_tracker = _gf7.track_config(config_data)
        simulation_cfg = config_data["simulation"]

    graph, distance_lookup, _nodes_df, _links_df, stations_df, summary = build_or_load_district_network(
        config=config_data,
        force_rebuild=False,
    )
    # gridfix7 (check S28): every outage district must exist in the active network
    _gf7.validate_outage_membership(config_data, (_nodes_df["district_id"].astype(int).tolist()
                                                  if "district_id" in _nodes_df.columns else _district_ids_for_validation(config_data)))
    # gridfix7 (check S25): the stored lookup pairs the shortest distance with the fastest time, which can be two
    # different routes; every look-ahead (next trip, terminal, station distance and reach, relocation reach and
    # transfer, legacy_daily movement) now reads the distance along the fastest time route the car drives
    # (RouteConsistentDistance; travel_time_lookup is already that route's time). Legacy: lookahead_independent_minima.
    decision_distance_lookup = (distance_lookup if _gf7.legacy(config_data, "lookahead_independent_minima")
                                else _gf7.RouteConsistentDistance(graph, distance_lookup))
    population_df, original_population_size = _load_population_frame(
        config_data, seed=seed, allowed_districts=sorted({int(a.get("district_id", a.get("district"))) for _, a in graph.nodes(data=True)}),
        node_districts={int(n): {int(a.get("district_id", a.get("district")))} for n, a in graph.nodes(data=True)})  # gridfix14
    if config_data.get("run_mode") == "production" and len(population_df) != int(config_data["population_sample_size"]):
        raise ValueError("The production population file does not contain the declared full fleet; no sampled or short-file substitution is permitted.")
    agents = _build_agent_states(population_df, config_data)
    # When `scale_sample_to_population` is true the run uses a representative
    # subsample but reports metrics scaled back to the full configured fleet, so
    # large sweeps can keep wall-clock manageable without distorting headline numbers.
    if str(config_data.get("run_mode", "production")) == "surrogate":
        represented_target = float(config_data["surrogate_target_population_size"])
        population_weight = represented_target / float(len(population_df))
    else:
        population_weight = (
            float(original_population_size) / float(len(population_df))
            if bool(config_data.get("scale_sample_to_population", False)) and len(population_df) > 0
            else 1.0
        )
    if len(population_df) < _MIN_RECOMMENDED_SAMPLE:
        LOGGER.warning(
            "Population sample size %d is below the recommended minimum %d for stable queue metrics.",
            len(population_df),
            _MIN_RECOMMENDED_SAMPLE,
        )
    represented_population = float(len(population_df)) * float(population_weight)
    power_load_weight = population_weight if bool(config_data.get("scale_power_loads", False)) else 1.0
    # Public positions and queueing agents are both physically downscaled in a
    # surrogate.  Their occupancy/arrival ratios remain native; only aggregate
    # people, events, energy and grid power use the expansion weight.
    station_physical_weight = (
        1.0 if str(config_data.get("run_mode", "production")) == "surrogate" else population_weight
    )
    station_inventory = _build_station_inventory(stations_df, config_data, seed=seed)
    station_inventory_by_node = _group_station_inventory_by_node(station_inventory)
    station_queues = {
        int(row["station_id"]): StationQueue(
            station_id=int(row["station_id"]),
            node_id=int(row["node"]),
            num_chargers=int(row["num_chargers"]),
            arrival_rate_per_h=0.0,
            service_rate_per_h=1.0,
        )
        for _, row in station_inventory.iterrows()
    }
    node_queue_view = _build_initial_node_queue_view(station_inventory_by_node)
    station_end_times = {int(station_id): [] for station_id in station_queues}
    base_load_profile_df = pd.read_csv(resolve_path(config_data["power"]["base_load_profile_source"], project_root()), comment="#")
    if _base_profile_time_bin_count(base_load_profile_df) != time_bins_per_day:
        raise ValueError(
            f"Base-load profile row count {len(base_load_profile_df)} does not match the configured {time_bins_per_day} time bins."
        )

    # scenarios may opt in to a 3-state {weekday, saturday, sunday}
    # calendar via `day_type_calendar.sunday_aware: true`. After warmup, the
    # production week restarts so day 3 can be Monday in final-run scenarios.
    _day_type_cfg = config_data.get("day_type_calendar", {}) or {}
    day_types = build_day_type_calendar(
        num_days,
        sunday_aware=bool(_day_type_cfg.get("sunday_aware", False)),
        warmup_days=int(simulation_cfg.get("warmup_days", 0)),
        production_start_weekday=int(_day_type_cfg.get("production_start_weekday", 0)),
    )
    trace_rows = []
    station_history_frames = []
    aggregated_frames = []
    bus_voltage_frames = []
    line_loading_frames = []
    system_summary_frames = []
    daily_metric_rows = []
    stranded_frames = []
    deferred_frames = []
    charging_event_frames = []
    recovery_action_frames = []
    agent_state_partition_rows = []

    # MCS semantics — reset SOC each day on baseline scenarios. Sequential
    # (outage) scenarios override reset_soc_each_day=false in their YAML.
    mcs_cfg = config_data.get("mcs", {})
    reset_soc_each_day = bool(mcs_cfg.get("reset_soc_each_day", False))
    soc_low = float(mcs_cfg.get("day_start_soc_distribution", {}).get("low_percent", 50.0))
    soc_high = float(mcs_cfg.get("day_start_soc_distribution", {}).get("high_percent", 80.0))

    # Progress reporting — emit a percentage-of-day line per agent batch so a
    # sidecar watcher (or tail -f) can render a bar. Controlled by env vars:
    #   EVCN_PROGRESS_STEPS (default 20)   -> number of updates per day
    #   EVCN_PROGRESS_DISABLE (unset/0)    -> set to 1 to silence
    progress_steps = int(os.environ.get("EVCN_PROGRESS_STEPS", "20"))
    progress_disabled = os.environ.get("EVCN_PROGRESS_DISABLE", "0") == "1"
    total_units = max(1, num_days * max(1, len(agents)))
    pipeline_start = time.monotonic()

    # v4: grid-reactive flags follow scenario YAML (no v3-style code-level disable).
    # The B1 / B4 comparison in v4 depends on YAML driving these flags.
    _grid_reactive_cfg = config_data.get("grid_reactive", {}) or {}
    _slack_capacity_mw = (PowerCase(config_data, base_load_profile_df).capacity_mw if config_data.get("network", {}).get("source") == "berlin" else sum(float(g["p_mw"]) for g in config_data["power"]["generators"] if g.get("is_slack", False)))
    config_data["_relay_state"] = RelayState(config=_grid_reactive_cfg, time_step_minutes=time_step_minutes)
    config_data["_shed_state"] = LoadSheddingState(config=_grid_reactive_cfg, slack_capacity_mw=float(_slack_capacity_mw or 40.0), time_step_minutes=time_step_minutes)

    # SHED-AWARE: load shed-schedule oracle if scenario declares it.
    _shed_oracle_src = config_data.get("shed_schedule_source")
    if _shed_oracle_src and not _gf7.legacy(config_data, "decision_fallbacks_silent"):
        # gridfix8 (check S44): a declared shed schedule that cannot be read fails the run (legacy_daily only; it was
        # skipped with a warning and the drivers then ran without the declared oracle)
        _src_path = resolve_path(str(_shed_oracle_src), project_root())
        _src_df = pd.read_csv(_src_path)
        config_data["_shed_schedule_oracle"] = [
            (int(row["shed_district"]), (int(row["day"]) - 1) * 24.0 + float(row["hour_in_day"]),
             (int(row["day"]) - 1) * 24.0 + float(row["hour_in_day"]) + float(row["shed_window_h"]))
            for _, row in _src_df.iterrows()]
        LOGGER.info("shed-schedule oracle loaded: %d windows from %s", len(config_data["_shed_schedule_oracle"]), _src_path)
    elif _shed_oracle_src:
        try:
            _src_path = resolve_path(str(_shed_oracle_src), project_root())
            _src_df = pd.read_csv(_src_path)
            _tuples = []
            for _, row in _src_df.iterrows():
                day_i = int(row["day"])
                start = (day_i - 1) * 24.0 + float(row["hour_in_day"])
                end = start + float(row["shed_window_h"])
                _tuples.append((int(row["shed_district"]), float(start), float(end)))
            config_data["_shed_schedule_oracle"] = _tuples
            LOGGER.info("shed-schedule oracle loaded: %d windows from %s", len(_tuples), _src_path)
        except Exception as _exc:
            LOGGER.warning("shed-schedule oracle failed to load (%s): %s", _shed_oracle_src, _exc)

    # if scenario declares `warmup_snapshot.source_csv`, load initial SOCs.
    _warmup = config_data.get("warmup_snapshot") or {}
    if _warmup.get("source_csv") and not _gf7.legacy(config_data, "warmup_snapshot_failure_ignored"):
        # gridfix8 (check S49): a declared warm-up SOC snapshot must be read and validated, or the run fails
        # (dev44 to gridfix7 caught every exception and continued with the population's SOCs while the saved input still
        # declared the snapshot). gridfix8.apply_warmup_snapshot: columns agent_id and initial_soc_percent, whole unique
        # ids, finite SOC in [0, 100]; coverage policy warmup_snapshot.coverage ('complete', the default: every agent of
        # the run needs a row; 'partial': agents without a row keep the population SOC, counted); the file's SHA-256,
        # applied / missing / extra / duplicate counts go to config_provenance.json and run_metadata.json.
        config_data["_gf8_warmup"] = _gf8.apply_warmup_snapshot(
            agents, resolve_path(_warmup["source_csv"], project_root()), str(_warmup.get("coverage", "complete")))
    elif _warmup.get("source_csv"):
        try:
            _snap = pd.read_csv(resolve_path(_warmup["source_csv"], project_root()))
            _by_agent = {int(r["agent_id"]): float(r["initial_soc_percent"]) for _, r in _snap.iterrows()}
            applied = 0
            for a in agents:
                if int(a.agent_id) in _by_agent:
                    a.current_soc_percent = _by_agent[int(a.agent_id)]
                    applied += 1
            LOGGER.info("warmup: applied initial SOC from snapshot for %d agents", applied)
        except Exception as _exc:
            LOGGER.warning("warmup snapshot load failed (%s) — continuing with default initial SOC.", _exc)

    # ---- Resumable runner: restore state from checkpoint if requested ----
    start_day = 1
    paused_at_day: int | None = None
    if _resume_from_checkpoint and _checkpoint_dir is not None:
        ckpt = _load_latest_checkpoint(_checkpoint_dir)
        if ckpt is not None:
            agents = ckpt["agents"]
            station_queues = ckpt["station_queues"]
            station_end_times = ckpt["station_end_times"]
            node_queue_view = ckpt["node_queue_view"]
            config_data["_relay_state"] = ckpt["relay_state"]
            config_data["_shed_state"] = ckpt["shed_state"]
            af = ckpt["accumulated_frames"]
            trace_rows = af["trace_rows"]
            station_history_frames = af["station_history_frames"]
            aggregated_frames = af["aggregated_frames"]
            bus_voltage_frames = af["bus_voltage_frames"]
            line_loading_frames = af["line_loading_frames"]
            system_summary_frames = af["system_summary_frames"]
            daily_metric_rows = af["daily_metric_rows"]
            stranded_frames = af["stranded_frames"]
            deferred_frames = af["deferred_frames"]
            charging_event_frames = af["charging_event_frames"]
            recovery_action_frames = af.get("recovery_action_frames", [])
            agent_state_partition_rows = af["agent_state_partition_rows"]
            start_day = int(ckpt["day_completed"]) + 1
            LOGGER.info("Resuming from checkpoint: completed=day %s, next=day %s", ckpt["day_completed"], start_day)

    public_carryover_events_by_day: dict[int, list[dict]] = defaultdict(list)
    _gf7_presubmit_abs: dict = {}  # gridfix7 (S12): pre submit rejections by (real day, district, bin)
    _gf7_presubmit_beyond_horizon = [0.0]
    execution_mode = str(config_data['simulation']['execution_mode'])  # gridfix1: no silent legacy_daily default (validated at entry)
    if execution_mode not in {'legacy_daily', 'chronological'}:
        raise ValueError('simulation.execution_mode must be chronological or legacy_daily')
    from evcn.simulation import outage_response as _dev40_response
    _dev40_response.settings(config_data)  # dev40-B1: validates the switch; heterogeneous needs chronological
    from evcn.charging import fis_27rule as _dev41_fis
    _dev41_fis.set_scenario_override(config_data.get("fis_27rule_override"))  # dev41-F1: None = published FIS
    causal_results = None
    causal_grid = None
    if execution_mode == 'chronological':
        if _resume_from_checkpoint or _hot_swap_config_path is not None or _workers_within > 1:
            raise ValueError('Chronological execution requires one shared event runtime; legacy checkpoints/hot-swap/chunked workers cannot be replayed causally')
        if config_data.get('shed_schedule_source'):
            raise ValueError('Chronological grid controls cannot consume a future shed-schedule oracle')
        from evcn.simulation.causal_driver import run_causal_drivers
        _electrical_mode = str(
            (config_data.get("power") or {}).get(
                "electrical_formulation_mode", "corrected"
            )
        )
        _chronological_solver = (
            _run_power_flow_with_fallback
            if _electrical_mode == "historical_high_response"
            else _run_power_flow_no_voltage_without_ac
        )
        causal_results, causal_grid, causal_runtime = run_causal_drivers(
            agents=agents, day_types=day_types, config=config_data, graph=graph,
            distance_lookup=decision_distance_lookup, station_inventory=station_inventory,
            station_inventory_by_node=station_inventory_by_node, station_queues=station_queues,
            station_end_times=station_end_times, node_queue_view=node_queue_view,
            base_profile=base_load_profile_df, solve=_chronological_solver,
            seed=seed, power_load_weight=power_load_weight, results_root=results_root)

    # gridfix8 (check S34): a chronological row's 'day' is its generation (plan) day and its times are hours from
    # that day's start, so a session that begins after midnight has start_time_h >= 24; the event based per bin / per day
    # metrics then put such rows in the generation day and clamped their time into its last bin (24,379 normal and
    # 16,761 D4 charging starts in the full tests). Every charging, deferred and stranded row now carries its absolute
    # times, generation_day, calendar_day and hour_in_calendar_day (gridfix8.annotate_calendar), and the event metrics
    # of day d use the rows whose grouping time falls on calendar day d, in the bin of that calendar hour. Interval
    # quantities (charging, driving and parking counts, loads, the energy balance) already used the runtime's calendar
    # split intervals; aggregate_charging_energy_kwh of daily_metrics.csv now uses them too (energy split by calendar
    # overlap). Rows whose time is at or after the horizon are counted in config_provenance.json. Legacy switch
    # event_metrics_by_generation_day.
    _gf8_cal = None; _gf8_cal_beyond: dict = {}
    if causal_results is not None and not _gf7.legacy(config_data, "event_metrics_by_generation_day"):
        if hasattr(causal_results, "calendar_view"):  # gridfix18: grouped while the agent-days finished (disk mode)
            _gf8_cal, _gf8_cal_beyond = causal_results.calendar_view()
        else:
            _gf8_cal, _gf8_cal_beyond = _gf8.group_events_by_calendar_day(causal_results, num_days)
    _gf8_count_every_failed_intent = not _gf7.legacy(config_data, "reliability_omits_deadline_and_private_outage")  # S35
    # gridfix8 (check S45): district driving counts (eevd, state_frame) and the timestep export place a driving
    # car in the district it physically occupies along its executed route (gridfix8.RouteDistricts), split at district
    # boundaries; dev44 to gridfix7 put it in its destination district for the whole trip. Legacy switch
    # drive_counted_in_destination_district.
    _gf8_route_districts = None; _gf8_moves_by_day = None
    if causal_results is not None and not _gf7.legacy(config_data, "drive_counted_in_destination_district"):
        _centers = None
        if str((config_data.get("network") or {}).get("source", "")) == "berlin":
            _centers = [{"district_id": int(r["district_id"]), "x": float(r["x"]), "y": float(r["y"]), "center_node": int(r["node"])}
                        for r in _nodes_df.to_dict("records")]
        _gf8_route_districts = _gf8.RouteDistricts(config_data["_route_registry"], graph, district_centers=_centers)
        if getattr(causal_runtime, "_spill_root", None):
            _gf8_moves_by_day = _GF18MovesByDay(causal_runtime)  # gridfix18: the same lists, read per day from disk
        else:
            _gf8_moves_by_day = defaultdict(list)
            for _m in causal_runtime.movements:
                for _d in range(int(math.floor(float(_m["absolute_start_h"]) / 24.0)) + 1,
                                int(math.ceil(float(_m["absolute_end_h"]) / 24.0 - 1e-12)) + 1):
                    _gf8_moves_by_day[_d].append(_m)

    # gridfix2 (task 3): legacy_daily is corrected and kept as an option. simulation.legacy_dev44_compat (default
    # false) reproduces dev44 legacy exactly (stale shed gate, previous day relay map, post hoc scheduler without a
    # supply test, protection aware DC fallback, abs() shed trigger), only for before and after comparisons.
    _legacy_dev44_compat, _fp_max, _fp_policy = _legacy_mode_settings(
        config_data, execution_mode, resume=_resume_from_checkpoint, checkpoint_dir=_checkpoint_dir, workers_within=_workers_within)
    _check_emergency_shed_mode(config_data, execution_mode)  # gridfix3
    # gridfix3 (S2/C7): provenance of private runtime refusals (home node -> 'home', otherwise 'work'), chronological only
    _private_kind_by_agent_node = None
    if causal_results is not None:
        _private_kind_by_agent_node = {}
        for _a in agents:
            if getattr(_a, "work_node", None) is not None:
                _private_kind_by_agent_node[(int(_a.agent_id), int(_a.work_node))] = "work"
            _private_kind_by_agent_node[(int(_a.agent_id), int(_a.home_node))] = "home"
    # gridfix18: disk mode of the chronological records (causal_driver / causal_runtime enable_spill): the traces and the
    # charging event frames go to disk as well, the output files are written from disk with the bytes of the in-memory
    # tables, and the dashboard / audit only files are written only with observability.audit_outputs 'full'
    _gf18_spill = getattr(causal_runtime, "_spill_root", None) if causal_results is not None else None
    _gf18_trace_log = None
    _gf18_keep_station_history = _gf18.writes(config_data, "station_queue_history.csv")
    if _gf18_spill:
        from evcn.simulation.spill import SpillLog as _SpillLog, FrameSpool as _FrameSpool
        _gf18_trace_log = _SpillLog(Path(_gf18_spill) / "traces.pkl")
        _gf18_trace_days = []
        charging_event_frames = _FrameSpool(Path(_gf18_spill) / "charging_event_frames.pkl")
        # gridfix21 (F1): the per-day deferred and stranded event frames on disk as well (a resumed run keeps its lists)
        if isinstance(deferred_frames, list) and not deferred_frames:
            deferred_frames = _FrameSpool(Path(_gf18_spill) / "deferred_frames.pkl")
        if isinstance(stranded_frames, list) and not stranded_frames:
            stranded_frames = _FrameSpool(Path(_gf18_spill) / "stranded_frames.pkl")
        # gridfix21 (M6): with audit_outputs 'full', the per-day station history frames (station_queue_history.csv) on disk too
        if _gf18_keep_station_history and isinstance(station_history_frames, list) and not station_history_frames:
            station_history_frames = _FrameSpool(Path(_gf18_spill) / "station_history_frames.pkl")
    legacy_grid = None
    _fp_log_rows: list[dict] = []
    _fp_tail_cut_rows: list[dict] = []
    if _legacy_dev44_compat:
        config_data["_shed_state"].dev44_compat = True
        LOGGER.warning("simulation.legacy_dev44_compat=true: dev44 legacy behaviour with its known defects (comparison only)")
    elif execution_mode == "legacy_daily":
        from evcn.simulation.legacy_grid import LegacyDayGrid, DarkSchedule, clip_carryover_tails
        legacy_grid = LegacyDayGrid(config_data, base_load_profile_df, _run_power_flow_with_fallback, power_load_weight=power_load_weight)
        config_data["execution_semantics"].update(legacy_fixed_point_max_iterations=_fp_max, legacy_fixed_point_on_nonconvergence=_fp_policy)

    for day in range(start_day, num_days + 1):
        LOGGER.info("Scenario %s day %s/%s", scenario_id, day, num_days)
        # ---- Hot-swap config (if a delta JSON exists in the run dir) ----
        if _hot_swap_config_path is not None:
            applied = _apply_hot_swap(config_data, _hot_swap_config_path)
            if applied:
                LOGGER.info("Hot-swap applied at start of day %s: %s", day, applied)
                # Rebuild charging_parameters merged view because override may have changed
                _override = config_data.get("charging_parameters_override", {})
                # gridfix7 (S17): the same merge as at the start (plain block from the original scenario included)
                config_data["charging_parameters"], config_data["_gf7_charging_provenance"] = _gf7.merge_charging_parameters(
                    _base_charging, (load_config_like(config).get("charging_parameters") or {}), _override,
                    ignore_plain=_gf7.legacy(config_data, "charging_merge_ignores_plain_block"),
        recursive=not _gf7.legacy(config_data, "charging_merge_shallow"))  # gridfix8 (S50)
                # Drain the live config to avoid re-applying same delta next day
                _hot_swap_config_path.unlink()
        _day_carryover = list(public_carryover_events_by_day.pop(int(day), []))
        if legacy_grid is not None:
            _fp_snap = _legacy_fp_snapshot(agents, station_queues, trace_rows, public_carryover_events_by_day, int(day),
                                           (stranded_frames, deferred_frames, charging_event_frames, recovery_action_frames, station_history_frames),
                                           legacy_grid)
            _fp_gate = legacy_grid.carry
        for _fp_iter in range(1, 1_000_000):
            if legacy_grid is not None:
                if _fp_iter > 1:
                    _legacy_fp_restore(_fp_snap, agents, station_queues, trace_rows, public_carryover_events_by_day, int(day),
                                       (stranded_frames, deferred_frames, charging_event_frames, recovery_action_frames, station_history_frames),
                                       legacy_grid)
                config_data["_legacy_dark"] = _fp_gate
                _fp_wall = time.monotonic()
            config_data["_current_day"] = int(day)
            day_type = day_types[day - 1]
            movement_events = []
            parking_events = []
            charging_events = []
            stranded_events = []
            deferred_events = []
            recovery_actions = []
            agent_timestep_state_rows = []
            carryover_charging_events = list(_day_carryover) if legacy_grid is None else [dict(e) for e in _day_carryover]
            _fp_tail_cuts = []
            if legacy_grid is not None and carryover_charging_events:
                # gridfix2 (task 3): sessions crossing midnight stop when their district loses supply this day
                _fp_tail_corr, _fp_tail_cuts = clip_carryover_tails(
                    carryover_charging_events, _fp_gate, int(day), {int(a.agent_id): float(a.battery_capacity_kwh) for a in agents})
                for _fp_od, _fp_c in _fp_tail_corr.items():
                    _apply_public_scheduler_soc_corrections(agents=agents, trace_rows=[], day=int(_fp_od), corrections=_fp_c)
            for _queue in station_queues.values():
                _queue.reset_daily_statistics()
            station_end_times = {int(station_id): [] for station_id in station_queues}
            for event in carryover_charging_events:
                station_id = event.get("station_id")
                if station_id is None:
                    continue
                station_id = int(station_id)
                if station_id not in station_end_times:
                    continue
                end_time_h = float(event.get("end_time_h", 0.0))
                if end_time_h > 1e-9:
                    station_end_times[station_id].append((0.0, end_time_h))
            for station_id, end_times in station_end_times.items():
                end_times.sort()
                if int(station_id) in station_queues:
                    station_queues[int(station_id)].current_queue_length = len(end_times)
            day_start_station_end_times = {
                int(station_id): list(end_times)
                for station_id, end_times in station_end_times.items()
                if end_times
            }
            node_queue_view = _build_initial_node_queue_view(station_inventory_by_node)
            for node_id, stations in station_inventory_by_node.items():
                queue = node_queue_view.get(int(node_id))
                if queue is None:
                    continue
                queue.current_queue_length = sum(
                    int(station_queues[int(station["station_id"])].current_queue_length)
                    for station in stations
                )

            if causal_results is None and day > 1 and reset_soc_each_day:
                for agent in agents:
                    soc_rng = np.random.default_rng(seed + day * 7919 + int(agent.agent_id))
                    agent.current_soc_percent = float(soc_rng.uniform(soc_low, soc_high))

            n_agents_today = max(1, len(agents))
            progress_batch = max(1, n_agents_today // max(1, progress_steps))
            day_started = time.monotonic()

            if causal_results is not None:
                _gf18_n0 = len(_gf18_trace_log) if _gf18_trace_log is not None else 0
                for result in (causal_results.pop(day, []) if _gf18_spill else causal_results.get(day, [])):
                    (trace_rows if _gf18_trace_log is None else _gf18_trace_log).append(result['trace'])
                    movement_events.extend(result.get('movement_events', []))  # gridfix18: on disk (replaced below)
                    parking_events.extend(result.get('parking_events', []))
                    charging_events.extend(result['charging_events'])
                    stranded_events.extend(result['stranded_events'])
                    deferred_events.extend(result.get('deferred_events', []))
                    recovery_actions.extend(result.get('recovery_actions', []))
                    agent_timestep_state_rows.extend(result.get('agent_timestep_states', []))
                if _gf18_trace_log is not None:
                    _gf18_trace_days.append((int(day), _gf18_n0, len(_gf18_trace_log)))
            elif _workers_within > 1 and len(agents) >= _workers_within:
                # Layer-2 within-scenario chunked parallelism. See
                # src/evcn/simulation/parallel_within.py for semantics + bias docs.
                from evcn.simulation.parallel_within import run_chunked_day
                ordered_results, station_queues_merged, station_end_times_merged, node_queue_view_merged = \
                    run_chunked_day(
                        agents=agents,
                        day=day,
                        day_type=day_type,
                        graph=graph,
                        distance_lookup=decision_distance_lookup,
                        travel_time_lookup=graph.graph["travel_time_lookup"],
                        station_inventory_by_node=station_inventory_by_node,
                        station_queues=station_queues,
                        station_end_times=station_end_times,
                        node_queue_view=node_queue_view,
                        scenario_config=config_data,
                        seed=seed,
                        workers_within=int(_workers_within),
                    )
                station_queues.update(station_queues_merged)
                station_end_times.clear()
                station_end_times.update(station_end_times_merged)
                node_queue_view.update(node_queue_view_merged)
                for result in ordered_results:
                    trace_rows.append(result["trace"])
                    movement_events.extend(result["movement_events"])
                    parking_events.extend(result["parking_events"])
                    charging_events.extend(result["charging_events"])
                    stranded_events.extend(result["stranded_events"])
                    deferred_events.extend(result.get("deferred_events", []))
                    if result.get("recovery_actions"):
                        recovery_actions.extend(result["recovery_actions"])
                    if observability_cfg.get("emit_agent_timestep_states", False):
                        agent_timestep_state_rows.extend(result["agent_timestep_states"])
                if not progress_disabled:
                    elapsed = time.monotonic() - pipeline_start
                    overall_frac = (day * n_agents_today) / total_units
                    eta = (elapsed / max(overall_frac, 1e-9)) * (1.0 - overall_frac)
                    print(
                        f"PROGRESS day={day}/{num_days} agent={n_agents_today}/{n_agents_today} "
                        f"day_pct=100.0% overall_pct={overall_frac*100:.1f}% "
                        f"elapsed={elapsed:.0f}s eta={eta:.0f}s "
                        f"[layer2 K={_workers_within}]",
                        flush=True,
                    )
            else:
                for agent_idx, agent in enumerate(agents, start=1):
                    agent_rng = np.random.default_rng(seed + day * 1_000_003 + int(agent.agent_id))
                    result = process_agent_day(
                        agent=agent,
                        day=day,
                        day_type=day_type,
                        graph=graph,
                        distance_lookup=decision_distance_lookup,
                        travel_time_lookup=graph.graph["travel_time_lookup"],
                        station_inventory_by_node=station_inventory_by_node,
                        node_queue_view=node_queue_view,
                        station_queues=station_queues,
                        station_end_times=station_end_times,
                        scenario_config=config_data,
                        rng=agent_rng,
                    )
                    trace_rows.append(result["trace"])
                    movement_events.extend(result["movement_events"])
                    parking_events.extend(result["parking_events"])
                    charging_events.extend(result["charging_events"])
                    stranded_events.extend(result["stranded_events"])
                    deferred_events.extend(result.get("deferred_events", []))
                    if result.get("recovery_actions"):
                        recovery_actions.extend(result["recovery_actions"])
                    if observability_cfg.get("emit_agent_timestep_states", False):
                        agent_timestep_state_rows.extend(result["agent_timestep_states"])

                    if (not progress_disabled
                            and (agent_idx % progress_batch == 0 or agent_idx == n_agents_today)):
                        day_frac = agent_idx / n_agents_today
                        overall_done = ((day - 1) * n_agents_today + agent_idx)
                        overall_frac = overall_done / total_units
                        elapsed = time.monotonic() - pipeline_start
                        eta = (elapsed / max(overall_frac, 1e-9)) * (1.0 - overall_frac)
                        print(
                            f"PROGRESS day={day}/{num_days} agent={agent_idx}/{n_agents_today} "
                            f"day_pct={day_frac*100:.1f}% overall_pct={overall_frac*100:.1f}% "
                            f"elapsed={elapsed:.0f}s eta={eta:.0f}s",
                            flush=True,
                        )

            if causal_results is None:
                charging_events, deferred_events, scheduler_soc_corrections = _enforce_public_station_capacity_schedule(
                    charging_events=charging_events,
                    deferred_events=deferred_events,
                    station_inventory=station_inventory,
                    charging_cfg=config_data["charging_parameters"],
                    distance_lookup=decision_distance_lookup,                                  # FIX C v2
                    travel_time_lookup=graph.graph["travel_time_lookup"],
                    agent_capacity_by_id={int(a.agent_id): float(a.battery_capacity_kwh)
                                          for a in agents},                           # FIX C v2
                    initial_station_end_times=day_start_station_end_times,
                    outage_config=config_data.get("outage"),
                    agent_consumption_by_id=({int(a.agent_id):float(a.energy_consumption_kwh_100km)/100. for a in agents}
                        if config_data.get("network", {}).get("source") == "berlin" else None),
                    power_window=(None if legacy_grid is None else  # gridfix2 (task 3c)
                                  (lambda _d, _s, _u, _k, _g=_fp_gate: _g.powered(_k, (int(_d) - 1) * 24.0 + float(_s), _u))),
                    agents_by_id=(None if legacy_grid is None else {int(a.agent_id): a for a in agents}),
                )
                _apply_public_scheduler_soc_corrections(
                    agents=agents,
                    trace_rows=trace_rows,
                    day=int(day),
                    corrections=scheduler_soc_corrections,
                )

            charge_accounting_events = carryover_charging_events + charging_events
            if causal_results is not None:
                from evcn.simulation.causal_observation import calendar_intervals, iter_physical_states
                from evcn.observability.state_export import OrderedStateRows
                if _gf18_spill:  # gridfix18: the day's records from disk (the same rows in the same order)
                    _gf18_day_services = causal_runtime.day_services(day)
                    charge_accounting_events=calendar_intervals(_gf18_day_services,day)
                    # the calendar copies of the movements are read only without the route districts (legacy switch
                    # drive_counted_in_destination_district); the S45 counts read _gf8_moves_by_day
                    movement_events=(calendar_intervals(causal_runtime.day_movements(day),day) if _gf8_route_districts is None else [])
                    parking_events=calendar_intervals(causal_runtime.day_stationary(day),day)
                else:
                    charge_accounting_events=calendar_intervals(causal_runtime.service_segments,day)
                    movement_events=calendar_intervals(causal_runtime.movements,day)
                    parking_events=calendar_intervals(causal_runtime.stationary_intervals,day)
                if observability_cfg.get('emit_agent_timestep_states',False):
                    agent_timestep_state_rows=OrderedStateRows(iter_physical_states(causal_runtime,agents,day,day_type,time_step_minutes,config_data['outage'],route_districts=_gf8_route_districts))  # gridfix8 (S45)
            if causal_results is None and day < num_days:
                for _ci, event in enumerate(charge_accounting_events):
                    tail = _public_carryover_tail_event(event, int(day) + 1)
                    if tail is not None:
                        if legacy_grid is not None:  # gridfix2: where the session is recorded, for a cut on the next day
                            if _ci >= len(carryover_charging_events):
                                tail["_legacy_origin"] = {"frame": len(charging_event_frames), "row": _ci - len(carryover_charging_events),
                                                          "day": int(day), "energy_kwh": float(event.get("energy_kwh", 0.0)),
                                                          "duration_h": float(event["end_time_h"]) - float(event["start_time_h"])}
                            else:
                                tail["_legacy_origin"] = dict(event.get("_legacy_origin") or {})
                        public_carryover_events_by_day[int(day) + 1].append(tail)

            if stranded_events:
                stranded_frames.append(pd.DataFrame(stranded_events))
            if deferred_events:
                deferred_frames.append(pd.DataFrame(deferred_events))
            if charging_events:
                charging_event_frames.append(pd.DataFrame(charging_events))
            if recovery_actions:
                recovery_action_frames.append(pd.DataFrame(recovery_actions))

            district_ids = sorted({int(a.get("district_id", a.get("district"))) for _, a in graph.nodes(data=True)})
            drive_counts = {district_id: [0.0] * time_bins_per_day for district_id in district_ids}
            park_counts = {district_id: [0.0] * time_bins_per_day for district_id in district_ids}
            charge_counts = {district_id: [0.0] * time_bins_per_day for district_id in district_ids}
            stranded_counts = {district_id: [0.0] * time_bins_per_day for district_id in district_ids}
            district_charge_load_mw = {district_id: [0.0] * time_bins_per_day for district_id in district_ids}

            if _gf8_route_districts is not None:  # gridfix8 (S45): district occupied along the executed route
                _gf8.accumulate_drive_counts_by_route(_gf8_moves_by_day.get(int(day), []), _gf8_route_districts, int(day),
                                                      drive_counts, time_step_minutes, population_weight)
            else:
                _accumulate_movement_counts(movement_events, drive_counts, time_step_minutes, population_weight)
            _accumulate_interval_counts(parking_events, park_counts, time_step_minutes, weight=population_weight)
            _accumulate_interval_counts(charge_accounting_events, charge_counts, time_step_minutes, weight=population_weight)
            _accumulate_charge_loads(charge_accounting_events, district_charge_load_mw, time_step_minutes, power_load_weight)
            _accumulate_interval_counts(
                (stranded_events if _gf8_cal is None else  # gridfix8 (S34): calendar day and hour of each stranding
                 [{"district_id": e["district_id"], "time_h": e["hour_in_calendar_day"]} for e in _gf8_cal["stranded"].get(int(day), [])]),
                stranded_counts,
                time_step_minutes,
                point_events=True,
                weight=population_weight,
            )

            state_frame = build_state_count_frame(
                day=day,
                day_type=day_type,
                drive_counts=drive_counts,
                park_counts=park_counts,
                charge_counts=charge_counts,
                stranded_counts=stranded_counts,
            )
            if causal_results is not None:
                from evcn.qos.causal_metrics import build_causal_station_history_frame
                station_history_day = build_causal_station_history_frame(
                    day=day, day_type=day_type,
                    # gridfix18 (disk mode): the public requests made before the end of this day, in ledger order, and the
                    # service segments that may overlap it; the function reads only these
                    charging_requests=(list(causal_runtime.public_requests.rows(until_h=float(day) * 24.0)) if _gf18_spill
                                       else list(causal_runtime.requests.values())),
                    service_segments=(_gf18_day_services if _gf18_spill else causal_runtime.service_segments),
                    station_inventory=station_inventory,
                    time_bins_per_day=time_bins_per_day, time_step_minutes=time_step_minutes,
                    population_weight=station_physical_weight)
            else:
                station_history_day = _build_station_history_frame(
                    day=day,
                    day_type=day_type,
                    charging_events=charge_accounting_events,
                    deferred_events=deferred_events,
                    station_inventory=station_inventory,
                    time_bins_per_day=time_bins_per_day,
                    time_step_minutes=time_step_minutes,
                    population_weight=station_physical_weight,
                )
            if _gf18_keep_station_history:  # gridfix19: also with in-memory records
                station_history_frames.append(station_history_day)
            district_station_metrics = aggregate_station_reports(station_history_day).drop(
                columns=["hour_of_day"],
                errors="ignore",
            )
            event_queue_metrics_day = _build_event_queue_metrics_frame(
                day=day,
                day_type=day_type,
                charging_events=(charging_events if _gf8_cal is None else _gf8_cal["charging"].get(int(day), [])),  # gridfix8 (S34)
                deferred_events=(deferred_events if _gf8_cal is None else _gf8_cal["deferred"].get(int(day), [])),
                district_ids=district_ids,
                time_bins_per_day=time_bins_per_day,
                time_step_minutes=time_step_minutes,
                population_weight=population_weight,
                stranded_events=(stranded_events if _gf8_cal is None else _gf8_cal["stranded"].get(int(day), [])),
                private_kind_by_agent_node=_private_kind_by_agent_node,  # gridfix3 (S2/C7): None in legacy_daily
                gf8_count_every_failed_intent=_gf8_count_every_failed_intent,  # gridfix8 (S35)
                gf8_bin_of_event=(None if _gf8_cal is None else
                                  (lambda _e: _gf8.bin_of_hour(_e["hour_in_calendar_day"], time_step_minutes, time_bins_per_day))),
            )

            if causal_results is not None:
                from evcn.qos.causal_metrics import build_causal_public_request_metrics
                public_requests = build_causal_public_request_metrics(
                    day=day, charging_requests=(list(causal_runtime.public_requests.rows(until_h=float(day) * 24.0)) if _gf18_spill
                                                else list(causal_runtime.requests.values())),
                    district_ids=district_ids, time_bins_per_day=time_bins_per_day,
                    time_step_minutes=time_step_minutes, population_weight=population_weight)
                keys=['day','district_id','time_bin']
                event_queue_metrics_day=event_queue_metrics_day.drop(
                    columns=[c for c in public_requests.columns if c not in keys],errors='ignore').merge(
                        public_requests,on=keys,how='left')
                # dev35-M3 (ontology brief follow-up): pre-submit rejections (predicted queue timeout, no time after queue, missed
                # parking window, drained reroute) never become runtime requests, so r_conn_evt does not count them. Count them per
                # district bin (generation day, bin of the rejection time, clamped to the day) and add r_conn over all attempts.
                # r_conn / r_conn_evt are unchanged.
                _pc={}
                if _gf7.legacy(config_data, "presubmit_diag_clamped"):
                    for _e in deferred_events:
                        if str(_e.get('failure_stage',''))!='pre_submit' or int(_e.get('day',-1))!=int(day):continue
                        _tb=max(0,min(int(float(_e.get('time_h',0.0) or 0.0)*60.0//time_step_minutes),time_bins_per_day-1))
                        _k=(int(_e.get('district_id',-1)),_tb);_pc[_k]=_pc.get(_k,0.0)+population_weight
                else:
                    # gridfix7 (check S12): a rejection is binned at its real time. dev44 to gridfix6 kept only rows of the
                    # generation day and clamped a time after midnight into that day's last bin; a rejection at 25:10 of
                    # generation day d now counts in day d+1, bin of 01:10 (carried in _gf7_presubmit_abs until that
                    # day's frame is built; rows beyond the horizon are counted in _gf7_presubmit_beyond_horizon).
                    _pc=_gf7_presubmit_counts(deferred_events,int(day),int(num_days),int(time_step_minutes),population_weight,
                                              _gf7_presubmit_abs,_gf7_presubmit_beyond_horizon)
                event_queue_metrics_day['pre_submit_rejections_evt']=[_pc.get((int(_d),int(_t)),0.0) for _d,_t in zip(event_queue_metrics_day['district_id'],event_queue_metrics_day['time_bin'])]
                _att=event_queue_metrics_day['charging_attempts_evt'].fillna(0.0)+event_queue_metrics_day['pre_submit_rejections_evt']
                event_queue_metrics_day['r_conn_all_attempts_censored']=(event_queue_metrics_day['charging_served_evt'].fillna(0.0)/_att).where(_att>0)
                event_queue_metrics_day['r_conn_all_attempts']=event_queue_metrics_day['r_conn_all_attempts_censored'].fillna(1.0)
            if causal_grid is not None:
                district_qos_day, bus_voltage_day, line_loading_day = causal_grid.day_frames(day, day_type)
            elif legacy_grid is not None:
                # gridfix2 (task 3, d and e): the corrected legacy day power flow is the chronological grid driven by
                # this pass's charging (gridfix1 fixes 2 and 3, voltage collapse, undervoltage, transformer relays)
                district_qos_day, bus_voltage_day, line_loading_day, _fp_actual, _fp_carry = legacy_grid.run_day(
                    int(day), day_type, charge_accounting_events)
            else:
                district_qos_day, bus_voltage_day, line_loading_day = _run_daily_power_flow(
                    day=day,
                    day_type=day_type,
                    config_data=config_data,
                    base_load_profile_df=base_load_profile_df,
                    district_charge_load_mw=district_charge_load_mw,
                    time_bins_per_day=time_bins_per_day,
                    time_step_minutes=time_step_minutes,
                )
            if legacy_grid is None:
                break
            # gridfix2 (task 3): fixed point test. The drivers of this pass were gated by _fp_gate; the day power flow
            # driven by their charging produced _fp_actual. Converged when both schedules are equal.
            _fp_conv = _fp_actual.signature() == _fp_gate.signature()
            _fp_row = {"day": int(day), "pass": int(_fp_iter), "gate_district_hours": _fp_gate.district_hours(),
                       "actual_district_hours": _fp_actual.district_hours(),
                       "mismatch_district_hours": _fp_actual.difference_hours(_fp_gate),
                       "gate_windows": len(_fp_gate.windows()), "actual_windows": len(_fp_actual.windows()),
                       "converged": bool(_fp_conv), "pass_wall_s": time.monotonic() - _fp_wall}
            _fp_log_rows.append(_fp_row)
            print(f"LEGACY_FIXED_POINT day={day} pass={_fp_iter} gate_h={_fp_row['gate_district_hours']:.3f} "
                  f"actual_h={_fp_row['actual_district_hours']:.3f} mismatch_h={_fp_row['mismatch_district_hours']:.3f} "
                  f"converged={_fp_conv}", flush=True)
            if _fp_conv:
                break
            if _fp_iter >= _fp_max:
                _fp_row["converged"] = False
                _fp_msg = (f"legacy_daily fixed point did not converge on day {day} after {_fp_iter} passes "
                           f"(mismatch {_fp_row['mismatch_district_hours']:.3f} district hours)")
                if _fp_policy == "error":
                    raise RuntimeError(_fp_msg + "; raise simulation.legacy_fixed_point_max_iterations or set legacy_fixed_point_on_nonconvergence='warn'")
                LOGGER.warning("NON-CONVERGED: %s; the last pass is kept (drivers saw the previous pass's schedule)", _fp_msg)
                print("LEGACY_FIXED_POINT_NOT_CONVERGED " + _fp_msg, flush=True)
                break
            _fp_gate = _fp_actual
        if legacy_grid is not None:
            legacy_grid.carry = _fp_carry
            _legacy_fp_accept_tail_cuts(_fp_tail_cuts, agents, trace_rows, charging_event_frames, _fp_tail_cut_rows)
        district_qos_day = district_qos_day.drop(columns=["hour_of_day"], errors="ignore")
        bus_voltage_frames.append(bus_voltage_day)
        line_loading_frames.append(line_loading_day)

        merged_day = state_frame.merge(
            district_station_metrics,
            on=["district_id", "day", "day_type", "time_bin"],
            how="left",
        ).merge(
            district_qos_day,
            on=["district_id", "day", "day_type", "time_bin"],
            how="left",
        ).merge(
            event_queue_metrics_day,
            on=["district_id", "day", "day_type", "time_bin"],
            how="left",
        )
        if "r_conn" in merged_day.columns:
            merged_day["r_conn_model_proxy"] = merged_day["r_conn"]
        if "r_conn_evt" in merged_day.columns:
            # Canonical R_conn is the empirical success share of public charging
            # attempts. Erlang-B/C remain diagnostics in r_conn_erlang_*.
            merged_day["r_conn"] = merged_day["r_conn_evt"]
            merged_day["r_conn_success"] = merged_day["r_conn_evt"]
            if "r_conn_evt_censored" in merged_day.columns:  # dev33-G5: NaN where a bin had no charging attempts
                merged_day["r_conn_censored"] = merged_day["r_conn_evt_censored"]
        # The canonical waiting time uses realized public waiting events,
        # including timed-out attempts capped by the configured queue timeout.
        # Retain the Erlang value separately as a diagnostic.
        if "queue_wait_mean_h_evt" in merged_day.columns:
            if "wt_h" in merged_day.columns:
                merged_day["wt_h_erlang_proxy"] = merged_day["wt_h"]
            merged_day["wt_h"] = pd.to_numeric(
                merged_day["queue_wait_mean_h_evt"], errors="coerce"
            ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            if "queue_wait_p95_h_evt" in merged_day.columns:
                merged_day["wt_h_p95"] = pd.to_numeric(
                    merged_day["queue_wait_p95_h_evt"], errors="coerce"
                ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            if "queue_wait_max_h_evt" in merged_day.columns:
                merged_day["wt_h_max"] = pd.to_numeric(
                    merged_day["queue_wait_max_h_evt"], errors="coerce"
                ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        # ===== end MERGED WT canonicalisation =====
        merged_day["hour_of_day"] = merged_day["time_bin"] * time_step_minutes / 60.0
        system_summary_day = _build_system_summary_frame(
            day=day,
            day_type=day_type,
            state_frame=state_frame,
            district_charge_load_mw=district_charge_load_mw,
            base_load_profile_df=base_load_profile_df,
            line_loading_day=line_loading_day,
            district_qos_day=district_qos_day,
            time_bins_per_day=time_bins_per_day,
            time_step_minutes=time_step_minutes,
            represented_population=represented_population,
            generation_capacity_mw=PowerCase(config_data, base_load_profile_df).capacity_mw,
        )
        merged_day = merged_day.merge(
            system_summary_day[
                [
                    "day",
                    "day_type",
                    "time_bin",
                    "tracked_population",
                    "represented_population",
                    "state_tracking_gap",
                    "state_tracking_gap_abs",
                ]
            ],
            on=["day", "day_type", "time_bin"],
            how="left",
        )
        merged_day["scenario_id"] = scenario_id
        merged_day["outage_duration_h"] = float(config_data["outage"].get("outage_duration_h", 0.0))
        merged_day["location_key"] = str(config_data.get("location_key", "baseline"))
        # ===== FIX M2 (2026-05-18) — stash this day's MEASURED
        # per-district grid state so the NEXT day's agent loop /
        # controllers act on it (feedback control) instead of
        # hardcoded constants. Peak utilisation/loading/voltage and
        # worst reliability are the stress the controller must react to.
        # gridfix8 (check S44): no broad catch outside the legacy switch decision_fallbacks_silent; a failure is a fault
        def _gf8_m2_stash():
            # The EVCAR study controller observations use voltage deviation from the
            # matched normal baseline.  Prefer the explicit delta metric;
            # nvd_abs is the absolute bus-voltage quantity and is not an
            # interchangeable recovery signal.
            _nvd_col = ("nvd_delta" if "nvd_delta" in merged_day.columns
                        else ("nvd_abs" if "nvd_abs" in merged_day.columns else None))
            _rc_col = ("r_conn" if "r_conn" in merged_day.columns
                       else ("r_conn_evt" if "r_conn_evt" in merged_day.columns else None))
            _pq: dict[int, dict] = {}
            for _d, _g in merged_day.groupby("district_id"):
                _wt = pd.to_numeric(_g.get("wt_h"), errors="coerce").replace(
                    [np.inf, -np.inf], np.nan) if "wt_h" in _g.columns else None
                _pq[int(_d)] = {
                    "uf": float(pd.to_numeric(_g.get("uf"), errors="coerce").max()) if "uf" in _g.columns else 0.7,
                    "tlr": float(pd.to_numeric(_g.get("tlr"), errors="coerce").max()) if "tlr" in _g.columns else 0.7,
                    "nvd": float(pd.to_numeric(_g[_nvd_col], errors="coerce").abs().max()) if _nvd_col else 0.005,
                    "r_conn": float(pd.to_numeric(_g[_rc_col], errors="coerce").min()) if _rc_col else 1.0,
                    "wt_h": float(_wt.max()) if (_wt is not None and _wt.notna().any()) else 0.0,
                }
            config_data["_prev_district_qos"] = _pq
        if _gf7.legacy(config_data, "decision_fallbacks_silent"):
            try:
                _gf8_m2_stash()
            except Exception as _exc:
                LOGGER.warning("M2 prev_qos stash failed (controllers fall back to nominal): %s", _exc)
        else:
            _gf8_m2_stash()
        # ===== end FIX M2 ==========================================
        aggregated_frames.append(merged_day)
        system_summary_frames.append(system_summary_day)

        # ---- Adaptive recovery detector (Interpretation B, AND-of-5, 24h consecutive) ----
        # gridfix8 (check S46): gridfix8.recovery_detector_update requires valid constituent data (no missing
        # column, no NaN, AC solved power flow in every district of the bin; otherwise the bin is invalid, breaks the
        # streak and is counted) and records the END of the bin that completes the 24 h. recovery_status
        # (recovered / not_recovered_by_horizon / unknown_invalid_bins) and recovery_invalid_bins are exported next to
        # recovery_achieved_at_abs_h. No broad catch: a detector fault fails the run. The detector runs on each day's
        # exported metrics after the day: in a chronological run that is after the whole simulation, so the recovery
        # controller (optional_control, evcar) sees recovery_window_open = True throughout such a run (recorded in
        # config_provenance.json); legacy_daily runs see the state from the next day. Legacy switch
        # recovery_detector_nan_healthy keeps the dev44 to gridfix7 detector (the block in _gf8_legacy_recovery_detector).
        if _gf7.legacy(config_data, "recovery_detector_nan_healthy"):
            _gf8_legacy_recovery_detector(config_data, merged_day, day, time_step_minutes)
        else:
            _outage_cfg = config_data.get("outage") or {}
            _thr = (config_data.get("recovery_thresholds") or {})
            _gf8.recovery_detector_update(
                config_data.setdefault("_recovery_state", {"consecutive_in_range_bins": 0, "recovery_achieved_at_abs_h": None}),
                merged_day, int(day), int(time_step_minutes),
                {"uf_max": float(_thr.get("uf_max", 1.0)), "r_conn_evt_min": float(_thr.get("r_conn_evt_min", 0.95)),
                 "tlr_max": float(_thr.get("tlr_max", 1.0)), "nvd_delta_max": float(_thr.get("nvd_delta_max", 0.03)),
                 "wt_max_h": float(_thr.get("wt_max_h", 0.25))},
                ((int(_outage_cfg.get("injection_day", 1)) - 1) * 24.0 + float(_outage_cfg.get("outage_start_hour", 0.0))
                 + float(_outage_cfg.get("outage_duration_h", 0.0))),
                _gf7.bins_per_day(time_step_minutes))

        # Observability per-day tick. No-op if no observers are subscribed.
        try:
            _emit_event(_build_tick_event(
                run_id=_run_id,
                scenario_id=scenario_id,
                day=int(day),
                day_type=str(day_type),
                time_step_minutes=int(time_step_minutes),
                system_summary_day=system_summary_day,
                merged_day=merged_day,
                agents=agents,
                deferred_events_today=deferred_events,
                **({} if _gf7.legacy(config_data, "decision_fallbacks_silent") else {"outage_config": config_data["outage"]}),  # gridfix8
            ))
        except Exception as _exc:
            LOGGER.warning("observability tick failed for day %s: %s", day, _exc)  # gridfix8 (S44): logged and counted
            _gf8_obs_failures.append(f"tick day {day}: {type(_exc).__name__}: {_exc}")
        if observability_cfg.get("emit_agent_timestep_states", False):
            agent_state_partition_rows.append(
                _write_agent_timestep_state_partition(
                    results_root=results_root,
                    day=int(day),
                    rows=agent_timestep_state_rows,
                    compression=str(observability_cfg.get("agent_timestep_state_compression", "gzip")),
                )
            )
        daily_metric_rows.extend(
            _summarize_daily_metrics(
                merged_day,
                (charging_events if _gf8_cal is None else  # gridfix8 (S34): energy split by calendar overlap
                 _gf8_daily_energy_rows(charge_accounting_events, _gf8_cal, int(day))),
                scenario_id,
                config_data,
                population_weight,
            )
        )

        # ---- Resumable runner: end-of-day checkpoint + sentinel check ----
        if _checkpoint_dir is not None:
            try:
                _checkpoint_state(
                    day_completed=day,
                    agents=agents,
                    station_queues=station_queues,
                    station_end_times=station_end_times,
                    node_queue_view=node_queue_view,
                    relay_state=config_data["_relay_state"],
                    shed_state=config_data["_shed_state"],
                    accumulated_frames={
                        "trace_rows": trace_rows,
                        "station_history_frames": station_history_frames,
                        "aggregated_frames": aggregated_frames,
                        "bus_voltage_frames": bus_voltage_frames,
                        "line_loading_frames": line_loading_frames,
                        "system_summary_frames": system_summary_frames,
                        "daily_metric_rows": daily_metric_rows,
                        "stranded_frames": stranded_frames,
                        "deferred_frames": deferred_frames,
                        "charging_event_frames": charging_event_frames,
                        "recovery_action_frames": recovery_action_frames,
                        "agent_state_partition_rows": agent_state_partition_rows,
                    },
                    config_data_excerpt={
                        k: v for k, v in config_data.items()
                        if k in ("scenario_id", "location_key", "seed", "outage", "outage_behaviour")
                    },
                    checkpoint_dir=_checkpoint_dir,
                )
            except Exception as exc:
                LOGGER.warning("Checkpoint at day %s failed (%s); continuing.", day, exc)
        # Sentinel files
        if _checkpoint_dir is not None:
            stop_path = _checkpoint_dir.parent / "STOP"
            pause_path = _checkpoint_dir.parent / "PAUSE"
            if stop_path.exists():
                LOGGER.info("STOP sentinel detected at end of day %s — aborting without final CSVs.", day)
                return {"status": "stopped", "last_day_completed": str(day),
                        "checkpoint_dir": str(_checkpoint_dir)}
            if pause_path.exists():
                LOGGER.info("PAUSE sentinel detected at end of day %s — writing partial CSVs and exiting.", day)
                paused_at_day = day
                break

    aggregated_metrics_df = pd.concat(aggregated_frames, ignore_index=True).sort_values(
        ["day", "district_id", "time_bin"]
    )
    # wire `simulation.warmup_days` to filter headline
    # metrics. Adds a boolean `headline` column = (day > warmup_days).
    # Downstream reports filter on `headline = True` to skip the warmup
    # transient. Backwards-compatible: if downstream code ignores the
    # column, every row is still present.
    _warmup_days = int(simulation_cfg.get("warmup_days", 0))
    aggregated_metrics_df["headline"] = aggregated_metrics_df["day"] > _warmup_days
    daily_metrics_df = pd.DataFrame(daily_metric_rows).sort_values(["district_id", "day"])
    daily_metrics_df["headline"] = daily_metrics_df["day"] > _warmup_days
    # Tipping is a headline result, so warmup days must not contribute to the
    # consecutive-day streak. Keep warmup rows in daily_metrics.csv, but mark
    # them explicitly as non-tipped and compute tipping_summary.csv from the
    # headline subset only.
    headline_mask = daily_metrics_df["headline"].astype(bool)
    warmup_daily_df = daily_metrics_df.loc[~headline_mask].copy()
    if not warmup_daily_df.empty:
        warmup_daily_df["tipped"] = False
        warmup_daily_df["trigger"] = ""
    headline_daily_df = compute_district_tipping_flags(daily_metrics_df.loc[headline_mask].copy())
    daily_metrics_df = pd.concat([warmup_daily_df, headline_daily_df], ignore_index=True).sort_values(
        ["district_id", "day"]
    )
    # Scenario-level recovery time (broadcast to every row of daily_metrics_df).
    # NaN if recovery never achieved within the simulation horizon.
    _rec_state = config_data.get("_recovery_state") or {}
    _rec_at = _rec_state.get("recovery_achieved_at_abs_h")
    daily_metrics_df["recovery_achieved_at_abs_h"] = float(_rec_at) if _rec_at is not None else float("nan")
    if not _gf7.legacy(config_data, "recovery_detector_nan_healthy"):  # gridfix8 (S46): additive columns
        daily_metrics_df["recovery_status"] = _gf8.recovery_status(_rec_state)
        daily_metrics_df["recovery_invalid_bins"] = int(_rec_state.get("invalid_bins_after_outage", 0))
    tipping_summary_df = extract_system_tipping_points(headline_daily_df)
    bus_voltages_df = pd.concat(bus_voltage_frames, ignore_index=True)
    line_loading_df = pd.concat(line_loading_frames, ignore_index=True)
    system_summary_df = pd.concat(system_summary_frames, ignore_index=True) if system_summary_frames else pd.DataFrame()
    station_history_df = (
        (_GF18Concat(station_history_frames) if not isinstance(station_history_frames, list) else  # gridfix21 (M6): from disk
         pd.concat(station_history_frames, ignore_index=True))
        if station_history_frames else pd.DataFrame())
    if not _gf18_keep_station_history:
        station_history_df = None  # gridfix18: station_queue_history.csv is written only with audit_outputs 'full'
    if _gf18_trace_log is not None:  # gridfix18: written from disk one day at a time (_GF18Traces)
        traces_df = _GF18Traces(_gf18_trace_log, _gf18_trace_days)
    else:
        traces_df = pd.DataFrame(trace_rows).sort_values(["day", "agent_id"]).reset_index(drop=True)
    agent_state_manifest_df = pd.DataFrame(agent_state_partition_rows)
    stranded_df = (
        (_GF21SortedSpool(stranded_frames, ["day", "agent_id"]) if not isinstance(stranded_frames, list) else  # gridfix21 (F1)
         pd.concat(stranded_frames, ignore_index=True).sort_values(["day", "agent_id"]))
        if stranded_frames
        else pd.DataFrame(columns=["agent_id", "day", "time_h", "district_id"])
    )
    deferred_df = (
        (_GF21SortedSpool(deferred_frames, ["day", "agent_id"]) if not isinstance(deferred_frames, list) else  # gridfix21 (F1)
         pd.concat(deferred_frames, ignore_index=True).sort_values(["day", "agent_id"]))
        if deferred_frames
        else pd.DataFrame(columns=["agent_id", "day", "time_h", "district_id"])
    )
    if _gf18_spill:  # gridfix18: the concatenation is written from disk frame by frame (_GF18Concat)
        charging_events_df = _GF18Concat(charging_event_frames) if charging_event_frames else pd.DataFrame()
    else:
        charging_events_df = (
            pd.concat(charging_event_frames, ignore_index=True)
            if charging_event_frames
            else pd.DataFrame()
        )
    recovery_actions_df = (
        pd.concat(recovery_action_frames, ignore_index=True)
        if recovery_action_frames
        else pd.DataFrame()
    )

    # energy-balance diagnostic. Build a soc-gain trace from charging events
    # (delta = soc_after - soc_before) × capacity and compare to delivered_kwh
    # per (day, time_bin). Raises if |residual_rel| > 1e-3 on any bin.
    energy_balance_df = _compute_energy_balance_frame(
        # gridfix18 (disk mode): the columns the function reads, with the values and dtypes of the whole tables
        charging_events_df=(charging_events_df.columns_frame(["day", "start_time_h", "soc_after_charge_percent", "soc_before_charge_percent",
                                                              "agent_id", "energy_kwh"])
                            if isinstance(charging_events_df, _GF18Concat) else charging_events_df),
        traces_df=(traces_df.columns_frame(["day", "agent_id", "charged_energy_kwh"]) if isinstance(traces_df, _GF18Traces) else traces_df),
        time_step_minutes=int(time_step_minutes),
        agent_capacity_by_id={int(a.agent_id): float(a.battery_capacity_kwh) for a in agents},
    )
    if not _gf7.legacy(config_data, "energy_balance_session_start"):
        # gridfix7 (check S23): the per bin balance integrates the service power over the bin overlaps (E = integral of
        # P dt) and compares it with the battery state ledger; the session start columns are kept under clear names
        energy_balance_df = _compute_energy_balance_integrated(
            session_start_frame=energy_balance_df,
            service_segments=(causal_runtime.service_segments if causal_results is not None else None),
            battery_adjustments=(causal_runtime.battery_adjustments if causal_results is not None else None),
            charging_events_df=(None if isinstance(charging_events_df, _GF18Concat) else charging_events_df),  # read only without segments
            time_step_minutes=int(time_step_minutes),
            agent_capacity_by_id={int(a.agent_id): float(a.battery_capacity_kwh) for a in agents},
            num_days=int(num_days))

    # gridfix7 (S17, S21, S29): provenance written next to the outputs (new files, purely additive)
    if _gf7_tracker is not None:
        _gf7_tracker.active = False  # serialising the snapshot below is not a read
    from evcn import config_effective as _cfg_eff
    from evcn.charging import station_selection as _ss_mod8
    import evcn as _evcn_pkg
    _cfg_eff.verify_unchanged(config_data["_gf8_effective_rules"])  # gridfix8 (S48): the rule set was not mutated
    _gf7_prov = {
        "engine": str(_evcn_pkg.__version__),  # gridfix8: was the fixed string 1.1.0.dev44+gridfix7
        "gridfix8": {  # gridfix8: provenance of the S31 to S49 changes (purely additive)
            "population": config_data.get("_gf8_population"),                       # S31
            "fleet": config_data.get("_gf8_fleet"),                                 # S32
            "event_rows_at_or_after_horizon": dict(_gf8_cal_beyond),                # S34
            "effective_rules": {k: config_data["_gf8_effective_rules"][k] for k in
                                ("key", "engine_files_sha256", "tables_sha256", "scenario_blocks_merged", "legacy_unmaterialized")},
            "files_opened_during_run": _cfg_eff.opened_files(),                     # S48
            "warmup_snapshot": config_data.get("_gf8_warmup"),                      # S49
            "recovery_detector": {k: v for k, v in (config_data.get("_recovery_state") or {}).items()},  # S46
            "recovery_controller_coupling": ("post hoc: the detector runs on the exported daily metrics; in chronological "
                                             "runs recovery_window_open is True for the whole run" if causal_results is not None
                                             else "legacy_daily: the controller sees the detector state from the next day"),
            "route_district_fallback_movements": (None if _gf8_route_districts is None else int(_gf8_route_districts.fallback_movements)),  # S45
            "station_path_cache_events": dict(_ss_mod8.PATH_CACHE_EVENTS),          # S44
            "observability_failures": list(_gf8_obs_failures),                      # S44
        },
        # gridfix23 (D): station selections on the cached path table, and those the gridfix22 K-path rule (any cached
        # path within the radius) would have decided differently from the fastest-route rule now used
        "gridfix23": {"route_consistent_selection": dict(_ss_mod8.GF23_ROUTE_EVENTS)},
        "gridfix19": {"router_limits": _gf19_router_limits()},  # check P10: effective Berlin router caches, EVCN_PRED_TABLE
        "gridfix24": {"vehicles": config_data.get("_gf24_vehicles")},  # per model DC curves: rule, model counts, table hashes
        "legacy_behaviour": dict(config_data.get("_gf7_legacy") or {}),
        "legacy_reproduction": (config_data.get("simulation") or {}).get("legacy_reproduction"),
        "charging_parameters": config_data.get("_gf7_charging_provenance"),
        "tariff_source_opened": config_data.get("_gf7_tariff_source_opened"),
        "network_cache": config_data.get("_gf7_network_cache"),
        "pre_submit_rejections_after_horizon": float(_gf7_presubmit_beyond_horizon[0]),  # S12: not in any day's bins
        "consumed_keys": (_gf7.consumed_key_report(_gf7_tracker, consumed_in_preparation=CONSUMED_IN_PREPARATION,
                                                   documented_unused=DOCUMENTED_UNUSED_KEYS)
                          if _gf7_tracker is not None else "observability.track_consumed_keys=false"),
    }
    (results_root / "config_provenance.json").write_text(json.dumps(_gf7_prov, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    pd.DataFrame(list(_gf7.PF_FAILURES), columns=["solve_call", "attempt", "method", "settings", "absolute_time_h", "exception_type",
                                               "message", "classified"]).to_csv(results_root / "power_flow_failures.csv", index=False)

    output_paths = _write_outputs(
        results_root=results_root,
        config_data=config_data,
        traces_df=traces_df,
        station_history_df=station_history_df,
        aggregated_metrics_df=aggregated_metrics_df,
        daily_metrics_df=daily_metrics_df,
        system_summary_df=system_summary_df,
        bus_voltages_df=bus_voltages_df,
        line_loading_df=line_loading_df,
        tipping_summary_df=tipping_summary_df,
        stranded_df=stranded_df,
        deferred_df=deferred_df,
        charging_events_df=charging_events_df,
        recovery_actions_df=recovery_actions_df,
        energy_balance_df=energy_balance_df,
        agent_state_manifest_df=agent_state_manifest_df,
    )
    if bool((config_data.get("observability") or {}).get("write_charging_episodes", False)):
        # dev39-F4 (switch, default off): charging-episode tables written by the engine; hashed in run_metadata with the other CSVs.
        from evcn.qos.episode_export import write_episode_tables
        output_paths.update(write_episode_tables(results_root, int(config_data.get("simulation", {}).get("time_step_minutes", 30))))
    if legacy_grid is not None:
        # gridfix2 (task 3): corrected legacy_daily writes the chronological grid logs and its fixed point log
        pd.DataFrame(legacy_grid.grid.records).to_csv(results_root / "grid_control_timeline.csv", index=False, float_format="%.9f")
        (results_root / "grid_interval_observations.jsonl").write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in legacy_grid.grid.interval_observations))
        pd.DataFrame(_fp_log_rows).to_csv(results_root / "legacy_fixed_point_log.csv", index=False)
        pd.DataFrame(_fp_tail_cut_rows, columns=["day", "agent_id", "district_id", "station_id", "cut_at_h", "planned_end_h",
                                                 "removed_energy_kwh", "reason", "origin_day"]).to_csv(results_root / "legacy_carryover_cuts.csv", index=False)
        _fp_days = pd.DataFrame(_fp_log_rows).groupby("day")
        LOGGER.info("legacy fixed point: %d days, passes per day max %d, total %d, all converged %s", _fp_days.ngroups,
                    int(_fp_days["pass"].max().max()), len(_fp_log_rows), bool(_fp_days["converged"].last().all()))
    # Flush relay + shed event logs
    _rs = config_data.get("_relay_state")
    _gf8_silent = _gf7.legacy(config_data, "decision_fallbacks_silent")
    if _rs is not None and hasattr(_rs, "flush"):
        if not _gf8_silent:
            _rs.flush(results_root)  # gridfix8 (check S44): a relay log that cannot be written fails the run
        else:
            try: _rs.flush(results_root)
            except Exception as _exc: LOGGER.warning("relay flush failed: %s", _exc)
    _ss = config_data.get("_shed_state")
    if _ss is not None and hasattr(_ss, "flush"):
        if not _gf8_silent:
            _ss.flush(results_root)  # gridfix8 (check S44): a shedding log that cannot be written fails the run
        else:
            try: _ss.flush(results_root)
            except Exception as _exc: LOGGER.warning("shed flush failed: %s", _exc)

    metadata_path = _write_run_metadata(
        results_root=results_root,
        config_data=config_data,
        output_paths=output_paths,
        source_hashes={
            "network_cache": _network_input_hash(config_data),
            "population_cache": sha256_file(resolve_path(config_data["population_cache"], project_root())),
            "tariff_source": sha256_file(Path(config_data.get("_gf7_tariff_source_opened") or resolve_path(config_data["charging_parameters"]["tariff_source"], project_root()))),  # gridfix7 (S19): the file opened
            "base_load_profile_source": sha256_file(resolve_path(config_data["power"]["base_load_profile_source"], project_root())),
            # gridfix8 (S48, S49): every rule file and source table of the effective rule set, and a warm-up snapshot
            **{f"rule_file:{k}": v for k, v in config_data["_gf8_effective_rules"]["engine_files_sha256"].items()},
            **{f"rule_table:{k}": v for k, v in config_data["_gf8_effective_rules"]["tables_sha256"].items()},
            **({"warmup_snapshot": config_data["_gf8_warmup"]["sha256"]} if config_data.get("_gf8_warmup") else {}),
            # gridfix24 (vehicles): the DC curve and model tables
            **{f"vehicle_table:{k}": v for k, v in _gf24_vehicle_table_hashes().items()},
        },
    )
    output_paths["run_metadata_path"] = str(metadata_path)
    if _gf18_spill:  # gridfix18: the run's temporary record files (every output is written)
        causal_results = None; causal_runtime = None; causal_grid = None
        config_data.pop("_causal_runtime", None)
        import shutil as _shutil
        _shutil.rmtree(_gf18_spill, ignore_errors=True)

    # Observability run_end event.
    try:
        _emit_event(_build_run_end_event(
            run_id=_run_id, scenario_id=scenario_id, status="ok", output_paths=output_paths,
        ))
    except Exception as _exc:
        LOGGER.warning("observability run_end failed: %s", _exc)  # gridfix8 (S44): after every output is written
    return output_paths

def _gf8_legacy_recovery_detector(config_data, merged_day, day, time_step_minutes):
    """gridfix8 (S46): the dev44 to gridfix7 back-to-normal detector, unchanged (legacy switch recovery_detector_nan_healthy):
    NaN treated as in range, the start of the completing bin recorded, every exception logged and ignored."""
    # Tracks whether all 5 indicators (UF, R_Conn, TLR, NVD_Δ, WT) stay within
    # their thresholds for >= 24 continuous hours AFTER the outage ends. First
    # bin where this is satisfied is recorded as recovery_achieved_at_abs_h.
    # NaN bins are treated as "in range" (sparse-bin noise must not reset counter).
    # The detector ALWAYS runs (so the column is populated for every case);
    # closed-loop coupling to controllers is added in S4 via recovery_window_open.
    try:
        _recov_state = config_data.setdefault("_recovery_state", {
            "consecutive_in_range_bins": 0,
            "recovery_achieved_at_abs_h": None,
        })
        if _recov_state["recovery_achieved_at_abs_h"] is None:
            _outage_cfg = config_data.get("outage") or {}
            _outage_end_abs_h = ((int(_outage_cfg.get("injection_day", 1)) - 1) * 24.0
                                  + float(_outage_cfg.get("outage_start_hour", 0.0))
                                  + float(_outage_cfg.get("outage_duration_h", 0.0)))
            _thr = (config_data.get("recovery_thresholds") or {})
            _uf_max    = float(_thr.get("uf_max",         1.0))
            _rconn_min = float(_thr.get("r_conn_evt_min", 0.95))
            _tlr_max   = float(_thr.get("tlr_max",        1.0))
            _nvd_max   = float(_thr.get("nvd_delta_max",  0.03))
            _wt_max    = float(_thr.get("wt_max_h",       0.25))
            _bins_per_24h = _gf7.bins_per_day(time_step_minutes)  # gridfix7 (S27)
            def _safe(val, default):
                try:
                    v = float(val)
                    if math.isnan(v):
                        return default
                    return v
                except Exception:
                    return default
            _uf = 0.0; _rc = 1.0; _tlr = 0.0; _nvd = 0.0; _wt = 0.0
            # Aggregation: user-side (UF, R_Conn, WT) -> mean across districts;
            # grid-side (TLR, NVD_Δ) -> max across grid elements.
            for _tb in sorted(merged_day["time_bin"].unique()):
                _abs_h = (int(day) - 1) * 24.0 + float(_tb) * float(time_step_minutes) / 60.0
                if _abs_h < _outage_end_abs_h:
                    _recov_state["consecutive_in_range_bins"] = 0
                    continue
                _bin_rows = merged_day[merged_day["time_bin"] == _tb]
                _uf  = _safe(_bin_rows["uf"].mean()        if "uf" in _bin_rows.columns        else None, 0.0)
                _rc  = _safe(_bin_rows["r_conn"].mean()    if "r_conn" in _bin_rows.columns    else None, 1.0)
                _tlr = _safe(_bin_rows["tlr"].max()        if "tlr" in _bin_rows.columns       else None, 0.0)
                _nvd_col = ("nvd_delta" if "nvd_delta" in _bin_rows.columns
                            else ("nvd_abs" if "nvd_abs" in _bin_rows.columns else None))
                _nvd = _safe(_bin_rows[_nvd_col].abs().max() if _nvd_col else None, 0.0)
                _wt  = _safe(_bin_rows["wt_h"].mean()      if "wt_h" in _bin_rows.columns      else None, 0.0)
                _in_range = (
                    _uf  <= _uf_max  and
                    _rc  >= _rconn_min and
                    _tlr <= _tlr_max and
                    _nvd <= _nvd_max and
                    _wt  <= _wt_max
                )
                if _in_range:
                    _recov_state["consecutive_in_range_bins"] += 1
                    if _recov_state["consecutive_in_range_bins"] >= _bins_per_24h:
                        _recov_state["recovery_achieved_at_abs_h"] = float(_abs_h)
                        LOGGER.info("Recovery achieved at day %s bin %s (abs_h=%.2f) — all 5 indicators in range for %s bins (24 h)",
                                    day, int(_tb), _abs_h, _bins_per_24h)
                        break
                else:
                    _recov_state["consecutive_in_range_bins"] = 0
            LOGGER.info("Recovery detector EOD day=%s consecutive_bins=%s recovered_at=%s last_metrics=(uf=%.4f,rc=%.4f,tlr=%.4f,nvd=%.4f,wt=%.4f)",
                        day, _recov_state["consecutive_in_range_bins"],
                        _recov_state["recovery_achieved_at_abs_h"],
                        _uf, _rc, _tlr, _nvd, _wt)
    except Exception as _rexc:
        LOGGER.warning("Recovery detector failed at day %s: %s", day, _rexc)


def _prepare_runtime_config(config: dict | str | Path) -> dict:
    """gridfix7: the configuration loading, merging and validation path of a run (requirement B: dry_validate_config
    runs exactly this, without simulating). Order: base.yaml merge, execution mode, legacy recipe, sample size guard,
    runtime validation (S18, S27, S28 structure, S30), optional control, charging parameters merge with provenance
    (S17), access mode, network and power overrides."""
    config_data = _materialize_runtime_config(config)
    # gridfix26 check A9: the accepted ambient-load PF remains the base-load
    # reference; EV charging receives its separately documented near-unity PF.
    # Both resolved values are retained in the effective configuration.
    _power26 = config_data.setdefault("power", {})
    _power26.setdefault("base_power_factor", float(_power26.get("power_factor", 0.90)))
    _power26.setdefault("evse_power_factor", 0.99)
    # gridfix1 (audit ENGINE_AUDIT_DEV44_20261011, "legacy is the default mode"): dev44 fell back silently to
    # legacy_daily when simulation.execution_mode was absent (master.py:532), while base.yaml switches shedding and
    # relays on, which the legacy path handles with the stale shed gate and the previous day relay map. The mode must
    # now be written explicitly; legacy_daily runs only when a config names it. Checked before any work is done.
    _execution_mode_setting = (config_data.get("simulation") or {}).get("execution_mode")
    if _execution_mode_setting not in ("chronological", "legacy_daily"):
        raise ValueError(
            "simulation.execution_mode must be written explicitly as 'chronological' or 'legacy_daily' "
            f"(got {_execution_mode_setting!r}); gridfix1 removed the silent legacy_daily default"
        )
    _gf7.resolve_legacy(config_data)  # gridfix7 requirement A: simulation.legacy_reproduction / legacy_behaviour
    _enforce_sample_size_guard(config_data)
    _validate_runtime_config(config_data)
    validate_optional_control(config_data)
    # gridfix7 (check S17): dev44 to gridfix6 rebuilt charging_parameters as config/charging.yaml + the
    # charging_parameters_override block only, so a scenario's plain charging_parameters block was accepted and silently
    # discarded. The order is now config/charging.yaml < charging_parameters < charging_parameters_override, key by key,
    # and the source of every effective key is recorded (_gf7_charging_provenance, written to config_provenance.json).
    # Legacy (charging_merge_ignores_plain_block): the plain block is ignored, its keys listed as ignored.
    _base_charging = load_config(resolve_path("config/charging.yaml", project_root()))["charging"]
    _override = config_data.get("charging_parameters_override", {}) or {}
    _plain = config_data.get("charging_parameters") or {}
    from evcn.simulation.gridfix17 import check_types_against_defaults as _typed  # gridfix17: typed against charging.yaml
    _bad = ([f"charging_parameters.{x}" for x in _typed(_base_charging, _plain if isinstance(_plain, dict) else {})]
            + [f"charging_parameters_override.{x}" for x in _typed(_base_charging, _override if isinstance(_override, dict) else {})])
    if _bad:
        raise ValueError("gridfix17: charging parameters of the wrong type: " + "; ".join(_bad))
    config_data["charging_parameters"], config_data["_gf7_charging_provenance"] = _gf7.merge_charging_parameters(
        _base_charging, _plain, _override, ignore_plain=_gf7.legacy(config_data, "charging_merge_ignores_plain_block"),
        recursive=not _gf7.legacy(config_data, "charging_merge_shallow"))  # gridfix8 (S50)
    if (_gf7.legacy(config_data, "free_means_free_legacy")
            and str(config_data["charging_parameters"].get("causal_access_mode", "")).lower() == "free"):
        # gridfix7 requirement A: under the recipe 'free' runs the gridfix5 rule, so production configs reproduce
        config_data["charging_parameters"]["causal_access_mode"] = "free_legacy"
        config_data["_gf7_charging_provenance"]["source_by_key"]["causal_access_mode"] = "legacy_reproduction ('free' -> 'free_legacy')"
    _check_causal_access_mode(config_data)  # gridfix6 (check S16): no silent access rule in chronological runs
    # gridfix8 (check S33): every AC path uses min(EVSE, the car's AC limit); an explicit public_ac_onboard_cap: false
    # (the DC limit at AC chargers) is refused outside the legacy switch (no production config sets it false)
    if (config_data["charging_parameters"].get("public_ac_onboard_cap", True) is False
            and not _gf7.legacy(config_data, "ac_power_ignores_vehicle_limit")):
        raise ValueError("charging_parameters.public_ac_onboard_cap: false would charge AC chargers at the car's DC limit; "
                         "gridfix8 (S33) refuses it (legacy switch ac_power_ignores_vehicle_limit reproduces gridfix5)")
    _gf8_validate_decision_inputs(config_data)  # gridfix8 (S44)
    if not _gf7.legacy(config_data, "charging_merge_shallow"):
        _gf7.validate_effective_charging(config_data["charging_parameters"])  # gridfix8 (S50): complete nested blocks
    # gridfix8 (check S48): one effective rule set (trip_chain, fis_rules, queuing) materialized and hashed per
    # run; refused scenario keys fail here (also in the dry validation)
    from evcn import config_effective as _cfg_eff
    config_data["_gf8_effective_rules"] = _cfg_eff.materialize(
        config_data, legacy_unmaterialized=_gf7.legacy(config_data, "rule_files_unmaterialized"))
    # gridfix9 (check S55): every boolean switch must be a real boolean (the string "false" was truthy); checked
    # after the rule set is materialized so the effective queuing rules are covered too
    from evcn.simulation import gridfix9 as _gf9
    config_data["_gf9_boolean_settings_checked"] = _gf9.validate_boolean_settings(config_data)
    # gridfix10 (check S57, S59): every mapping setting is a mapping, every boolean switch (including the nested
    # exact_road_access ones) a real boolean, exact_road_access complete and typed, the gridfix6-9 numbers finite; the
    # authoritative schema is gridfix10.BOOLEAN_SETTINGS / MAPPING_SETTINGS (an AST sweep test keeps it complete)
    from evcn.simulation import gridfix10 as _gf10
    config_data["_gf10_settings_checked"] = _gf10.validate_settings(config_data)

    # scenario YAML can override selected `network` keys (length_scale etc.)
    # via a `network_override` block. The override applies in-process only, and forces a
    # separate network cache directory keyed on `force_rebuild_cache_key` so the default
    # 2.5x cache is never contaminated. Safe to leave absent (backward-compat).
    _net_override = config_data.get("network_override", {})
    if _net_override:
        _cache_key = str(_net_override.get("force_rebuild_cache_key", "override"))
        # Mitigation M1/M3/M4: optional per-district charger count override. If present,
        # merge into network.fixed_chargers_by_district BEFORE building the network.
        _chg_override = _net_override.get("fixed_chargers_by_district_override") or {}
        _base_chargers = dict(config_data["network"].get("fixed_chargers_by_district", {}))
        if _chg_override:
            _base_chargers.update({str(k): int(v) for k, v in _chg_override.items()})
            LOGGER.info("Mitigation charger override: %s -> %s",
                        dict(config_data["network"].get("fixed_chargers_by_district", {})),
                        _base_chargers)
        config_data["network"] = {
            **config_data["network"],
            **{k: v for k, v in _net_override.items() if k not in ("force_rebuild_cache_key", "fixed_chargers_by_district_override")},
            "fixed_chargers_by_district": _base_chargers,
            "cache_dir": f"data/network_cache_{_cache_key}",
        }
        LOGGER.info(
            "plumbing: network_override applied keys=%s, cache_dir=%s",
            [k for k in _net_override if k not in ("force_rebuild_cache_key", "fixed_chargers_by_district_override")],
            config_data["network"]["cache_dir"],
        )

    # Mitigation M1/M2/M4: generator scale factor (raises 280 MW → 320 MW when factor ≈ 1.143).
    _pwr_override = config_data.get("power_override") or {}
    if _pwr_override.get("generator_scale_factor"):
        _sf = float(_pwr_override["generator_scale_factor"])
        _scaled = deepcopy(config_data["power"])
        for g in _scaled["generators"]:
            g["p_mw"] = float(g["p_mw"]) * _sf
        config_data["power"] = _scaled
        _new_total = sum(float(g["p_mw"]) for g in _scaled["generators"])
        LOGGER.info("Mitigation gen-scale: factor=%.4f  new_total=%.1f MW", _sf, _new_total)
    return config_data


# gridfix7 (S21, S30): keys present in production configs that the engine does not use; recorded, never an error
DOCUMENTED_UNUSED_KEYS = {
    "simulation.processes": "S30: the chronological engine runs in one process (one shared event runtime); the key is "
                            "not read. Values other than 1 are refused in chronological mode.",
    "charging_parameters.home_charging_trigger_soc_percent": "S21: the per-agent trigger (population file, "
        "agent_overrides.home_charging_trigger_soc_percent) is used; this charging key is not read. Removed from "
        "config/charging.yaml in gridfix7.",
    "outage_behaviour.rebound_window_h": "S21: the post-outage window is the elevated window (elevated_window_* keys); "
                                         "this key is not read. Removed from config/base.yaml in gridfix7.",
    "mcs.day_start_soc_distribution.distribution": "S21 addendum: not read (only low_percent/high_percent, legacy_daily reset)",
    "mcs.day_start_soc_distribution.mean_percent": "S21 addendum: not read (only low_percent/high_percent, legacy_daily reset)",
    "mcs.day_start_soc_distribution.stddev_percent": "S21 addendum: not read (only low_percent/high_percent, legacy_daily reset)",
    "fis_27rule_override.cost_normalization": "S18: refused; charging_parameters.public_cost_normalization is the one "
                                              "normalisation of the public tariff",
    "charging_parameters.realistic_cv_tail": "gridfix24 (vehicles): superseded by the per model DC curves "
        "(evcn.charging.dc_curves), which apply to every public DC session; not read. Removed from config/charging.yaml; "
        "still validated as a boolean so a string value is refused.",
    "charging_parameters.cv_tail_power_frac": "gridfix24 (vehicles): superseded by the per model DC curves; not read.",
}

# gridfix7 (S21): keys consumed while preparing the configuration (merged, copied into another block or used to build
# file paths), not read again by the simulation itself
CONSUMED_IN_PREPARATION = ("charging_parameters_override", "network_override", "power_override", "simulation.execution_mode",
                           "simulation.legacy_reproduction", "simulation.legacy_behaviour", "scenario_id", "seed",
                           "results_dir", "run_mode", "population_sample_size", "allow_small_sample", "fleet_multiplier",
                           "scale_sample_to_population", "scale_power_loads", "berlin_expected_population_size",
                           "surrogate_target_population_size", "surrogate_scale_factor", "surrogate_design",
                           "simulation.num_days", "simulation.time_step_minutes", "simulation.warmup_days")


def _gf8_validate_decision_inputs(config_data: dict) -> None:
    """gridfix8 (check S44): settings whose faults the decision handlers used to swallow are validated before the run.
    outage_behaviour.emergency_night_charging (absent from every production config): enabled bool; trigger_soc_percent in
    [0, 100]; probability_no_home_charging / probability_with_home_charging in [0, 1]; hours two numbers lo < hi."""
    # gridfix9 (check S52): the optional mobile recovery charge: target in [0, 100], powers positive
    _cp = config_data.get("charging_parameters") or {}
    if _cp.get("recovery_charge_target_soc_percent") is not None:
        from evcn.simulation.agent_day import _gf9_validate_recovery_target
        _gf9_validate_recovery_target(_cp["recovery_charge_target_soc_percent"])
    for _k in ("recovery_charge_power_kw", "recovery_charge_site_limit_kw"):
        from evcn.simulation import gridfix17 as _g17  # gridfix17 (S70)
        if _cp.get(_k) is not None and _g17.parse(_cp[_k], _g17.Field("power", positive=True))[1]:
            raise ValueError(f"charging_parameters.{_k} must be a finite positive number (got {_cp[_k]!r})")  # gridfix10 (S59)
    enc = ((config_data.get("outage_behaviour") or {}).get("emergency_night_charging"))
    if enc is None:
        return
    if not isinstance(enc, dict):
        raise ValueError("outage_behaviour.emergency_night_charging must be a mapping")
    if "enabled" in enc and not isinstance(enc["enabled"], bool):
        raise ValueError("outage_behaviour.emergency_night_charging.enabled must be true or false")
    def _num(key, lo, hi):
        if key in enc:
            from evcn.simulation import gridfix17 as _g17  # gridfix17 (S70): the typed field schema
            if _g17.parse(enc[key], _g17.Field("number"))[1]:
                raise ValueError(f"outage_behaviour.emergency_night_charging.{key} must be a number (got {enc[key]!r})")
            v = float(enc[key])
            if not (math.isfinite(v) and lo <= v <= hi):
                raise ValueError(f"outage_behaviour.emergency_night_charging.{key} must be in [{lo}, {hi}] (got {enc[key]!r})")
    _num("trigger_soc_percent", 0.0, 100.0)
    _num("probability_no_home_charging", 0.0, 1.0)
    _num("probability_with_home_charging", 0.0, 1.0)
    if "hours" in enc:
        h = enc["hours"]
        from evcn.simulation import gridfix17 as _g17  # gridfix17 (S70)
        if not (isinstance(h, (list, tuple)) and len(h) == 2 and all(_g17.parse(x, _g17.Field("number"))[1] is None for x in h)
                and float(h[0]) < float(h[1])):
            raise ValueError(f"outage_behaviour.emergency_night_charging.hours must be [lo, hi] with lo < hi (got {h!r})")


def _district_ids_for_validation(config_data: dict) -> list[int]:
    """gridfix7 (S28): district ids of the active network without building it (RBTS: network.districts; Berlin: the
    district ids of the configured cache's node file)."""
    net = config_data.get("network") or {}
    if str(net.get("source", "")) == "berlin":
        nodes = resolve_path(net.get("cache_dir", "data/network_cache_berlin"), project_root()) / "district_nodes.csv"
        return sorted({int(x) for x in pd.read_csv(nodes, usecols=["district_id"])["district_id"]})
    return sorted(int(k) for k in (net.get("districts") or {}))


def dry_validate_config(config: dict | str | Path, *, network_cache: bool = True) -> dict:
    """gridfix7 requirement B: run the configuration loading, merging and validation path of a run (no network, no
    population, no simulation) and return the effective charging parameters, their sources, the legacy switches, the
    outage membership check and the network cache verdict (S26, read only)."""
    config_data = _prepare_runtime_config(config)
    _gf7.validate_outage_membership(config_data, _district_ids_for_validation(config_data))
    from evcn.network.build_network import network_cache_verdict
    return {"effective_charging_parameters": config_data["charging_parameters"],
            "charging_provenance": config_data["_gf7_charging_provenance"],
            "legacy_behaviour": config_data["_gf7_legacy"],
            "execution_mode": config_data["simulation"]["execution_mode"],
            "network_cache": (network_cache_verdict(config_data) if network_cache else None),
            "network": config_data.get("network")}


def _materialize_runtime_config(config: dict | str | Path) -> dict:
    runtime_config = load_config_like(config)
    # Always merge scenario config over base to preserve required nested keys
    # when scenarios provide partial overrides (e.g., network.bpr only).
    base_cfg = load_config(resolve_path("config/base.yaml", project_root()))
    # gridfix17 (S70, S71): the typed schema of the configuration is the engine default it overrides: a scenario value
    # must have the default's type class (bool / number / string / mapping / list); refused before any coercion
    from evcn.simulation.gridfix17 import check_types_against_defaults as _typed
    _bad = _typed(base_cfg, runtime_config)
    if _bad:
        raise ValueError("gridfix17: configuration values of the wrong type: " + "; ".join(_bad))
    runtime_config = merge_dicts(base_cfg, runtime_config)
    runtime_config.setdefault("scenario_id", "ad_hoc")
    runtime_config.setdefault("seed", int(runtime_config.get("metadata", {}).get("seed", 42)))
    runtime_config.setdefault("results_dir", "data/results")
    # gridfix24 (vehicles): the default population is the curve-engine six district file (DC column = the car's peak)
    runtime_config.setdefault("population_cache", "data/population_cache/population_35k_seed42_vehicles_v2_curve.csv")
    runtime_config.setdefault("outage", {"enabled": False, "outage_districts": []})
    runtime_config.setdefault(
        "charging_policy",
        {"phase": "phase2", "partial_charge_alpha": 1.0, "hierarchy_enabled": True},
    )
    runtime_config.setdefault(
        "simulation",
        {"num_days": 14, "warmup_days": 3, "time_step_minutes": 30, "processes": 1},
    )
    runtime_config.setdefault(
        "observability",
        {
            "emit_agent_timestep_states": False,
            "agent_timestep_state_compression": "gzip",
        },
    )
    return runtime_config

def _enforce_sample_size_guard(config_data: dict) -> None:
    """hard guard on run_mode vs population_sample_size.

    This is an immutable threshold (SELF_HEAL_PROTOCOL §3.1). It must refuse
    mis-configured production runs. Anti-fabrication hook: diagnose_gate.py
    MUST NOT soften it during retries.
    """
    run_mode = str(config_data.get("run_mode", "production"))
    config_sample = int(config_data.get("population_sample_size", 0))
    fleet_mult = float(config_data.get("fleet_multiplier", 1.0))
    expected_production = int(round(fleet_mult * PUBLICATION_SAMPLE_SIZE))
    is_berlin = str(config_data.get("case_study", config_data.get("network", {}).get("source", ""))).lower() == "berlin"
    if is_berlin and run_mode == "production":
        expected_production = int(config_data.get("berlin_expected_population_size", 0))
        if expected_production <= 0:
            raise ValueError("Berlin production requires an explicit positive berlin_expected_population_size from the input population manifest.")
    scale_flag = bool(config_data.get("scale_sample_to_population", False))

    if run_mode == "production":
        if scale_flag:
            raise ValueError(
                "production runs must use true full fleet "
                "(scale_sample_to_population: false). Sample scaling is a "
                "smoke-mode affordance only."
            )
        if config_sample != expected_production:
            raise ValueError(
                f"production population_sample_size={config_sample} does not match "
                f"true-fleet target {expected_production}. Set population_sample_size: {expected_production} "
                f"in the scenario YAML, or switch to run_mode: smoke for iteration."
            )
    elif run_mode == "smoke":
        if config_sample < SMOKE_FLOOR and not bool(config_data.get("allow_small_sample", False)):
            raise ValueError(
                f"smoke sample {config_sample} is below floor {SMOKE_FLOOR}. "
                f"Set allow_small_sample: true to override (debug only)."
            )
    elif run_mode == "surrogate":
        target = int(config_data.get("surrogate_target_population_size", 0))
        factor = float(config_data.get("surrogate_scale_factor", 0.0))
        if config_sample <= 0 or target <= config_sample:
            raise ValueError(
                "surrogate runs require a positive population_sample_size and a larger "
                "surrogate_target_population_size"
            )
        expected_factor = float(target) / float(config_sample)
        if not math.isclose(factor, expected_factor, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"surrogate_scale_factor={factor} does not equal target/sample={expected_factor}"
            )
        if not scale_flag or not bool(config_data.get("scale_power_loads", False)):
            raise ValueError(
                "surrogate runs require scale_sample_to_population=true and scale_power_loads=true"
            )
        if not math.isclose(fleet_mult, 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                "surrogate runs require fleet_multiplier=1.0; the explicit surrogate factor is authoritative"
            )
    else:
        raise ValueError(
            f"unknown run_mode={run_mode!r}; expected 'production', 'smoke' or 'surrogate'."
        )

def _validate_runtime_config(config_data: dict) -> None:
    simulation_cfg = config_data.get("simulation", {})
    outage_cfg = config_data.get("outage", {})
    power_cfg = config_data.get("power", {})
    electrical_mode = str(power_cfg.get("electrical_formulation_mode", "corrected"))
    if electrical_mode not in {"corrected", "historical_high_response"}:
        raise ValueError(
            "power.electrical_formulation_mode must be 'corrected' or "
            "'historical_high_response'"
        )
    if electrical_mode == "historical_high_response":
        required_historical = {
            "district_disconnection_mode": "remove_bus",
            "dispatch_basis": "total_load",
        }
        mismatched = [
            f"power.{key}={power_cfg.get(key)!r}, expected {expected!r}"
            for key, expected in required_historical.items()
            if power_cfg.get(key) != expected
        ]
        if not math.isclose(float(power_cfg.get("evse_power_factor", 0.0)), 0.90, abs_tol=1e-12):
            mismatched.append(
                f"power.evse_power_factor={power_cfg.get('evse_power_factor')!r}, expected 0.9"
            )
        if mismatched:
            raise ValueError(
                "historical_high_response is an exact audit profile: " + "; ".join(mismatched)
            )
    _pf_values = {
        "base_power_factor": power_cfg.get("base_power_factor", power_cfg.get("power_factor", 0.90)),
        "evse_power_factor": power_cfg.get("evse_power_factor", 0.99),
    }
    for _pf_key, _raw_pf_value in _pf_values.items():
        _pf_value = float(_raw_pf_value)
        if not math.isfinite(_pf_value) or not (0.0 < _pf_value <= 1.0):
            raise ValueError(f"power.{_pf_key} must be finite and in (0, 1]")
    # gridfix16 (check S68): the time grid and outage numbers go through the shared finite-number parser first (the int()
    # below raised OverflowError on an infinite num_days instead of refusing the setting)
    _gf7.validate_time_grid(config_data)
    _gf7.validate_outage_structure(config_data)
    num_days = int(simulation_cfg.get("num_days", 0))
    injection_day = int(outage_cfg.get("injection_day", 0))
    if bool(outage_cfg.get("enabled", False)) and num_days < injection_day:
        raise ValueError(
            f"Scenario {config_data.get('scenario_id', 'unknown')} simulates only {num_days} day(s) "
            f"but the outage starts on day {injection_day}; this run would never reach the outage."
        )
    # gridfix7 (check S27): a time step that does not partition the day gave 28 bins in master and 29 in the
    # chronological grid (50 min), and a warm-up at or beyond the horizon left no headline day; both are refused.
    _gf7.validate_time_grid(config_data)
    # gridfix7 (check S28): an enabled outage must have a positive duration, a day within the horizon, a start
    # in [0, 24) and a non-empty set of unique districts; membership in the active network is checked once the network
    # is known (_gf7.validate_outage_membership, also in dry_validate_config).
    _gf7.validate_outage_structure(config_data)
    # gridfix7 (check S30): simulation.processes is not read by the chronological engine (one shared event runtime). Every
    # production config carries processes: 1, so 1 (or absent) is accepted and recorded as unused in
    # config_provenance.json; any other value would promise parallel execution that does not happen and is refused.
    if str(simulation_cfg.get("execution_mode")) == "chronological" and simulation_cfg.get("processes", 1) not in (1, None):
        raise ValueError("simulation.processes is not used by the chronological engine (one shared event runtime); "
                         f"remove it or set it to 1 (got {simulation_cfg.get('processes')!r})")
    # gridfix7 (check S18): fis_27rule_override.cost_normalization was accepted but no chronological decision
    # read it; the public tariff is normalised by charging_parameters.public_cost_normalization only. Refused.
    if "cost_normalization" in (config_data.get("fis_27rule_override") or {}):
        raise ValueError("fis_27rule_override.cost_normalization has no effect on decisions and is refused (gridfix7, S18); "
                         "the one normalisation of the public tariff is charging_parameters.public_cost_normalization "
                         "(min_eur_per_kwh, max_eur_per_kwh)")
    if bool(config_data.get("scale_sample_to_population", False)) and "scale_power_loads" not in config_data:
        config_data["scale_power_loads"] = True
        LOGGER.warning(
            "scale_sample_to_population=True without an explicit scale_power_loads value; defaulting scale_power_loads=True."
        )
    elif bool(config_data.get("scale_sample_to_population", False)) and not bool(config_data.get("scale_power_loads", False)):
        LOGGER.warning(
            "scale_sample_to_population=True with scale_power_loads=False will understate grid impacts and can invalidate NVD comparisons."
        )

def _load_population_frame(config_data: dict, seed: int, allowed_districts=None, node_districts=None) -> tuple[pd.DataFrame, int]:
    population_path = resolve_path(config_data["population_cache"], project_root())
    if _gf7.legacy(config_data, "population_unvalidated_truthiness"):
        population_df = pd.read_csv(population_path)
        config_data["_gf8_population"] = {"validated": False, "legacy_switch": "population_unvalidated_truthiness"}
    else:
        # gridfix8 (check S31): every core load is normalised and validated against the one canonical schema
        # (evcn.agents.population_schema, also used by the dashboard validator): occupation aliases mapped, strict
        # booleans, ranges, identifiers and districts of the active network. A file that breaks a rule is refused
        # (ValueError listing every broken rule). dev44 to gridfix7 read the CSV without validation.
        from evcn.agents.population_schema import load_population
        population_df, _pop_res = load_population(population_path, allowed_districts=allowed_districts,
                                                  node_districts=node_districts)
        config_data["_gf8_population"] = {"validated": True, "schema": "evcn.agents.population_schema",
                                          "rows": int(len(population_df)), "summary": _pop_res.summary,
                                          "warnings": list(_pop_res.warnings)}
    original_population_size = len(population_df)
    sample_size = config_data.get("population_sample_size")
    fleet_multiplier = float(config_data.get("fleet_multiplier", 1.0))
    if _gf7.legacy(config_data, "fleet_multiplier_applied_twice"):
        if sample_size is None or int(sample_size) >= len(population_df):
            sampled = population_df.sort_values("agent_id").reset_index(drop=True)
        else:
            sampled = population_df.sample(n=int(sample_size), random_state=seed).sort_values("agent_id").reset_index(drop=True)
        if not math.isclose(fleet_multiplier, 1.0, abs_tol=1e-12):
            scaled_size = max(1, int(round(len(sampled) * fleet_multiplier)))
            sampled = sampled.sample(n=scaled_size, replace=fleet_multiplier > 1.0, random_state=seed).reset_index(drop=True)
            sampled["agent_id"] = np.arange(1, len(sampled) + 1, dtype=int)
        config_data["_gf8_fleet"] = {"rule": "legacy fleet_multiplier_applied_twice", "source_rows": int(original_population_size),
                                     "population_sample_size": sample_size, "fleet_multiplier": fleet_multiplier,
                                     "realized_fleet": int(len(sampled))}
        return sampled, original_population_size
    # gridfix8 (check S32): the fleet scaling is applied exactly once. population_sample_size, when given, IS
    # the fleet (the production guard _enforce_sample_size_guard already requires population_sample_size =
    # round(fleet_multiplier x 35,000), so the multiplier is inside it); without it the fleet is
    # round(fleet_multiplier x rows of the file). dev44 to gridfix7 sampled population_sample_size rows and then
    # multiplied that sample by fleet_multiplier again (a half fleet became a quarter fleet). A fleet larger than the
    # file is drawn with replacement and renumbered 1..n (as before for multipliers above one); a sample size above
    # the file size without a multiplier above one is refused (it was truncated silently to the file).
    n_rows = len(population_df)
    if sample_size is not None:
        target = int(sample_size)
        rule = "population_sample_size is the fleet (fleet_multiplier already included)"
    else:
        target = max(1, int(round(n_rows * fleet_multiplier)))
        rule = "fleet = round(fleet_multiplier x rows of the population file)"
    if target <= 0:
        raise ValueError(f"population_sample_size must be positive (got {sample_size!r})")
    if target == n_rows:
        sampled = population_df.sort_values("agent_id").reset_index(drop=True)
    elif target < n_rows:
        sampled = population_df.sample(n=target, random_state=seed).sort_values("agent_id").reset_index(drop=True)
    else:
        if not fleet_multiplier > 1.0 + 1e-12:
            raise ValueError(f"population_sample_size={target} exceeds the {n_rows} rows of {population_path}; a larger "
                             f"fleet needs fleet_multiplier > 1 (drawn with replacement)")
        base = population_df.sort_values("agent_id").reset_index(drop=True)
        sampled = base.sample(n=target, replace=True, random_state=seed).reset_index(drop=True)
        sampled["agent_id"] = np.arange(1, len(sampled) + 1, dtype=int)
    config_data["_gf8_fleet"] = {"rule": rule, "source_rows": int(n_rows), "population_sample_size": sample_size,
                                 "fleet_multiplier": fleet_multiplier, "realized_fleet": int(len(sampled))}
    return sampled, original_population_size

def _gf24_vehicle_table_hashes() -> dict:
    from evcn.charging import dc_curves as _dcc
    return _dcc.file_sha256()


def _gf24_check_population_vehicles(states: list, config_data: dict) -> None:
    """gridfix24 (vehicles): before a run, every agent's vehicle_model must have a DC curve and a model row
    (evcn.charging.dc_curves), and its max_charge_power_dc_kw must be the model's DC peak (dc_peak_kw of
    data/sources/ev_models_v2.csv, within 0.5 kW): the curve engine reads the population DC column as the car's peak (the
    cap of min(usable charger power, curve, peak)). A file that breaks either rule is refused (ValueError naming the
    models): the original populations (Porsche Taycan; class DC values 50 / 150 / 270 kW) and the approved
    population_v2_vehicles files (DC = the 10 to 80 % average the flat gridfix22 rule needed) belong to the gridfix22
    rule; the curve-engine files are data/population_cache/*_vehicles_v2_curve.csv. Agents whose DC power the run
    overrides (charging_policy.legacy_uniform_charge_power_kw, dc_curve False) skip the peak rule."""
    from collections import Counter
    from evcn.charging import dc_curves as _dcc
    known = _dcc.known_models()
    unknown = Counter(str(s.vehicle_model) for s in states if str(s.vehicle_model) not in known)
    if unknown:
        raise ValueError(f"gridfix24: vehicle models without a DC charging curve / model row: "
                         f"{dict(unknown)} (known: {sorted(known)}); use a *_vehicles_v2_curve.csv population")
    wrong = Counter(str(s.vehicle_model) for s in states if bool(getattr(s, "dc_curve", True))
                    and abs(float(s.max_charge_power_dc_kw) - _dcc.dc_peak_kw(s.vehicle_model)) > 0.5)
    if wrong:
        raise ValueError(f"gridfix24: max_charge_power_dc_kw is not the model's DC peak (ev_models_v2.csv dc_peak_kw) for "
                         f"{dict(wrong)}; the curve engine needs the peak in that column (a *_vehicles_v2_curve.csv population)")
    config_data["_gf24_vehicles"] = {
        "rule": "public DC: min(usable charger power, model DC curve, car DC peak); usable = 45 kW at a nominal 50 kW "
                "charger, else the nameplate; curve power battery side, grid power = energy / (duration x charge_efficiency)",
        "agents": len(states), "agents_dc_curve": int(sum(1 for s in states if bool(getattr(s, "dc_curve", True)))),
        "models": dict(sorted(Counter(str(s.vehicle_model) for s in states).items())),
        "tables_sha256": _dcc.file_sha256()}


def _build_agent_states(population_df: pd.DataFrame, config_data: dict) -> list[EVAgentState]:
    policy = config_data.get("charging_policy", {})
    legacy_battery = policy.get("legacy_uniform_battery_kwh")
    legacy_power = policy.get("legacy_uniform_charge_power_kw")
    _strict = not _gf7.legacy(config_data, "population_unvalidated_truthiness")  # gridfix8 (S31)
    states = [
        EVAgentState.from_record(
            row,
            legacy_uniform_battery_kwh=legacy_battery,
            legacy_uniform_dc_power_kw=legacy_power,
            strict=_strict,
        )
        for _, row in population_df.iterrows()
    ]
    _gf24_check_population_vehicles(states, config_data)  # gridfix24 (vehicles): every car has its curve and its peak
    if "home_access_uniform" in config_data:
        rng = np.random.default_rng(int(config_data["seed"]))
        home_access = float(config_data["home_access_uniform"])
        for state in states:
            state.has_home_charging = bool(rng.random() < home_access)
    if "work_access_uniform" in config_data:
        rng_w = np.random.default_rng(int(config_data["seed"]) + 17389)
        work_access = float(config_data["work_access_uniform"])
        for state in states:
            state.has_work_charging = bool(rng_w.random() < work_access)
    # per-scenario override of home-charging trigger distribution.
    # `agent_overrides.home_charging_trigger_soc_percent` may be a scalar
    # (constant for all agents) or a dict {mean, std, min, max} (truncnorm
    # sampled per agent at scenario load time). Without this knob the runtime
    # falls back to whatever is in the population cache (all-70 % in P1, see
    # CHARGING_LOGIC_AUDIT §7).
    overrides = config_data.get("agent_overrides", {})
    trigger_spec = overrides.get("home_charging_trigger_soc_percent")
    if trigger_spec is not None:
        if isinstance(trigger_spec, (int, float)):
            for state in states:
                state.home_charging_trigger_soc_percent = float(trigger_spec)
        elif isinstance(trigger_spec, dict):
            rng = np.random.default_rng(int(config_data["seed"]) + 7919)
            mean = float(trigger_spec.get("mean", 50.0))
            std = float(trigger_spec.get("std", 8.0))
            lo = float(trigger_spec.get("min", 30.0))
            hi = float(trigger_spec.get("max", 70.0))
            for state in states:
                # Simple rejection sampling for truncated normal — N is small (≤ 35k).
                while True:
                    candidate = float(rng.normal(mean, std))
                    if lo <= candidate <= hi:
                        state.home_charging_trigger_soc_percent = candidate
                        break
    return states

def _build_station_inventory(stations_df: pd.DataFrame, config_data: dict, seed: int) -> pd.DataFrame:
    # gridfix7 (check S19): the inventory is built from the materialized configuration (effective charging_parameters:
    # tariff_source and public_dc_share_by_power_kw), and the file actually opened is recorded
    # (config_data['_gf7_tariff_source_opened'], hashed in run_metadata.json). dev44 to gridfix6 reloaded the base
    # config/charging.yaml here, so a scenario's tariff_source was ignored while the metadata hashed it. Legacy switch
    # station_inventory_from_base_yaml restores that. Every production config names the base tariff file.
    _legacy_inv = _gf7.legacy(config_data, "station_inventory_from_base_yaml")
    if _legacy_inv:
        charging_cfg = load_config(resolve_path("config/charging.yaml", project_root()))["charging"]
    else:
        charging_cfg = config_data["charging_parameters"]
    _tariff_path = resolve_path(charging_cfg["tariff_source"], project_root())
    tariff_df = pd.read_csv(_tariff_path, comment="#")
    config_data["_gf7_tariff_source_opened"] = str(_tariff_path)
    tariff_lookup = dict(zip(tariff_df["charger_type"], tariff_df["tariff_eur_per_kwh"]))
    if not _legacy_inv:
        tariff_lookup = _StrictTariffs(tariff_lookup, str(_tariff_path))
    # scenario YAML can override the DC charger-power mix via
    # charging_parameters_override.public_dc_share_by_power_kw. Without this,
    # the override would be silently ignored at inventory-build time because
    # the charging.yaml cache is read directly here.
    _shares_src = (
        (config_data.get("charging_parameters_override", {}).get("public_dc_share_by_power_kw")
         or charging_cfg["public_dc_share_by_power_kw"]) if _legacy_inv
        else charging_cfg["public_dc_share_by_power_kw"]
    )
    shares = {
        int(power_kw): float(share)
        for power_kw, share in _shares_src.items()
    }
    sorted_powers = sorted(shares)
    records = stations_df.sort_values("station_id").to_dict("records")
    if str(config_data.get("network", {}).get("source", "")) == "berlin":
        if "power_kw" not in stations_df or (stations_df["power_kw"] <= 0).any():
            raise ValueError("Berlin stations require recorded positive power_kw values")
        return pd.DataFrame([{**row, "power_kw": float(row["power_kw"]), "tariff_eur_per_kwh": _tariff_for_station_power(float(row["power_kw"]), row, tariff_lookup)} for row in records])
    if str(config_data.get("run_mode", "")) == "surrogate":
        if "power_kw" not in stations_df or (
            pd.to_numeric(stations_df["power_kw"], errors="coerce") <= 0
        ).any():
            raise ValueError("surrogate station rows require explicit positive power_kw values")
        allowed = set(sorted_powers)
        observed = {int(float(row["power_kw"])) for row in records}
        if not observed.issubset(allowed):
            raise ValueError(
                f"surrogate station powers {sorted(observed)} are not in configured powers {sorted(allowed)}"
            )
        return pd.DataFrame([
            {
                **row,
                "power_kw": int(float(row["power_kw"])),
                "tariff_eur_per_kwh": float(
                    tariff_lookup[f"public_dc_{int(float(row['power_kw']))}kw"]
                ),
            }
            for row in records
        ]).sort_values("station_id").reset_index(drop=True)
    assignment = _assign_station_power_classes(len(records), shares, seed)
    rows = []
    for row, power_kw in zip(records, assignment):
        rows.append(
            {
                **row,
                "power_kw": int(power_kw),
                "tariff_eur_per_kwh": float(tariff_lookup[f"public_dc_{int(power_kw)}kw"]),
            }
        )
    return pd.DataFrame(rows).sort_values("station_id").reset_index(drop=True)

def _assign_station_power_classes(num_stations: int, shares: dict[int, float], seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    ordered_powers = sorted(shares)
    counts = {}
    remaining = num_stations
    for power_kw in ordered_powers[:-1]:
        counts[power_kw] = int(round(num_stations * shares[power_kw]))
        remaining -= counts[power_kw]
    counts[ordered_powers[-1]] = remaining
    assignments = []
    for power_kw in ordered_powers:
        assignments.extend([int(power_kw)] * int(counts[power_kw]))
    rng.shuffle(assignments)
    return assignments

def _group_station_inventory_by_node(station_inventory: pd.DataFrame) -> dict[int, list[dict]]:
    grouped = {}
    for node, group in station_inventory.groupby("node", sort=True):
        grouped[int(node)] = group.sort_values("station_id").to_dict("records")
    return grouped

def _build_initial_node_queue_view(station_inventory_by_node: dict[int, list[dict]]) -> dict[int, StationQueue]:
    node_queue_view = {}
    for node_id, stations in station_inventory_by_node.items():
        total_chargers = sum(int(station["num_chargers"]) for station in stations)
        node_queue_view[int(node_id)] = StationQueue(
            station_id=int(node_id),
            node_id=int(node_id),
            num_chargers=int(total_chargers),
            arrival_rate_per_h=0.0,
            service_rate_per_h=1.0,
        )
    return node_queue_view

def _accumulate_interval_counts(
    events: list[dict],
    district_counts: dict[int, list[float]],
    time_step_minutes: int,
    point_events: bool = False,
    weight: float = 1.0,
) -> None:
    for event in events:
        district_id = int(event["district_id"])
        target = district_counts[district_id]
        n_bins = len(target)
        if point_events:
            time_bin = hour_to_time_bin(float(event["time_h"]), time_step_minutes)
            if 0 <= time_bin < n_bins:
                target[time_bin] += float(weight)
            continue
        for time_bin, overlap_fraction in _iter_bin_overlap_fractions(
            start_time_h=float(event["start_time_h"]),
            end_time_h=float(event["end_time_h"]),
            time_step_minutes=int(time_step_minutes),
        ):
            # 2026-05-18: with the cross-midnight charge fix a
            # session can legitimately end after hour 24.0. This day-
            # decomposed accumulator only holds `time_bins_per_day` bins;
            # the in-day portion (time_bin < n_bins) is counted here, the
            # post-midnight tail is intentionally NOT carried into this
            # independent day's per-bin arrays (same philosophy as the
            # existing retroactive overnight_home_charge; energy/SoC is
            # already fully credited in agent_day). See OPTION1_DESIGN.md.
            if 0 <= time_bin < n_bins:
                target[time_bin] += float(weight) * float(overlap_fraction)

def _accumulate_movement_counts(
    movement_events: list[dict],
    drive_counts: dict[int, list[float]],
    time_step_minutes: int,
    weight: float = 1.0,
) -> None:
    for event in movement_events:
        district_id = int(event["destination_district"])
        target = drive_counts[district_id]
        n_bins = len(target)
        for time_bin, overlap_fraction in _iter_bin_overlap_fractions(
            start_time_h=float(event["start_time_h"]),
            end_time_h=float(event["end_time_h"]),
            time_step_minutes=int(time_step_minutes),
        ):
            # 2026-05-18: bound to the day horizon (see
            # _accumulate_interval_counts / OPTION1_DESIGN.md).
            if 0 <= time_bin < n_bins:
                target[time_bin] += float(weight) * float(overlap_fraction)

def _accumulate_charge_loads(
    charging_events: list[dict],
    district_charge_load_mw: dict[int, list[float]],
    time_step_minutes: int,
    weight: float = 1.0,
) -> None:
    for event in charging_events:
        district_id = int(event["district_id"])
        target = district_charge_load_mw[district_id]
        n_bins = len(target)
        for time_bin, overlap_fraction in _iter_bin_overlap_fractions(
            start_time_h=float(event["start_time_h"]),
            end_time_h=float(event["end_time_h"]),
            time_step_minutes=int(time_step_minutes),
        ):
            # 2026-05-18: bound grid charge-load accounting to the
            # day horizon; post-midnight tail not carried into this
            # independent day's power flow (see OPTION1_DESIGN.md §45-53).
            if not (0 <= time_bin < n_bins):
                continue
            target[time_bin] += (
                float(weight)
                * float(event["grid_power_kw"] if "grid_power_kw" in event else event["power_kw"])
                / 1000.0
                * float(overlap_fraction)
            )

def _public_carryover_tail_event(event: dict, next_day: int) -> dict | None:
    """Return the next-day public charging tail when a session crosses midnight."""
    if event.get("location_kind") != "public" or event.get("station_id") is None:
        return None
    try:
        end_time_h = float(event.get("end_time_h", 0.0))
    except (TypeError, ValueError):
        return None
    tail_end_h = end_time_h - 24.0
    if tail_end_h <= 1e-9:
        return None
    tail = dict(event)
    tail["day"] = int(next_day)
    tail["requested_start_time_h"] = -1.0
    tail["service_start_time_h"] = 0.0
    tail["start_time_h"] = 0.0
    tail["end_time_h"] = float(tail_end_h)
    tail["queue_wait_h"] = 0.0
    tail["available_charge_window_h"] = float(tail_end_h)
    tail["carryover_from_previous_day"] = True
    tail["carried_from_day"] = int(event.get("day", int(next_day) - 1))
    return tail


def _enforce_public_station_capacity_schedule(
    charging_events: list[dict],
    deferred_events: list[dict],
    station_inventory: pd.DataFrame,
    charging_cfg: dict,
    distance_lookup: dict | None = None,        # FIX C v2: reachability gate
    travel_time_lookup: dict | None = None,
    agent_capacity_by_id: dict | None = None,   # FIX C v2: SoC->range gate
    initial_station_end_times: dict[int, list[float]] | None = None,
    outage_config: dict | None = None,
    agent_consumption_by_id: dict[int, float] | None = None,
    power_window=None,
    agents_by_id: dict | None = None,
) -> tuple[list[dict], list[dict], dict[int, dict[str, float]]]:
    """Make public charging sessions physically valid before metrics.

    The agent loop is agent-ordered, not request-time ordered. This pass sorts
    public charging attempts by requested time and applies a deterministic
    per-station charger scheduler before state counts, grid loads, and QoS
    metrics are computed.

    gridfix2 (task 3c, corrected legacy_daily only; both arguments None reproduces dev44):
      power_window(day, start_h, duration_h, district) -> powered hours from start_h (0 when the district has no
        supply then) for grid reasons (shed, relay, island, voltage collapse, undervoltage); a candidate station,
        the original included, is infeasible when its district has no supply at the driver's station arrival or at
        the service start, and its session stops when supply is lost, as available_service_window does for the
        scheduled outage. So no alternative lies in a district without power at the session's time.
      agents_by_id: a moved session takes the power of the station it moves to (agent_day._public_power_kw: car
        limit and station rating); its duration is the original energy at that power, so its energy is never
        raised and is cut by the parking window and loss of supply. dev44 kept the old station's power.
    """
    if not charging_events:
        return charging_events, deferred_events, {}

    station_caps = {
        int(row["station_id"]): int(row["num_chargers"])
        for _, row in station_inventory.iterrows()
    }
    station_rows = {
        int(row["station_id"]): row.to_dict()
        for _, row in station_inventory.iterrows()
    }
    stations_by_district: dict[int, list[int]] = defaultdict(list)
    for station_id, row in station_rows.items():
        stations_by_district[int(row["district_id"])].append(int(station_id))
    station_next_free: dict[int, list[float]] = defaultdict(list)
    if initial_station_end_times:
        for station_id, end_times in initial_station_end_times.items():
            active: list[float] = []
            for reservation in end_times:
                try:
                    end_time = reservation[1] if isinstance(reservation, (tuple, list)) and len(reservation) >= 2 else reservation
                    end_h = float(end_time)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(end_h) and end_h > 1e-9:
                    active.append(end_h)
            if active:
                heapq.heapify(active)
                station_next_free[int(station_id)] = active
    non_public: list[dict] = []
    public: list[tuple[tuple[float, float, int, int], dict]] = []
    for index, event in enumerate(charging_events):
        if event.get("location_kind") == "public" and event.get("station_id") is not None:
            request_h = float(event.get("requested_start_time_h", event.get("start_time_h", 0.0)))
            # SoC-PRIORITY QUEUE ORDERING (2026-05-19):
            # within the same requested-time bin the most-depleted EV
            # (lowest SoC) gets the scarce port first — realistic triage,
            # NO controller. Replaces the arbitrary agent_id tiebreak.
            # Non-finite/missing SoC -> sent last (no priority).
            _soc_raw = event.get("soc_before_charge_percent")
            try:
                _soc_pri = float(_soc_raw)
                if not math.isfinite(_soc_pri):
                    _soc_pri = 1e9
            except (TypeError, ValueError):
                _soc_pri = 1e9
            public.append((
                (request_h, _soc_pri, int(event.get("agent_id", index)), index),
                dict(event),
            ))
        else:
            non_public.append(event)
    if not public:
        return charging_events, deferred_events, {}

    min_public_energy_kwh = float(
        charging_cfg.get(
            "public_min_charge_energy_kwh",
            charging_cfg.get("min_charge_energy_kwh", 0.0),
        )
    )
    default_queue_wait_max_h = float(charging_cfg.get("queue_wait_max_h", 0.25))
    adjusted_public: list[dict] = []
    extra_deferred: list[dict] = []
    soc_corrections: dict[int, dict[str, float]] = defaultdict(
        lambda: {
            "energy_kwh": 0.0,
            "soc_percent": 0.0,
            "reroute_distance_km": 0.0,
            "reroute_energy_kwh": 0.0,
            "physical_reroute_h": 0.0,
        }
    )

    def finite_or_default(value, default: float) -> float:
        try:
            out = float(value)
        except (TypeError, ValueError):
            return float(default)
        return out if math.isfinite(out) else float(default)

    def record_soc_correction(
        event: dict,
        delivered_energy_kwh: float,
        delivered_soc_after_percent: float | None = None,
    ) -> None:
        try:
            agent_id = int(event.get("agent_id", -1))
        except (TypeError, ValueError):
            return
        if agent_id < 0:
            return

        original_energy_kwh = finite_or_default(event.get("energy_kwh"), 0.0)
        delivered_energy_kwh = max(0.0, finite_or_default(delivered_energy_kwh, 0.0))
        removed_energy_kwh = max(0.0, original_energy_kwh - delivered_energy_kwh)

        soc_before = finite_or_default(event.get("soc_before_charge_percent"), float("nan"))
        soc_after_old = finite_or_default(event.get("soc_after_charge_percent"), float("nan"))
        if delivered_soc_after_percent is None:
            battery_kwh = finite_or_default((agent_capacity_by_id or {}).get(agent_id), float("nan"))
            if math.isfinite(soc_before) and math.isfinite(battery_kwh) and battery_kwh > 0.0:
                delivered_soc_after_percent = soc_before + 100.0 * delivered_energy_kwh / battery_kwh
        delivered_soc_after = finite_or_default(delivered_soc_after_percent, float("nan"))

        removed_soc_percent = 0.0
        if math.isfinite(soc_after_old) and math.isfinite(delivered_soc_after):
            removed_soc_percent = max(0.0, soc_after_old - delivered_soc_after)
        elif removed_energy_kwh > 0.0:
            battery_kwh = finite_or_default((agent_capacity_by_id or {}).get(agent_id), float("nan"))
            if math.isfinite(battery_kwh) and battery_kwh > 0.0:
                removed_soc_percent = 100.0 * removed_energy_kwh / battery_kwh

        if removed_energy_kwh <= 1e-9 and removed_soc_percent <= 1e-9:
            return
        soc_corrections[agent_id]["energy_kwh"] += float(removed_energy_kwh)
        soc_corrections[agent_id]["soc_percent"] += float(removed_soc_percent)

    def record_physical_reroute_correction(event: dict) -> None:
        try:
            agent_id = int(event.get("agent_id", -1))
        except (TypeError, ValueError):
            return
        if agent_id < 0:
            return
        soc_corrections[agent_id]["reroute_distance_km"] += max(
            0.0, finite_or_default(event.get("scheduler_reroute_distance_km"), 0.0)
        )
        soc_corrections[agent_id]["reroute_energy_kwh"] += max(
            0.0, finite_or_default(event.get("scheduler_reroute_energy_kwh"), 0.0)
        )
        soc_corrections[agent_id]["physical_reroute_h"] += max(
            0.0, finite_or_default(event.get("scheduler_physical_reroute_h"), 0.0)
        )

    def defer_from_event(
        event: dict,
        reason: str,
        wait_h: float,
        service_start_h: float,
        active_at_arrival: int,
        cap: int,
    ) -> dict:
        request_h = float(event.get("requested_start_time_h", event.get("start_time_h", 0.0)))
        out = {
            "agent_id": int(event.get("agent_id", -1)),
            "day": int(event.get("day", 0)),
            "time_h": request_h,
            "requested_start_time_h": request_h,
            "service_start_time_h": float(service_start_h),
            "station_arrival_time_h": float(event.get("station_arrival_time_h", request_h)),
            "district_id": int(event.get("district_id", -1)),
            "node_id": int(event.get("node", -1)) if event.get("node") is not None else -1,
            "station_id": int(event.get("station_id", -1)),
            "location_label": "public_capacity_scheduler",
            "reason": str(reason),
            "soc_percent": float(event.get("soc_before_charge_percent", float("nan"))),
            "queue_wait_h": float(wait_h),
            "queue_wait_max_h": finite_or_default(event.get("queue_wait_max_h"), default_queue_wait_max_h),
            "active_sessions_at_arrival": int(active_at_arrival),
            "occupied_ports_at_arrival": int(min(active_at_arrival, cap)),
            "queue_length_at_arrival": int(max(0, active_at_arrival - cap)),
            "num_chargers_at_station": int(cap),
        }
        for key in (
            "_audit_request_id", "evcar_request_id", "evcar_controller_id",
            "evcar_soc_class", "evcar_service_tier", "evcar_target_district",
            "evcar_service_district", "evcar_final_service_allowance",
            "evcar_terminal_outcome",
            "original_station_id", "original_node", "original_station_district",
            "final_station_id", "final_node", "final_station_district",
            "reroute_tier", "reroute_distance_km", "reroute_travel_time_h",
            "same_node_station_transfer_time_h", "physical_reroute_h",
            "reroute_soc_drain_percent", "reroute_energy_kwh",
            "reroute_distance_imputed", "scheduler_reroute_tier",
            "scheduler_reroute_distance_km", "scheduler_reroute_travel_time_h",
            "scheduler_same_node_station_transfer_time_h",
            "scheduler_physical_reroute_h", "scheduler_reroute_soc_drain_percent",
            "scheduler_reroute_energy_kwh",
        ):
            if key in event:
                out[key] = event[key]
        return out

    for _, event in sorted(public, key=lambda item: item[0]):
        station_id = int(event["station_id"])
        request_h = float(event.get("requested_start_time_h", event.get("start_time_h", 0.0)))
        original_start_h = float(event.get("start_time_h", event.get("service_start_time_h", request_h)))
        original_end_h = float(event.get("end_time_h", original_start_h))
        original_duration_h = max(0.0, original_end_h - original_start_h)
        if original_duration_h <= 1e-9:
            continue
        queue_wait_max_h = finite_or_default(event.get("queue_wait_max_h"), default_queue_wait_max_h)
        available_window_h = finite_or_default(
            event.get("available_charge_window_h"),
            max(0.0, 24.0 - original_start_h),
        )
        # 2026-05-18: the public capacity scheduler is a SECOND
        # clamp the original design spec missed. `available_charge_window_h`
        # on the event is now the agent's TRUE (un-truncated) parking
        # window (agent_day.py:2092/2263), so the parking deadline must be
        # the real one, not min(24.0,...). Without this, public sessions
        # (the bulk of outage demand) would still be truncated at midnight
        # and still emit spurious `no_time_after_queue`. See OPTION1_DESIGN.md.
        parking_deadline_h = original_start_h + available_window_h
        event_station_arrival_h = finite_or_default(
            event.get("station_arrival_time_h"),
            request_h + max(0.0, finite_or_default(event.get("physical_reroute_h"), 0.0)),
        )
        base_station_arrival_h = max(float(request_h), float(event_station_arrival_h))
        _original_power_kw = finite_or_default(event.get("power_kw"), 0.0)

        def candidate_power_kw(candidate_station_id: int) -> float:
            # gridfix2 (task 3c): session power at a candidate station (None mode: the event's own power)
            if agents_by_id is None or int(candidate_station_id) == int(event["station_id"]):
                return _original_power_kw
            agent_obj = agents_by_id.get(int(event.get("agent_id", -1)))
            row = station_rows.get(int(candidate_station_id))
            if agent_obj is None or row is None or "power_kw" not in row:
                return _original_power_kw
            return float(_public_power_kw(agent_obj, row, charging_cfg))

        def evaluate_candidate(candidate_station_id: int, request_time_h: float | None = None) -> dict:
            effective_request_h = float(base_station_arrival_h if request_time_h is None else request_time_h)
            cap = max(1, int(station_caps.get(candidate_station_id, event.get("num_chargers_at_station", 1))))
            heap = station_next_free[candidate_station_id]
            while heap and heap[0] <= effective_request_h + 1e-9:
                heapq.heappop(heap)
            active_at_arrival = len(heap)
            service_start_h = effective_request_h if active_at_arrival < cap else max(effective_request_h, float(heap[0]))
            queue_wait_h = max(0.0, service_start_h - effective_request_h)
            candidate_duration_h = original_duration_h
            candidate_power = _original_power_kw
            if agents_by_id is not None:
                candidate_power = candidate_power_kw(candidate_station_id)
                if candidate_power > 1e-9 and _original_power_kw > 1e-9:
                    candidate_duration_h = original_duration_h * _original_power_kw / candidate_power
            actual_duration_h = min(candidate_duration_h, max(0.0, parking_deadline_h - service_start_h))
            candidate_district = int(station_rows.get(candidate_station_id, {}).get("district_id", event.get("district_id", -1)))
            _physical_outage_at_service = candidate_district in outage_districts_at(
                day=int(event.get("day", 1)),
                hour_in_day=float(service_start_h),
                outage_config=outage_config or {},
            )
            actual_duration_h = available_service_window(
                int(event.get("day", 1)), service_start_h, actual_duration_h,
                candidate_district,
                outage_config,
            )
            if power_window is not None:
                if power_window(int(event.get("day", 1)), effective_request_h, 1.0, candidate_district) <= 1e-9:
                    actual_duration_h = 0.0  # gridfix2: no supply when the driver reaches the station
                else:
                    actual_duration_h = power_window(int(event.get("day", 1)), service_start_h, actual_duration_h, candidate_district)
            scale = min(1.0, actual_duration_h / max(1e-9, candidate_duration_h)) if actual_duration_h > 0.0 else 0.0
            energy_kwh = float(event.get("energy_kwh", 0.0)) * scale
            if _physical_outage_at_service:
                reason = "physical_outage_before_service"
                feasible = False
            elif queue_wait_h > queue_wait_max_h + 1e-9:
                reason = "queue_timeout"
                feasible = False
            elif service_start_h >= parking_deadline_h - 1e-9 or actual_duration_h <= 1e-9:
                reason = "no_time_after_queue"
                feasible = False
            elif energy_kwh < min_public_energy_kwh - 1e-9:
                reason = "no_time_after_queue"
                feasible = False
            else:
                reason = ""
                feasible = True
            return {
                "station_id": int(candidate_station_id),
                "power_kw": float(candidate_power),
                "cap": int(cap),
                "active_at_arrival": int(active_at_arrival),
                "service_start_h": float(service_start_h),
                "queue_wait_h": float(queue_wait_h),
                "actual_duration_h": float(actual_duration_h),
                "scale": float(scale),
                "energy_kwh": float(energy_kwh),
                "reason": reason,
                "feasible": bool(feasible),
            }

        chosen = evaluate_candidate(station_id)
        # ===== FIX C v2 (2026-05-18, user spec) ===================
        # Relocate to a healthy REACHABLE station instead of stacking.
        # Trigger: chosen infeasible OR (feasible but realized queue
        # wait > the accepted 15-min threshold = queue_wait_max_h). An
        # alternative is taken only if the EV can physically REACH it on
        # remaining SoC (battery/range gate) and it is materially
        # better; otherwise a low-SoC / unreachable EV stays and waits
        # up to its SoC-band tolerance (existing feasible path) and only
        # genuinely fails (queue_timeout) if it still cannot charge.
        # Locality preferred (same district first) then cross-district,
        # any power tier (slower-but-free > no charge).
        # INSTANT REROUTE (2026-05-19): relocate the
        # MOMENT a chosen station is occupied/over-wait, not after the
        # 15-min tolerance. _reloc_h=0 -> any positive realized queue
        # wait triggers relocation. The SoC/_reachable gate below is
        # UNCHANGED (low-SoC / unreachable EVs still wait, by design).
        # Configurable knob; default 0.0 = instant.
        _reloc_h = float(charging_cfg.get("instant_reroute_threshold_h", 0.0))
        _need_reloc = (not chosen["feasible"]) or (
            float(chosen["queue_wait_h"]) > _reloc_h + 1e-9)
        if _need_reloc:
            district_id = int(event.get("district_id", -1))
            _cons = float((agent_consumption_by_id or {}).get(int(event.get("agent_id", -1)), charging_cfg.get("mean_consumption_kwh_per_km", 0.18)))
            _soc = float(event.get("soc_before_charge_percent", float("nan")))
            _batt = float((agent_capacity_by_id or {}).get(
                int(event.get("agent_id", -1)), float("nan")))
            _ev_node = int(event.get("node", -1))
            if np.isfinite(_soc) and np.isfinite(_batt) and _cons > 0:
                _range_km = max(0.0, (_soc / 100.0) * _batt / _cons)
            else:
                _range_km = None
            def _reachable(alt_sid):
                exact_access = get_access(charging_cfg)
                if exact_access is not None:
                    route = exact_access.route_between_sites(station_id, int(alt_sid))
                    return math.isfinite(route.distance_km) and _range_km is not None and route.distance_km <= 0.5 * _range_km
                # no reachability data -> permit only when chosen is
                # already infeasible (failing anyway); a feasible EV
                # stays put rather than be sent an unknown distance.
                if distance_lookup is None or _range_km is None:
                    return not chosen["feasible"]
                _an = int(station_rows.get(int(alt_sid), {}).get("node", -1))
                _d = distance_lookup.get((_ev_node, _an))
                if _d is None:
                    _d = distance_lookup.get((_an, _ev_node))
                if _an != _ev_node and travel_time_lookup is not None:
                    _t = travel_time_lookup.get((_ev_node, _an))
                    if _t is None:
                        _t = travel_time_lookup.get((_an, _ev_node))
                    if _t is None:
                        return False
                return (_d is not None) and (float(_d) <= 0.5 * _range_km)
            _same = list(stations_by_district.get(district_id, []))
            _other = [s for d, ss in stations_by_district.items()
                      if int(d) != district_id for s in ss]
            alternatives = []
            for alt_station_id in _same + _other:
                if int(alt_station_id) == station_id:
                    continue
                if not _reachable(alt_station_id):
                    continue
                alt_row = station_rows.get(int(alt_station_id), {})
                _alt_dist = int(alt_row.get("district_id", -999))
                alt = evaluate_candidate(int(alt_station_id))
                if alt["feasible"]:
                    alternatives.append((
                        0 if _alt_dist == district_id else 1,
                        float(alt["queue_wait_h"]),
                        float(alt["active_at_arrival"]) / max(1.0, float(alt["cap"])),
                        int(alt_station_id),
                        alt,
                    ))
            _best = min(alternatives, key=lambda it: it[:4])[4] if alternatives else None
            if not chosen["feasible"]:
                if _best is not None:
                    chosen = _best
                else:
                    record_soc_correction(
                        event,
                        delivered_energy_kwh=0.0,
                        delivered_soc_after_percent=event.get("soc_before_charge_percent"),
                    )
                    extra_deferred.append(
                        defer_from_event(
                            event,
                            str(chosen["reason"] or "queue_timeout"),
                            float(chosen["queue_wait_h"]),
                            float(chosen["service_start_h"]),
                            int(chosen["active_at_arrival"]),
                            int(chosen["cap"]),
                        )
                    )
                    continue
            elif _best is not None and float(_best["queue_wait_h"]) < float(chosen["queue_wait_h"]) - 1e-9:
                chosen = _best   # feasible-but-slow: take a faster reachable station
        # ===== end FIX C v2 ======================================

        original_station_id = int(event["station_id"])
        original_station_row = station_rows.get(original_station_id)
        station_id = int(chosen["station_id"])
        final_station_row = station_rows.get(station_id)
        scheduler_reroute_fields = _empty_reroute_fields(original_station_row, final_station_row)
        if station_id != original_station_id:
            _cons = float((agent_consumption_by_id or {}).get(int(event.get("agent_id", -1)), charging_cfg.get("mean_consumption_kwh_per_km", 0.18)))
            if _cons <= 0.0:
                _cons = 0.18
            _soc_for_reroute = finite_or_default(event.get("soc_before_charge_percent"), float("nan"))
            _batt_for_reroute = finite_or_default(
                (agent_capacity_by_id or {}).get(int(event.get("agent_id", -1))),
                float("nan"),
            )
            scheduler_reroute_fields, scheduler_reroute_error = _physical_reroute_fields(
                agent_id=int(event.get("agent_id", -1)),
                day=int(event.get("day", 0)),
                original_station=original_station_row,
                final_station=final_station_row,
                charging_cfg=charging_cfg,
                distance_lookup=distance_lookup,
                travel_time_lookup=travel_time_lookup,
                current_soc_percent=_soc_for_reroute,
                battery_capacity_kwh=_batt_for_reroute,
                consumption_kwh_per_km=_cons,
            )
            if scheduler_reroute_error is not None:
                chosen = evaluate_candidate(original_station_id)
                station_id = original_station_id
                final_station_row = original_station_row
                scheduler_reroute_fields = _empty_reroute_fields(original_station_row, original_station_row)
            elif float(scheduler_reroute_fields.get("physical_reroute_h", 0.0)) > 0.0:
                station_arrival_h = float(base_station_arrival_h) + float(scheduler_reroute_fields["physical_reroute_h"])
                chosen = evaluate_candidate(station_id, request_time_h=station_arrival_h)
                if not bool(chosen["feasible"]):
                    record_soc_correction(
                        event,
                        delivered_energy_kwh=0.0,
                        delivered_soc_after_percent=event.get("soc_before_charge_percent"),
                    )
                    extra_deferred.append(
                        defer_from_event(
                            event,
                            str(chosen["reason"] or "no_time_after_queue"),
                            float(chosen["queue_wait_h"]),
                            float(chosen["service_start_h"]),
                            int(chosen["active_at_arrival"]),
                            int(chosen["cap"]),
                        )
                    )
                    continue
        if not chosen["feasible"]:
            record_soc_correction(event, 0.0, event.get("soc_before_charge_percent"))
            extra_deferred.append(defer_from_event(
                event, str(chosen["reason"] or "no_time_after_queue"),
                chosen["queue_wait_h"], chosen["service_start_h"],
                chosen["active_at_arrival"], chosen["cap"],
            ))
            continue
        # A capacity-scheduler shift can move service into the physical
        # outage even when the request and station arrival preceded it.
        # Recheck the final chosen station at its actual start time.
        _final_station_row = station_rows.get(int(chosen["station_id"]), {})
        _final_district = int(
            _final_station_row.get("district_id", event.get("district_id", -1))
        )
        _outage_at_final_start = outage_districts_at(
            day=int(event.get("day", 0)),
            hour_in_day=float(chosen["service_start_h"]),
            outage_config=outage_config or {},
        )
        if _final_district in _outage_at_final_start:
            record_soc_correction(
                event,
                delivered_energy_kwh=0.0,
                delivered_soc_after_percent=event.get("soc_before_charge_percent"),
            )
            _outage_event = dict(event)
            _outage_event.update(
                station_id=int(chosen["station_id"]),
                node=int(_final_station_row.get("node", event.get("node", -1))),
                district_id=_final_district,
                final_station_id=int(chosen["station_id"]),
                final_node=int(_final_station_row.get("node", event.get("node", -1))),
                final_station_district=_final_district,
            )
            extra_deferred.append(
                defer_from_event(
                    _outage_event,
                    "physical_outage_before_service",
                    float(chosen["queue_wait_h"]),
                    float(chosen["service_start_h"]),
                    int(chosen["active_at_arrival"]),
                    int(chosen["cap"]),
                )
            )
            continue

        cap = int(chosen["cap"])
        heap = station_next_free[station_id]
        if int(chosen["active_at_arrival"]) >= cap and heap:
            heapq.heappop(heap)
        service_start_h = float(chosen["service_start_h"])
        queue_wait_h = float(chosen["queue_wait_h"])
        actual_duration_h = float(chosen["actual_duration_h"])
        scale = float(chosen["scale"])
        energy_kwh = float(chosen["energy_kwh"])
        if station_id != int(event["station_id"]):
            alt_row = station_rows[station_id]
            if agents_by_id is not None and _original_power_kw > 1e-9 and float(chosen["power_kw"]) > 1e-9:
                # gridfix2 (task 3c): the moved session charges at the power of its new station
                _ratio = float(chosen["power_kw"]) / _original_power_kw
                event["power_kw"] = float(chosen["power_kw"])
                if "grid_power_kw" in event:
                    event["grid_power_kw"] = float(event["grid_power_kw"]) * _ratio
                event["scheduler_power_kw_before_move"] = _original_power_kw
            event["station_id"] = int(station_id)
            event["node"] = int(alt_row.get("node", event.get("node", -1)))
            event["district_id"] = int(alt_row.get("district_id", event.get("district_id", -1)))
            if "tariff_eur_per_kwh" in alt_row:
                event["tariff_eur_per_kwh"] = float(alt_row["tariff_eur_per_kwh"])
            event["secondary_search_retry"] = int(event.get("secondary_search_retry", 0) or 0) + 1

        event.setdefault("original_station_id", scheduler_reroute_fields.get("original_station_id"))
        event.setdefault("original_node", scheduler_reroute_fields.get("original_node"))
        event.setdefault("original_station_district", scheduler_reroute_fields.get("original_station_district"))
        event["final_station_id"] = int(event.get("station_id", -1))
        event["final_node"] = int(event.get("node", -1))
        event["final_station_district"] = int(event.get("district_id", -1))
        event["scheduler_reroute_tier"] = int(scheduler_reroute_fields.get("reroute_tier", 0))
        event["scheduler_reroute_distance_km"] = float(scheduler_reroute_fields.get("reroute_distance_km", 0.0))
        event["scheduler_reroute_travel_time_h"] = float(scheduler_reroute_fields.get("reroute_travel_time_h", 0.0))
        event["scheduler_same_node_station_transfer_time_h"] = float(
            scheduler_reroute_fields.get("same_node_station_transfer_time_h", 0.0)
        )
        event["scheduler_physical_reroute_h"] = float(scheduler_reroute_fields.get("physical_reroute_h", 0.0))
        event["scheduler_reroute_soc_drain_percent"] = float(
            scheduler_reroute_fields.get("reroute_soc_drain_percent", 0.0)
        )
        event["scheduler_reroute_energy_kwh"] = float(scheduler_reroute_fields.get("reroute_energy_kwh", 0.0))
        event["reroute_tier"] = max(
            int(event.get("reroute_tier", 0) or 0),
            int(scheduler_reroute_fields.get("reroute_tier", 0) or 0),
        )
        event["reroute_distance_km"] = float(event.get("reroute_distance_km", 0.0) or 0.0) + float(
            scheduler_reroute_fields.get("reroute_distance_km", 0.0)
        )
        event["reroute_travel_time_h"] = float(event.get("reroute_travel_time_h", 0.0) or 0.0) + float(
            scheduler_reroute_fields.get("reroute_travel_time_h", 0.0)
        )
        event["same_node_station_transfer_time_h"] = float(
            event.get("same_node_station_transfer_time_h", 0.0) or 0.0
        ) + float(scheduler_reroute_fields.get("same_node_station_transfer_time_h", 0.0))
        event["physical_reroute_h"] = float(event.get("physical_reroute_h", 0.0) or 0.0) + float(
            scheduler_reroute_fields.get("physical_reroute_h", 0.0)
        )
        event["reroute_soc_drain_percent"] = float(event.get("reroute_soc_drain_percent", 0.0) or 0.0) + float(
            scheduler_reroute_fields.get("reroute_soc_drain_percent", 0.0)
        )
        event["reroute_energy_kwh"] = float(event.get("reroute_energy_kwh", 0.0) or 0.0) + float(
            scheduler_reroute_fields.get("reroute_energy_kwh", 0.0)
        )
        event["reroute_distance_imputed"] = bool(event.get("reroute_distance_imputed", False))
        event["station_arrival_time_h"] = float(base_station_arrival_h) + float(
            scheduler_reroute_fields.get("physical_reroute_h", 0.0)
        )

        if energy_kwh < min_public_energy_kwh - 1e-9:
            record_soc_correction(
                event,
                delivered_energy_kwh=0.0,
                delivered_soc_after_percent=event.get("soc_before_charge_percent"),
            )
            extra_deferred.append(
                defer_from_event(event, "no_time_after_queue", queue_wait_h, service_start_h, int(chosen["active_at_arrival"]), cap)
            )
            continue

        # 2026-05-18: session may end after midnight; the heap
        # carries the TRUE release time so a cross-midnight session keeps
        # the port occupied for the rest of the day (within-day arrivals
        # have request_h<24 < this entry, so it is never popped early —
        # physically correct, was artificially freed at midnight before).
        # Per-bin accumulators bound the post-24h tail (guarded).
        end_h = service_start_h + actual_duration_h
        heapq.heappush(heap, end_h)
        event["service_start_time_h"] = float(service_start_h)
        event["start_time_h"] = float(service_start_h)
        event["end_time_h"] = float(end_h)
        event["queue_wait_h"] = float(queue_wait_h)
        event["queue_wait_max_h"] = float(queue_wait_max_h)
        event["active_sessions_at_arrival"] = int(chosen["active_at_arrival"])
        event["occupied_ports_at_arrival"] = int(min(int(chosen["active_at_arrival"]), cap))
        event["queue_length_at_arrival"] = int(max(0, int(chosen["active_at_arrival"]) - cap))
        event["num_chargers_at_station"] = int(cap)
        event["available_charge_window_h"] = float(max(0.0, parking_deadline_h - service_start_h))
        scheduler_drain_pp = float(event.get("scheduler_reroute_soc_drain_percent", 0.0) or 0.0)
        if scale < 1.0 or scheduler_drain_pp > 1e-9:
            soc_before = float(event.get("soc_before_charge_percent", float("nan")))
            battery_kwh = finite_or_default(
                (agent_capacity_by_id or {}).get(int(event.get("agent_id", -1))),
                float("nan"),
            )
            soc_before_new = max(0.0, soc_before - scheduler_drain_pp) if math.isfinite(soc_before) else soc_before
            if math.isfinite(soc_before_new) and math.isfinite(battery_kwh) and battery_kwh > 0.0:
                soc_after_new = float(soc_before_new + 100.0 * energy_kwh / battery_kwh)
            else:
                soc_after_old = float(event.get("soc_after_charge_percent", soc_before))
                soc_after_new = float(soc_before_new + (soc_after_old - soc_before) * scale)
            record_soc_correction(
                event,
                delivered_energy_kwh=energy_kwh,
                delivered_soc_after_percent=soc_after_new,
            )
            record_physical_reroute_correction(event)
            event["soc_before_charge_percent"] = soc_before_new
            event["energy_kwh"] = float(energy_kwh)
            event["soc_after_charge_percent"] = soc_after_new
        elif float(event.get("scheduler_physical_reroute_h", 0.0) or 0.0) > 1e-9:
            record_physical_reroute_correction(event)
        adjusted_public.append(event)

    combined = non_public + adjusted_public
    combined.sort(
        key=lambda event: (
            int(event.get("day", 0)),
            float(event.get("start_time_h", event.get("requested_start_time_h", 0.0))),
            int(event.get("agent_id", 0)),
        )
    )
    return combined, deferred_events + extra_deferred, {
        int(agent_id): {
            "energy_kwh": float(values["energy_kwh"]),
            "soc_percent": float(values["soc_percent"]),
            "reroute_distance_km": float(values.get("reroute_distance_km", 0.0)),
            "reroute_energy_kwh": float(values.get("reroute_energy_kwh", 0.0)),
            "physical_reroute_h": float(values.get("physical_reroute_h", 0.0)),
        }
        for agent_id, values in soc_corrections.items()
        if (
            values["energy_kwh"] > 1e-9
            or values["soc_percent"] > 1e-9
            or values.get("reroute_distance_km", 0.0) > 1e-9
            or values.get("reroute_energy_kwh", 0.0) > 1e-9
            or values.get("physical_reroute_h", 0.0) > 1e-9
        )
    }

def _apply_public_scheduler_soc_corrections(
    agents,
    trace_rows: list[dict],
    day: int,
    corrections: dict[int, dict[str, float]],
) -> None:
    """Apply post-scheduler charge reductions to live agent state and traces."""
    if not corrections:
        return

    agents_by_id = {int(agent.agent_id): agent for agent in agents}
    current_day_traces: dict[int, dict] = {}
    for row in trace_rows:
        try:
            row_day = int(row.get("day", -1))
            agent_id = int(row.get("agent_id"))
        except (TypeError, ValueError):
            continue
        if row_day == int(day):
            current_day_traces[agent_id] = row

    for agent_id, values in corrections.items():
        removed_energy_kwh = max(0.0, float(values.get("energy_kwh", 0.0)))
        removed_soc_percent = max(0.0, float(values.get("soc_percent", 0.0)))
        reroute_distance_km = max(0.0, float(values.get("reroute_distance_km", 0.0)))
        reroute_energy_kwh = max(0.0, float(values.get("reroute_energy_kwh", 0.0)))
        physical_reroute_h = max(0.0, float(values.get("physical_reroute_h", 0.0)))
        if (
            removed_energy_kwh <= 1e-9
            and removed_soc_percent <= 1e-9
            and reroute_distance_km <= 1e-9
            and reroute_energy_kwh <= 1e-9
            and physical_reroute_h <= 1e-9
        ):
            continue

        agent = agents_by_id.get(int(agent_id))
        if agent is not None and removed_soc_percent > 0.0:
            agent.current_soc_percent = max(
                0.0,
                min(100.0, float(agent.current_soc_percent) - removed_soc_percent),
            )

        trace = current_day_traces.get(int(agent_id))
        if trace is None:
            continue
        if reroute_distance_km > 0.0 or reroute_energy_kwh > 0.0 or physical_reroute_h > 0.0:
            trace["distance_km"] = float(trace.get("distance_km", 0.0)) + reroute_distance_km
            trace["driving_energy_kwh"] = (
                float(trace.get("driving_energy_kwh", 0.0)) + reroute_energy_kwh
            )
            trace["physical_reroute_distance_km"] = (
                float(trace.get("physical_reroute_distance_km", 0.0)) + reroute_distance_km
            )
            trace["physical_reroute_energy_kwh"] = (
                float(trace.get("physical_reroute_energy_kwh", 0.0)) + reroute_energy_kwh
            )
            trace["physical_reroute_h"] = (
                float(trace.get("physical_reroute_h", 0.0)) + physical_reroute_h
            )
            trace["physical_reroute_events"] = int(trace.get("physical_reroute_events", 0)) + 1
        trace["charged_energy_kwh"] = max(
            0.0,
            float(trace.get("charged_energy_kwh", 0.0)) - removed_energy_kwh,
        )
        if removed_soc_percent > 0.0:
            adjusted_end_soc = max(
                0.0,
                min(100.0, float(trace.get("end_soc_percent", 0.0)) - removed_soc_percent),
            )
            trace["end_soc_percent"] = adjusted_end_soc
            trace["min_soc_percent_during_day"] = min(
                float(trace.get("min_soc_percent_during_day", adjusted_end_soc)),
                adjusted_end_soc,
            )
        trace["public_scheduler_soc_correction_kwh"] = (
            float(trace.get("public_scheduler_soc_correction_kwh", 0.0))
            + removed_energy_kwh
        )
        trace["public_scheduler_soc_correction_pp"] = (
            float(trace.get("public_scheduler_soc_correction_pp", 0.0))
            + removed_soc_percent
        )

def _iter_bin_overlap_fractions(
    start_time_h: float,
    end_time_h: float,
    time_step_minutes: int,
):
    """Generator wrapper preserving the historical API. Inner numerical
    kernel is JIT-compiled via numba (when available)."""
    bins_arr, fracs_arr = _iter_bin_overlap_arrays(
        float(start_time_h),
        float(end_time_h),
        int(time_step_minutes),
    )
    for k in range(bins_arr.shape[0]):
        yield int(bins_arr[k]), float(fracs_arr[k])

def _build_station_history_frame(
    day: int,
    day_type: str,
    charging_events: list[dict],
    deferred_events: list[dict],
    station_inventory: pd.DataFrame,
    time_bins_per_day: int,
    time_step_minutes: int,
    population_weight: float,
) -> pd.DataFrame:
    rows = []
    public_events = [event for event in charging_events if event["location_kind"] == "public" and event["station_id"] is not None]
    queue_failed_events = [
        event
        for event in deferred_events
        if event.get("station_id") is not None
        and str(event.get("reason", "")) in {"queue_timeout", "no_time_after_queue"}
    ]
    grouped_events = defaultdict(list)
    for event in public_events:
        grouped_events[int(event["station_id"])].append(event)
    grouped_failed_events = defaultdict(list)
    for event in queue_failed_events:
        grouped_failed_events[int(event["station_id"])].append(event)

    def _requested_time_h(event: dict) -> float:
        return float(event.get("requested_start_time_h", event.get("time_h", event.get("start_time_h", 0.0))))

    for _, station in station_inventory.iterrows():
        station_id = int(station["station_id"])
        events = grouped_events.get(station_id, [])
        attempts = events + grouped_failed_events.get(station_id, [])
        if events:
            overall_mean_duration = np.mean(
                [max(1e-6, float(event["end_time_h"]) - float(event["start_time_h"])) for event in events]
            )
            default_service_rate = 1.0 / overall_mean_duration
        else:
            default_service_rate = 1.0
        for time_bin in range(time_bins_per_day):
            bin_start_h = time_bin * time_step_minutes / 60.0
            bin_end_h = bin_start_h + time_step_minutes / 60.0
            arrivals = [
                event
                for event in attempts
                if bin_start_h <= _requested_time_h(event) < bin_end_h
            ]
            successful_arrivals = [
                event
                for event in events
                if bin_start_h <= _requested_time_h(event) < bin_end_h
            ]
            occupied_ports = float(population_weight) * sum(
                max(
                    0.0,
                    min(float(event["end_time_h"]), float(bin_end_h))
                    - max(float(event["start_time_h"]), float(bin_start_h)),
                )
                / max(1e-9, float(time_step_minutes) / 60.0)
                for event in events
                if float(event["start_time_h"]) < bin_end_h and float(event["end_time_h"]) > bin_start_h
            )
            if successful_arrivals:
                mean_duration_h = np.mean(
                    [max(1e-6, float(event["end_time_h"]) - float(event["start_time_h"])) for event in successful_arrivals]
                )
                service_rate_per_h = 1.0 / mean_duration_h
            else:
                service_rate_per_h = default_service_rate
            arrival_rate_per_h = float(population_weight) * len(arrivals) / (time_step_minutes / 60.0)
            metric_row = calculate_station_waiting_metrics(
                station_id=station_id,
                district_id=int(station["district_id"]),
                num_chargers=int(station["num_chargers"]),
                arrival_rate_per_h=float(arrival_rate_per_h),
                service_rate_per_h=float(service_rate_per_h),
                occupied_ports=float(occupied_ports),
            )
            metric_row.update(
                {
                    "day": int(day),
                    "day_type": str(day_type),
                    "time_bin": int(time_bin),
                    "hour_of_day": float(bin_start_h),
                }
            )
            rows.append(metric_row)
    return pd.DataFrame(rows).sort_values(["station_id", "time_bin"]).reset_index(drop=True)

def _build_event_queue_metrics_frame(
    day: int,
    day_type: str,
    charging_events: list[dict],
    deferred_events: list[dict],
    district_ids: list[int],
    time_bins_per_day: int,
    time_step_minutes: int,
    population_weight: float,
    stranded_events: list[dict] | None = None,
    private_kind_by_agent_node: dict | None = None,
    gf8_count_every_failed_intent: bool = False,
    gf8_bin_of_event=None,
) -> pd.DataFrame:
    """Event-observed queue reliability per district/time bin.

    The Erlang metrics in station history are model-based. These columns are
    measured directly from accepted and deferred public charging attempts so
    zero-wait results can be audited against the actual event stream.

    The `_all_evt` variants extend R_Conn to a system-level definition that
    counts EVERY intended charging attempt (home, work, public) and treats
    any failed intent as a connection failure: home_power_outage,
    work_power_outage, queue_timeout, no_time_after_queue,
    reroute_lookup_missing, reroute_drained_unreachable,
    missed_parking_window, no_station_available, battery_critical_in_trip,
    battery_depleted, battery_critical_idle.
    """
    rows: list[dict] = []
    keyed: dict[tuple[int, int], dict] = {}
    for district_id in district_ids:
        for time_bin in range(time_bins_per_day):
            keyed[(int(district_id), int(time_bin))] = {
                "day": int(day),
                "day_type": str(day_type),
                "district_id": int(district_id),
                "time_bin": int(time_bin),
                "charging_attempts_evt": 0.0,
                "charging_served_evt": 0.0,
                "queue_failures_evt": 0.0,
                "queue_wait_gt0_events_evt": 0.0,
                "queue_wait_gt5min_events_evt": 0.0,
                "queue_wait_gt15min_events_evt": 0.0,
                "queue_timeout_events_evt": 0.0,
                "no_time_after_queue_events_evt": 0.0,
                "queue_wait_mean_h_evt": 0.0,
                "queue_wait_p95_h_evt": 0.0,
                "queue_wait_max_h_evt": 0.0,
                "projected_queue_delay_mean_h_evt": 0.0,
                "projected_queue_delay_p95_h_evt": 0.0,
                "projected_queue_delay_max_h_evt": 0.0,
                "queue_patience_cap_mean_h_evt": 0.0,
                "r_conn_evt": 1.0,
                "r_conn_evt_5min": 1.0,
                "r_conn_evt_15min": 1.0,
                "_wait_values": [],
                # 2026-05-14: system-level (all-location) R_Conn columns.
                "charging_attempts_all_evt": 0.0,
                "charging_served_all_evt": 0.0,
                "intent_failures_all_evt": 0.0,
                "home_outage_failures_evt": 0.0,
                "work_outage_failures_evt": 0.0,
                "home_load_shedding_failures_evt": 0.0,
                "work_load_shedding_failures_evt": 0.0,
                "home_relay_isolation_failures_evt": 0.0,
                "work_relay_isolation_failures_evt": 0.0,
                "home_other_protection_failures_evt": 0.0,
                "work_other_protection_failures_evt": 0.0,
                "battery_critical_failures_evt": 0.0,
                "no_station_failures_evt": 0.0,
                "missed_window_failures_evt": 0.0,
                "r_conn_all_evt": 1.0,
                "_projected_wait_values": [],
                "_patience_cap_values": [],
            }
            if gf8_count_every_failed_intent:  # gridfix8 (S35): additive column
                keyed[(int(district_id), int(time_bin))]["deadline_failures_evt"] = 0.0

    def _bin_from_event(event: dict) -> int:
        if gf8_bin_of_event is not None:  # gridfix8 (S34): calendar bin of the event's absolute time
            return int(gf8_bin_of_event(event))
        event_time = None
        for key in ("requested_start_time_h", "time_h", "start_time_h", "arrival_time_h", "hour_in_day"):
            if key not in event:
                continue
            try:
                candidate = float(event.get(key))
            except (TypeError, ValueError):
                continue
            if math.isfinite(candidate):
                event_time = candidate
                break
        if event_time is None:
            event_time = 0.0
        return hour_to_time_bin(float(event_time), time_step_minutes=time_step_minutes)

    def _projected_deferred_wait_h(event: dict) -> float:
        """Predicted port-free delay attached to a rejected request."""
        try:
            projected_wait_h = float(event.get("queue_wait_h", 0.0))
        except (TypeError, ValueError):
            projected_wait_h = 0.0
        if not math.isfinite(projected_wait_h):
            projected_wait_h = 0.0
        projected_wait_h = max(0.0, projected_wait_h)

        return projected_wait_h

    def _patience_cap_h(event: dict) -> float:
        try:
            cap = float(event.get("queue_wait_max_h"))
        except (TypeError, ValueError):
            cap = 0.25
        return cap if math.isfinite(cap) and cap >= 0.0 else 0.25

    def _realized_deferred_wait_h(event: dict) -> float:
        """Elapsed physical wait, never a prediction or willingness threshold.

        A pre-submit rejection observes congestion and declines immediately, so
        ``time_h == station_arrival_time_h`` and the realized wait is zero.  The
        old calculation inserted ``min(projected delay, patience cap)`` as if the
        driver had physically waited that long.  Projected delay and the cap are
        now exported in separate columns.
        """
        def _finite(*keys, default=0.0):
            for key in keys:
                try:
                    value = float(event.get(key))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    return value
            return float(default)

        start = _finite("station_arrival_time_h", "arrival_time_h", "requested_start_time_h", default=0.0)
        end = _finite("time_h", "service_start_time_h", default=start)
        return max(0.0, end - start)

    for event in charging_events:
        district_id = int(event.get("district_id", -1))
        time_bin = _bin_from_event(event)
        row = keyed.get((district_id, time_bin))
        if row is None:
            continue
        loc_kind = str(event.get("location_kind", ""))
        # system-level (all-location) counter
        row["charging_attempts_all_evt"] += float(population_weight)
        row["charging_served_all_evt"] += float(population_weight)
        # public-only counters (unchanged behaviour)
        if loc_kind != "public" or event.get("station_id") is None:
            continue
        wait_h = max(0.0, float(event.get("queue_wait_h", 0.0)))
        row["charging_attempts_evt"] += float(population_weight)
        row["charging_served_evt"] += float(population_weight)
        row["_wait_values"].append(wait_h)
        if wait_h > 1e-9:
            row["queue_wait_gt0_events_evt"] += float(population_weight)
        if wait_h > 5.0 / 60.0:
            row["queue_wait_gt5min_events_evt"] += float(population_weight)
        if wait_h > 15.0 / 60.0:
            row["queue_wait_gt15min_events_evt"] += float(population_weight)

    # ===== FIX B (2026-05-18) — F1 + C2 =====================
    # F1: the engine emits the deferral reason "relay_tripped_dead_charger"
    # (agent_day.py:819) but this set only had "relay_dead_charger" — a
    # string never produced — so relay-trip failures were counted in NO
    # reliability metric. C2: a dead/shed/relay charger IS a connection
    # failure; include those reasons in the public r_conn denominator too
    # so R_conn reflects relay/shed-caused inability to charge (sudden,
    # no awareness — exactly the protection-aware mechanism the papers
    # study). Verified in data: 4609 relay_tripped_dead_charger deferrals
    # in one gridON run, all previously invisible to R_conn.
    failed_reasons = {
        "queue_timeout", "no_time_after_queue",
        "relay_tripped_dead_charger", "shed_dead_charger", "phase_a_dead_charger",
        "reroute_lookup_missing", "reroute_drained_unreachable",
    }
    all_failed_deferred_reasons = {
        "queue_timeout",
        "no_time_after_queue",
        "missed_parking_window",
        "phase_a_dead_charger",
        "shed_dead_charger",
        "relay_tripped_dead_charger",
        "reroute_lookup_missing",
        "reroute_drained_unreachable",
    }
    # ===== end FIX B ========================================
    # gridfix3 (check S2, review C7): the chronological runtime refuses with its own supply labels, which neither set
    # above held, so a refused attempt counted in no reliability column (one served home intent plus one load_shedding
    # home refusal gave r_conn_all_evt = 1.0 instead of 0.5). In the chronological path (private_kind_by_agent_node
    # given) they now count: every one in the all location columns, public ones (station_id set) also in the public
    # r_conn columns, home and work ones in home_outage_failures_evt / work_outage_failures_evt (provenance from the
    # agent's home node; legacy_daily keeps the old sets).
    runtime_supply_reasons = {"scheduled_outage", "load_shedding", "relay_isolation", "island_no_supply",
                              "voltage_collapse", "undervoltage"} if private_kind_by_agent_node is not None else set()
    private_protection_reasons = {
        "home_load_shedding", "work_load_shedding",
        "home_relay_isolation", "work_relay_isolation",
        "home_protection_unavailable", "work_protection_unavailable",
        "home_shed_relay_outage", "work_shed_relay_outage",
    }
    for event in deferred_events:
        reason = str(event.get("reason", ""))
        district_id = int(event.get("district_id", -1))
        time_bin = _bin_from_event(event)
        row = keyed.get((district_id, time_bin))
        if row is None:
            continue
        # system-level: any deferred failure reason counts as one intent failure
        if reason in all_failed_deferred_reasons:
            row["charging_attempts_all_evt"] += float(population_weight)
            row["intent_failures_all_evt"] += float(population_weight)
            if reason == "missed_parking_window":
                row["missed_window_failures_evt"] += float(population_weight)
        if reason in ("no_station_available", "no_reachable_charger"):
            # gridfix23 (C): no_reachable_charger (a car with energy left that cannot reach any compatible charger stays where
            # it is) is a failed intent counted like no_station_available
            # gridfix22 (fix 4): a public intent without a charger is now a deferral (it was a stranding row); it counts
            # exactly as before: one failed intent in the all-location columns and in no_station_failures_evt
            row["charging_attempts_all_evt"] += float(population_weight)
            row["intent_failures_all_evt"] += float(population_weight)
            row["no_station_failures_evt"] += float(population_weight)
            continue
        if reason in private_protection_reasons:
            row["charging_attempts_all_evt"] += float(population_weight)
            row["intent_failures_all_evt"] += float(population_weight)
            if reason == "home_load_shedding":
                row["home_load_shedding_failures_evt"] += float(population_weight)
            elif reason == "work_load_shedding":
                row["work_load_shedding_failures_evt"] += float(population_weight)
            elif reason == "home_relay_isolation":
                row["home_relay_isolation_failures_evt"] += float(population_weight)
            elif reason == "work_relay_isolation":
                row["work_relay_isolation_failures_evt"] += float(population_weight)
            elif reason.startswith("home_"):
                row["home_other_protection_failures_evt"] += float(population_weight)
            else:
                row["work_other_protection_failures_evt"] += float(population_weight)
            continue
        if gf8_count_every_failed_intent and reason in ("parking_deadline", "home_power_outage", "work_power_outage"):
            # gridfix8 (check S35): every failed intent counts once in the all-location columns. A runtime
            # parking_deadline refusal (the stay ended before the car got a port or energy; home, work or public) and a
            # failed private intent at a home / work charger in outage (dev12-P2 deferral, with or without the public
            # fallback that follows as its own attempt) were counted in no reliability column in dev44 to gridfix7.
            row["charging_attempts_all_evt"] += float(population_weight)
            row["intent_failures_all_evt"] += float(population_weight)
            if reason == "parking_deadline":
                row["deadline_failures_evt"] += float(population_weight)
            elif reason == "home_power_outage":
                row["home_outage_failures_evt"] += float(population_weight)
            else:
                row["work_outage_failures_evt"] += float(population_weight)
            continue
        if reason in runtime_supply_reasons:  # gridfix3 (S2/C7)
            row["charging_attempts_all_evt"] += float(population_weight)
            row["intent_failures_all_evt"] += float(population_weight)
            _sid = event.get("station_id")
            if _sid is None or (isinstance(_sid, float) and not math.isfinite(_sid)):
                try:
                    _key = (int(event.get("agent_id", -1)), int(event.get("node_id", event.get("node", -1)) if event.get("node_id", event.get("node")) is not None else -1))
                except (TypeError, ValueError):
                    _key = (-1, -1)
                _kind = private_kind_by_agent_node.get(_key, "work")
                row["home_outage_failures_evt" if _kind == "home" else "work_outage_failures_evt"] += float(population_weight)
                continue
            row["charging_attempts_evt"] += float(population_weight)
            row["queue_failures_evt"] += float(population_weight)
            continue
        if reason not in failed_reasons:
            continue
        row["charging_attempts_evt"] += float(population_weight)
        row["queue_failures_evt"] += float(population_weight)
        if reason in {"queue_timeout", "no_time_after_queue"}:
            row["_wait_values"].append(_realized_deferred_wait_h(event))
            row["_projected_wait_values"].append(_projected_deferred_wait_h(event))
            row["_patience_cap_values"].append(_patience_cap_h(event))
        if reason == "queue_timeout":
            row["queue_timeout_events_evt"] += float(population_weight)
        else:
            row["no_time_after_queue_events_evt"] += float(population_weight)

    # 2026-05-14: stranded events (home/work outage + battery exhaustion +
    # no_station_available) count as failed intended attempts for the
    # system-level R_Conn_all metric. They are NOT included in the
    # public-only r_conn_evt because they did not reach a public station.
    if stranded_events:
        home_work_outage_reasons = {
            "home_power_outage", "work_power_outage",
            "home_shed_relay_outage", "work_shed_relay_outage",
            "home_load_shedding", "work_load_shedding",
            "home_relay_isolation", "work_relay_isolation",
            "home_protection_unavailable", "work_protection_unavailable",
        }
        battery_reasons = {
            "battery_critical_in_trip",
            "battery_depleted",
            "battery_depleted_idle",
            "battery_critical_idle",
        }
        no_station_reasons = {"no_station_available"}
        all_strand_failure_reasons = (
            home_work_outage_reasons | battery_reasons | no_station_reasons
        )
        for event in stranded_events:
            reason = str(event.get("reason", ""))
            if reason not in all_strand_failure_reasons:
                continue
            district_id = int(event.get("district_id", -1))
            time_bin = _bin_from_event(event)
            row = keyed.get((district_id, time_bin))
            if row is None:
                continue
            row["charging_attempts_all_evt"] += float(population_weight)
            row["intent_failures_all_evt"] += float(population_weight)
            if reason == "home_power_outage":
                row["home_outage_failures_evt"] += float(population_weight)
            elif reason == "work_power_outage":
                row["work_outage_failures_evt"] += float(population_weight)
            elif reason == "home_load_shedding":
                row["home_load_shedding_failures_evt"] += float(population_weight)
            elif reason == "work_load_shedding":
                row["work_load_shedding_failures_evt"] += float(population_weight)
            elif reason == "home_relay_isolation":
                row["home_relay_isolation_failures_evt"] += float(population_weight)
            elif reason == "work_relay_isolation":
                row["work_relay_isolation_failures_evt"] += float(population_weight)
            elif reason in {"home_shed_relay_outage", "home_protection_unavailable"}:
                row["home_other_protection_failures_evt"] += float(population_weight)
            elif reason in {"work_shed_relay_outage", "work_protection_unavailable"}:
                row["work_other_protection_failures_evt"] += float(population_weight)
            elif reason in battery_reasons:
                row["battery_critical_failures_evt"] += float(population_weight)
            elif reason in no_station_reasons:
                row["no_station_failures_evt"] += float(population_weight)

    for row in keyed.values():
        waits = row.pop("_wait_values")
        projected_waits = row.pop("_projected_wait_values")
        patience_caps = row.pop("_patience_cap_values")
        if waits:
            row["queue_wait_mean_h_evt"] = float(np.mean(waits))
            row["queue_wait_p95_h_evt"] = float(np.percentile(waits, 95))
            row["queue_wait_max_h_evt"] = float(np.max(waits))
        if projected_waits:
            row["projected_queue_delay_mean_h_evt"] = float(np.mean(projected_waits))
            row["projected_queue_delay_p95_h_evt"] = float(np.percentile(projected_waits, 95))
            row["projected_queue_delay_max_h_evt"] = float(np.max(projected_waits))
        if patience_caps:
            row["queue_patience_cap_mean_h_evt"] = float(np.mean(patience_caps))
        attempts = float(row["charging_attempts_evt"])
        if attempts > 0.0:
            row["r_conn_evt"] = max(0.0, 1.0 - float(row["queue_failures_evt"]) / attempts)
            row["r_conn_evt_5min"] = max(
                0.0,
                1.0
                - (
                    float(row["queue_wait_gt5min_events_evt"])
                    + float(row["queue_failures_evt"])
                )
                / attempts,
            )
            row["r_conn_evt_15min"] = max(
                0.0,
                1.0
                - (
                    float(row["queue_wait_gt15min_events_evt"])
                    + float(row["queue_failures_evt"])
                )
                / attempts,
            )
        attempts_all = float(row["charging_attempts_all_evt"])
        if attempts_all > 0.0:
            row["r_conn_all_evt"] = max(
                0.0,
                1.0 - float(row["intent_failures_all_evt"]) / attempts_all,
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["district_id", "time_bin"]).reset_index(drop=True)

def _legacy_mode_settings(config_data: dict, execution_mode: str, *, resume=False, checkpoint_dir=None, workers_within=1):
    """gridfix2 (task 3): validate the legacy switches. Returns (legacy_dev44_compat, max passes, non convergence
    policy). simulation.legacy_dev44_compat (default false) is for before and after comparisons only and applies to
    legacy_daily only. The corrected legacy path refuses what its per day fixed point cannot replay."""
    sim = config_data.get("simulation") or {}
    compat = bool(sim.get("legacy_dev44_compat", False))
    if compat and execution_mode != "legacy_daily":
        raise ValueError("simulation.legacy_dev44_compat applies to execution_mode 'legacy_daily' only")
    fp_max = int(sim.get("legacy_fixed_point_max_iterations", 10))
    policy = str(sim.get("legacy_fixed_point_on_nonconvergence", "error")).lower()
    if execution_mode == "legacy_daily" and not compat:
        if resume or checkpoint_dir is not None or workers_within > 1:
            raise ValueError("Corrected legacy_daily (gridfix2 fixed point) does not support checkpoints, resume or chunked workers; set simulation.legacy_dev44_compat to reproduce dev44")
        if config_data.get("shed_schedule_source"):
            raise ValueError("Corrected legacy_daily computes the same day shed schedule itself; shed_schedule_source (a future oracle) is refused")
        if fp_max < 1 or policy not in ("error", "warn"):
            raise ValueError("simulation.legacy_fixed_point_max_iterations must be >= 1 and legacy_fixed_point_on_nonconvergence 'error' or 'warn'")
    return compat, fp_max, policy


def _legacy_fp_snapshot(agents, station_queues, trace_rows, carryover_by_day, day, frame_lists, legacy_grid) -> dict:
    """gridfix2 (task 3): everything a corrected legacy_daily pass changes and that outlives the pass, taken at the
    start of the day so that pass k >= 2 starts from exactly the same state as pass 1 (agents, station queue
    objects, run level lists, the next day's carryover, the grid). Per agent random streams are reseeded per day
    (seed + day x 1,000,003 + agent id), so every pass draws the same numbers."""
    return {
        "agents": [deepcopy(vars(a)) for a in agents],
        "queues": {sid: deepcopy(vars(q)) for sid, q in station_queues.items()},
        "n_trace": len(trace_rows),
        "frames": [len(x) for x in frame_lists],
        "next_carry": (int(day) + 1 in carryover_by_day, list(carryover_by_day.get(int(day) + 1, []))),
        "grid": legacy_grid.snapshot(),
    }


def _legacy_fp_restore(snap, agents, station_queues, trace_rows, carryover_by_day, day, frame_lists, legacy_grid) -> None:
    for a, saved in zip(agents, snap["agents"]):
        a.__dict__.update(deepcopy(saved))
    for sid, saved in snap["queues"].items():
        station_queues[sid].__dict__.update(deepcopy(saved))
    del trace_rows[snap["n_trace"]:]
    for lst, n in zip(frame_lists, snap["frames"]):
        del lst[n:]
    present, items = snap["next_carry"]
    carryover_by_day.pop(int(day) + 1, None)
    if present:
        carryover_by_day[int(day) + 1] = list(items)
    legacy_grid.restore(snap["grid"])


def _legacy_fp_accept_tail_cuts(cuts, agents, trace_rows, charging_event_frames, log_rows) -> None:
    """gridfix2 (task 3): a public session that crossed midnight and was cut on the accepted pass of the next day
    is shortened where it is recorded (the previous day's charging event and trace). The agent's state of charge
    was already reduced at the start of each pass."""
    for cut in cuts:
        origin = cut.get("origin") or {}
        removed = float(cut["removed_energy_kwh"])
        frame_idx, row = origin.get("frame"), origin.get("row")
        if frame_idx is not None and frame_idx < len(charging_event_frames) and row is not None:
            frame = charging_event_frames[frame_idx]
            if 0 <= row < len(frame):
                idx = frame.index[row]
                cap = next((float(a.battery_capacity_kwh) for a in agents if int(a.agent_id) == int(cut["agent_id"])), float("nan"))
                frame.loc[idx, "energy_kwh"] = max(0.0, float(frame.loc[idx, "energy_kwh"]) - removed)
                frame.loc[idx, "end_time_h"] = 24.0 * (int(cut["day"]) - int(origin.get("day", int(cut["day"]) - 1))) + float(cut["cut_at_h"])
                if "soc_after_charge_percent" in frame.columns and math.isfinite(cap) and cap > 0:
                    frame.loc[idx, "soc_after_charge_percent"] = float(frame.loc[idx, "soc_after_charge_percent"]) - 100.0 * removed / cap
                frame.loc[idx, "legacy_cut_next_day_reason"] = str(cut["reason"])
        if origin.get("day") is not None:
            for t in trace_rows:
                if int(t.get("day", -1)) == int(origin["day"]) and int(t.get("agent_id", -1)) == int(cut["agent_id"]):
                    t["charged_energy_kwh"] = max(0.0, float(t.get("charged_energy_kwh", 0.0)) - removed)
                    break
        log_rows.append({k: v for k, v in cut.items() if k != "origin"} | {"origin_day": origin.get("day")})


def _check_emergency_shed_mode(config_data: dict, execution_mode: str) -> None:
    """gridfix3 (task A): stepwise emergency shedding needs per charger gating, which only the chronological runtime
    has; legacy_daily (out of scope) gates whole districts and keeps the gridfix2 behaviour."""
    mode = str((config_data.get("grid_reactive") or {}).get("emergency_shed_mode", "district")).lower()
    if execution_mode == "legacy_daily" and mode != "district":
        raise ValueError("grid_reactive.emergency_shed_mode 'stepwise' needs simulation.execution_mode 'chronological' (gridfix3: legacy_daily gates whole districts only)")


CAUSAL_ACCESS_MODES = ("free", "free_legacy", "physical")


def _check_causal_access_mode(config_data: dict) -> None:
    """gridfix6 (check S16): a chronological run must name its public charger access rule; no silent default.

    'free'        six district (RBTS) rule from gridfix6: the car drives from its activity to the chosen public charger
                  and back before its planned departure (agent_day.py, gridfix6 block in _execute_charge_steps_core).
    'free_legacy' the gridfix5 rule (charger treated as if at the activity, 5-10 min access time, no drive except a
                  relocation); kept only to reproduce the frozen production runs byte for byte.
    'physical'    exact road access (Berlin) and the dev9/dev27 RBTS physical mode, unchanged.
    dev44 to gridfix5 read the key with a 'physical' default, so a config without it ran the physical mode silently. Every
    production campaign config (716 RBTS 'free', 57 Berlin 'physical') states the key. legacy_daily ignores it."""
    if str((config_data.get("simulation") or {}).get("execution_mode")) != "chronological":
        return
    cp = config_data.get("charging_parameters") or {}
    mode = cp.get("causal_access_mode")
    if mode is None:
        raise ValueError("charging_parameters_override.causal_access_mode must be written explicitly in chronological runs: "
                         "'free' (gridfix6: drive to the public charger and back), 'free_legacy' (gridfix5 rule, reproduces "
                         "the production runs) or 'physical' (exact road access, Berlin); gridfix6 removed the silent default")
    if str(mode).lower() not in CAUSAL_ACCESS_MODES:
        raise ValueError(f"charging_parameters.causal_access_mode must be one of {CAUSAL_ACCESS_MODES} (got {mode!r})")
    if str(mode).lower() == "free" and not bool(cp.get("relocation_return_leg", True)):
        raise ValueError("charging_parameters.relocation_return_leg=false is not available with causal_access_mode 'free' "
                         "(gridfix6: every public charge drives back to the activity); use 'free_legacy' to reproduce gridfix5")


def _run_power_flow_no_voltage_without_ac(net) -> tuple[list[float], list[float], str]:
    """gridfix3 (task B2), chronological path: as _run_power_flow_with_fallback, but a solve without an AC solution
    (DC fallback or failed) returns NaN bus voltages instead of 0.0 pu, so no reader can take them for a measured
    voltage (a DC power flow has no voltage magnitude). The mode string ('dc_fallback', 'failed') is unchanged, and AC
    results are returned unchanged (0.0 pu at de-energised buses, as before). Production runs never reach a non AC
    solve (gridfix2 scan: 0 of 6,028,272 bus rows), so their outputs are identical. legacy_daily and the dev44
    protection aware evaluation keep _run_power_flow_with_fallback."""
    vm, line, mode = _run_power_flow_with_fallback(net)
    if mode != "ac":
        vm = [float("nan")] * len(vm)
    return vm, line, mode


_PF_CATCH_ALL = [False]  # gridfix7 (S29): legacy switch power_flow_catch_all of the running scenario


def _run_power_flow_with_fallback(net) -> tuple[list[float], list[float], str]:
    """AC power flow with two retries (looser tolerance, flat start), then a DC power flow, then 'failed'.

    gridfix7 (check S29): only the documented non-convergence failures (pandapower LoadflowNotConverged, a singular
    system matrix) move on to the next attempt; each failed attempt is recorded with its cause (gridfix7.PF_FAILURES,
    written to power_flow_failures.csv); any other exception (a programming or data error) is raised. Legacy switch
    power_flow_catch_all: every exception is treated as non-convergence (dev44 to gridfix6), still recorded."""
    import pandapower as pp

    # pandapower and sparse backends can report a genuine solve failure as a
    # RuntimeError.  Treat that as non-convergence, but continue to raise
    # unrelated programming/data exceptions unless legacy catch-all is set.
    catch = Exception if _PF_CATCH_ALL[0] else (_gf7.convergence_errors() + (RuntimeError,))
    _gf7.PF_COUNTER[0] += 1
    call = _gf7.PF_COUNTER[0]
    attempts = [
        {"max_iteration": 10, "tolerance_mva": 1e-8},
        {"max_iteration": 50, "tolerance_mva": 1e-4},
        {"max_iteration": 50, "tolerance_mva": 1e-4, "init": "flat"},
    ]
    for _i, kwargs in enumerate(attempts, 1):
        try:
            pp.runpp(net, **kwargs)
            return (
                [
                    float(v) if math.isfinite(float(v)) else 0.0
                    for v in net.res_bus["vm_pu"].tolist()
                ],
                [
                    float(v) if math.isfinite(float(v)) else 0.0
                    for v in net.res_line["loading_percent"].tolist()
                ],
                "ac",
            )
        except catch as exc:
            _gf7.record_pf_failure(call, _i, "ac", kwargs, exc, unexpected=not isinstance(exc, _gf7.convergence_errors()))
            continue

    try:
        pp.rundcpp(net)
        line_loading = (
            net.res_line["loading_percent"].tolist()
            if hasattr(net, "res_line") and "loading_percent" in net.res_line
            else [float("nan")] * len(net.line)
        )
        return (
            [float("nan")] * len(net.bus),
            [float("nan")] * len(net.line),
            "dc_fallback",
        )
    except catch as exc:
        _gf7.record_pf_failure(call, len(attempts) + 1, "dc", {}, exc, unexpected=not isinstance(exc, _gf7.convergence_errors()))
        return (
            [float("nan")] * len(net.bus),
            [float("nan")] * len(net.line),
            "failed",
        )

def _run_daily_power_flow(
    day: int,
    day_type: str,
    config_data: dict,
    base_load_profile_df: pd.DataFrame,
    district_charge_load_mw: dict[int, list[float]],
    time_bins_per_day: int,
    time_step_minutes: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    power_cfg = deepcopy(config_data["power"])
    base_pf = float(power_cfg.get("base_power_factor", power_cfg["power_factor"]))
    evse_pf = float(power_cfg.get("evse_power_factor", 0.99))
    base_reactive_multiplier = math.tan(math.acos(base_pf))
    ev_reactive_multiplier = math.tan(math.acos(evse_pf))
    case = PowerCase(config_data, base_load_profile_df)
    generation_capacity_mw = case.capacity_mw
    district_rows = []
    bus_rows = []
    line_rows = []
    # 2026-05-16 REALISTIC RELAY DEAD-CHARGER GATE.
    # Track which districts' buses are genuinely DISCONNECTED FROM GENERATION
    # after the relay trips (a topology-connectivity test on the post-trip
    # network), excluding the scheduled-outage district which is handled
    # separately. Topology is used rather than the solved voltage because the
    # AC power flow flaps to spurious 0 V at multiple buses during a scheduled
    # outage (non-convergence of the islanded sub-network); voltage is not a
    # trustworthy relay-collapse signal during outage bins. The old heuristic
    # ("any line into the bus tripped → whole district dead") spuriously
    # blacked out buses (e.g. the slack bus 1) that physically cannot lose
    # power from a single line trip.
    _relay_voltage_isolated: set[int] = set()
    # Per-bin relay-isolated district sets for this day. The published set is
    # consulted at PER-BIN resolution by the next day's agent loop, so a
    # relay trip that resets within 8 h does not contaminate a whole
    # subsequent day (the day-granular union was over-counting badly).
    _relay_isolated_by_bin: dict[int, set[int]] = {}
    try:
        import pandapower.topology as _pp_topology  # noqa: WPS433
    except Exception:
        _pp_topology = None

    if case.dispatch_basis != "total_load":  # dev40-G2 is implemented in the chronological grid only
        raise NotImplementedError("power.dispatch_basis='connected_load' requires simulation.execution_mode='chronological'")
    for time_bin in range(time_bins_per_day):
        scenario_net = case.make_net()
        base_net = case.make_net()
        base_loads = case.base_loads(time_bin)
        system_base_load_mw = float(sum(base_loads.values()))
        system_ev_load_mw = float(sum(float(district_charge_load_mw[d][time_bin]) for d in case.districts))
        system_total_load_mw = system_base_load_mw + system_ev_load_mw
        case.set_loads(base_net, base_loads, {d: 0.0 for d in case.districts},
                       base_reactive_multiplier, ev_reactive_multiplier)
        case.set_loads(scenario_net, base_loads, {d: float(district_charge_load_mw[d][time_bin]) for d in case.districts},
                       base_reactive_multiplier, ev_reactive_multiplier)
        case.dispatch(base_net, system_base_load_mw)
        case.dispatch(scenario_net, system_total_load_mw)

        outage_districts = outage_districts_at(
            day=day,
            hour_in_day=time_bin * time_step_minutes / 60.0,
            outage_config=config_data["outage"],
        )
        # merge any currently-shedding districts into the effective outage
        # set for this bin. LoadSheddingState is stashed by run_simulation().
        _shed_state = config_data.get("_shed_state")
        _shed_set = set()
        if _shed_state is not None and hasattr(_shed_state, "enabled") and _shed_state.enabled:
            _absolute_time_h = float((int(day) - 1) * 24.0 + time_bin * time_step_minutes / 60.0)
            _shed_set = set(_shed_state.active_districts_at(_absolute_time_h))
        effective_outage = set(outage_districts) | _shed_set
        for district_id in sorted(effective_outage):
            case.apply_outage(scenario_net, int(district_id))
            case.apply_outage(base_net, int(district_id))

        # before solving, disable any lines tripped on previous bins.
        _relay_state = config_data.get("_relay_state")
        if _relay_state is not None and hasattr(_relay_state, "prepare_interval"):
            _relay_state.prepare_interval(
                day=day,
                hour_in_day=time_bin * time_step_minutes / 60.0,
            )
        if _relay_state is not None and hasattr(_relay_state, "tripped_line_ids"):
            for lid in _relay_state.tripped_line_ids:
                if lid in scenario_net.line.index:
                    scenario_net.line.loc[lid, "in_service"] = False

        base_vm, _base_line_loading, base_solver_mode = _run_power_flow_with_fallback(base_net)
        scenario_vm, line_loading, scenario_solver_mode = _run_power_flow_with_fallback(scenario_net)

        # relay check + shed trigger (both post-solve)
        if _relay_state is not None and hasattr(_relay_state, "update_and_trip"):
            _relay_state.update_and_trip(
                scenario_net,
                day=day,
                hour_in_day=time_bin * time_step_minutes / 60.0,
                solver_mode=scenario_solver_mode,
            )
        if _shed_state is not None and hasattr(_shed_state, "update"):
            _shed_state.update(
                scenario_net,
                day=day,
                hour_in_day=time_bin * time_step_minutes / 60.0,
                solver_mode=scenario_solver_mode,
            )
        _outaged_now = outage_districts_at(
            day=day,
            hour_in_day=time_bin * time_step_minutes / 60.0,
            outage_config=config_data["outage"],
        )
        outage_active = bool(_outaged_now)

        # Record relay-caused bus isolation by the relay's MARGINAL effect: a
        # district is relay-dead iff it is not serviceable WITH the tripped
        # lines out of service but WOULD be serviceable if those same lines were
        # back in service, holding the scheduled outage constant.
        _rs_now = config_data.get("_relay_state")
        _tripped_now = (
            set(int(x) for x in _rs_now.tripped_line_ids)
            if (_rs_now is not None and getattr(_rs_now, "tripped_line_ids", None))
            else set()
        )
        _protection_aware_cfg = config_data.get("protection_aware") or {}
        if _tripped_now and bool(_protection_aware_cfg.get("enabled", False)):
            try:
                _eval = evaluate_relay_serviceability(
                    scenario_net,
                    power_cfg,
                    day=int(day),
                    time_bin=int(time_bin),
                    hour_of_day=float(time_bin * time_step_minutes / 60.0),
                    tripped_line_ids=set(_tripped_now),
                    scheduled_outage_districts=set(int(x) for x in _outaged_now),
                    run_power_flow=_run_power_flow_with_fallback,
                    options=_protection_aware_cfg,
                )
                if bool(_protection_aware_cfg.get("export_trace", True)):
                    config_data.setdefault("_protection_aware_trace_rows", []).extend(_eval.trace_rows)
                _bin_set = set(int(x) for x in _eval.relay_dead_districts)
                if _bin_set:
                    _relay_voltage_isolated.update(_bin_set)
                    _relay_isolated_by_bin[int(time_bin)] = _bin_set
            except Exception as _exc:
                LOGGER.warning("protection-aware relay serviceability failed: %s", _exc)
        elif _tripped_now and _pp_topology is not None:
            try:
                # A bus is "supplied" if it can reach ANY generation, not only
                # the ext_grid slack. District 2 (bus index 1) hosts 8 local
                # generators (~150 MW); islanding it from the slack does NOT
                # de-energise it. Treat every ext_grid bus AND every gen bus
                # as a supply point.
                _supply_buses = set(int(b) for b in scenario_net.ext_grid.bus.tolist())
                if len(scenario_net.gen):
                    _supply_buses |= set(int(b) for b in scenario_net.gen.bus.tolist())
                _unsup_with = set(
                    int(b) for b in _pp_topology.unsupplied_buses(scenario_net, slacks=_supply_buses)
                )
                # Counterfactual: re-energise the relay-tripped lines only.
                _saved = {}
                for _li in _tripped_now:
                    if _li in scenario_net.line.index:
                        _saved[_li] = bool(scenario_net.line.loc[_li, "in_service"])
                        scenario_net.line.loc[_li, "in_service"] = True
                _unsup_without = set(
                    int(b) for b in _pp_topology.unsupplied_buses(scenario_net, slacks=_supply_buses)
                )
                # restore
                for _li, _v in _saved.items():
                    scenario_net.line.loc[_li, "in_service"] = _v
                _relay_marginal = _unsup_with - _unsup_without
                _bin_set: set[int] = set()
                for _b in _relay_marginal:
                    _d = case.bus_to_district.get(int(_b), -1)
                    if _d in _outaged_now:
                        continue
                    if _d in case.districts:
                        _relay_voltage_isolated.add(_d)
                        _bin_set.add(_d)
                if _bin_set:
                    _relay_isolated_by_bin[int(time_bin)] = _bin_set
            except Exception:
                pass

        undervoltage_threshold_pu = float(power_cfg.get("undervoltage_threshold_pu", 0.90))
        bus_to_district = {bus + 1: district for bus, district in case.bus_to_district.items()}
        nvd_by_district: dict[int, list[dict[str, float]]] = defaultdict(list)
        for bus_idx, scenario_raw in enumerate(scenario_vm, start=1):
            district_for_bus = bus_to_district.get(int(bus_idx))
            if district_for_bus is None:
                continue
            scenario_vm_eff = (
                float(scenario_raw)
                if math.isfinite(float(scenario_raw))
                else 0.0
            )
            base_raw = float(base_vm[bus_idx - 1])
            base_vm_eff = (
                base_raw
                if math.isfinite(base_raw) and abs(base_raw) > 1e-9
                else 1.0
            )
            nvd_by_district[int(district_for_bus)].append(
                calculate_nvd_both(
                    scenario_vm_eff,
                    base_vm_eff,
                    undervoltage_threshold_pu=undervoltage_threshold_pu,
                )
            )
        for district_id in case.districts:
            district_nvd = nvd_by_district.get(int(district_id), [])
            if district_nvd:
                nvd = {
                    "nvd_abs": max(float(item["nvd_abs"]) for item in district_nvd),
                    "nvd_delta": max(float(item["nvd_delta"]) for item in district_nvd),
                    "nvd_below_floor": max(float(item["nvd_below_floor"]) for item in district_nvd),
                    "nvd_paper": max(float(item["nvd_paper"]) for item in district_nvd),
                }
            else:
                nvd = calculate_nvd_both(
                    float(scenario_vm[case.district_buses[district_id][0]]),
                    float(base_vm[case.district_buses[district_id][0]]),
                    undervoltage_threshold_pu=undervoltage_threshold_pu,
                )
            district_bus_indices = {
                int(bus_id) - 1
                for bus_id, bus_district in bus_to_district.items()
                if int(bus_district) == int(district_id)
            }
            district_line_loading = [float(line_loading[idx]) / 100.0 for idx in case.district_lines[district_id]]

            district_rows.append(
                {
                    "day": int(day),
                    "day_type": str(day_type),
                    "district_id": int(district_id),
                    "time_bin": int(time_bin),
                    "hour_of_day": float(time_bin * time_step_minutes / 60.0),
                    "base_load_mw": float(base_loads[district_id]),
                    "ev_load_mw": float(district_charge_load_mw[district_id][time_bin]),
                    "total_load_mw": float(base_loads[district_id] + district_charge_load_mw[district_id][time_bin]),
                    "system_base_load_mw": float(system_base_load_mw),
                    "system_ev_load_mw": float(system_ev_load_mw),
                    "system_total_load_mw": float(system_total_load_mw),
                    "generation_capacity_mw": float(generation_capacity_mw),
                    "generation_headroom_mw": float(generation_capacity_mw - system_total_load_mw),
                    "over_generation_limit": bool(system_total_load_mw > generation_capacity_mw + 1e-9),
                    "outage_active": bool(outage_active),
                    "nvd_abs": float(nvd["nvd_abs"]),
                    "nvd_delta": float(nvd["nvd_delta"]),
                    "nvd_below_floor": float(nvd.get("nvd_below_floor", float("nan"))),
                    "nvd_paper": float(nvd.get("nvd_paper", float("nan"))),
                    "tlr": float(max(district_line_loading) if district_line_loading else 0.0),
                    "power_flow_mode": str(scenario_solver_mode),
                    "base_power_flow_mode": str(base_solver_mode),
                }
            )
        for bus_idx, vm_pu in enumerate(scenario_vm, start=1):
            vm_export = float(vm_pu) if math.isfinite(float(vm_pu)) else 0.0
            base_vm_raw = float(base_vm[bus_idx - 1])
            base_vm_export = (
                base_vm_raw
                if math.isfinite(base_vm_raw) and abs(base_vm_raw) > 1e-9
                else 1.0
            )
            bus_rows.append(
                {
                    "day": int(day),
                    "time_bin": int(time_bin),
                    "bus_id": int(bus_idx),
                    "vm_pu": float(vm_export),
                    "base_vm_pu": float(base_vm_export),
                    "power_flow_mode": str(scenario_solver_mode),
                    "base_power_flow_mode": str(base_solver_mode),
                }
            )
        for line_idx, loading_percent in enumerate(line_loading):
            loading_export = (
                float(loading_percent)
                if math.isfinite(float(loading_percent))
                else 0.0
            )
            line_rows.append(
                {
                    "day": int(day),
                    "time_bin": int(time_bin),
                    "line_id": str(scenario_net.line.loc[line_idx, "name"]),
                    "loading_percent": float(loading_export),
                    "tlr": float(loading_export) / 100.0,
                    "power_flow_mode": str(scenario_solver_mode),
                }
            )
    # Publish the relay-caused voltage-collapsed district set for the next
    # day's agent loop to consult (faithful replacement of the old
    # tripped-line→to-bus heuristic — see agent_day.py dead-charger gate).
    config_data["_relay_voltage_isolated_districts"] = set(_relay_voltage_isolated)
    config_data["_relay_isolated_by_bin"] = dict(_relay_isolated_by_bin)

    return pd.DataFrame(district_rows), pd.DataFrame(bus_rows), pd.DataFrame(line_rows)

def _build_system_summary_frame(
    day: int,
    day_type: str,
    state_frame: pd.DataFrame,
    district_charge_load_mw: dict[int, list[float]],
    base_load_profile_df: pd.DataFrame,
    line_loading_day: pd.DataFrame,
    district_qos_day: pd.DataFrame,
    time_bins_per_day: int,
    time_step_minutes: int,
    represented_population: float,
    generation_capacity_mw: float,
) -> pd.DataFrame:
    rows = []
    state_grouped = state_frame.groupby("time_bin", sort=True)
    qos_by_time = {
        int(time_bin): group
        for time_bin, group in district_qos_day.groupby("time_bin", sort=True)
    }
    line_by_time = {
        int(time_bin): group
        for time_bin, group in line_loading_day.groupby("time_bin", sort=True)
    }
    for time_bin in range(time_bins_per_day):
        state_group = state_grouped.get_group(time_bin) if time_bin in state_grouped.groups else pd.DataFrame()
        qos_group = qos_by_time.get(time_bin, pd.DataFrame())
        line_group = line_by_time.get(time_bin, pd.DataFrame())
        base_total_mw = _base_profile_total_for_bin(base_load_profile_df, time_bin)
        ev_total_mw = float(sum(float(district_charge_load_mw[district_id][time_bin]) for district_id in sorted(district_charge_load_mw)))
        tracked_population = float(
            state_group["eevd"].sum() + state_group["eevp"].sum() + state_group["eevc"].sum()
        ) if not state_group.empty else 0.0
        rows.append(
            {
                "day": int(day),
                "day_type": str(day_type),
                "time_bin": int(time_bin),
                "hour_of_day": float(time_bin * time_step_minutes / 60.0),
                "system_eevd": float(state_group["eevd"].sum()) if not state_group.empty else 0.0,
                "system_eevp": float(state_group["eevp"].sum()) if not state_group.empty else 0.0,
                "system_eevc": float(state_group["eevc"].sum()) if not state_group.empty else 0.0,
                "system_stranded": float(state_group["stranded"].sum()) if not state_group.empty else 0.0,
                "tracked_population": float(tracked_population),
                "represented_population": float(represented_population),
                "state_tracking_gap": float(represented_population - tracked_population),
                "state_tracking_gap_abs": float(abs(represented_population - tracked_population)),
                "system_base_load_mw": float(base_total_mw),
                "system_ev_load_mw": float(ev_total_mw),
                "system_total_load_mw": float(base_total_mw + ev_total_mw),
                "generation_capacity_mw": float(generation_capacity_mw),
                "generation_headroom_mw": float(generation_capacity_mw - (base_total_mw + ev_total_mw)),
                "over_generation_limit": bool(base_total_mw + ev_total_mw > generation_capacity_mw + 1e-9),
                "peak_line_tlr": float(line_group["tlr"].max()) if not line_group.empty else float("nan"),
                "max_nvd_delta": float(qos_group["nvd_delta"].max()) if not qos_group.empty else float("nan"),
                "power_flow_mode": str(qos_group["power_flow_mode"].mode().iloc[0]) if not qos_group.empty else "",
            }
        )
    return pd.DataFrame(rows)

def _write_agent_timestep_state_partition(
    results_root: Path,
    day: int,
    rows: list[dict],
    compression: str,
) -> dict:
    partitions_dir = results_root / "agent_timestep_states"
    partitions_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".csv.gz" if compression in ("gzip", "gzip_deterministic") else ".csv"  # dev39-F6 adds gzip_deterministic
    output_path = partitions_dir / f"day_{int(day):03d}{suffix}"
    from evcn.observability.state_export import OrderedStateRows, write_ordered_state_rows
    if isinstance(rows, OrderedStateRows):
        count = write_ordered_state_rows(rows, output_path, compression)
        return {"day": int(day), "path": str(output_path), "rows": count,
                "sha256": sha256_file(output_path)}
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["time_bin", "agent_id"]).reset_index(drop=True)
    if compression == "gzip":
        frame.to_csv(output_path, index=False, float_format="%.6f", lineterminator="\n", compression="gzip")
    elif compression == "gzip_deterministic":  # dev39-F6: fixed gzip header time, reproducible file hashes
        frame.to_csv(output_path, index=False, float_format="%.6f", lineterminator="\n", compression={"method": "gzip", "mtime": 0})
    else:
        frame.to_csv(output_path, index=False, float_format="%.6f", lineterminator="\n")
    return {
        "day": int(day),
        "path": str(output_path),
        "rows": int(len(frame)),
        "sha256": sha256_file(output_path),
    }

def _gf8_daily_energy_rows(charge_accounting_events: list[dict], cal: dict, day: int) -> list[dict]:
    """gridfix8 (S34): the charging energy of calendar day `day` by district: the runtime's service segments split at the
    calendar boundaries (the rows the charge counts and loads use) plus mobile recovery charges (S39, no grid
    session) split the same way."""
    from evcn.simulation.causal_observation import calendar_intervals
    rows = [{"district_id": int(e["district_id"]), "energy_kwh": float(e["energy_kwh"])} for e in charge_accounting_events]
    if "_mobile" not in cal:  # once per run
        cal["_mobile"] = [e for evs in cal["charging"].values() for e in evs
                          if str(e.get("location_kind")) == "recovery_mobile" and e.get("absolute_start_h") is not None]
    for e in calendar_intervals(cal["_mobile"], day):
        rows.append({"district_id": int(e["district_id"]), "energy_kwh": float(e["energy_kwh"])})
    return rows


def _summarize_daily_metrics(
    merged_day: pd.DataFrame,
    charging_events: list[dict],
    scenario_id: str,
    config_data: dict,
    population_weight: float,
) -> list[dict]:
    charging_df = pd.DataFrame(charging_events)
    rows = []
    for district_id, group in merged_day.groupby("district_id", sort=True):
        if charging_df.empty:
            aggregate_energy = 0.0
        else:
            aggregate_energy = float(
                charging_df.loc[charging_df["district_id"] == int(district_id), "energy_kwh"].sum()
            )
        aggregate_energy *= float(population_weight)
        rows.append(
            {
                "scenario_id": str(scenario_id),
                "location_key": str(config_data.get("location_key", "baseline")),
                "outage_duration_h": float(config_data["outage"].get("outage_duration_h", 0.0)),
                "district_id": int(district_id),
                "day": int(group["day"].iloc[0]),
                "day_type": str(group["day_type"].iloc[0]),
                "peak_uf": float(group["uf"].fillna(0.0).max()),
                "peak_nvd_delta": float(group["nvd_delta"].fillna(0.0).max()),
                "min_r_conn": float(group["r_conn"].fillna(1.0).min()),
                "min_r_conn_censored": (float(group["r_conn_censored"].min()) if "r_conn_censored" in group and group["r_conn_censored"].notna().any() else float("nan")),  # dev33-G5
                "zero_attempt_bins": (int((group["charging_attempts_evt"].fillna(0.0) <= 0.0).sum()) if "charging_attempts_evt" in group else -1),  # dev33-G5
                "min_r_conn_all_attempts_censored": (float(group["r_conn_all_attempts_censored"].min()) if "r_conn_all_attempts_censored" in group and group["r_conn_all_attempts_censored"].notna().any() else float("nan")),  # dev35-M3
                "peak_tlr_incl_transformers": (float(group["tlr_incl_transformers"].max()) if "tlr_incl_transformers" in group and group["tlr_incl_transformers"].notna().any() else float("nan")),  # dev35-M1
                "peak_nvd_delta_censored": (float(group["nvd_delta_censored"].max()) if "nvd_delta_censored" in group and group["nvd_delta_censored"].notna().any() else float("nan")),  # dev35-M2
                "peak_tlr": float(group["tlr"].fillna(0.0).max()),
                "peak_eevd": float(group["eevd"].fillna(0.0).max()),
                "peak_eevp": float(group["eevp"].fillna(0.0).max()),
                "peak_eevc": float(group["eevc"].fillna(0.0).max()),
                "peak_ev_load_mw": float(group["ev_load_mw"].fillna(0.0).max()) if "ev_load_mw" in group else 0.0,
                "peak_total_load_mw": float(group["total_load_mw"].fillna(0.0).max()) if "total_load_mw" in group else 0.0,
                "peak_system_ev_load_mw": float(group["system_ev_load_mw"].fillna(0.0).max()) if "system_ev_load_mw" in group else 0.0,
                "peak_system_total_load_mw": float(group["system_total_load_mw"].fillna(0.0).max()) if "system_total_load_mw" in group else 0.0,
                "min_generation_headroom_mw": float(group["generation_headroom_mw"].min()) if "generation_headroom_mw" in group else float("nan"),
                "generation_limit_violations": int(group["over_generation_limit"].fillna(False).astype(bool).sum()) if "over_generation_limit" in group else 0,
                "state_tracking_gap_max": float(group["state_tracking_gap_abs"].fillna(0.0).max()) if "state_tracking_gap_abs" in group else 0.0,
                "power_flow_fallback_bins": int(
                    (~group["power_flow_mode"].fillna("ac").eq("ac")).sum()
                ) if "power_flow_mode" in group else 0,
                "aggregate_charging_energy_kwh": float(aggregate_energy),
            }
        )
    return rows

def _reconcile_recovery_actions(
    rows: list[dict],
    terminal_rows: list[dict],
) -> list[dict]:
    """Apply the authoritative post-scheduler outcome to action telemetry."""
    terminals = {
        str(row.get("request_id", "")): row
        for row in terminal_rows
        if str(row.get("request_id", "")).strip()
    }
    reconciled = []
    for source in rows:
        row = dict(source)
        terminal = terminals.get(str(row.get("request_id", "")))
        if terminal is not None:
            outcome = terminal.get("final_terminal_outcome")
            if outcome is not None:
                row["terminal_outcome"] = outcome
            row["will_charge_after"] = bool(
                terminal.get("will_charge_after", False)
            )
            station_id = terminal.get("station_id")
            district_id = terminal.get("district_id")
            if (
                outcome != "skipped"
                and station_id is not None
                and district_id is not None
            ):
                row["selected_station_id"] = station_id
                row["selected_district"] = district_id
            elif outcome == "deferred_by_district_agent" and district_id is not None:
                row["selected_station_id"] = None
                row["selected_district"] = district_id
        reconciled.append(row)
    return reconciled


def _write_outputs(
    results_root: Path,
    config_data: dict,
    traces_df: pd.DataFrame,
    station_history_df: pd.DataFrame,
    aggregated_metrics_df: pd.DataFrame,
    daily_metrics_df: pd.DataFrame,
    system_summary_df: pd.DataFrame,
    bus_voltages_df: pd.DataFrame,
    line_loading_df: pd.DataFrame,
    tipping_summary_df: pd.DataFrame,
    stranded_df: pd.DataFrame,
    deferred_df: pd.DataFrame,
    charging_events_df: pd.DataFrame,
    recovery_actions_df: pd.DataFrame,
    energy_balance_df: pd.DataFrame,
    agent_state_manifest_df: pd.DataFrame,
) -> dict[str, str]:
    # config_snapshot must reflect actual num_days / scenario, not a stale
    # hardcoded string. Derive mode dynamically.
    scenario_id = str(config_data.get("scenario_id", "ad_hoc"))
    num_days = int(config_data.get("simulation", {}).get("num_days", 0))
    config_data = dict(config_data)
    config_data["mode"] = f"{scenario_id}_{num_days}d"
    # Strip underscore-prefixed runtime objects (_relay_state, _shed_state, _current_day)
    # which are stashed at runtime and NOT JSON-serializable. They are internal-only
    # runtime state, never part of the reproducible-config snapshot.
    _serializable_config = {k: v for k, v in config_data.items() if not str(k).startswith("_")}
    # dev33-G6 (trust audit F10): default-on behaviour switches are read with .get(key, default) and were invisible in
    # the snapshot. Record, for each, where a value was found (search order: charging_parameters, its exact_road_access
    # block, station_selection) or that the code default applies.
    _cp6 = dict(config_data.get("charging_parameters") or {}); _era6 = dict(_cp6.get("exact_road_access") or {}); _ss6 = dict(config_data.get("station_selection") or {})
    _defaults6 = {"causal_access_mode": "physical", "terminal_lookahead": True, "next_opportunity_is_next_trip": True, "same_node_access_km": 2.0,
                  "physical_access_max_km": 20.0, "physical_nearest_search": True, "depleted_tow_to_nearest_charger": True,
                  "return_to_plan_start": True, "terminal_stay_until_next_departure": True, "scheduler_load_balance_threshold_h": 0.0,
                  "scheduler_relocation_range_fraction": 0.5, "free_access_time_min_h": 5.0 / 60.0, "free_access_time_max_h": 0.0,
                  "same_node_station_transfer_min_h": 8.0 / 60.0, "same_node_station_transfer_max_h": 12.0 / 60.0,
                  "immobile_min_stay_h": 12.0, "stranded_soc_floor_percent": 5.0, "physical_relocation_bounded": True, "physical_relocation_candidates": 12, "immobile_relocate_wait_h": 0.25}
    _prov6 = {}
    for _k6, _d6 in _defaults6.items():
        _src6 = ("charging_parameters" if _k6 in _cp6 else "charging_parameters.exact_road_access" if _k6 in _era6
                 else "station_selection" if _k6 in _ss6 else "code_default")
        _prov6[_k6] = {"value": _cp6.get(_k6, _era6.get(_k6, _ss6.get(_k6, _d6))), "source": _src6, "code_default": _d6}
    # gridfix6: the relocation switches default to true in the 'free' access rule and to false otherwise (gridfix5)
    _free6 = str(_cp6.get("causal_access_mode", "physical")).lower() == "free"
    for _k6 in ("relocation_rank_with_transfer", "relocation_return_leg"):
        _prov6[_k6] = {"value": bool(_cp6.get(_k6, _free6)), "source": "charging_parameters" if _k6 in _cp6 else "code_default",
                       "code_default": _free6}
    # gridfix7: the S9 default (true in 'free' unless the legacy switch) and the legacy switches of the run
    _leg7 = dict(config_data.get("_gf7_legacy") or {})
    _ref7 = bool(not _leg7.get("retry_state_refreshed_once", False))  # gridfix22 (fix 6): every chronological access mode
    _prov6["secondary_search_refresh_each_retry"] = {"value": bool(_ss6.get("secondary_search_refresh_each_retry", _ref7)),
                                                     "source": "station_selection" if "secondary_search_refresh_each_retry" in _ss6 else "code_default",
                                                     "code_default": _ref7}
    _prov6["gridfix7_legacy_behaviour"] = {"value": _leg7, "source": "simulation.legacy_reproduction / simulation.legacy_behaviour",
                                           "code_default": {k: False for k in _leg7}}
    _serializable_config["behaviour_switch_provenance"] = _prov6
    # gridfix19 (check P10): the router cache limits and the predecessor table in effect for this run (the derivation notes
    # copied from the input configuration describe earlier engine versions)
    _serializable_config["gridfix19_effective_router_limits"] = _gf19_router_limits()
    config_snapshot_path = results_root / "config_snapshot.json"
    config_snapshot_path.write_text(json.dumps(_serializable_config, indent=2, sort_keys=True), encoding="utf-8")
    output_frames = {
        "agent_day_traces.csv": traces_df,
        "station_queue_history.csv": station_history_df,
        "aggregated_metrics.csv": aggregated_metrics_df,
        "daily_metrics.csv": daily_metrics_df,
        "system_time_series.csv": system_summary_df,
        "bus_voltages.csv": bus_voltages_df,
        "line_loading.csv": line_loading_df,
        "tipping_summary.csv": tipping_summary_df,
        "stranded_events.csv": stranded_df,
        "deferred_events.csv": deferred_df,
        "charging_events.csv": charging_events_df,
        "energy_balance_per_bin.csv": energy_balance_df,
        "agent_timestep_state_partitions.csv": agent_state_manifest_df,
    }
    protection_rows = config_data.get("_protection_aware_trace_rows") or []
    if protection_rows:
        output_frames["protection_aware_serviceability.csv"] = pd.DataFrame(protection_rows)
    if recovery_actions_df is not None and not recovery_actions_df.empty:
        output_frames["recovery_actions.csv"] = recovery_actions_df
    output_paths = {}
    for filename, frame in output_frames.items():
        if frame is None:  # gridfix18: not written in this output mode (gridfix18.DASHBOARD_AUDIT_FILES)
            continue
        path = results_root / filename
        if isinstance(frame, pd.DataFrame):  # gridfix18: same bytes, faster formatting (spill.fast_to_csv)
            from evcn.simulation.spill import fast_to_csv as _fast_to_csv
            with open(path, "w", newline="", encoding="utf-8") as _fh:
                _fast_to_csv(frame, _fh, float_format="%.6f", lineterminator="\n")
        else:  # gridfix18: _GF18Traces / _GF18Concat write from disk
            frame.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")
        output_paths[filename.replace(".csv", "_path")] = str(path)
    output_paths["config_snapshot_path"] = str(config_snapshot_path)
    return output_paths

def _compute_energy_balance_frame(
    charging_events_df: pd.DataFrame,
    traces_df: pd.DataFrame,
    time_step_minutes: int,
    agent_capacity_by_id: dict[int, float],
) -> pd.DataFrame:
    """per-bin energy-balance diagnostic.

    Checks that Σ delivered_kwh ≈ Σ (soc_gain × capacity) per (day, time_bin).
    Raises if |residual_rel| > tolerance_rel on any bin.
    """
    if charging_events_df is None or charging_events_df.empty:
        return pd.DataFrame(columns=[
            "day", "time_bin", "delivered_kwh", "soc_gain_kwh", "residual_kwh", "residual_rel"
        ])
    if traces_df is not None and not traces_df.empty and "charged_energy_kwh" in traces_df.columns:
        delivered_by_day = (
            charging_events_df.groupby("day", sort=True)["energy_kwh"]
            .sum()
            .astype(float)
        )
        trace_by_day = (
            traces_df.groupby("day", sort=True)["charged_energy_kwh"]
            .sum()
            .astype(float)
        )
        daily = pd.concat(
            [delivered_by_day.rename("delivered_kwh"), trace_by_day.rename("trace_charged_kwh")],
            axis=1,
        ).fillna(0.0)
        daily["residual_kwh"] = daily["delivered_kwh"] - daily["trace_charged_kwh"]
        magnitude = daily[["delivered_kwh", "trace_charged_kwh"]].abs().sum(axis=1).replace(0.0, 1.0)
        daily["residual_rel"] = daily["residual_kwh"].abs() / magnitude
        worst = float(daily["residual_rel"].max()) if not daily.empty else 0.0
        if worst > 1e-3:
            bad = daily[daily["residual_rel"] > 1e-3]
            raise AssertionError(
                "daily trace/event charge-energy mismatch. "
                f"max relative residual {worst:.3e} > tolerance 1.0e-03. "
                f"Offending days (up to 20):\n{bad.head(20)}"
            )
    df = charging_events_df.copy()
    # Map each event to a time_bin at its start_time_h.
    df["time_bin"] = (df["start_time_h"].astype(float) * 60.0 / float(time_step_minutes)).astype(int)
    df["delta_soc_percent"] = df["soc_after_charge_percent"].astype(float) - df["soc_before_charge_percent"].astype(float)
    df["battery_capacity_kwh"] = df["agent_id"].astype(int).map(agent_capacity_by_id).astype(float)
    df["soc_gain_kwh"] = df["delta_soc_percent"] / 100.0 * df["battery_capacity_kwh"]
    return compute_energy_balance(
        charging_events=df.rename(columns={"energy_kwh": "energy_kwh"}),
        soc_trace=df[["day", "time_bin", "delta_soc_percent", "battery_capacity_kwh"]],
        time_step_minutes=int(time_step_minutes),
    )

def _gf7_presubmit_counts(deferred_events, day: int, num_days: int, time_step_minutes: int, weight: float,
                          carry: dict, beyond: list) -> dict:
    """gridfix7 (check S12): pre submit rejections of one generation day's rows, binned at their real time: absolute time
    (generation day - 1) x 24 + time_h gives the real day and its bin. Rows of later real days wait in ``carry`` (keyed
    (real day, district, bin)) until that day's frame is built; rows after the horizon are added to beyond[0]. Returns
    {(district, bin): weighted count} for real day ``day``."""
    nb = _gf7.bins_per_day(time_step_minutes)
    for e in deferred_events:
        if str(e.get('failure_stage', '')) != 'pre_submit':
            continue
        a = (int(e.get('day', day)) - 1) * 24.0 + float(e.get('time_h', 0.0) or 0.0)
        rd = int(math.floor(a / 24.0 + 1e-12)) + 1
        tb = max(0, min(int((a - (rd - 1) * 24.0) * 60.0 // time_step_minutes), nb - 1))
        if rd > num_days:
            beyond[0] += weight; continue
        k = (rd, int(e.get('district_id', -1)), tb); carry[k] = carry.get(k, 0.0) + weight
    out: dict = {}
    for k in [k for k in carry if k[0] == int(day)]:
        out[(k[1], k[2])] = out.get((k[1], k[2]), 0.0) + carry.pop(k)
    return out


def _compute_energy_balance_integrated(*, session_start_frame, service_segments, battery_adjustments, charging_events_df,
                                      time_step_minutes: int, agent_capacity_by_id: dict, num_days: int) -> pd.DataFrame:
    """gridfix7 (check S23): time resolved energy balance per (real day, bin).

    delivered_kwh: battery side energy E = integral of P dt of every charging service interval over its overlap with the
      bin (chronological: the runtime's service segments, power = grid_power_kw x efficiency, constant within a segment;
      legacy_daily: each charging event at its mean power between start and end).
    grid_energy_kwh: the same integral of the grid side power (grid_power_kw).
    soc_gain_kwh: the battery state ledger: the change of the battery's state of charge across each crediting step
      (soc_after - soc_before) x capacity, apportioned to the bins by the same overlap; plus roadside recovery charges
      (battery_adjustments 'recovery_roadside_charge'), instantaneous, in their bin.
    residual_kwh = delivered_kwh - soc_gain_kwh; residual_rel as before; |residual_rel| > 1e-3 raises.
    session_start_delivered_kwh / session_start_soc_gain_kwh: the dev44 to gridfix6 columns (whole session in its start
      bin, generation day and bin of the event start), kept for consumers of the old file.
    Bins are of real (absolute) time, so a session after midnight counts on the next day."""
    step_h = float(time_step_minutes) / 60.0
    nb = _gf7.bins_per_day(time_step_minutes)
    acc: dict = defaultdict(lambda: [0.0, 0.0, 0.0])  # (day, bin) -> delivered, grid, soc_gain

    def _spread(a0: float, a1: float, delivered: float, grid: float, soc_gain: float) -> None:
        dur = a1 - a0
        if dur <= 1e-12:
            d = int(math.floor(a0 / 24.0 + 1e-12)) + 1; b = min(nb - 1, int((a0 - (d - 1) * 24.0) / step_h + 1e-9))
            v = acc[(d, b)]; v[0] += delivered; v[1] += grid; v[2] += soc_gain
            return
        k = int(math.floor(a0 / step_h + 1e-9))
        while True:
            lo = max(a0, k * step_h); hi = min(a1, (k + 1) * step_h)
            if hi > lo:
                f = (hi - lo) / dur
                d = k // nb + 1; b = k % nb
                v = acc[(d, b)]; v[0] += delivered * f; v[1] += grid * f; v[2] += soc_gain * f
            if (k + 1) * step_h >= a1 - 1e-12:
                break
            k += 1

    if service_segments is not None:
        for seg in service_segments:
            a0 = float(seg["absolute_start_h"]); a1 = float(seg["absolute_end_h"])
            cap = float(agent_capacity_by_id.get(int(seg["agent_id"]), float("nan")))
            eff = float(seg["energy_kwh"]) / float(seg["grid_energy_kwh"]) if float(seg["grid_energy_kwh"]) > 0 else 1.0
            p_grid = float(seg["grid_power_kw"])
            delivered = p_grid * eff * max(0.0, a1 - a0)          # E = P x dt, constant power within the segment
            grid = p_grid * max(0.0, a1 - a0)
            soc_gain = (float(seg["soc_after_charge_percent"]) - float(seg["soc_before_charge_percent"])) / 100.0 * cap
            _spread(a0, a1, delivered, grid, soc_gain)
        for adj in (battery_adjustments or []):
            _reason = str(adj.get("reason"))
            if _reason not in ("recovery_roadside_charge", "recovery_mobile_charge"):
                continue
            cap = float(agent_capacity_by_id.get(int(adj["agent_id"]), float("nan")))
            gain = (float(adj["soc_after_percent"]) - float(adj["soc_before_percent"])) / 100.0 * cap
            if _reason == "recovery_mobile_charge":
                # gridfix8 (S39): mobile recovery charging over its real interval, no grid energy (external source)
                _spread(float(adj["absolute_start_h"]), float(adj["absolute_end_h"]), gain, 0.0, gain)
            else:
                _spread(float(adj["absolute_time_h"]), float(adj["absolute_time_h"]), gain, 0.0, gain)
    elif charging_events_df is not None and not charging_events_df.empty:
        for ev in charging_events_df.to_dict("records"):
            off = (int(ev["day"]) - 1) * 24.0
            a0 = off + float(ev["start_time_h"]); a1 = off + float(ev["end_time_h"])
            cap = float(agent_capacity_by_id.get(int(ev["agent_id"]), float("nan")))
            e = float(ev["energy_kwh"])
            soc_gain = (float(ev["soc_after_charge_percent"]) - float(ev["soc_before_charge_percent"])) / 100.0 * cap
            gp = float(ev.get("grid_power_kw", 0.0) or 0.0)
            _spread(a0, a1, e, gp * max(0.0, a1 - a0), soc_gain)
    rows = [{"day": d, "time_bin": b, "delivered_kwh": v[0], "grid_energy_kwh": v[1], "soc_gain_kwh": v[2]}
            for (d, b), v in sorted(acc.items())]
    frame = pd.DataFrame(rows, columns=["day", "time_bin", "delivered_kwh", "grid_energy_kwh", "soc_gain_kwh"])
    frame["residual_kwh"] = frame["delivered_kwh"] - frame["soc_gain_kwh"]
    mag = frame[["delivered_kwh", "soc_gain_kwh"]].abs().sum(axis=1).replace(0.0, 1.0)
    frame["residual_rel"] = frame["residual_kwh"].abs() / mag
    # rounding noise of tiny overlaps: a bin with both sides below 1e-9 kWh is not tested
    _test = frame[(frame["delivered_kwh"].abs() > 1e-9) | (frame["soc_gain_kwh"].abs() > 1e-9)]
    worst = float(_test["residual_rel"].max()) if not _test.empty else 0.0
    if worst > 1e-3:
        raise AssertionError(f"gridfix7 S23: time resolved energy balance violated, max relative residual {worst:.3e} > 1e-3:\n"
                             f"{_test[_test['residual_rel'] > 1e-3].head(20)}")
    old = session_start_frame.rename(columns={"delivered_kwh": "session_start_delivered_kwh",
                                              "soc_gain_kwh": "session_start_soc_gain_kwh"})
    if not old.empty:
        # the old key is (generation day, bin of the start time, not clamped); a start after midnight belongs to the next
        # real day
        old = old.assign(day=old["day"].astype(int) + old["time_bin"].astype(int) // nb, time_bin=old["time_bin"].astype(int) % nb)
        old = old.groupby(["day", "time_bin"], as_index=False)[["session_start_delivered_kwh", "session_start_soc_gain_kwh"]].sum()
        old["session_start_residual_kwh"] = old["session_start_delivered_kwh"] - old["session_start_soc_gain_kwh"]
        _m = old[["session_start_delivered_kwh", "session_start_soc_gain_kwh"]].abs().sum(axis=1).replace(0.0, 1.0)
        old["session_start_residual_rel"] = old["session_start_residual_kwh"].abs() / _m
    if old.empty:
        for c in ("session_start_delivered_kwh", "session_start_soc_gain_kwh", "session_start_residual_kwh", "session_start_residual_rel"):
            frame[c] = pd.Series(dtype=float)
        return frame
    out = frame.merge(old, on=["day", "time_bin"], how="outer").sort_values(["day", "time_bin"]).reset_index(drop=True)
    for c in ("delivered_kwh", "grid_energy_kwh", "soc_gain_kwh", "residual_kwh", "residual_rel",
              "session_start_delivered_kwh", "session_start_soc_gain_kwh", "session_start_residual_kwh", "session_start_residual_rel"):
        out[c] = out[c].fillna(0.0)
    return out


def _write_run_metadata(
    results_root: Path,
    config_data: dict,
    output_paths: dict[str, str],
    source_hashes: dict[str, str],
) -> Path:
    metadata_path = results_root / "run_metadata.json"
    output_sha256 = {}
    for key, path_str in output_paths.items():
        path = Path(path_str)
        if path.suffix == ".csv":
            output_sha256[path.name] = sha256_file(path)
        elif path.name == "config_snapshot.json":
            output_sha256[path.name] = sha256_file(path)
    if config_data.get("simulation", {}).get("execution_mode") == "chronological":
        for name in ("charging_requests.csv", "charging_service_segments.csv", "movement_events.csv", "routes.jsonl", "activity_intervals.csv", "battery_adjustments.csv", "driver_decision_timeline.csv", "grid_control_timeline.csv", "grid_interval_observations.jsonl", "causal_execution_manifest.json", "engine_source_at_start.zip", "input_config_at_start.json"):
            path = results_root / name
            if path.exists():output_sha256[name] = sha256_file(path)
    for name in ("config_provenance.json", "power_flow_failures.csv"):  # gridfix7 (S17, S21, S29)
        path = results_root / name
        if path.exists():output_sha256[name] = sha256_file(path)
    # 2026-05-18 (gate-caught, pre-existing, NOT an effect of the cross-midnight charge fix):
    # `_write_outputs` derives `mode` on a *local copy* of config_data, so
    # the original dict passed here lacks "mode" for any scenario whose
    # config has no explicit top-level `mode:` (e.g. the reconstructed
    # operational V5_B* YAMLs). Derive it here with the SAME formula
    # `_write_outputs` uses (faithful, identical value; provenance-only,
    # never affects simulation results). See OPTION1_DESIGN.md gate notes.
    _scenario_id = str(config_data.get("scenario_id", "ad_hoc"))
    _num_days = int(config_data.get("simulation", {}).get("num_days", 0))
    _mode = config_data.get("mode") or f"{_scenario_id}_{_num_days}d"
    source_manifest = config_data.get("_engine_source_manifest", {})
    from evcn import __version__
    if config_data.get("network", {}).get("source") == "berlin":
        cache = resolve_path(config_data["network"]["cache_dir"], project_root())
        for name in ("district_nodes.csv", "district_stations.csv", "district_links.csv", "all_pairs_shortest_paths.csv"):
            source_hashes[name] = sha256_file(cache/name)
        exact = config_data.get("charging_parameters", {}).get("exact_road_access", {})
        for key in ("sqlite", "links"):
            if key in exact: source_hashes["exact_road_"+key] = sha256_file(resolve_path(exact[key], project_root()))
    metadata = {
        "engine_version": __version__,
        "engine_source_sha256": hashlib.sha256(json.dumps(source_manifest, sort_keys=True).encode()).hexdigest(),
        "engine_source_manifest": source_manifest,
        "scenario_id": _scenario_id,
        "seed": int(config_data.get("seed", config_data.get("metadata", {}).get("seed", 0))),
        "mode": str(_mode),
        "python_version": platform.python_version(),
        "git_commit_hash": _git_commit_hash(),
        "source_sha256": source_hashes,
        "output_sha256": output_sha256,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata_path

def _git_commit_hash() -> str | None:
    if not (project_root()/".git").exists():
        return None
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root(),
            capture_output=True,
            check=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None

class _StrictTariffs(dict):
    """gridfix7 (S19): a tariff class missing from the opened tariff file is an error, not a hard-coded price."""
    def __init__(self, data, path):
        super().__init__(data); self.path = path

    def get(self, key, default=None):
        if key not in self:
            raise ValueError(f"tariff class {key!r} missing from {self.path} (gridfix7 S19: no hard-coded substitute)")
        return dict.__getitem__(self, key)

    def __missing__(self, key):
        raise ValueError(f"tariff class {key!r} missing from {self.path}")


def _tariff_for_station_power(power_kw: float, station_row: dict, tariff_lookup: dict[str, float]) -> float:
    charger_class = str(station_row.get("charger_class", "")).upper()
    art = str(station_row.get("art", station_row.get("charger_type", ""))).upper()
    if power_kw < 50.0 or "AC" in charger_class or art == "AC":
        return float(tariff_lookup.get("public_ac_22kw", tariff_lookup.get("public_dc_50kw", 0.55)))
    if power_kw < 150.0:
        return float(tariff_lookup.get("public_dc_50kw", 0.55))
    if power_kw < 350.0:
        return float(tariff_lookup.get("public_dc_150kw", 0.65))
    return float(tariff_lookup.get("public_dc_350kw", 0.79))


def _base_profile_time_bin_count(base_load_profile_df: pd.DataFrame) -> int:
    if "bin_idx" in base_load_profile_df.columns:
        return int(base_load_profile_df["bin_idx"].nunique())
    return int(len(base_load_profile_df))


def _base_profile_total_for_bin(base_load_profile_df: pd.DataFrame, time_bin: int) -> float:
    if "bin_idx" in base_load_profile_df.columns and "base_load_mw" in base_load_profile_df.columns:
        rows = base_load_profile_df[base_load_profile_df["bin_idx"].astype(int) == int(time_bin)]
        return float(rows["base_load_mw"].sum())
    row = base_load_profile_df.iloc[int(time_bin)]
    return float(sum(float(row[col]) for col in base_load_profile_df.columns if str(col).startswith("bus_") and str(col).endswith("_mw")))



def _network_input_hash(config_data):
    """Hash consumed cache inputs; Berlin's unused city visualisation is optional."""
    cache=resolve_path(config_data['network']['cache_dir'],project_root())
    if config_data.get('network',{}).get('source')!='berlin':
        return sha256_file(cache/'city_network.json')
    names=['district_nodes.csv','district_links.csv','district_stations.csv',
        'all_pairs_shortest_paths.csv','network_summary.json','district_centers.csv','district_shortest_paths.csv']
    files={name:sha256_file(cache/name)for name in names}
    config_data['network_input_sha256']=files
    return hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()



class _GF18MovesByDay:
    """gridfix18 (disk mode): the gridfix8 (S45) per-day movement lists: movement m is in day d when
    floor(start / 24) + 1 <= d <= ceil(end / 24 - 1e-12), in the order of the former runtime.movements list."""

    def __init__(self, runtime):
        self.runtime = runtime

    def get(self, day, default=None):
        d = int(day)
        rows = [m for m in self.runtime.day_movements(d)
                if int(math.floor(float(m["absolute_start_h"]) / 24.0)) + 1 <= d <= int(math.ceil(float(m["absolute_end_h"]) / 24.0 - 1e-12))]
        return rows if rows else ([] if default is None else default)


class _GF18Traces:
    """gridfix18 (disk mode): agent_day_traces as pd.DataFrame(trace_rows).sort_values(["day", "agent_id"]) without the
    whole table in memory. The rows were appended day by day; when every day's rows carry that day and each agent once,
    the sorted table is the days in order, each sorted by agent_id, so it is written one day at a time with the column
    order and dtypes of the whole table (spill.frame_spec). Otherwise the whole table is built (spill.frame_like_pandas)
    and sorted as before."""

    def __init__(self, log, days):
        from evcn.simulation.spill import frame_spec
        self.log, self.days = log, days
        self.cols, self.dtypes, self.n = frame_spec(lambda: iter(log))

    def _chunks(self):
        from evcn.simulation.spill import frame_from_rows
        it = iter(self.log)
        for day, a, b in self.days:
            rows = [next(it) for _ in range(b - a)]
            yield day, frame_from_rows(rows, self.cols, self.dtypes)

    def _per_day_ok(self):
        if getattr(self, "_ok", None) is None:
            self._ok = self._check_per_day()
        return self._ok

    def _check_per_day(self):
        if "day" not in self.cols or "agent_id" not in self.cols or self.dtypes.get("day") != "int64" or self.dtypes.get("agent_id") != "int64":
            return False
        last = None
        for day, frame in self._chunks():
            if len(frame) and (not (frame["day"] == day).all() or frame["agent_id"].duplicated().any()):
                return False
            if last is not None and day <= last:
                return False
            last = day
        return True

    def _whole(self):
        from evcn.simulation.spill import frame_like_pandas
        return frame_like_pandas(lambda: iter(self.log)).sort_values(["day", "agent_id"]).reset_index(drop=True)

    def to_csv(self, path, **kw):
        if self.n == 0 or not self._per_day_ok():
            frame = self._whole() if self.n else pd.DataFrame()
            frame.to_csv(path, **kw)
            return
        from evcn.simulation.spill import fast_to_csv
        with open(path, "w", newline="", encoding="utf-8") as fh:
            first = True
            for day, frame in self._chunks():
                if not len(frame):
                    continue
                fast_to_csv(frame.sort_values("agent_id", kind="stable"), fh, header=first, **kw)
                first = False

    def columns_frame(self, columns):
        if self.n == 0:
            return pd.DataFrame()
        if not self._per_day_ok():
            return self._whole()[[c for c in columns if c in self.cols]]
        cols = [c for c in columns if c in self.cols]
        parts = [f[cols].sort_values("agent_id", kind="stable") if "agent_id" in cols else f[cols] for _, f in self._chunks()]
        return pd.concat(parts, ignore_index=True)

    @property
    def empty(self):
        return self.n == 0


class _GF18Concat:
    """gridfix18 (disk mode): pd.concat(frames, ignore_index=True) of the per-day charging event frames, written from
    disk frame by frame (spill.FrameSpool)."""

    def __init__(self, spool):
        self.spool = spool

    def to_csv(self, path, **kw):
        kw.pop("index", None)
        self.spool.write_csv(path, **kw)

    def columns_frame(self, columns):
        return self.spool.concat_columns(columns)

    @property
    def empty(self):
        return not self.spool


def _gf19_router_limits() -> dict:
    """gridfix19 (check P10): exact_road.effective_router_limits(), the six Berlin router cache limits with their source and
    the EVCN_PRED_TABLE choice with its sha256 (provenance only)."""
    from evcn.case_studies.exact_road import effective_router_limits
    return effective_router_limits()


class _GF21SortedSpool:
    """gridfix21 (F1): pd.concat(frames, ignore_index=True).sort_values(by) of the frames in a spill.FrameSpool, written to
    CSV in chunks of rows without holding the whole table. The row order is the one sort_values gives: it is computed by
    sort_values itself on the concatenated key columns (the same values; pandas 2.2 sorts several keys with np.lexsort,
    a stable sort). The columns and dtypes are those of the concatenation (FrameSpool.prototype / _conform, as
    _GF18Concat writes charging_events.csv); each chunk is written by spill.fast_to_csv, which formats row by row."""

    def __init__(self, spool, by, chunk=20000):
        self.spool, self.by, self.chunk = spool, list(by), int(chunk)

    @property
    def empty(self):
        return not self.spool

    def to_csv(self, path, **kw):
        import pickle as _pickle
        from evcn.simulation.spill import fast_to_csv as _fast_to_csv
        kw.pop("index", None)
        log = self.spool.log
        log._flush()
        if log._fh is not None:
            log._fh.flush()
        # positions of the frames in the spool file (one pickled [frame] per append, chunk=1)
        pos, lens = [], []
        with open(log.path, "rb") as f:
            while True:
                at = f.tell()
                try:
                    chunk = _pickle.load(f)
                except EOFError:
                    break
                for fr in chunk:
                    pos.append(at); lens.append(len(fr))
        offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        keys = self.spool.concat_columns(self.by)
        order = keys.sort_values(self.by).index.to_numpy()
        del keys
        proto = self.spool.prototype()
        cache = {}

        def frame(i):
            if i not in cache:
                if len(cache) >= 3:
                    cache.pop(next(iter(cache)))
                with open(log.path, "rb") as f:
                    f.seek(pos[i])
                    cache[i] = self.spool._conform(_pickle.load(f)[0], proto).reset_index(drop=True)
            return cache[i]

        with open(path, "w", newline="", encoding="utf-8") as fh:
            first = True
            for a in range(0, len(order), self.chunk):
                g = order[a:a + self.chunk]
                fid = np.searchsorted(offsets, g, side="right") - 1
                loc = g - offsets[fid]
                parts, where = [], np.empty(len(g), dtype=np.int64)
                k = 0
                for i in np.unique(fid):
                    sel = np.nonzero(fid == i)[0]
                    parts.append(frame(int(i)).iloc[loc[sel]])
                    where[sel] = np.arange(k, k + len(sel)); k += len(sel)
                piece = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0].reset_index(drop=True)
                piece = piece.iloc[where].reset_index(drop=True)
                for c in proto.columns:  # concat of conformed parts keeps the dtypes; guard anyway
                    if piece[c].dtype != proto[c].dtype:
                        piece[c] = piece[c].astype(proto[c].dtype)
                _fast_to_csv(piece, fh, header=first, **kw)
                first = False
