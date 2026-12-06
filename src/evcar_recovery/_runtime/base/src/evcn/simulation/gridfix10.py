"""gridfix10: the authoritative schema of configuration values the engine reads by truthiness (check S57) and of the
numeric settings added in gridfix6 to gridfix9 (check S59). FIX_gridfix10 documents each change.

Every place in src/evcn where a keyed value (``x.get("k")`` or ``x["k"]``) is passed to ``bool(...)``, used as an
``if`` / ``while`` / conditional-expression test, negated with ``not`` or used as an operand of ``and`` / ``or`` is
classified in TRUTHINESS_CLASSIFICATION by its key (tests/test_gridfix10.py::test_s57_every_truthiness_read_is_classified
re-scans the source with the AST and fails on any unclassified key, so the S55/S57 class cannot come back silently):

* "boolean_setting": a configuration switch; every path where it can appear is in BOOLEAN_SETTINGS and must hold a
  real boolean (validate_settings, run before any consumer, also in the dry validation);
* "mapping_setting": a configuration block; must be a mapping when present (MAPPING_SETTINGS);
* "scalar_setting": a non-boolean configuration value tested for presence or zero (string path, number, list), with the
  meaning of the test documented;
* "population_data": a value of the population file, parsed strictly where it is read;
* "runtime": a value the engine computes itself (decision and event dictionaries, network / power-flow tables, route
  dictionaries, dashboard payloads, private keys starting with "_").
"""
from __future__ import annotations

import math
from collections.abc import Mapping

# --------------------------------------------------------------------------------------------- boolean settings (S57)
_CP_BOOL = ("relocation_rank_with_transfer", "relocation_return_leg", "public_ac_onboard_cap", "terminal_lookahead",
            "next_opportunity_is_next_trip", "depleted_tow_to_nearest_charger", "private_outage_public_fallback",
            "panic_charge_to_full", "panic_redirect_on_intent_failure", "realistic_cv_tail",
            "deferral_strict_queue_timeout_only", "queue_wait_smooth_decay", "queue_wait_post_elev_low_soc_persist")
# path = tuple of mapping keys from the configuration root; "[]" = every element of a list
BOOLEAN_SETTINGS: tuple[tuple[str, ...], ...] = tuple(
    [("charging_parameters", k) for k in _CP_BOOL] + [("charging_parameters_override", k) for k in _CP_BOOL]
    + [(b, "exact_road_access", k) for b in ("charging_parameters", "charging_parameters_override")
       for k in ("depleted_tow_to_nearest_charger", "physical_relocation_bounded")]
    + [(b, "dynamic_pricing", "enabled") for b in ("charging_parameters", "charging_parameters_override")]
    + [("station_selection", k) for k in ("secondary_search_refresh_each_retry", "secondary_search_on_busy",
                                           "restrict_search_to_known_districts", "physical_nearest_search", "saturation_aware")]
    + [("_gf8_effective_rules", "blocks", "queuing", "use_path_cache"), ("queuing", "use_path_cache")]
    + [("observability", k) for k in ("track_consumed_keys", "emit_agent_timestep_states", "stream_routes",
                                       "write_charging_episodes")]
    + [("grid_reactive", k) for k in ("relay_trip_enabled", "load_shedding_enabled", "undervoltage_load_shedding_enabled",
                                       "relay_trip_transformers_enabled", "require_ac_power_flow", "post_contingency_power_flow")]
    + [("protection_aware", k) for k in ("enabled", "export_trace", "allow_generator_islands", "post_contingency_power_flow",
                                          "require_ac_power_flow")]
    + [("simulation", "legacy_dev44_compat"), ("outage", "enabled"), ("mcs", "reset_soc_each_day"),
       ("trip_chain", "return_to_plan_start"), ("trip_chain", "terminal_stay_until_next_departure"),
       ("trip_chain", "use_matsim_leg_distance"), ("evcar", "enabled"), ("evcar", "activation", "enabled"),
       ("evcar", "ra_vehicle_feasibility_mask"),
       ("evcar", "ra_soc_priority_capacity_admission"),
       ("evcar", "redistribution_control", "enabled"), ("evcar", "service_control", "enabled"),
       ("night_activity", "enabled"), ("pretrip_distance_aware", "enabled"), ("dynamic_pricing", "enabled"),
       ("partial_charging", "enabled"), ("charging_policy", "hierarchy_enabled"), ("day_type_calendar", "sunday_aware"),
       ("power", "allow_slack_reassignment"), ("power", "generators", "[]", "is_slack"),
       ("outage_behaviour", "disable_l3b_wait"), ("outage_behaviour", "emergency_night_charging", "enabled"),
       ("outage_behaviour", "emergency_night_charging", "allow_normal_operation"),
       ("towing_service", "enabled"),
       ("allow_small_sample",), ("scale_sample_to_population",), ("scale_power_loads",)]
)

MAPPING_SETTINGS: tuple[tuple[str, ...], ...] = (
    ("charging_parameters",), ("charging_parameters_override",), ("charging_parameters", "exact_road_access"),
    ("charging_parameters_override", "exact_road_access"), ("charging_parameters", "dynamic_pricing"),
    ("charging_parameters", "public_cost_normalization"), ("charging_parameters", "public_dc_share_by_power_kw"),
    ("charging_parameters", "queue_wait_soc_bands"), ("charging_parameters", "queue_wait_soc_bands_stochastic"),
    ("charging_parameters", "queue_wait_normal_soc_bands"), ("simulation",), ("simulation", "legacy_behaviour"),
    ("outage",), ("outage_behaviour",), ("outage_behaviour", "emergency_night_charging"),
    ("outage_behaviour", "response_type_shares"), ("night_activity",), ("dynamic_pricing",), ("partial_charging",),
    ("pretrip_distance_aware",), ("evcar",), ("protection_aware",), ("grid_reactive",), ("station_selection",),
    ("observability",), ("trip_chain",), ("queuing",), ("warmup_snapshot",), ("recovery_thresholds",),
    ("day_type_calendar",), ("network",), ("network", "source_options"), ("network", "districts"), ("network_override",),
    ("network_override", "fixed_chargers_by_district_override"), ("power",), ("power_override",), ("fis_27rule_override",),
    ("fis_27rule_override", "membership_functions"), ("fis_27rule_override", "output_centers"), ("mcs",),
    ("charging_policy",), ("audit",), ("towing_service",),
)

# exact_road_access (Berlin road access): every key known, with its type (S57: the block must be a mapping; its
# booleans real booleans; unknown keys refused so a misspelt switch cannot be ignored)
EXACT_ROAD_ACCESS_KEYS = {"sqlite": "path", "stations": "path", "links": "path", "inventory_policy": "str",
                          "physical_access_max_km": "positive", "immobile_relocate_wait_h": "non_negative",
                          "physical_relocation_candidates": "positive_int",
                          "depleted_tow_to_nearest_charger": "bool", "physical_relocation_bounded": "bool"}

# every key the AST sweep finds in a truthiness position, with its class and the reason / where it is validated
TRUTHINESS_CLASSIFICATION: dict[str, tuple[str, str]] = {}
for _p in BOOLEAN_SETTINGS:
    TRUTHINESS_CLASSIFICATION.setdefault(_p[-1], ("boolean_setting", "BOOLEAN_SETTINGS: " + ".".join(_p)))
for _p in MAPPING_SETTINGS:
    TRUTHINESS_CLASSIFICATION.setdefault(_p[-1], ("mapping_setting", "MAPPING_SETTINGS: " + ".".join(_p)))
TRUTHINESS_CLASSIFICATION.update({
    # boolean switches inside mappings already validated by name above
    "enabled": ("boolean_setting", "BOOLEAN_SETTINGS: outage / night_activity / pretrip_distance_aware / partial_charging / "
                "dynamic_pricing (top level and charging_parameters) / protection_aware / evcar (+ activation, "
                "redistribution_control, service_control) / outage_behaviour.emergency_night_charging .enabled"),
    "is_slack": ("boolean_setting", "BOOLEAN_SETTINGS: power.generators[].is_slack"),
    # non-boolean settings tested for presence / zero
    "generator_scale_factor": ("scalar_setting", "power_override.generator_scale_factor: absent or 0 = no scaling (number)"),
    "shed_schedule_source": ("scalar_setting", "path of a legacy_daily shed schedule; refused in chronological runs"),
    "source_csv": ("scalar_setting", "warmup_snapshot.source_csv: path; S49 validates the file"),
    "hours": ("scalar_setting", "emergency_night_charging.hours: [lo, hi] list, absent = default (validated, S44)"),
    "night_hours": ("scalar_setting", "night_activity.night_hours: [lo, hi] list, absent = default"),
    "peak_hours": ("scalar_setting", "dynamic_pricing.peak_hours: [lo, hi] list, absent = default"),
    "offpeak_hours": ("scalar_setting", "dynamic_pricing.offpeak_hours: [lo, hi] list, absent = default"),
    "relay_reset_after_h": ("scalar_setting", "grid_reactive.relay_reset_after_h: absent / 0 / null = never reset"),
    "mode": ("scalar_setting", "top-level label of the run's metadata; absent = scenario id and days"),
    "source": ("scalar_setting", "network.source string (dashboard runner default)"),
    "population_sample_size": ("scalar_setting", "dashboard runner: absent = population file size"),
    "geo": ("scalar_setting", "network.source_options.geo list (dashboard map)"),
    "zone_to_bus": ("scalar_setting", "network.source_options.zone_to_bus mapping (dashboard map)"),
    "outage_districts": ("scalar_setting", "outage.outage_districts list (validated, S28)"),
    "generators": ("scalar_setting", "power.generators list"),
    "districts": ("mapping_setting", "MAPPING_SETTINGS: network.districts"),
    "membership_functions": ("mapping_setting", "MAPPING_SETTINGS: fis_27rule_override.membership_functions"),
    "output_centers": ("mapping_setting", "MAPPING_SETTINGS: fis_27rule_override.output_centers"),
    "sunday_parking_multipliers": ("mapping_setting", "config/trip_chain.yaml mapping (effective rule set, S48)"),
    "queuing": ("mapping_setting", "effective rule set block (S48)"),
    "blocks": ("runtime", "effective rule set record (S48)"),
    # population data
    "outside_berlin": ("population_data", "daily_plan_json stop flag; parsed with population_schema.parse_bool (S57)"),
    # engine-computed values
    **{k: ("runtime", "decision / event / route / network-table / dashboard value computed by the engine") for k in (
        "agents", "at_station_id", "base_overrides", "cache_files_sha256", "charge_to_full", "connector_segments",
        "critical_state_reached_today", "deferred", "deferred_event", "departure_time_h", "district_id", "event", "feasible",
        "generation_adequate", "grid_power_kw", "halt", "has_ext_grid", "has_generator", "has_supply", "imported_from",
        "in_service", "is_district_center", "is_interdistrict", "is_shared_border", "is_station", "length_km", "lines",
        "media_aware", "missing_metrics", "node_ids", "num_chargers", "nvd_valid", "ok", "origin", "overrides", "parallel",
        "pf_feasible", "physical_reroute_h", "pos", "private_power_outage_public_fallback", "reason", "reason_detail",
        "recovery_actions", "reroute_distance_imputed", "reroute_distance_km", "reroute_energy_kwh",
        "reroute_soc_drain_percent", "reroute_tier", "reroute_travel_time_h", "route_fraction_start", "run_id", "same_node",
        "same_node_station_transfer_time_h", "scheduler_physical_reroute_h", "scheduler_reroute_soc_drain_percent",
        "secondary_search_retry", "segment_districts", "segment_reference_nodes", "segment_travel_time_h", "serviceable",
        "skipped", "speed_limit_kmh", "station_inventory_verified", "stranded", "supplied", "time_h", "values", "warnings",
        "will_charge", "window_behaviour", "network_cache_trusted_by_presence", "retry_state_refreshed_once",
        "gf23_no_reachable", "immediate_point_available",
        "ra_no_feasible_destination", "ra_vehicle_feasibility", "ra_commitment_projection")},
        # Chronological V8: runtime feasibility/commitment payloads are produced by the simulator/controller bridge.
        # They are not user-facing information and they do not imply booking or knowledge of unrelated en-route EVs.
})


def _walk(config, path, problems=None):
    """Yield (dotted path, value) for every value at `path` (list elements via '[]'). gridfix13 (S64 audit): a container
    on the path that is present but of the wrong type (not a list where '[]' is expected, not a mapping where a key is
    expected) is reported in `problems` (when given) instead of ending the walk silently, so the settings below it are
    never "valid because nothing was checked"; an absent or null container is optional."""
    def rec(node, rest, done):
        if not rest:
            yield ".".join(done), node
            return
        head = rest[0]
        where = ".".join(done) if done else "<configuration root>"
        if head == "[]":
            if isinstance(node, list):
                for i, el in enumerate(node):
                    yield from rec(el, rest[1:], done[:-1] + [f"{done[-1]}[{i}]"] if done else [f"[{i}]"])
            elif node is not None and problems is not None:
                problems.append(f"{where} must be a list (got {node!r} of type {type(node).__name__})")
            return
        if isinstance(node, Mapping):
            if head in node:
                yield from rec(node[head], rest[1:], done + [head])
        elif node is not None and problems is not None:
            problems.append(f"{where} must be a mapping (got {node!r} of type {type(node).__name__})")
    yield from rec(config, list(path), [])


def _finite(v) -> bool:
    """gridfix17 (S70): a number through the typed field schema (booleans, strings, None, NaN and +-inf are not)."""
    from evcn.simulation import gridfix17 as _g17
    return _g17.parse(v, _g17.Field("number"))[1] is None


def validate_settings(config: Mapping) -> dict:
    """S57 / S59: mappings are mappings, booleans are real booleans, exact_road_access is complete and typed, and the
    gridfix6-9 numeric settings are finite. Raises ValueError listing every problem. Returns the checked paths."""
    bad: list[str] = []
    checked = {"mapping": [], "boolean": [], "numeric": []}
    structure: list[str] = []  # gridfix13: wrong container types on a schema path (reported once each)
    for path in MAPPING_SETTINGS:
        for name, v in _walk(config, path, structure):
            if v is None:
                continue
            checked["mapping"].append(name)
            if not isinstance(v, Mapping):
                bad.append(f"{name} must be a mapping (got {v!r} of type {type(v).__name__})")
    for path in BOOLEAN_SETTINGS:
        for name, v in _walk(config, path, structure):
            checked["boolean"].append(name)
            if not isinstance(v, bool):
                bad.append(f"{name} must be true or false (a boolean), got {v!r} of type {type(v).__name__}")
    for block in ("charging_parameters", "charging_parameters_override"):
        era = (config.get(block) or {}).get("exact_road_access") if isinstance(config.get(block), Mapping) else None
        if isinstance(era, Mapping):
            for k, v in era.items():
                kind = EXACT_ROAD_ACCESS_KEYS.get(k)
                name = f"{block}.exact_road_access.{k}"
                if kind is None:
                    bad.append(f"{name} is not a known exact_road_access key ({sorted(EXACT_ROAD_ACCESS_KEYS)})")
                elif kind in ("path", "str") and not isinstance(v, str):
                    bad.append(f"{name} must be a string (got {v!r})")
                elif kind == "positive" and not (_finite(v) and float(v) > 0.0):
                    bad.append(f"{name} must be a finite positive number (got {v!r})")
                elif kind == "non_negative" and not (_finite(v) and float(v) >= 0.0):
                    bad.append(f"{name} must be a finite number >= 0 (got {v!r})")
                elif kind == "positive_int" and not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
                    bad.append(f"{name} must be a positive whole number (got {v!r})")
    # S59: numeric settings added or made decisive in gridfix6 to gridfix9
    cp = config.get("charging_parameters") if isinstance(config.get("charging_parameters"), Mapping) else {}
    for k, kind in (("recovery_charge_power_kw", "positive"), ("recovery_charge_site_limit_kw", "positive"),
                    ("recovery_charge_target_soc_percent", "percent"), ("same_node_access_km", "non_negative"),
                    ("same_node_station_transfer_min_h", "non_negative"), ("same_node_station_transfer_max_h", "non_negative"),
                    ("free_access_time_min_h", "non_negative"), ("free_access_time_max_h", "non_negative"),
                    ("scheduler_relocation_range_fraction", "non_negative"), ("immobile_min_stay_h", "non_negative"),
                    ("charge_efficiency", "efficiency")):  # gridfix17 (S70): the efficiency every charge uses, (0, 1]
        # gridfix14: an explicit null is refused (the engine would fail on float(None) when it reads the key); only the
        # optional site limit takes null (no limit)
        if k not in cp or (cp[k] is None and k == "recovery_charge_site_limit_kw"):
            continue
        v = cp[k]; checked["numeric"].append(f"charging_parameters.{k}")
        if kind == "positive" and not (_finite(v) and float(v) > 0.0):
            bad.append(f"charging_parameters.{k} must be a finite positive number (got {v!r})")
        elif kind == "non_negative" and not (_finite(v) and float(v) >= 0.0):
            bad.append(f"charging_parameters.{k} must be a finite number >= 0 (got {v!r})")
        elif kind == "percent" and not (_finite(v) and 0.0 <= float(v) <= 100.0):
            bad.append(f"charging_parameters.{k} must be a finite number in [0, 100] (got {v!r})")
        elif kind == "efficiency" and not (_finite(v) and 0.0 < float(v) <= 1.0):
            bad.append(f"charging_parameters.{k} must be a finite number in (0, 1] (got {v!r})")
    for lo, hi in (("same_node_station_transfer_min_h", "same_node_station_transfer_max_h"),
                   ("free_access_time_min_h", "free_access_time_max_h")):
        if _finite(cp.get(lo)) and _finite(cp.get(hi)) and float(cp[lo]) > float(cp[hi]):
            bad.append(f"charging_parameters.{lo} must not exceed {hi} (got {cp[lo]!r} > {cp[hi]!r})")
    net = config.get("network") if isinstance(config.get("network"), Mapping) else {}
    if "layout_seed" in net:
        v = net["layout_seed"]; checked["numeric"].append("network.layout_seed")
        if not (isinstance(v, int) and not isinstance(v, bool) and v >= 0):
            bad.append(f"network.layout_seed must be a whole number >= 0 (got {v!r})")
    tow = config.get("towing_service") if isinstance(config.get("towing_service"), Mapping) else {}
    if tow:
        known = {"enabled", "fleet_size", "dispatch_delay_h", "hookup_time_h"}
        for key in tow:
            if key not in known:
                bad.append(f"towing_service.{key} is not a known towing-service key ({sorted(known)})")
        if "fleet_size" in tow:
            value = tow["fleet_size"]; checked["numeric"].append("towing_service.fleet_size")
            if not (isinstance(value, int) and not isinstance(value, bool) and value > 0):
                bad.append(f"towing_service.fleet_size must be a positive whole number (got {value!r})")
        for key in ("dispatch_delay_h", "hookup_time_h"):
            if key in tow:
                value = tow[key]; checked["numeric"].append(f"towing_service.{key}")
                if not (_finite(value) and float(value) >= 0.0):
                    bad.append(f"towing_service.{key} must be a finite number >= 0 (got {value!r})")
        if tow.get("enabled") is True and "fleet_size" not in tow:
            bad.append("towing_service.fleet_size is required when towing_service.enabled is true")
    bad.extend(dict.fromkeys(structure))
    # gridfix16 (check S68): no non-finite number anywhere in the configuration (NaN / Infinity tokens of JSON, .inf of
    # YAML); engine-internal keys starting with '_' are not configuration
    from evcn.simulation.gridfix16 import nonfinite_leaves
    for path in nonfinite_leaves(config):
        bad.append(f"{path} must be a finite number")
    if bad:
        raise ValueError("gridfix10 (S57 / S59): invalid settings: " + "; ".join(bad))
    return checked
