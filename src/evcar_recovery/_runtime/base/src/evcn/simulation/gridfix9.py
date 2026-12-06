"""gridfix9 helpers ( gridfix8 review findings S52 to S56). FIX_gridfix9 documents each change."""
from __future__ import annotations

from collections.abc import Mapping

# ------------------------------------------------------------------------------------------------------------- S55
# Boolean settings (switches) of the engine read with bool(...). Each must be a real boolean when present: the string
# "false" is truthy in Python, so bool("false") switched these on. Every production config (834) and config/base.yaml
# and config/charging.yaml carry real booleans at every one of these paths (FIX_gridfix9, S55).
BOOLEAN_SETTINGS: tuple[tuple[str | None, str], ...] = tuple(
    [("charging_parameters", k) for k in (
        "relocation_rank_with_transfer", "relocation_return_leg", "public_ac_onboard_cap", "terminal_lookahead",
        "next_opportunity_is_next_trip", "depleted_tow_to_nearest_charger", "private_outage_public_fallback",
        "panic_charge_to_full", "panic_redirect_on_intent_failure", "realistic_cv_tail", "deferral_strict_queue_timeout_only",
        "queue_wait_smooth_decay", "queue_wait_post_elev_low_soc_persist")]
    + [("charging_parameters_override", k) for k in (
        "relocation_rank_with_transfer", "relocation_return_leg", "public_ac_onboard_cap", "terminal_lookahead",
        "next_opportunity_is_next_trip", "depleted_tow_to_nearest_charger", "private_outage_public_fallback",
        "panic_charge_to_full", "panic_redirect_on_intent_failure", "realistic_cv_tail", "deferral_strict_queue_timeout_only",
        "queue_wait_smooth_decay", "queue_wait_post_elev_low_soc_persist")]
    + [("station_selection", k) for k in ("secondary_search_refresh_each_retry", "secondary_search_on_busy",
                                           "restrict_search_to_known_districts", "physical_nearest_search", "saturation_aware")]
    + [("queuing", "use_path_cache"), ("outage_behaviour", "disable_l3b_wait")]
    + [("observability", k) for k in ("track_consumed_keys", "emit_agent_timestep_states", "stream_routes",
                                       "write_charging_episodes")]
    + [("grid_reactive", k) for k in ("relay_trip_enabled", "load_shedding_enabled", "undervoltage_load_shedding_enabled",
                                       "relay_trip_transformers_enabled", "require_ac_power_flow", "post_contingency_power_flow")]
    + [("simulation", "legacy_dev44_compat"), ("outage", "enabled"), ("mcs", "reset_soc_each_day"),
       ("trip_chain", "return_to_plan_start"), ("trip_chain", "terminal_stay_until_next_departure"),
       ("trip_chain", "use_matsim_leg_distance"), ("evcar", "enabled"), ("night_activity", "enabled"),
       ("pretrip_distance_aware", "enabled"), ("dynamic_pricing", "enabled"), ("partial_charging", "enabled"),
       ("charging_policy", "hierarchy_enabled"), ("day_type_calendar", "sunday_aware"), ("protection_aware", "enabled"),
       ("protection_aware", "export_trace"), ("protection_aware", "allow_generator_islands"),
       ("power", "allow_slack_reassignment"), (None, "allow_small_sample"), (None, "scale_sample_to_population"),
       (None, "scale_power_loads")]
)


def validate_boolean_settings(config: Mapping) -> list[str]:
    """S55: every boolean setting present in the configuration must be a real boolean; raises ValueError listing every
    offending key with its value. Returns the dotted paths that were checked and present."""
    bad, checked = [], []
    for block, key in BOOLEAN_SETTINGS:
        src = config if block is None else config.get(block)
        if src is not None and not isinstance(src, Mapping):  # gridfix13 (S64 audit): was skipped silently
            bad.append(f"{block} must be a mapping (got {src!r} of type {type(src).__name__})")
            continue
        if src is None or key not in src:
            continue
        path = key if block is None else f"{block}.{key}"
        checked.append(path)
        value = src[key]
        if not isinstance(value, bool):
            bad.append(f"{path}={value!r} ({type(value).__name__})")
    # nested ones: generator slack flags, the emergency night charging switches, the effective queuing rules (S48)
    _gens = (config.get("power") or {}).get("generators") if isinstance(config.get("power") or {}, Mapping) else None
    if _gens is not None and not isinstance(_gens, list):  # gridfix13 (S64 audit)
        bad.append(f"power.generators must be a list (got {type(_gens).__name__})")
        _gens = None
    for i, g in enumerate(_gens or []):
        if isinstance(g, Mapping) and "is_slack" in g:
            checked.append(f"power.generators[{i}].is_slack")
            if not isinstance(g["is_slack"], bool):
                bad.append(f"power.generators[{i}].is_slack={g['is_slack']!r} ({type(g['is_slack']).__name__})")
    _ob = config.get("outage_behaviour") or {}
    enc = _ob.get("emergency_night_charging") if isinstance(_ob, Mapping) else None
    if enc is not None and not isinstance(enc, Mapping):  # gridfix13 (S64 audit)
        bad.append(f"outage_behaviour.emergency_night_charging must be a mapping (got {type(enc).__name__})")
    if isinstance(enc, Mapping):
        for k in ("enabled", "allow_normal_operation"):
            if k in enc:
                checked.append(f"outage_behaviour.emergency_night_charging.{k}")
                if not isinstance(enc[k], bool):
                    bad.append(f"outage_behaviour.emergency_night_charging.{k}={enc[k]!r} ({type(enc[k]).__name__})")
    rules = (config.get("_gf8_effective_rules") or {}).get("blocks") or {}
    q = rules.get("queuing") or {}
    if "use_path_cache" in q:
        checked.append("effective queuing.use_path_cache")
        if not isinstance(q["use_path_cache"], bool):
            bad.append(f"effective queuing.use_path_cache={q['use_path_cache']!r}")
    if bad:
        raise ValueError("gridfix9 (S55): these settings must be true or false (booleans), not strings, numbers or null: "
                         + "; ".join(dict.fromkeys(bad)))
    return checked
