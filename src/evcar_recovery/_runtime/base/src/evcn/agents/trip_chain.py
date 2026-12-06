from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import numpy as np
import pandas as pd

from evcn.config import load_config, project_root, resolve_path
from evcn import config_effective as _cfg_eff

BUCKET_ORDER = [
    "early_morning",
    "morning",
    "late_morning",
    "midday",
    "afternoon",
    "evening",
    "night",
]

# gridfix8 (check S48): the trip chain rules come from the run's effective rule set (evcn.config_effective:
# config/trip_chain.yaml merged with the scenario's trip_chain block, hashed and archived per run); the source tables are
# cached by path and file hash, every derived lookup by the rule set key. dev44 to gridfix7 read the engine file and the
# tables through unkeyed process wide lru caches.
def _trip_chain_config() -> dict:
    return _cfg_eff.block("trip_chain")

def _start_time_source_df() -> pd.DataFrame:
    return _cfg_eff.table(_trip_chain_config()["start_time_source"])

def _overall_hourly_df() -> pd.DataFrame:
    return _cfg_eff.table(_trip_chain_config()["overall_hourly_source"])

def _weekend_modifier_df() -> pd.DataFrame:
    return _cfg_eff.table(_trip_chain_config()["weekend_modifier_source"])

def _first_trip_start_df() -> pd.DataFrame:
    """Fallback first-trip-of-day start distribution."""
    return _cfg_eff.table(_trip_chain_config()["first_trip_start_source"])

def _first_trip_bucket_distribution(occupation: str, day_type: str) -> dict[str, float]:
    return _first_trip_bucket_distribution_keyed(occupation, day_type, _cfg_eff.active_key())

@lru_cache(maxsize=None)
def _first_trip_bucket_distribution_keyed(occupation: str, day_type: str, _rules_key: str) -> dict[str, float]:
    df = _first_trip_start_df()
    occupation_key = occupation.replace("-", "_")
    # fall back saturday/sunday → weekend table (no separate
    # rows in the source CSV yet — Sunday-specific tuning is layered at the
    # call site via `sample_start_time` / `sample_parking_duration`).
    lookup_day_type = "weekend" if day_type in {"saturday", "sunday"} else day_type
    subset = df[
        (df["occupation"] == occupation_key)
        & (df["day_type"] == lookup_day_type)
        & (df["start_time_bucket"].isin(BUCKET_ORDER))
    ].copy()
    subset["probability"] = subset["probability"].astype(float)
    total = float(subset["probability"].sum())
    if total <= 0.0:
        # Conservative fallback if table is missing a row: uniform across buckets.
        uniform = 1.0 / float(len(BUCKET_ORDER))
        return {bucket: uniform for bucket in BUCKET_ORDER}
    return {
        bucket: float(
            subset.loc[subset["start_time_bucket"] == bucket, "probability"].iloc[0] / total
        )
        if not subset.loc[subset["start_time_bucket"] == bucket, "probability"].empty
        else 0.0
        for bucket in BUCKET_ORDER
    }

def sample_first_trip_start_time(
    occupation: str,
    day_type: str,
    rng: np.random.Generator | None = None,
) -> float:
    """Sample the first trip from the configured first-departure fallback profile.

    The shipped profile is explicitly assumption-labelled; direct MiD BW3
    extraction is pending. Its numerical values are unchanged here.
    """
    rng = rng or np.random.default_rng()
    distribution = _first_trip_bucket_distribution(occupation=occupation, day_type=day_type)
    buckets = np.array(list(distribution.keys()), dtype=object)
    probs = np.array(list(distribution.values()), dtype=float)
    probs = probs / probs.sum()
    bucket = str(rng.choice(buckets, p=probs))
    start_hour, end_hour = _bucket_bounds(bucket)
    return min(float(rng.uniform(start_hour, end_hour)), 23.999)

def sample_trip_count(occupation: str, day_type: str = "weekday", rng: np.random.Generator | None = None) -> int:
    del day_type
    rng = rng or np.random.default_rng()
    cfg = _trip_chain_config()
    probabilities = cfg["trip_count_probabilities"][occupation]
    # MiD trip-count buckets are compressed into the two-state chain abstraction
    # (2-trip vs 3-trip) used by the population specification.
    counts = np.array([int(count) for count in probabilities.keys()], dtype=int)
    probs = np.array([float(probability) for probability in probabilities.values()], dtype=float)
    probs = probs / probs.sum()
    return int(rng.choice(counts, p=probs))

def sample_chain_type(
    occupation: str,
    num_trips: int,
    day_type: str = "weekday",
    rng: np.random.Generator | None = None,
    o_chain_probability_multiplier: float = 1.0,
) -> str:
    del day_type
    rng = rng or np.random.default_rng()
    cfg = _trip_chain_config()
    chain_probabilities = cfg["chain_probabilities"][occupation][str(num_trips)]
    chains = list(chain_probabilities.keys())
    probs = np.array([float(probability) for probability in chain_probabilities.values()], dtype=float)
    # D5 boost. When `o_chain_probability_multiplier > 1.0`,
    # multiply the probabilities of chains containing an O-stop and renormalize.
    # Since shop_district = 5 in config/population.yaml, every O-stop lands in
    # D5, so this directly boosts D5 traffic without changing destination
    # logic. Default 1.0 = back-compat.
    if abs(float(o_chain_probability_multiplier) - 1.0) > 1e-9:
        weights = np.array([float(o_chain_probability_multiplier) if "O" in chain.replace("-", "") else 1.0
                             for chain in chains], dtype=float)
        probs = probs * weights
    probs = probs / probs.sum()
    return str(rng.choice(chains, p=probs))

_NIGHT_ACTIVITY_NONWORKER_OCCUPATIONS = {"unemployed", "non_worker", "non-worker", "retired", "homemaker"}

def inject_emergency_night_charging(
    chain_type: str,
    current_start_time_h: float,
    current_soc_percent: float,
    has_home_charging: bool,
    in_elevated_window: bool,
    rng: np.random.Generator,
    cfg: dict | None,
    sampled_time_allowed: Callable[[float], bool] | None = None,
) -> tuple[str, float, bool]:
    """v4 NightCharging: during the post-outage elevated window, an agent
    with low SoC (and especially without home charging) injects an emergency
    overnight HO-OH trip to a public station at a sampled night hour.

    Models realistic behaviour: real EV drivers
    with desperate-to-charge urgency will drive to a charger at unusual
    hours (01:00-04:00) instead of waiting for the morning. Without this,
    the simulator's UF drops to ~0 every night during outage / elevated
    period because no one is on the road.

    Returns ``(chain_type, current_start_time_h, fired)``.
    """
    if not cfg or not bool(cfg.get("enabled", False)):
        return chain_type, current_start_time_h, False
    allow_normal_operation = bool(cfg.get("allow_normal_operation", False))
    if not bool(in_elevated_window) and not allow_normal_operation and sampled_time_allowed is None:
        return chain_type, current_start_time_h, False
    trigger_soc = float(cfg.get("trigger_soc_percent", 50.0))
    if float(current_soc_percent) >= trigger_soc:
        return chain_type, current_start_time_h, False
    # Two probability tracks: agents WITHOUT home charging react more
    # strongly because they cannot top up at home overnight.
    p_no_home = float(cfg.get("probability_no_home_charging", 0.70))
    p_with_home = float(cfg.get("probability_with_home_charging", 0.25))
    p = p_no_home if not has_home_charging else p_with_home
    if p <= 0.0 or float(rng.random()) >= p:
        return chain_type, current_start_time_h, False
    hours = cfg.get("hours") or [23.0, 29.0]
    lo, hi = float(hours[0]), float(hours[1])
    sampled = None
    for _ in range(32):
        candidate = float(rng.uniform(lo, hi)) % 24.0
        if allow_normal_operation:
            sampled = candidate
            break
        if sampled_time_allowed is not None:
            if bool(sampled_time_allowed(candidate)):
                sampled = candidate
                break
        elif bool(in_elevated_window):
            sampled = candidate
            break
    if sampled is None:
        return chain_type, current_start_time_h, False
    # Force chain to HO-OH so the agent makes the trip to a public station.
    if "O" not in chain_type.replace("-", ""):
        chain_type = "HO-OH"
    elif chain_type in ("HW-WH", "HW-WO-OH", "HW-WH-HH", "HW-WW-WH"):
        # Override with HO-OH to ensure a night trip happens; preserves
        # work-trip cancellation semantics elsewhere.
        chain_type = "HO-OH"
    return chain_type, sampled, True

def inject_night_activity(
    chain_type: str,
    occupation: str,
    current_start_time_h: float,
    rng: np.random.Generator,
    night_cfg: dict | None,
) -> tuple[str, float]:
    """Inject a small floor of night-time first-trip activity.

    With probability ``p``, shift the agent's first trip of the day into the
    23:00–05:00 window. ``p`` resolves in this order:

    1. If ``night_cfg["per_occupation_probability"]`` (dict) is present, look
       up the probability by ``occupation`` (lower-cased); fall back to the
       ``default`` key, else ``0``.
    2. Otherwise, only fire for the non-worker set
       (``unemployed`` / ``non_worker`` / ``retired`` / ``homemaker``) at the
       scalar ``night_activity_probability`` (default 0.02).

    The per-occupation form lets full-time and part-time workers carry a small
    but non-zero share of night trips, matching MiD 2023 evidence.
    """
    if not night_cfg or not bool(night_cfg.get("enabled", False)):
        return chain_type, current_start_time_h
    occ = occupation.lower()
    per_occ = night_cfg.get("per_occupation_probability")
    if isinstance(per_occ, dict):
        p = float(per_occ.get(occ, per_occ.get("default", 0.0)))
    else:
        if occ not in _NIGHT_ACTIVITY_NONWORKER_OCCUPATIONS:
            return chain_type, current_start_time_h
        p = float(night_cfg.get("night_activity_probability", 0.02))
    if p <= 0.0 or float(rng.random()) >= p:
        return chain_type, current_start_time_h
    hours = night_cfg.get("night_hours") or [23.0, 29.0]
    lo, hi = float(hours[0]), float(hours[1])
    sampled = float(rng.uniform(lo, hi)) % 24.0
    if "O" not in chain_type.replace("-", ""):
        chain_type = "HO-OH"
    return chain_type, sampled

def apply_outage_travel_behaviour(
    chain_type: str,
    occupation: str,
    work_district: int | None,
    home_district: int,
    outage_districts: set[int],
    outage_behaviour_cfg: dict | None,
    rng: np.random.Generator,
) -> str:
    """Modify a sampled trip chain in response to a co-occurring outage.

    Applied after ``sample_chain_type``; returns the (possibly modified) chain
    string. Two mechanisms are applied:

    1. Work-trip cancellation: workers whose work district is in the outage
       set cancel with probability ``work_trip_cancellation_probability``.
       Cancelled chains collapse to the non-worker ``HH-HH`` / ``HH-HH-HH``
       equivalent.
    2. Discretionary cancellation: when an ``O`` stop would land in an outage
       district, with probability ``discretionary_cancellation_probability``
       the agent either substitutes the destination to a non-outage district
       (with sub-probability ``substitution_redirect_probability``) or cancels
       the leg outright. Because the chain labels are district-agnostic
       (H/W/O), cancellation is encoded by collapsing ``HO-OH`` to ``HH-HH``;
       substitution is a no-op at this layer — the actual O-destination is
       sampled later inside the agent-day worker.

    Returns the input chain unchanged when the configuration is empty or the
    agent is unaffected. The function is pure; all stochasticity flows
    through ``rng``.
    """
    if not outage_behaviour_cfg or not outage_districts:
        return chain_type

    work_cancel_p = float(outage_behaviour_cfg.get("work_trip_cancellation_probability", 0.0))
    disc_cancel_p = float(outage_behaviour_cfg.get("discretionary_cancellation_probability", 0.0))
    substitute_p = float(outage_behaviour_cfg.get("substitution_redirect_probability", 0.0))

    # Mechanism 1: worker whose W-district is blacked out
    has_w_stop = "W" in chain_type.replace("-", "")
    if has_w_stop and work_district is not None and int(work_district) in outage_districts:
        if float(rng.random()) < work_cancel_p:
            # Cancel: turn HW-based chain into a stay-home chain with matching trip count.
            trips_in_chain = chain_type.count("-") + 1
            if trips_in_chain == 2:
                return "HH-HH"
            if trips_in_chain == 3:
                return "HH-HH-HH"
            return "HH-HH"

    # Mechanism 2: chains that route through an O (shopping/leisure) destination. If
    # home district is in outage, the agent is probably housebound; O-legs within the
    # same district drop. We do not know the O-destination here, so apply mech-2 only
    # when the agent's home_district is in outage_districts (meaning "my local errands
    # are in the outage zone").
    has_o_stop = "O" in chain_type.replace("-", "")
    if has_o_stop and int(home_district) in outage_districts:
        if float(rng.random()) < disc_cancel_p:
            if float(rng.random()) < substitute_p:
                # Substitution: keep the chain; agent_day will pick a different O-node.
                # Signaled via a chain-level tag; agent_day treats "*" as "must resample
                # destination outside outage district".
                return chain_type.replace("O", "O*", 1)
            trips_in_chain = chain_type.count("-") + 1
            if trips_in_chain == 2:
                return "HH-HH"
            if trips_in_chain == 3:
                return "HH-HH-HH"
            return "HH-HH"

    return chain_type

def _resolve_day_type(day_type: str) -> str:
    """compatibility shim: when called with `saturday` / `sunday`,
    fall back to the legacy `weekend` data tables. Layered tuning happens at
    the call sites."""
    if day_type in {"saturday", "sunday"}:
        return "weekend"
    return day_type

def _is_weekendish(day_type: str) -> bool:
    return day_type in {"weekend", "saturday", "sunday"}

def sample_start_time(
    occupation: str,
    day_type: str,
    rng: np.random.Generator | None = None,
    trip_index: int = 0,
) -> float:
    """Sample a trip start time.

    for the FIRST trip of the day (``trip_index == 0``) this delegates to
    ``sample_first_trip_start_time`` which uses the configured, assumption-labelled
    first-departure fallback profile (direct MiD BW3 extraction pending). Intermediate trips (``trip_index > 0``) still
    use the "any-trip" distribution as a proxy.
    """
    rng = rng or np.random.default_rng()
    if trip_index == 0:
        return sample_first_trip_start_time(occupation=occupation, day_type=day_type, rng=rng)
    base_day_type = _resolve_day_type(day_type)
    distribution = get_start_time_bucket_distribution(occupation=occupation, day_type=base_day_type)
    bucket = str(rng.choice(np.array(list(distribution.keys()), dtype=object), p=np.array(list(distribution.values()), dtype=float)))
    start_hour, end_hour = _bucket_bounds(bucket)
    sampled_hour = float(rng.uniform(start_hour, end_hour))
    if _is_weekendish(day_type):
        if occupation == "full-time":
            sampled_hour += 1.5
        elif occupation == "part-time":
            sampled_hour += 1.0
    # Sundays start even later than Saturdays
    if day_type == "sunday":
        sampled_hour += 0.75
    return min(sampled_hour, 23.999)

def sample_parking_duration(
    node_type: str,
    occupation: str,
    day_type: str,
    rng: np.random.Generator | None = None,
    d5_o_parking_multiplier: float = 1.0,
    is_d5_destination: bool = False,
    work_mean_override_h: float | None = None,
) -> float:
    rng = rng or np.random.default_rng()
    cfg = _trip_chain_config()
    node_type = node_type.upper()
    occupation_cfg = cfg["parking_duration_hours"][occupation]
    if node_type not in occupation_cfg:
        raise ValueError(f"Parking duration is not defined for occupation={occupation}, node_type={node_type}.")
    spec = dict(occupation_cfg[node_type])
    # dev38-W2 (2026-09-11, test switch): full-time work stay mean from trip_chain.full_time_work_stay_mean_h
    # (e.g. 9.0 h instead of 10.0 h; std unchanged). None = the table value.
    if work_mean_override_h is not None and node_type == "W" and occupation == "full-time":
        spec["mean"] = float(work_mean_override_h)
    if _is_weekendish(day_type):
        if occupation in {"full-time", "part-time"} and node_type == "H":
            spec["mean"] = float(spec["mean"]) * float(cfg["weekend_parking_multipliers"]["employed_home"])
        elif occupation in {"full-time", "part-time"} and node_type == "O":
            spec["mean"] = float(spec["mean"]) * float(cfg["weekend_parking_multipliers"]["employed_other"])
        elif occupation == "unemployed" and node_type == "O":
            spec["mean"] = float(spec["mean"]) * float(cfg["weekend_parking_multipliers"]["unemployed_other"])
    # Sunday-specific tuning. Workers are even more home-bound on
    # Sundays (longer H-parking, shorter O-parking). gridfix7 (check S21): this comment claimed the factors were tunable
    # from a scenario's `sunday_multipliers`, but 1.20 / 0.80 were hard-coded and no key was read. They are now read from
    # config/trip_chain.yaml `sunday_parking_multipliers` (home, other), whose shipped values are 1.20 and 0.80, so the
    # behaviour is unchanged; a missing block keeps 1.20 / 0.80.
    if day_type == "sunday":
        _sun = cfg.get("sunday_parking_multipliers") or {}
        if node_type == "H":
            spec["mean"] = float(spec["mean"]) * float(_sun.get("home", 1.20))  # +20% home dwell on Sundays
        elif node_type == "O":
            spec["mean"] = float(spec["mean"]) * float(_sun.get("other", 0.80))  # -20% errand dwell on Sundays
    # D5 commercial-parking boost. When the O-stop is in
    # district 5 AND the scenario sets `d5_o_parking_multiplier > 1.0`, lengthen
    # the mean parking — model "shopping at D5 mall takes hours". Default 1.0.
    if (
        node_type == "O"
        and is_d5_destination
        and abs(float(d5_o_parking_multiplier) - 1.0) > 1e-9
    ):
        spec["mean"] = float(spec["mean"]) * float(d5_o_parking_multiplier)
    sampled = float(rng.normal(float(spec["mean"]), float(spec["std"])))
    return max(0.1, sampled)

def get_start_time_bucket_distribution(occupation: str, day_type: str) -> dict[str, float]:
    return _get_start_time_bucket_distribution_keyed(occupation, day_type, _cfg_eff.active_key())

@lru_cache(maxsize=None)
def _get_start_time_bucket_distribution_keyed(occupation: str, day_type: str, _rules_key: str) -> dict[str, float]:
    base_day_type = _resolve_day_type(day_type)
    if occupation in {"full-time", "part-time"}:
        base_distribution = _occupation_bucket_distribution(occupation)
        if base_day_type == "weekday":
            return base_distribution
        return _apply_weekend_modifier(base_distribution)

    # MiD 2023 does not publish a non-workforce-only start-time row, so the
    # overall all-trips day-type profile is used as the proxy for the U bucket.
    # gridfix7 (check S21): config/trip_chain.yaml `unemployed_start_time_proxy` named this choice but was never read;
    # it is now read and 'overall_all_trips' (the shipped value, the only implemented proxy) is the one accepted value.
    _proxy = str(_trip_chain_config().get("unemployed_start_time_proxy", "overall_all_trips"))
    if _proxy != "overall_all_trips":
        raise ValueError(f"trip_chain.unemployed_start_time_proxy={_proxy!r} is not implemented; the only proxy is "
                         "'overall_all_trips' (MiD 2023 overall all-trips day-type profile)")
    return _overall_day_type_distribution(base_day_type)

def classify_start_time_bucket(hour_of_day: float) -> str:
    for bucket in BUCKET_ORDER:
        start_hour, end_hour = _bucket_bounds(bucket)
        if start_hour <= hour_of_day < end_hour:
            return bucket
    return "night"

def _occupation_bucket_distribution(occupation: str) -> dict[str, float]:
    source_df = _start_time_source_df()
    occupation_key = occupation.replace("-", "_")
    subset = source_df[
        (source_df["occupation"] == occupation_key)
        & (source_df["start_time_bucket"].isin(BUCKET_ORDER))
    ].copy()
    subset["probability"] = subset["probability"].astype(float)
    total = float(subset["probability"].sum())
    return {
        bucket: float(
            subset.loc[subset["start_time_bucket"] == bucket, "probability"].iloc[0] / total
        )
        for bucket in BUCKET_ORDER
    }

def _overall_day_type_distribution(day_type: str) -> dict[str, float]:
    overall_df = _overall_hourly_df()
    # saturday/sunday fall back to the weekend table.
    lookup_day_type = "weekend" if day_type in {"saturday", "sunday"} else day_type
    subset = overall_df[
        (overall_df["profile"] == "all_trips")
        & (overall_df["day_type"] == lookup_day_type)
        & (overall_df["start_time_bucket"].isin(BUCKET_ORDER))
    ].copy()
    subset["probability"] = subset["probability"].astype(float)
    total = float(subset["probability"].sum())
    return {
        bucket: float(
            subset.loc[subset["start_time_bucket"] == bucket, "probability"].iloc[0] / total
        )
        for bucket in BUCKET_ORDER
    }

def _apply_weekend_modifier(base_distribution: dict[str, float]) -> dict[str, float]:
    modifiers_df = _weekend_modifier_df()
    ratios = {
        str(row["start_time_bucket"]): float(row["weekend_to_weekday_ratio"])
        for _, row in modifiers_df.iterrows()
        if str(row["start_time_bucket"]) in BUCKET_ORDER
    }
    adjusted = {
        bucket: float(base_distribution[bucket]) * float(ratios.get(bucket, 1.0))
        for bucket in BUCKET_ORDER
    }
    total = sum(adjusted.values())
    return {bucket: value / total for bucket, value in adjusted.items()}

def _bucket_bounds(bucket: str) -> tuple[float, float]:
    return _bucket_bounds_keyed(bucket, _cfg_eff.active_key())

@lru_cache(maxsize=None)
def _bucket_bounds_keyed(bucket: str, _rules_key: str) -> tuple[float, float]:
    overall_df = _overall_hourly_df()
    row = overall_df[overall_df["start_time_bucket"] == bucket].iloc[0]
    start_hour = float(row["start_hour"])
    end_hour = min(float(row["end_hour"]), 24.0)
    return start_hour, end_hour


# gridfix8 (S48): callers and tests that clear the lookups clear the keyed caches
get_start_time_bucket_distribution.cache_clear = _get_start_time_bucket_distribution_keyed.cache_clear
_first_trip_bucket_distribution.cache_clear = _first_trip_bucket_distribution_keyed.cache_clear
_bucket_bounds.cache_clear = _bucket_bounds_keyed.cache_clear
