"""Bridge between the v2 POMDP controllers and the v1 RecoveryDecision API.

The v1 simulator expects a `build_recovery_decision(...)` call that returns
a `RecoveryDecision` dataclass. The v2 controllers (AdaptiveFuzzy,
RollingHorizon, DistributedMPC, ExpertSystem) speak the POMDP interface
(AgentObservations -> POMDPDecision). The bridge wraps the v2 controllers
so that `run_evcar_matrix.py` can dispatch on the controller_id and get
either a v1 or a v2 decision back without changing the simulator's
agent-day loop.

Usage in run_evcar_matrix.py:

    if controller_id in V2_CONTROLLER_IDS:
        decision = build_v2_recovery_decision(...)
    else:
        decision = build_recovery_decision(...)   # v1 path

The keyword arguments are the same so the call sites are interchangeable.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Iterable

from evcn.recovery.controllers import RecoveryDecision, redistribution_trigger
from evcn.recovery.interface import (
    DISTRICTS, SERVICE_TIERS, SOC_CLASSES,
    deterministic_role_seed, recovery_active, service_control_active,
)
from . import CONTROLLER_REGISTRY, make_controller
from .agents import (
    DISTRICTS as V2_DISTRICTS,
    SOC_CLASSES as V2_SOC_CLASSES,
    AgentObservations,
    DistrictObservation,
    NetworkAction,
    NetworkObservation,
    build_observations,
    soc_class_for_percent,
)


V2_CONTROLLER_IDS = frozenset(CONTROLLER_REGISTRY.keys())
_TRACE_SEEN_KEYS: set[tuple] = set()


# Observation-set masks for the V3 ablation. Each entry maps to the set of
# DistrictObservation fields to mask (replace with the neutral default below).
# `full` and `minimal` are special-cased.
_OBS_MASKS = {
    "full": set(),
    "minimal": {
        "queue_pressure", "r_conn", "mean_wait_h", "utilization_factor",
        "line_loading", "voltage_deviation",
    },
    "drop_queue": {"queue_pressure"},
    "drop_rconn": {"r_conn"},
    "drop_wt": {"mean_wait_h"},
    "drop_uf_tlr": {"utilization_factor", "line_loading"},
}

# Neutral defaults applied when a field is masked. Picked so a masked field
# looks "normal / low stress" to the controller.
_OBS_NEUTRALS = {
    "queue_pressure": 0.0,
    "r_conn": 1.0,
    "mean_wait_h": 0.0,
    "utilization_factor": 0.7,
    "line_loading": 0.7,
    "voltage_deviation": 0.005,
}


def _jsonable(value):
    """Return a JSON-serialisable copy of common Python/numpy containers."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, bool)) or value is None:
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except Exception:
            return str(value)
    return str(value)


def _district_to_dict(dobs: DistrictObservation) -> dict:
    return {
        "district_id": int(dobs.district_id),
        "queue_pressure": float(dobs.queue_pressure),
        "r_conn": float(dobs.r_conn),
        "mean_wait_h": float(dobs.mean_wait_h),
        "utilization_factor": float(dobs.utilization_factor),
        "line_loading": float(dobs.line_loading),
        "voltage_deviation": float(dobs.voltage_deviation),
        "outage_active": bool(dobs.outage_active),
        "time_since_outage_h": float(dobs.time_since_outage_h),
    }


def _network_to_dict(nobs: NetworkObservation) -> dict:
    return {
        "soc_percent": float(nobs.soc_percent),
        "soc_class": str(nobs.soc_class),
        "origin_district": int(nobs.origin_district),
        "reachable_districts": [int(d) for d in nobs.reachable_districts],
        "outage_districts": [int(d) for d in nobs.outage_districts],
        "time_since_outage_h": float(nobs.time_since_outage_h),
        "per_district": {
            str(int(d)): _district_to_dict(o)
            for d, o in sorted(nobs.per_district.items())
        },
    }


def _feasible_mask(
    *,
    origin_district: int,
    reachable_districts: Iterable[int],
    outage_districts: Iterable[int],
) -> list[int]:
    reachable = {int(d) for d in reachable_districts}
    outages = {int(d) for d in outage_districts}
    return [1 if d in reachable and d not in outages else 0 for d in V2_DISTRICTS]


def _trace_file(config: dict) -> Path | None:
    trace_root = os.environ.get("EVCAR_DECISION_TRACE", "").strip()
    if not trace_root:
        return None
    root = Path(trace_root)
    if root.suffix.lower() == ".jsonl":
        return root
    case_id = str(config.get("scenario_id") or config.get("location_key") or "case")
    safe_case_id = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in case_id)
    return root / f"{safe_case_id}.jsonl"


def _append_trace_record(config: dict, record: dict) -> None:
    # A provisional v36 same-day protection pass is a transaction that will
    # be rolled back. It must not consume sampling keys or append external
    # trace bytes. The accepted committed pass writes the trace exactly once.
    if bool(
        config.get("_v36_replay_provisional", False)
        or config.get("_v36_replay_buffer_outputs", False)
    ):
        config.setdefault("_v36_pending_trace_records", []).append(
            deepcopy(record)
        )
        return
    path = _trace_file(config)
    if path is None:
        return
    sample = os.environ.get("EVCAR_DECISION_TRACE_SAMPLE", "").strip().lower()
    if sample in {"first_per_key", "first-per-key", "per_bin", "per-bin"}:
        key = (
            str(record.get("case_id")),
            str(record.get("controller_id")),
            int(record.get("day", -1)),
            int(record.get("bin_idx", -1)),
            int(record.get("origin_district", -1)),
            str(record.get("soc_class")),
        )
        if key in _TRACE_SEEN_KEYS:
            return
        _TRACE_SEEN_KEYS.add(key)
    elif sample:
        try:
            every = max(1, int(sample))
            agent_id = int(record.get("agent_id", 0))
            if agent_id % every != 0:
                return
        except ValueError:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_jsonable(record), sort_keys=True) + "\n")


def flush_v36_trace_records(config: dict) -> None:
    """Publish only the trace records from an accepted committed day."""
    pending = list(config.pop("_v36_pending_trace_records", []) or [])
    config["_v36_replay_provisional"] = False
    config["_v36_replay_buffer_outputs"] = False
    for record in pending:
        _append_trace_record(config, record)


def _decision_outcome(
    *,
    active: bool,
    service_tier: str,
    served_alpha: float,
    origin_district: int,
    target_district: int | None,
) -> str:
    if not active:
        return "inactive"
    if service_tier == "defer" or float(served_alpha) <= 0.0:
        return "defer_admission"
    if target_district is not None and int(target_district) != int(origin_district):
        return "reroute"
    if float(served_alpha) < 0.95:
        return "serve_partial"
    return "serve_full"


def _apply_ra_strict_improvement_guard(
    *,
    origin_district: int,
    target_district: int,
    probabilities: tuple[float, ...],
    enabled: bool,
    tolerance: float = 1e-12,
) -> tuple[int, tuple[float, ...], dict | None]:
    """Prevent a sampled redistribution from worsening its own RA score.

    The inherited stochastic RA samples from every live district, so it can
    move a vehicle away from the origin even when the sampled destination has
    an equal or worse controller score.  In a recovery integration this is a
    harmful-action mapping, not exploration: the same controller probability
    row already tells us whether the sampled target is an improvement.
    """
    probs = tuple(float(value) for value in probabilities)
    origin = int(origin_district)
    target = int(target_district)
    if not enabled or target == origin:
        return target, probs, None
    if not (1 <= origin <= len(probs) and 1 <= target <= len(probs)):
        return target, probs, None
    origin_probability = probs[origin - 1]
    target_probability = probs[target - 1]
    if origin_probability <= 0.0 or target_probability > origin_probability + float(tolerance):
        return target, probs, None
    final = [0.0] * len(probs)
    final[origin - 1] = 1.0
    return origin, tuple(final), {
        "applied": True,
        "reason": "sampled target did not strictly improve the controller route score",
        "sampled_target_district": target,
        "retained_origin_district": origin,
        "sampled_target_probability": target_probability,
        "origin_probability": origin_probability,
        "tolerance": float(tolerance),
    }


def _trace_base_record(
    *,
    config: dict,
    controller_id: str,
    agent_id: int,
    day: int,
    hour_in_day: float,
    soc_percent: float,
    soc_class: str,
    origin_district: int,
    candidate_districts: Iterable[int] | None,
    outage_districts: Iterable[int] | None,
    time_since_outage_h: float,
    master_seed: int,
    bin_idx: int,
    per_call_seed: int,
    active: bool,
) -> dict:
    evcar_cfg = config.get("evcar") or {}
    return {
        "schema_version": "evcar-decision-trace-1",
        "case_id": str(config.get("scenario_id") or config.get("location_key") or ""),
        "controller_id": str(controller_id),
        "agent_id": int(agent_id),
        "day": int(day),
        "hour_in_day": float(hour_in_day),
        "abs_h": float(int(day) * 24.0 + float(hour_in_day)),
        "bin_idx": int(bin_idx),
        "master_seed": int(master_seed),
        "per_call_seed": int(per_call_seed),
        "recovery_active": bool(active),
        "service_control_active": bool(service_control_active(config, int(day), float(hour_in_day))),
        "activation_mode": str((evcar_cfg.get("activation") or {}).get("mode", "")),
        "gate_reason": "active" if active else "recovery_inactive",
        "soc_percent": float(soc_percent),
        "soc_class": str(soc_class),
        "origin_district": int(origin_district),
        "reachable_districts": [
            int(d)
            for d in (DISTRICTS if candidate_districts is None else candidate_districts)
        ],
        "outage_districts": [int(d) for d in (outage_districts or [])],
        "time_since_outage_h": float(time_since_outage_h),
        "feasible_mask": _feasible_mask(
            origin_district=int(origin_district),
            reachable_districts=(
                DISTRICTS if candidate_districts is None else candidate_districts
            ),
            outage_districts=outage_districts or [],
        ),
    }


def is_v2_controller(controller_id: str) -> bool:
    return controller_id in V2_CONTROLLER_IDS


def _mask_observations(obs: AgentObservations, observation_set: str) -> AgentObservations:
    """Return a new AgentObservations with the masked fields replaced by
    neutral-default values across every per-district observation and the
    requesting EV's district observation."""
    fields = _OBS_MASKS.get(observation_set, set())
    if not fields:
        return obs
    def _mask(dobs: DistrictObservation) -> DistrictObservation:
        kwargs = dict(
            district_id=dobs.district_id,
            queue_pressure=dobs.queue_pressure,
            r_conn=dobs.r_conn,
            mean_wait_h=dobs.mean_wait_h,
            utilization_factor=dobs.utilization_factor,
            line_loading=dobs.line_loading,
            voltage_deviation=dobs.voltage_deviation,
            outage_active=dobs.outage_active,
            time_since_outage_h=dobs.time_since_outage_h,
        )
        for f in fields:
            kwargs[f] = _OBS_NEUTRALS[f]
        return DistrictObservation(**kwargs)
    per = {d: _mask(o) for d, o in obs.network.per_district.items()}
    net = NetworkObservation(
        soc_percent=obs.network.soc_percent,
        soc_class=obs.network.soc_class,
        origin_district=obs.network.origin_district,
        reachable_districts=obs.network.reachable_districts,
        outage_districts=obs.network.outage_districts,
        per_district=per,
        time_since_outage_h=obs.network.time_since_outage_h,
    )
    masked_district = per[obs.network.origin_district]
    return AgentObservations(network=net, district=masked_district)


def _umbrella_observations(obs: AgentObservations) -> AgentObservations:
    """Reduce per-district observations to a single 'umbrella' district seen
    by every DA. Used when evcar.decision_mode == 'umbrella'."""
    perd = list(obs.network.per_district.values())
    # Aggregate by max-stress (worst case); outage_active=True if any is.
    agg = DistrictObservation(
        district_id=obs.network.origin_district,
        queue_pressure=max(d.queue_pressure for d in perd),
        r_conn=min(d.r_conn for d in perd),
        mean_wait_h=max(d.mean_wait_h for d in perd),
        utilization_factor=max(d.utilization_factor for d in perd),
        line_loading=max(d.line_loading for d in perd),
        voltage_deviation=max(d.voltage_deviation for d in perd),
        outage_active=any(d.outage_active for d in perd),
        time_since_outage_h=obs.network.time_since_outage_h,
    )
    per = {d: agg for d in obs.network.per_district.keys()}
    net = NetworkObservation(
        soc_percent=obs.network.soc_percent,
        soc_class=obs.network.soc_class,
        origin_district=obs.network.origin_district,
        reachable_districts=obs.network.reachable_districts,
        outage_districts=obs.network.outage_districts,
        per_district=per,
        time_since_outage_h=obs.network.time_since_outage_h,
    )
    return AgentObservations(network=net, district=agg)


def _service_tier_for_alpha(alpha: float) -> str:
    """Map a v2 alpha-grid value to the closest v1 service-tier string.
    The v1 tier string is preserved in `RecoveryDecision.service_tier` for
    log compatibility; the actual numeric alpha is stored in
    `service_alpha_continuous`."""
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("District Agent allowance must be within [0, 1]")
    if alpha <= 1e-12:
        return "defer"
    if alpha >= 0.95:
        return "full"
    if alpha >= 0.65:
        return "partial_80"
    return "partial_50"


def build_v2_recovery_decision(
    *,
    config: dict,
    agent_id: int,
    day: int,
    hour_in_day: float,
    soc_percent: float,
    origin_district: int,
    candidate_districts: Iterable[int] | None,
    outage_districts: Iterable[int] | None,
    queue_pressure: float = 0.0,
    grid_stress: float = 0.0,
    system_state: dict | None = None,
    per_district_state: dict[int, dict] | None = None,
    time_since_outage_h: float = 0.0,
) -> RecoveryDecision | None:
    """v2 equivalent of `controllers.build_recovery_decision`.

    Differences from the v1 path:
    - Routes the decision through a v2 controller from CONTROLLER_REGISTRY.
    - Action space is the 11-level discrete grid per SoC class.
    - The DA decision is per-district: the DA observation is taken from
      `per_district_state[origin_district]`.

    Backwards-compatible with the v1 RecoveryDecision dataclass: the
    `service_tier` string is set for log compatibility, and the actual alpha
    is stored on the new `service_alpha_continuous` field.
    """
    evcar_cfg = config.get("evcar") or {}
    if not bool(evcar_cfg.get("enabled", False)):
        return None
    controller_id = str(evcar_cfg.get("controller_id", "adaptive_fuzzy_v2"))
    if controller_id not in V2_CONTROLLER_IDS:
        # Caller mis-dispatched: fall through to v1 path.
        return None
    soc_class = soc_class_for_percent(
        float(soc_percent),
        evcar_cfg.get("soc_boundaries") or (20.0, 40.0, 70.0),
    )
    ra_enabled = bool((evcar_cfg.get("redistribution_control") or {}).get("enabled", True))
    da_enabled = bool((evcar_cfg.get("service_control") or {}).get("enabled", True))
    master_seed = int(config.get("seed", 0))
    decision_interval_minutes = int(
        (config.get("simulation") or {}).get("time_step_minutes", 30)
    )
    if decision_interval_minutes <= 0:
        raise ValueError("simulation.time_step_minutes must be positive")
    bin_idx = int((float(hour_in_day) * 60.0) // decision_interval_minutes)
    ra_seed = deterministic_role_seed(
        master_seed, "ra", int(agent_id), int(day), float(hour_in_day)
    )
    active = recovery_active(
        config,
        int(day),
        float(hour_in_day),
        system_state=system_state,
    )
    if not active:
        decision_inactive = RecoveryDecision(
            controller_id=controller_id,
            active=False,
            soc_class=soc_class,
            service_tier="full",
            target_district=None,
            redistribution_probs=(1.0 / 6.0,) * 6,
            service_probs=(1.0, 0.0, 0.0, 0.0),
            queue_pressure=float(queue_pressure),
            grid_stress=float(grid_stress),
            redistribution_trigger=redistribution_trigger(evcar_cfg),
            ra_enabled=ra_enabled,
            da_enabled=da_enabled,
            ra_executed=False,
            da_executed=False,
        )
        trace_record = _trace_base_record(
            config=config,
            controller_id=controller_id,
            agent_id=int(agent_id),
            day=int(day),
            hour_in_day=float(hour_in_day),
            soc_percent=float(soc_percent),
            soc_class=soc_class,
            origin_district=int(origin_district),
            candidate_districts=candidate_districts,
            outage_districts=outage_districts,
            time_since_outage_h=float(time_since_outage_h),
            master_seed=master_seed,
            bin_idx=bin_idx,
            per_call_seed=ra_seed,
            active=False,
        )
        trace_record.update({
            "runtime_us": 0,
            "rng_draw_u01": None,
            "ra_action": {
                "probs_raw": list(decision_inactive.redistribution_probs),
                "probs_final": list(decision_inactive.redistribution_probs),
                "target_district": None,
            },
            "da_action": {
                "alpha_raw": 1.0,
                "alpha_served": 1.0,
                "alpha_vector": [1.0, 1.0, 1.0, 1.0],
                "service_tier": "full",
            },
            "decision_outcome": "inactive",
            "reason": "recovery gate inactive",
            "role_execution": {
                "ra_enabled": ra_enabled,
                "da_enabled": da_enabled,
                "ra_executed": False,
                "da_executed": False,
                "ra_seed": None,
                "da_seed": None,
            },
        })
        _append_trace_record(config, trace_record)
        return decision_inactive

    # Optional author-proposed SOC-priority admission experiment.  This is a
    # central-controller rule, not driver knowledge: when a high-SOC request
    # arrives during recovery, retain only physically feasible districts that
    # are still inside the causal recovery utilisation envelope and whose
    # observed queue plus the RA's own outstanding commitments has not reached
    # the declared pressure limit.  Low/critical requests are deliberately
    # untouched.  If no destination remains, the existing explicit empty-set
    # path fails public redistribution closed; agent_day can then use a genuine
    # private opportunity or record a deferral.  No destination is booked.
    # V19 (point 5, spec 7): the old RA (a district drawn from controller scores at every stop, confinement, and
    # "no feasible destination = no restriction") is removed. The stop level call keeps only what the District Agent
    # needs: 'coordination_only' runs the controller's RA once for its coordination handoff (auction clearing, DMPC
    # consensus plans) and discards its district; 'skip' does not call it. The new RA acts per public request in
    # agent_day (evcar_v19). None = V18.
    _evcar_v19_ra_call = (system_state or {}).get("evcar_v19_controller_ra_call")
    _soc_capacity_audit: dict = {
        "enabled": False,
        "applied": False,
        "original_candidates": (
            None
            if candidate_districts is None
            else sorted(int(d) for d in candidate_districts)
        ),
        "admitted_candidates": None,
        "rejected": {},
    }
    if (
        ra_enabled
        and _evcar_v19_ra_call is None
        and bool(evcar_cfg.get("ra_soc_priority_capacity_admission", False))
        and soc_class == "high"
        and candidate_districts is not None
    ):
        _soc_capacity_audit["enabled"] = True
        _soc_capacity_audit["applied"] = True
        _state = per_district_state or {}
        _boundaries = (
            (config.get("_recovery_activation_state") or {}).get("boundaries")
            or {}
        )
        _queue_limit = float(
            evcar_cfg.get("ra_soc_priority_queue_pressure_limit", 1.0)
        )
        _admitted: list[int] = []
        _rejected: dict[int, dict] = {}
        for _district in sorted(int(d) for d in candidate_districts):
            _row = dict(_state.get(_district) or _state.get(str(_district)) or {})
            _boundary = dict(
                _boundaries.get(str(_district))
                or _boundaries.get(_district)
                or {}
            )
            _uf = float(_row.get("utilization_factor", 0.0))
            _uf_limit = min(1.0, float(_boundary.get("uf_max", 1.0)))
            _pressure = float(_row.get("queue_pressure", 0.0))
            if _uf <= _uf_limit + 1e-12 and _pressure < _queue_limit - 1e-12:
                _admitted.append(_district)
            else:
                _rejected[_district] = {
                    "utilization_factor": _uf,
                    "utilization_limit": _uf_limit,
                    "queue_pressure_with_commitments": _pressure,
                    "queue_pressure_limit": _queue_limit,
                }
        candidate_districts = tuple(_admitted)
        _soc_capacity_audit["admitted_candidates"] = list(_admitted)
        _soc_capacity_audit["rejected"] = _rejected

    raw_obs = build_observations(
        soc_percent=float(soc_percent),
        origin_district=int(origin_district),
        reachable_districts=list(
            DISTRICTS if candidate_districts is None else candidate_districts
        ),
        outage_districts=list(outage_districts or []),
        per_district_state=per_district_state or {},
        time_since_outage_h=float(time_since_outage_h),
    )
    # V3 ablation: zero-out masked observation fields if requested.
    observation_set = str(evcar_cfg.get("observation_set") or "full")
    obs = _mask_observations(raw_obs, observation_set)
    # V8 ablation: collapse per-district observation to one umbrella view if
    # requested. The DA then sees one synthetic district instead of its own.
    decision_mode = str(evcar_cfg.get("decision_mode") or "per_district")
    if decision_mode == "umbrella":
        obs = _umbrella_observations(obs)
    network_action = None
    runtime_us = 0
    controller_trace: dict = {}
    target = None
    redist_probs = (1.0 / 6.0,) * 6
    _explicit_no_feasible_destination = bool(
        ra_enabled
        and _evcar_v19_ra_call is None
        and candidate_districts is not None
        and not tuple(candidate_districts)
    )
    if _explicit_no_feasible_destination:
        # The simulator supplied a hard, per-vehicle physical feasibility
        # mask and no public destination passed.  Fail closed at the origin;
        # agent_day interprets the explicit flag as an empty public search
        # set, while the established home/work hierarchy remains available.
        _identity = [0.0] * len(DISTRICTS)
        _identity[int(origin_district) - 1] = 1.0
        target = int(origin_district)
        redist_probs = tuple(_identity)
        network_action = NetworkAction(
            target_district=int(origin_district),
            probabilities=tuple(_identity),
            trace={
                "probabilities_raw": tuple(_identity),
                "objective": {"kind": "no_vehicle_feasible_public_destination"},
                "solver": {
                    "type": "hard_feasibility_gate",
                    "status": "fail_closed",
                    "iters": 0,
                    "feasible": False,
                },
                "controller_state": {
                    "no_feasible_destination": True,
                },
            },
        )
        controller_trace["ra"] = network_action.trace
    elif ra_enabled and _evcar_v19_ra_call != "skip" and not (
        _evcar_v19_ra_call is not None and candidate_districts is not None and not tuple(candidate_districts)
    ):
        controller_cfg = dict(evcar_cfg)
        controller_cfg["seed"] = int(ra_seed)
        controller_cfg["role"] = "ra"
        controller_cfg["case_id"] = str(config.get("scenario_id") or config.get("location_key") or "")
        controller_cfg["day"] = int(day)
        controller_cfg["bin_idx"] = int(bin_idx)
        controller_cfg["decision_interval_minutes"] = int(decision_interval_minutes)
        controller = make_controller(controller_id, controller_cfg)
        start_ns = time.perf_counter_ns()
        network_action = controller.decide_RA(obs.network)
        runtime_us = int((time.perf_counter_ns() - start_ns) / 1000)
        target = network_action.target_district
        redist_probs = (
            network_action.probabilities
            if network_action.probabilities
            else (1.0 / 6.0,) * 6
        )
        if network_action.trace:
            controller_trace["ra"] = network_action.trace
        # Auction clearing is itself the feasibility-constrained allocation.
        # Replacing its accepted target afterward would execute a different
        # mechanism than the one recorded in the auction trace and handed to
        # its District Agent.  Other controller families retain the explicit
        # strict-improvement integration guard.
        _strict_guard_enabled = bool(
            evcar_cfg.get("ra_require_strict_improvement", False)
        ) and controller_id != "auction_clearing_v3"
        target, redist_probs, ra_guard = _apply_ra_strict_improvement_guard(
            origin_district=int(origin_district),
            target_district=int(target),
            probabilities=tuple(float(value) for value in redist_probs),
            enabled=_strict_guard_enabled,
            tolerance=float(evcar_cfg.get("ra_strict_improvement_tolerance", 1e-12)),
        )
        if ra_guard is not None:
            controller_trace["ra_integration_guard"] = ra_guard
        if _evcar_v19_ra_call is not None:
            # V19: the controller's district is not applied (coordination handoff only)
            controller_trace["evcar_v19_discarded_target_district"] = target
            target = None

    # DA execution is intentionally deferred until station choice. The
    # identity service values below are placeholders, not a DA call.
    served_alpha = 1.0
    alpha_vec = (1.0, 1.0, 1.0, 1.0)
    service_probs = (1.0, 0.0, 0.0, 0.0)
    service_tier = "full"
    ra_trace = dict(controller_trace.get("ra") or {})
    ra_state = dict(ra_trace.get("controller_state") or {})
    ra_handoff: dict = {}
    # A market handoff exists only when the Redistribution Agent actually
    # cleared the auction.  In a DA-only ablation, an empty-but-keyed handoff
    # would otherwise be interpreted by AuctionClearingController as a real
    # market with zero accepted capacity, forcing every DA alpha to zero.
    if controller_id == "auction_clearing_v3" and ra_enabled and network_action is not None:
        ra_handoff = {
            "accepted_bids": ra_state.get("accepted_bids", []),
            "fallback_used": bool(ra_state.get("fallback_used", False)),
            "clearing_price": (
                (ra_trace.get("objective") or {}).get("terms") or {}
            ).get("clearing_price"),
        }
    elif controller_id == "distributed_mpc_admm_v3":
        ra_handoff = {
            "coordinated_plans": ra_state.get("coordinated_plans", {}),
            "primal_residual": ra_state.get("primal_residual"),
            "dual_residual": ra_state.get("dual_residual"),
            "feasibility_repair_count": ra_state.get("feasibility_repair_count", 0),
            "solver": ra_trace.get("solver", {}),
        }
    role_context = {
        "schema_version": "evcar-role-context-1",
        "soc_percent": float(soc_percent),
        "soc_class": str(soc_class),
        "candidate_districts": [
            int(d)
            for d in (DISTRICTS if candidate_districts is None else candidate_districts)
        ],
        "outage_districts": [int(d) for d in (outage_districts or [])],
        "per_district_state": _jsonable(per_district_state or {}),
        "time_since_outage_h": float(time_since_outage_h),
        "observation_set": observation_set,
        "decision_mode": decision_mode,
        "ra_handoff": _jsonable(ra_handoff),
    }
    recovery_decision = RecoveryDecision(
        controller_id=controller_id,
        active=True,
        soc_class=soc_class,
        service_tier=service_tier,
        target_district=int(target) if target is not None else None,
        redistribution_probs=tuple(float(x) for x in redist_probs),
        service_probs=service_probs,
        queue_pressure=float(queue_pressure),
        grid_stress=float(grid_stress),
        service_district=None,
        redistribution_trigger=redistribution_trigger(evcar_cfg),
        service_alpha_continuous=float(served_alpha),
        system_state={
            "alpha_vector": list(alpha_vec),
            "v7_role_context": role_context,
            "ra_no_feasible_destination": bool(_explicit_no_feasible_destination),
            "ra_vehicle_feasible_public_districts": (
                (system_state or {}).get("ra_vehicle_feasible_public_districts")
            ),
            "ra_soc_priority_capacity_filter": _soc_capacity_audit,
        },
        ra_enabled=ra_enabled,
        da_enabled=da_enabled,
        ra_executed=bool(ra_enabled) and _evcar_v19_ra_call != "skip",
        da_executed=False,
        ra_seed=int(ra_seed) if ra_enabled else None,
        da_seed=None,
    )
    rng_draw = controller_trace.get("rng_draw_u01")
    if rng_draw is None and isinstance(controller_trace.get("ra"), dict):
        rng_draw = controller_trace["ra"].get("rng_draw_u01")
    solver_trace = (
        controller_trace.get("solver")
        or (controller_trace.get("da") or {}).get("solver")
        or (controller_trace.get("ra") or {}).get("solver")
        or {"type": "none", "status": "not_reported"}
    )
    objective_trace = (
        controller_trace.get("objective")
        or (controller_trace.get("da") or {}).get("objective")
        or (controller_trace.get("ra") or {}).get("objective")
        or {}
    )
    controller_state_trace = (
        controller_trace.get("controller_state")
        or (controller_trace.get("da") or {}).get("controller_state")
        or (controller_trace.get("ra") or {}).get("controller_state")
        or {}
    )
    trace_record = _trace_base_record(
        config=config,
        controller_id=controller_id,
        agent_id=int(agent_id),
        day=int(day),
        hour_in_day=float(hour_in_day),
        soc_percent=float(soc_percent),
        soc_class=soc_class,
        origin_district=int(origin_district),
        candidate_districts=candidate_districts,
        outage_districts=outage_districts,
        time_since_outage_h=float(time_since_outage_h),
        master_seed=master_seed,
        bin_idx=bin_idx,
            per_call_seed=ra_seed,
        active=True,
    )
    trace_record.update({
        "ra_obs_raw": _network_to_dict(raw_obs.network),
        "da_obs_raw": _district_to_dict(raw_obs.district),
        "ra_obs": _network_to_dict(obs.network),
        "da_obs": _district_to_dict(obs.district),
        "observation_set": observation_set,
        "decision_mode": decision_mode,
        "runtime_us": runtime_us,
        "rng_draw_u01": rng_draw,
        "controller_trace": controller_trace,
        "solver": solver_trace,
        "objective": objective_trace,
        "controller_state": controller_state_trace,
        "ra_action": {
            "probs_raw": list(
                (network_action.trace or {}).get("probabilities_raw", redist_probs)
                if network_action else redist_probs
            ),
            "probs_final": list(recovery_decision.redistribution_probs),
            "target_district": recovery_decision.target_district,
        },
        "da_action": {
            "alpha_raw": (
                served_alpha
            ),
            "alpha_served": float(served_alpha),
            "alpha_vector": [float(x) for x in alpha_vec],
            "service_tier": service_tier,
        },
        "decision_outcome": _decision_outcome(
            active=True,
            service_tier=service_tier,
            served_alpha=served_alpha,
            origin_district=int(origin_district),
            target_district=recovery_decision.target_district,
        ),
        "trace_stage": "ra_before_station_choice",
        "role_execution": {
            "ra_enabled": ra_enabled,
            "da_enabled": da_enabled,
            "ra_executed": bool(ra_enabled) and _evcar_v19_ra_call != "skip",
            "da_executed": False,
            "ra_seed": int(ra_seed) if ra_enabled else None,
            "da_seed": None,
        },
    })
    if "reason" not in trace_record:
        if trace_record["decision_outcome"] == "reroute":
            trace_record["reason"] = "controller selected a district different from origin"
        elif trace_record["decision_outcome"] == "serve_partial":
            trace_record["reason"] = "DA served alpha below full"
        elif trace_record["decision_outcome"] == "defer_admission":
            trace_record["reason"] = "DA deferred admission"
        else:
            trace_record["reason"] = "full service"
    _append_trace_record(config, trace_record)
    return recovery_decision


def update_v2_service_for_district(
    decision: RecoveryDecision,
    *,
    config: dict,
    agent_id: int,
    day: int,
    hour_in_day: float,
    service_district: int | None,
    queue_pressure: float,
    grid_stress: float,
) -> RecoveryDecision:
    """Run only the DA, after the EV has chosen its actual station district."""
    evcar_cfg = config.get("evcar") or {}
    da_enabled = bool((evcar_cfg.get("service_control") or {}).get("enabled", True))
    if (
        not da_enabled
        or service_district is None
        or not service_control_active(config, int(day), float(hour_in_day))
    ):
        state = dict(decision.system_state or {})
        state["alpha_vector"] = [1.0, 1.0, 1.0, 1.0]
        return replace(
            decision,
            service_tier="full",
            service_probs=(1.0, 0.0, 0.0, 0.0),
            service_district=None if service_district is None else int(service_district),
            service_alpha_continuous=1.0,
            system_state=state,
            da_enabled=da_enabled,
            da_executed=False,
            da_seed=None,
        )

    context = dict((decision.system_state or {}).get("v7_role_context") or {})
    raw_state = context.get("per_district_state") or {}
    per_district_state = {int(k): dict(v or {}) for k, v in raw_state.items()}
    district_state = dict(per_district_state.get(int(service_district), {}))
    # The station-choice hook supplies the current physical queue pressure.
    # Preserve the RA coordinator's still-unresolved incoming commitments as
    # an additive pressure term; otherwise the DA would receive a stale view
    # immediately after the RA used the corrected commitment-aware state.
    # The current EV is not a prior commitment in this context.
    incoming_commitment_share = float(
        district_state.get("incoming_commitment_share", 0.0)
    )
    district_state["physical_queue_pressure"] = float(queue_pressure)
    district_state["queue_pressure"] = (
        float(queue_pressure) + incoming_commitment_share
    )
    per_district_state[int(service_district)] = district_state
    candidate_districts = [int(d) for d in context.get("candidate_districts", DISTRICTS)]
    outage_districts = [int(d) for d in context.get("outage_districts", [])]
    raw_obs = build_observations(
        soc_percent=float(context.get("soc_percent", 0.0)),
        origin_district=int(service_district),
        reachable_districts=candidate_districts,
        outage_districts=outage_districts,
        per_district_state=per_district_state,
        time_since_outage_h=float(context.get("time_since_outage_h", 0.0)),
    )
    observation_set = str(context.get("observation_set", "full"))
    obs = _mask_observations(raw_obs, observation_set)
    decision_mode = str(context.get("decision_mode", "per_district"))
    if decision_mode == "umbrella":
        obs = _umbrella_observations(obs)

    master_seed = int(config.get("seed", 0))
    da_seed = deterministic_role_seed(
        master_seed,
        "da",
        int(agent_id),
        int(day),
        float(hour_in_day),
        int(service_district),
    )
    decision_interval_minutes = int(
        (config.get("simulation") or {}).get("time_step_minutes", 30)
    )
    if decision_interval_minutes <= 0:
        raise ValueError("simulation.time_step_minutes must be positive")
    bin_idx = int((float(hour_in_day) * 60.0) // decision_interval_minutes)
    controller_cfg = dict(evcar_cfg)
    controller_cfg["seed"] = int(da_seed)
    controller_cfg["role"] = "da"
    controller_cfg["case_id"] = str(config.get("scenario_id") or config.get("location_key") or "")
    controller_cfg["day"] = int(day)
    controller_cfg["bin_idx"] = int(bin_idx)
    controller_cfg["decision_interval_minutes"] = int(decision_interval_minutes)
    controller_cfg["ra_handoff"] = dict(context.get("ra_handoff") or {})
    if str(decision.controller_id) == "auction_clearing_v3":
        # V19D (section 135): the Auction DA without the market cap, only with the switch and the
        # evcar_v19 DA umbrella on (the umbrella floors stay)
        from evcn.recovery import evcar_v19 as _v19
        if _v19.on(config, "da") and _v19.v19d_on(config, "auction_da_no_market_cap"):
            controller_cfg["evcar_v19d_auction_no_market_cap"] = True
    if str(decision.controller_id) == "nsga2_offline_v3":
        # P3 NSGA hook (folder 113): the DA's district stress relative to its own normal lines, computed exactly as
        # agent_day._evcar_v19d_openings computes it for the openings (last closed half hour against the district's normal
        # lines of the same day type). The controller uses it only when its policy says stress_measure 'relative'.
        from evcn.recovery import evcar_v19 as _v19
        if _v19.v19e_on(config, "openings_fixed"):
            _now_abs = 24.0 * (int(day) - 1) + float(hour_in_day)
            _qos = ((config.get("_latest_closed_recovery_qos") or {}).get("districts") or {})
            _lines = (config.get("_evcar_v19_normal_lines") or {}).get("recovery_lines") or {}
            _dt = _v19.day_type_of(_now_abs, _v19.calendar_from_config(config))
            _sd = int(service_district)
            _live = _qos.get(_sd) if _sd in _qos else _qos.get(str(_sd))
            _line = ((_lines.get(str(_sd)) or {}).get(_dt))
            controller_cfg["evcar_nsga_relative_excess"] = float(_v19.district_relative_stress(_live, _line)["excess"])
    controller = make_controller(decision.controller_id, controller_cfg)
    start_ns = time.perf_counter_ns()
    district_action = controller.decide_DA(obs.district, decision.soc_class)
    runtime_us = int((time.perf_counter_ns() - start_ns) / 1000)
    served_alpha = float(district_action.served_alpha)
    alpha_vec = tuple(float(x) for x in district_action.alpha_vector)
    service_tier = _service_tier_for_alpha(served_alpha)
    service_probs = (
        1.0 if served_alpha >= 0.95 else 0.0,
        1.0 if 0.65 <= served_alpha < 0.95 else 0.0,
        1.0 if 0.35 <= served_alpha < 0.65 else 0.0,
        1.0 if served_alpha < 0.35 else 0.0,
    )
    state = dict(decision.system_state or {})
    state["alpha_vector"] = list(alpha_vec)
    state["da_trace"] = _jsonable(district_action.trace or {})
    updated = replace(
        decision,
        service_tier=service_tier,
        service_probs=service_probs,
        queue_pressure=float(queue_pressure),
        grid_stress=float(grid_stress),
        service_district=int(service_district),
        service_alpha_continuous=served_alpha,
        system_state=state,
        da_enabled=True,
        da_executed=True,
        da_seed=int(da_seed),
    )
    _append_trace_record(
        config,
        {
            "schema_version": "evcar-decision-trace-2",
            "trace_stage": "da_after_station_choice",
            "case_id": str(config.get("scenario_id") or config.get("location_key") or ""),
            "controller_id": str(decision.controller_id),
            "agent_id": int(agent_id),
            "day": int(day),
            "hour_in_day": float(hour_in_day),
            "service_district": int(service_district),
            "da_obs_raw": _district_to_dict(raw_obs.district),
            "da_obs": _district_to_dict(obs.district),
            "da_action": {
                "alpha_raw": (district_action.trace or {}).get("alpha_raw", served_alpha),
                "alpha_served": served_alpha,
                "alpha_vector": list(alpha_vec),
                "service_tier": service_tier,
            },
            "runtime_us": runtime_us,
            "role_execution": {
                "ra_enabled": bool(decision.ra_enabled),
                "da_enabled": True,
                "ra_executed": bool(decision.ra_executed),
                "da_executed": True,
                "ra_seed": decision.ra_seed,
                "da_seed": int(da_seed),
            },
        },
    )
    return updated
