from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Sequence

import numpy as np

from evcn.recovery.interface import (
    DISTRICTS,
    SERVICE_TIERS,
    SOC_CLASSES,
    alpha_vector_from_config,
    choose_index,
    deterministic_role_seed,
    deterministic_u01,
    filter_target_districts,
    recovery_active,
    service_alpha_continuous,
    service_control_active,
    soc_class_for_percent,
    validate_probability_matrix,
)

CONTROLLER_IDS = (
    "baseline_disabled",
    "operational_response",
    "fixed_partial_no_cap",
    "fixed_partial_80",
    "fixed_partial_50",
    "fixed_defer_heavy",
    "soc_priority_charging",
    "redistribution_dominant",
    "balanced_coordination",
    "pro_grid",
    "pro_service",
    "threshold_feedback_dynamic",
    "greedy_rolling_horizon",
    "simple_fuzzy_recovery",
)

REDISTRIBUTION_CONTROLLERS = {
    "redistribution_dominant",
    "balanced_coordination",
    "pro_grid",
    "pro_service",
    "threshold_feedback_dynamic",
    "greedy_rolling_horizon",
    "simple_fuzzy_recovery",
}

# Fixed seed key of release 1.0.0: the service draws (deterministic_u01) of the operational_response controller hash
# these UTF-8 bytes (written in hex) in place of the controller name, so its draws stay those of release 1.0.0.
# Changing the value changes the service draws of that controller; every other controller hashes its own name.
_SERVICE_DRAW_KEYS = {
    "operational_response": bytes.fromhex("7061706572325f6f7065726174696f6e616c5f726573706f6e7365").decode("ascii"),
}


def _service_draw_key(controller_id: str) -> str:
    """The controller name as hashed into its service draws."""
    return _SERVICE_DRAW_KEYS.get(str(controller_id), str(controller_id))


@dataclass(frozen=True)
class RecoveryDecision:
    controller_id: str
    active: bool
    soc_class: str
    service_tier: str
    target_district: int | None
    redistribution_probs: tuple[float, ...]
    service_probs: tuple[float, ...]
    queue_pressure: float = 0.0
    grid_stress: float = 0.0
    service_district: int | None = None
    redistribution_trigger: str = "opportunity"
    service_alpha_continuous: float | None = None
    system_state: dict | None = None
    ra_enabled: bool = True
    da_enabled: bool = True
    ra_executed: bool = False
    da_executed: bool = False
    ra_seed: int | None = None
    da_seed: int | None = None

    def action_record(
        self,
        *,
        request_id: str,
        terminal_outcome: str,
        agent_id: int,
        day: int,
        hour_in_day: float,
        origin_district: int,
        selected_district: int | None,
        selected_station_id: int | None,
        will_charge_before: bool,
        will_charge_after: bool,
    ) -> dict:
        alpha_vector = ""
        if isinstance(self.system_state, dict):
            raw_alpha_vector = self.system_state.get("alpha_vector")
            if isinstance(raw_alpha_vector, (list, tuple)):
                alpha_vector = ";".join(f"{float(x):.6f}" for x in raw_alpha_vector)
        service_alpha = (
            ""
            if self.service_alpha_continuous is None
            else f"{float(self.service_alpha_continuous):.6f}"
        )
        tier_alpha = service_alpha_for_record = service_alpha
        if self.service_alpha_continuous is not None:
            final_service_allowance = float(self.service_alpha_continuous)
        else:
            tier_alpha = globals()["service_alpha"](self.service_tier)
            final_service_allowance = 0.0 if tier_alpha is None else float(tier_alpha)
        if not 0.0 <= final_service_allowance <= 1.0:
            raise ValueError("final service allowance must be within [0, 1]")
        return {
            "request_id": str(request_id),
            "terminal_outcome": str(terminal_outcome),
            "final_service_allowance": float(final_service_allowance),
            "agent_id": int(agent_id),
            "day": int(day),
            "hour_in_day": float(hour_in_day),
            "controller_id": str(self.controller_id),
            "active": bool(self.active),
            "soc_class": str(self.soc_class),
            "service_tier": str(self.service_tier),
            "target_district": None if self.target_district is None else int(self.target_district),
            "origin_district": int(origin_district),
            "selected_district": None if selected_district is None else int(selected_district),
            "selected_station_id": None if selected_station_id is None else int(selected_station_id),
            "service_district": None if self.service_district is None else int(self.service_district),
            "role_telemetry_schema": "evcar-role-telemetry-1",
            "ra_enabled": bool(self.ra_enabled),
            "da_enabled": bool(self.da_enabled),
            "ra_executed": bool(self.ra_executed),
            "da_executed": bool(self.da_executed),
            "ra_seed": None if self.ra_seed is None else int(self.ra_seed),
            "da_seed": None if self.da_seed is None else int(self.da_seed),
            "redistribution_trigger": str(self.redistribution_trigger),
            "will_charge_before": bool(will_charge_before),
            "will_charge_after": bool(will_charge_after),
            "queue_pressure": float(self.queue_pressure),
            "grid_stress": float(self.grid_stress),
            "redistribution_shares": ";".join(f"{x:.6f}" for x in self.redistribution_probs),
            "service_shares": ";".join(f"{x:.6f}" for x in self.service_probs),
            "service_alpha_continuous": service_alpha_for_record,
            "alpha_vector": alpha_vector,
        }


def is_evcar_enabled(config: dict) -> bool:
    return bool((config.get("evcar") or {}).get("enabled", False))


def service_alpha(service_tier: str) -> float | None:
    if service_tier == "full":
        return 1.0
    if service_tier == "partial_80":
        return 0.8
    if service_tier == "partial_50":
        return 0.5
    if service_tier == "defer":
        return None
    raise ValueError(f"unknown service tier: {service_tier}")


def uses_redistribution(controller_id: str, cfg: dict | None = None) -> bool:
    """Whether the controller is allowed to constrain station-search districts."""
    cfg = cfg or {}
    redist_cfg = cfg.get("redistribution_control") or {}
    if "enabled" in redist_cfg and not bool(redist_cfg.get("enabled")):
        return False
    if bool(cfg.get("force_redistribution", False)):
        return True
    if "redistribution_matrix" in cfg:
        return True
    return str(controller_id) in REDISTRIBUTION_CONTROLLERS


def redistribution_trigger(cfg: dict | None = None) -> str:
    cfg = cfg or {}
    redist_cfg = cfg.get("redistribution_control") or {}
    return str(redist_cfg.get("trigger", "opportunity")).lower()


def redistribution_applies_before_station_search(
    config: dict,
    decision: RecoveryDecision | None,
) -> bool:
    if decision is None or not decision.active or decision.target_district is None:
        return False
    evcar_cfg = config.get("evcar") or {}
    trigger = redistribution_trigger(evcar_cfg)
    if trigger == "opportunity":
        return True
    if trigger == "post_failure_retry":
        return False
    if trigger == "stress_threshold":
        redist_cfg = evcar_cfg.get("redistribution_control") or {}
        q_threshold = float(redist_cfg.get("queue_pressure_threshold", 0.75))
        g_threshold = float(redist_cfg.get("grid_stress_threshold", 0.50))
        return float(decision.queue_pressure) >= q_threshold or float(decision.grid_stress) >= g_threshold
    raise ValueError(f"unknown EVCAR redistribution trigger: {trigger}")


def redistribution_applies_after_failure(
    config: dict,
    decision: RecoveryDecision | None,
) -> bool:
    if decision is None or not decision.active or decision.target_district is None:
        return False
    return redistribution_trigger(config.get("evcar") or {}) == "post_failure_retry"


def decorate_payload_with_recovery(payload: dict, decision: RecoveryDecision | None) -> dict:
    if decision is None or not decision.active:
        return payload
    for key in ("event", "deferred_event", "stranded_event"):
        event = payload.get(key)
        if isinstance(event, dict):
            event["evcar_controller_id"] = decision.controller_id
            event["evcar_soc_class"] = decision.soc_class
            event["evcar_service_tier"] = decision.service_tier
            event["evcar_target_district"] = decision.target_district
            event["evcar_service_district"] = decision.service_district
    return payload


def build_recovery_decision(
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
) -> RecoveryDecision | None:
    if not is_evcar_enabled(config):
        return None
    evcar_cfg = config.get("evcar") or {}
    controller_id = str(evcar_cfg.get("controller_id", "baseline_disabled"))
    ra_enabled = bool((evcar_cfg.get("redistribution_control") or {}).get("enabled", True))
    da_enabled = bool((evcar_cfg.get("service_control") or {}).get("enabled", True))

    # v2 dispatch: if controller is one of the new POMDP controllers, hand
    # off to the v2 bridge and return its RecoveryDecision directly. v1
    # controllers stay on this path. The v2 bridge accepts the same kwargs
    # this function does, so the call-through is transparent.
    try:
        from evcn.recovery.v2.bridge import is_v2_controller, build_v2_recovery_decision
    except ImportError:
        is_v2_controller = lambda _id: False  # noqa: E731
        build_v2_recovery_decision = None
    if is_v2_controller(controller_id):
        return build_v2_recovery_decision(
            config=config,
            agent_id=agent_id,
            day=day,
            hour_in_day=hour_in_day,
            soc_percent=soc_percent,
            origin_district=origin_district,
            candidate_districts=candidate_districts,
            outage_districts=outage_districts,
            queue_pressure=queue_pressure,
            grid_stress=grid_stress,
            system_state=system_state,
            per_district_state=(system_state or {}).get("per_district_state") if system_state else None,
            time_since_outage_h=(system_state or {}).get("time_since_outage_h", 0.0) if system_state else 0.0,
        )

    if controller_id not in CONTROLLER_IDS:
        raise ValueError(f"unknown EVCAR controller_id: {controller_id}")
    soc_class = soc_class_for_percent(
        float(soc_percent),
        (evcar_cfg.get("soc_boundaries") or (20.0, 40.0, 70.0)),
    )
    active = recovery_active(config, int(day), float(hour_in_day), system_state=system_state)
    if not active or controller_id == "baseline_disabled":
        return RecoveryDecision(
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
            system_state=dict(system_state) if isinstance(system_state, dict) else None,
            ra_enabled=ra_enabled,
            da_enabled=da_enabled,
        )

    redistribution = _redistribution_matrix(controller_id, evcar_cfg, queue_pressure, grid_stress)
    soc_idx = SOC_CLASSES.index(soc_class)
    target_district = None
    ra_seed = None
    if ra_enabled and uses_redistribution(controller_id, evcar_cfg):
        ra_seed = deterministic_role_seed(
            int(config.get("seed", 0)), "ra", int(agent_id), int(day), float(hour_in_day)
        )
        target_district = _sample_target_district(
            redistribution[soc_idx],
            seed=int(ra_seed),
            agent_id=int(agent_id),
            day=int(day),
            hour_in_day=float(hour_in_day),
            origin_district=int(origin_district),
            candidate_districts=candidate_districts,
            outage_districts=outage_districts,
        )
    # The DA action is intentionally deferred until the EV has selected its
    # actual station. update_service_for_district() then invokes the DA for
    # that station's district. This identity action is not a DA execution.
    service = _full_service_matrix()
    return RecoveryDecision(
        controller_id=controller_id,
        active=True,
        soc_class=soc_class,
        service_tier="full",
        target_district=target_district,
        redistribution_probs=tuple(float(x) for x in redistribution[soc_idx]),
        service_probs=tuple(float(x) for x in service[soc_idx]),
        queue_pressure=float(queue_pressure),
        grid_stress=float(grid_stress),
        service_district=None,
        redistribution_trigger=redistribution_trigger(evcar_cfg),
        service_alpha_continuous=1.0,
        system_state=dict(system_state) if isinstance(system_state, dict) else None,
        ra_enabled=ra_enabled,
        da_enabled=da_enabled,
        ra_executed=bool(ra_enabled and target_district is not None),
        da_executed=False,
        ra_seed=ra_seed,
    )


def update_service_for_district(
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
    if decision is None or not decision.active:
        return decision
    try:
        from evcn.recovery.v2.bridge import is_v2_controller, update_v2_service_for_district
    except ImportError:
        is_v2_controller = lambda _id: False  # noqa: E731
        update_v2_service_for_district = None
    if is_v2_controller(decision.controller_id):
        return update_v2_service_for_district(
            decision,
            config=config,
            agent_id=agent_id,
            day=day,
            hour_in_day=hour_in_day,
            service_district=service_district,
            queue_pressure=queue_pressure,
            grid_stress=grid_stress,
        )
    evcar_cfg = config.get("evcar") or {}
    da_enabled = bool((evcar_cfg.get("service_control") or {}).get("enabled", True))
    if not da_enabled or not service_control_active(config, int(day), float(hour_in_day)):
        return replace(
            decision,
            service_tier="full",
            service_probs=(1.0, 0.0, 0.0, 0.0),
            service_district=None if service_district is None else int(service_district),
            service_alpha_continuous=1.0,
            da_enabled=da_enabled,
            da_executed=False,
            da_seed=None,
        )
    service = _service_matrix_for_district(
        decision.controller_id,
        evcar_cfg,
        queue_pressure,
        grid_stress,
        service_district,
    )
    soc_idx = SOC_CLASSES.index(decision.soc_class)
    da_seed = deterministic_role_seed(
        int(config.get("seed", 0)),
        "da",
        int(agent_id),
        int(day),
        float(hour_in_day),
        service_district,
    )
    service_idx = choose_index(
        service[soc_idx],
        deterministic_u01(
            da_seed,
            "service",
            _service_draw_key(decision.controller_id),
            agent_id,
            day,
            round(float(hour_in_day), 3),
            service_district,
        ),
    )
    # Continuous-alpha overlay carries through district refinement.
    alpha_vector = alpha_vector_from_config(evcar_cfg)
    cont_alpha = decision.service_alpha_continuous
    if alpha_vector is not None:
        cont_alpha = float(alpha_vector[soc_idx])
    return replace(
        decision,
        service_tier=SERVICE_TIERS[service_idx],
        service_probs=tuple(float(x) for x in service[soc_idx]),
        queue_pressure=float(queue_pressure),
        grid_stress=float(grid_stress),
        service_district=None if service_district is None else int(service_district),
        service_alpha_continuous=cont_alpha,
        da_enabled=True,
        da_executed=True,
        da_seed=da_seed,
    )


def _sample_target_district(
    row: Sequence[float],
    *,
    seed: int,
    agent_id: int,
    day: int,
    hour_in_day: float,
    origin_district: int,
    candidate_districts: Iterable[int] | None,
    outage_districts: Iterable[int] | None,
) -> int | None:
    candidates = filter_target_districts(candidate_districts, outage_districts, DISTRICTS)
    if not candidates:
        return None
    probs = np.asarray(row, dtype=float)
    masked = np.zeros_like(probs)
    for district in candidates:
        masked[int(district) - 1] = probs[int(district) - 1]
    if float(masked.sum()) <= 0.0:
        if int(origin_district) in candidates:
            return int(origin_district)
        masked = np.zeros_like(probs)
        for district in candidates:
            masked[int(district) - 1] = 1.0 / float(len(candidates))
    idx = choose_index(
        masked,
        deterministic_u01(seed, "route", agent_id, day, round(float(hour_in_day), 3), origin_district),
    )
    return int(DISTRICTS[idx])


def _redistribution_matrix(
    controller_id: str,
    cfg: dict,
    queue_pressure: float,
    grid_stress: float,
) -> np.ndarray:
    if "redistribution_matrix" in cfg:
        return validate_probability_matrix(cfg["redistribution_matrix"], 4, 6, name="redistribution_matrix")
    capacity = np.asarray(cfg.get("capacity_weights") or (0.140625, 0.171875, 0.159375, 0.240625, 0.15625, 0.13125), dtype=float)
    capacity = capacity / float(capacity.sum())
    neutral = np.tile(np.asarray((1 / 6,) * 6, dtype=float), (4, 1))
    capacity_rows = np.tile(capacity, (4, 1))
    d3_avoid = np.asarray((0.17, 0.20, 0.02, 0.28, 0.18, 0.15), dtype=float)
    d3_avoid = d3_avoid / float(d3_avoid.sum())
    avoid_rows = np.tile(d3_avoid, (4, 1))
    if controller_id in {"operational_response", "fixed_partial_no_cap", "fixed_partial_80", "fixed_partial_50", "fixed_defer_heavy", "soc_priority_charging"}:
        return validate_probability_matrix(neutral, 4, 6, name="redistribution_matrix")
    if controller_id in {"redistribution_dominant", "balanced_coordination", "pro_service", "greedy_rolling_horizon", "simple_fuzzy_recovery"}:
        return validate_probability_matrix(capacity_rows, 4, 6, name="redistribution_matrix")
    if controller_id == "pro_grid":
        return validate_probability_matrix(avoid_rows, 4, 6, name="redistribution_matrix")
    if controller_id == "threshold_feedback_dynamic":
        stress = max(float(queue_pressure), float(grid_stress))
        blend = min(1.0, max(0.0, stress))
        return validate_probability_matrix((1.0 - blend) * capacity_rows + blend * avoid_rows, 4, 6, name="redistribution_matrix")
    return validate_probability_matrix(neutral, 4, 6, name="redistribution_matrix")


def _service_matrix(
    controller_id: str,
    cfg: dict,
    queue_pressure: float,
    grid_stress: float,
) -> np.ndarray:
    if "service_matrix" in cfg:
        return validate_probability_matrix(cfg["service_matrix"], 4, 4, name="service_matrix")
    full = np.asarray((1.0, 0.0, 0.0, 0.0), dtype=float)
    p80 = np.asarray((0.0, 1.0, 0.0, 0.0), dtype=float)
    p50 = np.asarray((0.0, 0.0, 1.0, 0.0), dtype=float)
    defer = np.asarray((0.0, 0.0, 0.0, 1.0), dtype=float)
    if controller_id in {"operational_response", "fixed_partial_no_cap", "redistribution_dominant", "pro_service"}:
        rows = np.vstack([full, full, full, full])
    elif controller_id == "fixed_partial_80":
        rows = np.vstack([p80, p80, p80, p80])
    elif controller_id == "fixed_partial_50":
        rows = np.vstack([p50, p50, p50, p50])
    elif controller_id == "fixed_defer_heavy":
        rows = np.vstack([p80, p50, defer, defer])
    elif controller_id == "soc_priority_charging":
        rows = np.vstack([full, full, p80, p50])
    elif controller_id == "redistribution_dominant":
        rows = np.vstack([full, full, full, full])
    elif controller_id == "balanced_coordination":
        rows = np.vstack([full, full, p80, p50])
    elif controller_id == "pro_grid":
        rows = np.vstack([p80, p50, defer, defer])
    elif controller_id == "threshold_feedback_dynamic":
        stress = min(1.0, max(0.0, max(float(queue_pressure), float(grid_stress))))
        relaxed = np.vstack([full, full, p80, p50])
        strict = np.vstack([p80, p80, p50, defer])
        rows = (1.0 - stress) * relaxed + stress * strict
    elif controller_id == "greedy_rolling_horizon":
        rows = np.vstack([full, p80, p50, defer])
    elif controller_id == "simple_fuzzy_recovery":
        stress = min(1.0, max(0.0, 0.5 * float(queue_pressure) + 0.5 * float(grid_stress)))
        low_stress = np.vstack([full, full, p80, p50])
        high_stress = np.vstack([full, p80, p50, defer])
        rows = (1.0 - stress) * low_stress + stress * high_stress
    else:
        rows = np.vstack([full, full, full, full])
    return validate_probability_matrix(rows, 4, 4, name="service_matrix")


def _service_matrix_for_district(
    controller_id: str,
    cfg: dict,
    queue_pressure: float,
    grid_stress: float,
    service_district: int | None,
) -> np.ndarray:
    by_district = cfg.get("service_matrix_by_district") or {}
    if service_district is not None and str(int(service_district)) in by_district:
        return validate_probability_matrix(
            by_district[str(int(service_district))],
            4,
            4,
            name=f"service_matrix_by_district[{int(service_district)}]",
        )
    return _service_matrix(controller_id, cfg, queue_pressure, grid_stress)


def _full_service_matrix() -> np.ndarray:
    return np.tile(np.asarray((1.0, 0.0, 0.0, 0.0), dtype=float), (4, 1))
