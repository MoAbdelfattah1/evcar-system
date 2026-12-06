"""EVCAR recovery interface.

The recovery package is intentionally side-effect free: disabled mode should
return before deterministic sampling or controller logic is touched.
"""

from evcn.recovery.controllers import (
    CONTROLLER_IDS,
    RecoveryDecision,
    build_recovery_decision,
    decorate_payload_with_recovery,
    is_evcar_enabled,
    redistribution_applies_after_failure,
    redistribution_applies_before_station_search,
    service_alpha,
    update_service_for_district,
)
from evcn.recovery.interface import (
    SERVICE_TIERS,
    SOC_CLASSES,
    choose_index,
    deterministic_u01,
    filter_target_districts,
    recovery_active,
    service_control_active,
    soc_class_for_percent,
    validate_probability_matrix,
)

__all__ = [
    "CONTROLLER_IDS",
    "RecoveryDecision",
    "SERVICE_TIERS",
    "SOC_CLASSES",
    "build_recovery_decision",
    "choose_index",
    "decorate_payload_with_recovery",
    "deterministic_u01",
    "filter_target_districts",
    "is_evcar_enabled",
    "redistribution_applies_after_failure",
    "redistribution_applies_before_station_search",
    "recovery_active",
    "service_alpha",
    "service_control_active",
    "soc_class_for_percent",
    "update_service_for_district",
    "validate_probability_matrix",
]
