"""Time commands shared by driver continuations and the causal runtime.

Hours are absolute from the beginning of a run. A request grants no energy;
only the runtime's elapsed-time integrator may credit its battery.
"""
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class WaitUntil:
    time_h: float

@dataclass
class ChargeRequest:
    agent: Any
    day: int
    arrival_h: float
    deadline_h: float
    district_id: int
    station_id: int | None
    node_id: int
    power_kw: float
    efficiency: float
    energy_needed_kwh: float
    queue_wait_max_h: float | None = None
    location_kind: str = 'public'
    layer: str = 'L3_public'
    # gridfix12 (check S62): the target SOC the driver chose, and the inputs of the SOC dependent power rule, so the
    # runtime can recompute energy and power at admission. gridfix24 (vehicles): the rule is the car's DC curve
    # (kind 'dc_curve', vehicle_model, charger_power_kw, usable_power_kw, dc_power_cap_kw, target_soc_percent;
    # gridfix12.service_plan / evcn.charging.dc_curves); None = constant power
    target_soc_percent: float | None = None
    service_power_rule: dict | None = None
    # Optional capacity resource distinct from the public station identifier.
    # Used for finite shared home/work sites while station_id remains None in
    # scientific outputs (a private point is not a public station).
    capacity_id: int | None = None


def pause_at(config, hour_h):
    if config.get('_causal_enabled'):
        yield WaitUntil((int(config['_current_day'])-1)*24. + float(hour_h))


def drain_legacy(program):
    """Preserve ordinary dictionary-returning entry points for legacy callers."""
    try:
        command = next(program)
    except StopIteration as result:
        return result.value
    raise RuntimeError(f'Causal command {type(command).__name__} requires the chronological runtime')

@dataclass
class DriveRequest:
    agent: Any
    day: int
    start_h: float
    end_h: float
    energy_kwh: float
    event: dict
