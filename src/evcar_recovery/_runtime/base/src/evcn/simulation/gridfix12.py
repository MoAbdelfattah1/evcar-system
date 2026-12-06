"""gridfix12: the SOC dependent charging power of a queued request is revised at admission (check S62). FIX_gridfix12
documents the change.

The engine models the constant-current / constant-voltage taper of public DC charging (realistic_cv_tail, or always
inside the elevated outage window, at public chargers of 50 kW and above) with one constant-equivalent power per
session: the energy up to the 80 % knee at the nominal power (station power after the vehicle and control limits), the
energy above it at nominal x cv_tail_power_frac. The equivalent power therefore depends on the SOC the session starts
from. cv_tail_effective_power_kw is that rule, moved verbatim out of agent_day._execute_charge_steps_core (same
operations in the same order, so the driver's pre-queue estimate is bit-identical to gridfix11); the driver passes the
rule's inputs with its ChargeRequest (service_power_rule) and the runtime applies it again at admission from the SOC at
service start, to the unchanged chosen target, after the S61 idle debit (causal_runtime._gf11_revise).

gridfix24 (vehicles): the CV-tail rule is no longer used by the engine. Public DC sessions follow the car's DC curve
(evcn.charging.dc_curves); the request carries the curve inputs (service_power_rule kind 'dc_curve') and service_power_kw
recomputes the equivalent power at admission from the SOC at service start and the remaining parking window.
cv_tail_effective_power_kw stays below unchanged, as the record of the gridfix12 to gridfix22 rule (old-rule comparison
tables, inherited tests); no engine path calls it. charging_parameters.realistic_cv_tail and cv_tail_power_frac are
documented unused keys (master.DOCUMENTED_UNUSED_KEYS).
"""
from __future__ import annotations

CV_TAIL_KNEE_SOC_PERCENT = 80.0


def cv_tail_effective_power_kw(power_kw: float, charge_efficiency: float, frac: float, soc0: float,
                               target_soc_percent: float, energy_needed_kwh: float, capacity_kwh: float) -> float:
    """Constant-equivalent grid power of a tapered DC session from soc0 to target_soc_percent (the engine's CV-tail rule,
    gridfix11 agent_day.py:4627-4636): below the knee at power_kw, above it at power_kw x frac. gridfix24: not called by
    the engine any more (kept as the record of the replaced rule)."""
    if target_soc_percent <= 80.0 or soc0 >= 80.0:
        return float(power_kw) if soc0 < 80.0 else float(power_kw) * frac
    kwh_to_80 = max(0.0, (80.0 - soc0) * float(capacity_kwh) / 100.0)
    kwh_after_80 = max(0.0, energy_needed_kwh - kwh_to_80)
    t_full = kwh_to_80 / max(1e-9, float(power_kw) * charge_efficiency)
    t_taper = kwh_after_80 / max(1e-9, float(power_kw) * frac * charge_efficiency)
    t_total = max(1e-9, t_full + t_taper)
    return (kwh_to_80 + kwh_after_80) / (t_total * charge_efficiency)


def service_plan(request, soc0: float, energy_needed_kwh: float, window_h: float | None = None):
    """gridfix24 (vehicles): the DC curve plan of `request` (a ChargeRequest whose service_power_rule has kind 'dc_curve')
    from soc0 with energy_needed_kwh into the battery, within window_h (the remaining parking window, known at admission);
    None for a request without a rule (constant power)."""
    rule = getattr(request, 'service_power_rule', None)
    if rule is None:
        return None
    if rule.get('kind') != 'dc_curve':
        raise ValueError(f"unknown service_power_rule {rule!r} (gridfix24: only the 'dc_curve' rule exists)")
    from evcn.charging.dc_curves import plan_dc_session
    return plan_dc_session(rule['vehicle_model'], float(rule['dc_power_cap_kw']), float(request.agent.battery_capacity_kwh),
                           float(soc0), float(energy_needed_kwh), float(request.efficiency), window_h=window_h)


def service_power_kw(request, soc0: float, energy_needed_kwh: float, window_h: float | None = None) -> float:
    """Grid power of `request` (a ChargeRequest) for a session from soc0 with energy_needed_kwh: gridfix24, the constant
    equivalent power of the DC curve within window_h when the request carries the curve rule (service_power_rule), else
    its constant power."""
    plan = service_plan(request, soc0, energy_needed_kwh, window_h)
    return float(request.power_kw) if plan is None else float(plan.grid_power_kw)
