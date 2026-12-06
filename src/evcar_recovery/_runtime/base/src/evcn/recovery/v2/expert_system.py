"""Expert-system contingency controller for the EVCAR v2 system.

The DA is an operator-authored, first-match rule table. The RA is a separate
stress-scored categorical routing policy. The implementation is therefore a
hybrid expert-rule charging policy, not a claim that both agents execute the
same crisp inference table.

Primary-method anchor:
- Hafez, Omran, and Hegazy (2018), DOI 10.1109/TSG.2016.2602541, for
  decentralized multi-agent restoration using expert-system rules, customer
  priority, and operational constraints. EVCAR's ordered rules and numerical
  thresholds are authored for this simulator and are not copied from the paper.
"""
from __future__ import annotations

import numpy as np

from .agents import (
    ALPHA_GRID, DISTRICTS, SOC_CLASSES,
    DistrictAction, DistrictObservation,
    NetworkAction, NetworkObservation, POMDPController,
)
from .full.common import (
    feasible_districts,
    load_return_to_normal_thresholds,
    normal_envelope_score,
    return_to_normal_gaps,
    sample_from_probabilities,
)


# Thresholds for the EVCAR-authored expert rules.
QUEUE_HIGH = 0.7         # >0.7 = high
QUEUE_LOW = 0.3          # <0.3 = low
GRID_HIGH = 0.5          # combined grid stress >0.5 = high
NVD_HIGH = 0.03          # >0.03 pu = voltage band breach
RCONN_LOW = 0.85         # <0.85 = service in danger

RULE_PRIORITY = {
    "critical_safety_floor": 1,
    "outage_low_cap": 2,
    "outage_medium_cap": 2,
    "outage_high_cap": 2,
    "return_to_normal_low_cap": 3,
    "return_to_normal_medium_cap": 3,
    "return_to_normal_high_cap": 3,
    "queue_or_rconn_low_cap": 4,
    "queue_or_rconn_medium_cap": 4,
    "queue_or_rconn_high_cap": 4,
    "normal_envelope_full": 5,
    "mid_stress_low_cap": 6,
    "mid_stress_medium_cap": 6,
    "mid_stress_high_cap": 6,
}


def _grid_stress(dobs: DistrictObservation, targets: dict | None = None) -> float:
    if targets is not None:
        return min(1.0, normal_envelope_score(dobs, targets))
    return min(
        1.0,
        0.4 * max(0.0, dobs.utilization_factor - 1.0)
        + 0.4 * max(0.0, dobs.line_loading - 1.0)
        + 0.2 * min(1.0, dobs.voltage_deviation / 0.05),
    )


class ExpertSystemController(POMDPController):
    controller_id = "expert_system_v2"

    def __init__(self, cfg: dict | None = None) -> None:
        super().__init__(cfg)
        self.rng = np.random.default_rng(int((cfg or {}).get("seed", 0)))
        self.thresholds = load_return_to_normal_thresholds(cfg or {})

    # ------------------------------------------------------------------ DA
    def _da_alpha_for_class(self, dobs: DistrictObservation, soc_class: str) -> tuple[float, str]:
        q = dobs.queue_pressure
        targets = self.thresholds[int(dobs.district_id)]
        gaps = return_to_normal_gaps(dobs, targets)
        g = _grid_stress(dobs, targets)

        # Expert protocol:
        # 1. Critical: always full top-up. Never override safety floor.
        if soc_class == "critical":
            return 1.0, "critical_safety_floor"

        # 2. Outage-active district: cap at 0.7 to slow charging while the
        #    upstream feeder is impaired.
        if dobs.outage_active:
            if soc_class == "low":
                return 0.7, "outage_low_cap"
            if soc_class == "medium":
                return 0.5, "outage_medium_cap"
            return 0.3, "outage_high_cap"

        # 3. Normal district outside its v3 normal envelope: ration high SoC
        #    first to drive UF/TLR/|NVD|/WT/RConn back to the district baseline.
        if g > 0.10 or gaps["uf"] > 0.0 or gaps["tlr"] > 0.0 or gaps["nvd_abs"] > 0.0:
            if soc_class == "low":
                return 0.8, "return_to_normal_low_cap"
            if soc_class == "medium":
                return 0.5, "return_to_normal_medium_cap"
            return 0.2, "return_to_normal_high_cap"

        # 4. Normal district, high queue: similar rationing to spread service.
        if q > QUEUE_HIGH or gaps["wt_h"] > 0.0 or gaps["rconn"] > 0.0:
            if soc_class == "low":
                return 0.9, "queue_or_rconn_low_cap"
            if soc_class == "medium":
                return 0.6, "queue_or_rconn_medium_cap"
            return 0.3, "queue_or_rconn_high_cap"

        # 5. Normal district, low stress and queue: full top-up for everyone.
        if g < 0.2 and q < QUEUE_LOW:
            return 1.0, "normal_envelope_full"

        # 6. Mid-stress fallback: moderate rationing.
        if soc_class == "low":
            return 0.9, "mid_stress_low_cap"
        if soc_class == "medium":
            return 0.7, "mid_stress_medium_cap"
        return 0.5, "mid_stress_high_cap"

    def decide_DA(self, dobs: DistrictObservation, soc_class: str) -> DistrictAction:
        served, fired_rule = self._da_alpha_for_class(dobs, soc_class)
        served = float(min(ALPHA_GRID, key=lambda a: abs(a - served)))
        rule_by_class = {}
        alpha_vec = []
        for c in SOC_CLASSES:
            alpha, rule = self._da_alpha_for_class(dobs, c)
            alpha_vec.append(float(min(ALPHA_GRID, key=lambda a: abs(a - alpha))))
            rule_by_class[c] = rule
        return DistrictAction(
            served_alpha=served,
            soc_class=soc_class,
            alpha_vector=tuple(alpha_vec),
            trace={
                "alpha_raw": float(served),
                "objective": {
                    "kind": "expert_return_to_normal_rules",
                    "terms": return_to_normal_gaps(dobs, self.thresholds[int(dobs.district_id)]),
                },
                "solver": {
                    "type": "rule_table",
                    "status": "first_match",
                    "iters": 1,
                    "feasible": True,
                },
                "controller_state": {
                    "fired_rule_id": fired_rule,
                    "fired_rule_priority": RULE_PRIORITY[fired_rule],
                    "rule_by_class": rule_by_class,
                    "return_to_normal_targets": dict(self.thresholds[int(dobs.district_id)]),
                },
            },
        )

    # ------------------------------------------------------------------ V19D opening (variant B, section 134)
    def district_opening(self, dobs: DistrictObservation) -> tuple[float, dict]:
        """V19D: the opening of a lit district, first matching rule (the DA's own thresholds):
        dark -> closed (0); outside normal (g > 0.10 or any UF, TLR or NVD gap) -> 0.3; queue > 0.7 or a WT or
        R_Conn gap -> 0.5; calm (g < 0.2 and queue < 0.3) -> 1.0; otherwise 0.8."""
        q = float(dobs.queue_pressure)
        targets = self.thresholds[int(dobs.district_id)]
        gaps = return_to_normal_gaps(dobs, targets)
        g = _grid_stress(dobs, targets)
        if dobs.outage_active:
            opening, rule = 0.0, "dark_closed"
        elif g > 0.10 or gaps["uf"] > 0.0 or gaps["tlr"] > 0.0 or gaps["nvd_abs"] > 0.0:
            opening, rule = 0.3, "outside_normal"
        elif q > QUEUE_HIGH or gaps["wt_h"] > 0.0 or gaps["rconn"] > 0.0:
            opening, rule = 0.5, "queue_or_wait_or_rconn_gap"
        elif g < 0.2 and q < QUEUE_LOW:
            opening, rule = 1.0, "calm"
        else:
            opening, rule = 0.8, "otherwise"
        return opening, {"rule": rule, "g": float(g), "queue_pressure": q,
                         "gaps": {k: float(v) for k, v in gaps.items()}}

    # ------------------------------------------------------------------ V19E opening (section 155)
    def district_opening_relative(self, dobs: DistrictObservation, rel: dict) -> tuple[float, dict]:
        """V19E (section 155): the same first matching rule table and the same opening values as
        V19D, but every threshold is measured RELATIVE TO THE DISTRICT'S OWN NORMAL (``rel`` from
        evcar_v19.district_relative_stress: live closed half hour against the district's normal lines of the same day
        type), so the rules respond to the outage instead of firing all run on the controller thresholds file:
        dark -> closed (0); outside normal (UF over its normal UF line, or the grid at a hard limit) -> 0.3;
        service gap (wait over its normal wait line, reliability below its on arrival line, or queue > 0.7) -> 0.5;
        calm (every ratio below half its line and queue < 0.3) -> 1.0; otherwise 0.8."""
        q = float(dobs.queue_pressure)
        if dobs.outage_active:
            opening, rule = 0.0, "dark_closed"
        elif rel.get("uf_excess", 0.0) > 0.0 or rel.get("grid_excess", 0.0) > 0.0 or rel.get("grid", 0.0) >= 1.0:
            opening, rule = 0.3, "outside_normal_relative"
        elif q > QUEUE_HIGH or rel.get("wait_excess", 0.0) > 0.0 or rel.get("rel_excess", 0.0) > 0.0:
            opening, rule = 0.5, "service_gap_relative"
        elif float(rel.get("ratio_max", 0.0)) < 0.5 and q < QUEUE_LOW:
            opening, rule = 1.0, "calm_relative"
        else:
            opening, rule = 0.8, "otherwise"
        return opening, {"rule": rule, "queue_pressure": q,
                         "relative": {k: rel[k] for k in sorted(rel) if not isinstance(rel[k], bool)},
                         "has_live": bool(rel.get("has_live", False))}

    # ------------------------------------------------------------------ RA
    def decide_RA(self, nobs: NetworkObservation) -> NetworkAction:
        """Route over reachable, non-outage districts using envelope stress.

        Queue pressure above the low threshold and movement by a low-energy EV
        add explicit penalties. The final target is sampled from exponentially
        decreasing score weights.
        """
        weights = np.zeros(6)
        scores = [None] * 6
        live = feasible_districts(
            origin_district=nobs.origin_district,
            reachable_districts=nobs.reachable_districts,
            outage_districts=nobs.outage_districts,
        )
        if not live:
            raise RuntimeError(
                "Expert System redistribution requires at least one live reachable district"
            )
        for d in live:
            s = nobs.per_district[d]
            targets = self.thresholds[int(d)]
            score = normal_envelope_score(s, targets) + 0.5 * max(0.0, s.queue_pressure - QUEUE_LOW)
            if d != nobs.origin_district and nobs.soc_class in ("critical", "low"):
                score += 0.20
            scores[d - 1] = float(score)
            base = float(np.exp(-2.0 * score))
            weights[d - 1] = max(0.0, base)
        if weights.sum() <= 1e-9:
            for d in live:
                weights[d - 1] = 1.0
        probs = weights / weights.sum()
        target, draw = sample_from_probabilities(probs, self.rng)
        return NetworkAction(
            target_district=int(target),
            probabilities=tuple(float(x) for x in probs),
            trace={
                "rng_draw_u01": float(draw),
                "probabilities_raw": tuple(float(x) for x in probs),
                "objective": {
                    "kind": "expert_return_to_normal_route_rules",
                    "ra_scores": scores,
                },
                "solver": {
                    "type": "rule_table",
                    "status": "weighted_rule_choice",
                    "iters": 1,
                    "feasible": True,
                },
                "controller_state": {
                    "return_to_normal_thresholds_loaded": True,
                },
            },
        )
