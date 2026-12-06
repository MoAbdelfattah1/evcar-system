"""Safety-projected zero-order Sugeno controller for the EVCAR v2 system.

The DA is a zero-order Sugeno/singleton fuzzy inference system: bounded
antecedent memberships activate fixed output singletons and a weighted average
is snapped to the EVCAR alpha grid. The RA is not a fuzzy inference system; it
is a stress-weighted categorical district selector.

DA inputs (fuzzy antecedents):
- queue pressure  : low / medium / high (per district for DA; aggregate for RA)
- grid stress     : low / medium / high (UF, TLR, NVD combined)
- SoC class       : critical / low / medium / high
- outage proximity (RA only) : self / adjacent / far

Outputs:
- DA alpha        : full / partial_80 / partial_50 / defer  -> mapped to {1.0, 0.8, 0.5, 0.0}
- RA target_weight: avoid / neutral / prefer per district   -> normalised to a probability row

Primary-method anchors:
- Takagi and Sugeno (1985), DOI 10.1109/TSMC.1985.6313399, for the
  consequent-weighted Sugeno inference structure.
- Faddel, Mohamed, and Mohammed (2017), DOI 10.1016/j.epsr.2017.03.009,
  for state-responsive fuzzy EV charging. EVCAR's inputs, rules, safety floors,
  and output grid are its own design and are not reproduced from that paper.
"""
from __future__ import annotations

import numpy as np

from .agents import (
    ALPHA_GRID, DISTRICTS, SOC_CLASSES,
    AgentObservations, DistrictAction, DistrictObservation,
    NetworkAction, NetworkObservation, POMDPController,
)
from .full.common import (
    feasible_districts,
    load_return_to_normal_thresholds,
    normal_envelope_score,
    return_to_normal_gaps,
    sample_from_probabilities,
    snap_opening,
)


SUGENO_SINGLETONS = {
    "full": 1.0,
    "p80": 0.8,
    "p50": 0.5,
    "defer": 0.0,
}


def _triangular(x: float, a: float, b: float, c: float) -> float:
    """Mamdani triangular membership function."""
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


def _trapezoidal(x: float, a: float, b: float, c: float, d: float) -> float:
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (d - x) / (d - c)


def _membership_low_med_high(value: float) -> tuple[float, float, float]:
    """Three-band membership over a normalized, closed [0, 1] universe.

    Queue pressure and the composite envelope score can exceed one. Clipping
    avoids the former all-zero firing case, which silently reverted severe
    observations to full service.
    """
    value = float(np.clip(value, 0.0, 1.0))
    return (
        _trapezoidal(value, -0.05, 0.0, 0.2, 0.4),
        _triangular(value, 0.2, 0.5, 0.8),
        _trapezoidal(value, 0.6, 0.8, 1.05, 1.10),
    )


def _sugeno_singleton_output(rule_strengths: dict[str, float]) -> tuple[float, float]:
    """Return the zero-order Sugeno weighted average and its denominator."""
    weights = np.asarray([rule_strengths[key] for key in SUGENO_SINGLETONS], dtype=float)
    if not np.isfinite(weights).all() or np.any(weights < 0.0) or np.any(weights > 1.0):
        raise ValueError("Sugeno rule strengths must be finite values in [0, 1]")
    denominator = float(weights.sum())
    if denominator <= 1e-12:
        return 1.0, denominator
    consequents = np.asarray(list(SUGENO_SINGLETONS.values()), dtype=float)
    return float(np.dot(weights, consequents) / denominator), denominator


class AdaptiveFuzzyController(POMDPController):
    controller_id = "adaptive_fuzzy_v2"

    def __init__(self, cfg: dict | None = None) -> None:
        super().__init__(cfg)
        cfg = cfg or {}
        self.rng = np.random.default_rng(int(cfg.get("seed", 0)))
        self.thresholds = load_return_to_normal_thresholds(cfg)

    def _stress_value(self, obs: DistrictObservation) -> tuple[float, dict[str, float], dict[str, float]]:
        targets = self.thresholds[int(obs.district_id)]
        gaps = return_to_normal_gaps(obs, targets)
        stress = min(1.0, normal_envelope_score(obs, targets))
        return float(stress), gaps, targets

    def _fuzzy_da_for_class(self, obs: DistrictObservation, soc_class: str) -> tuple[float, dict, dict]:
        q_low, q_med, q_high = _membership_low_med_high(obs.queue_pressure)
        s_value, gaps, targets = self._stress_value(obs)
        s_low, s_med, s_high = _membership_low_med_high(s_value)

        rules = {"full": 0.0, "p80": 0.0, "p50": 0.0, "defer": 0.0}
        cls_idx = SOC_CLASSES.index(soc_class)

        if cls_idx <= 1:
            rules["full"] = max(rules["full"], min(q_low, s_low), q_low * 0.5, s_low * 0.5)
            rules["p80"] = max(rules["p80"], q_med, s_med)
            rules["p50"] = max(rules["p50"], min(q_high, s_low), min(q_low, s_high))
            rules["defer"] = max(rules["defer"], min(q_high, s_high) * 0.5)
        elif cls_idx == 2:
            rules["full"] = max(rules["full"], min(q_low, s_low) * 0.7)
            rules["p80"] = max(rules["p80"], q_low, s_low)
            rules["p50"] = max(rules["p50"], q_med, s_med)
            rules["defer"] = max(rules["defer"], min(q_high, s_high))
        else:
            rules["full"] = max(rules["full"], min(q_low, s_low) * 0.3)
            rules["p80"] = max(rules["p80"], q_low * 0.5)
            rules["p50"] = max(rules["p50"], q_med, s_med)
            rules["defer"] = max(rules["defer"], q_high, s_high)

        raw, firing_sum = _sugeno_singleton_output(rules)
        quantized = float(min(ALPHA_GRID, key=lambda a: abs(a - raw)))
        # Preserve the EVCAR safety floor: low-energy vehicles are never fully
        # denied by the fuzzy return-to-normal correction.
        safety_floor = {"critical": 0.8, "low": 0.5}.get(soc_class, 0.0)
        served = max(quantized, safety_floor)
        trace = {
            "alpha_raw": float(raw),
            "alpha_quantized": float(quantized),
            "safety_floor": float(safety_floor),
            "alpha_served": float(served),
            "firing_strength_sum": float(firing_sum),
            "stress_value": float(s_value),
            "return_to_normal_gaps": gaps,
            "return_to_normal_targets": dict(targets),
            "memberships": {
                "queue": {"low": float(q_low), "medium": float(q_med), "high": float(q_high)},
                "stress": {"low": float(s_low), "medium": float(s_med), "high": float(s_high)},
            },
            "rule_strengths": {k: float(v) for k, v in rules.items()},
        }
        return served, trace, gaps

    # ------------------------------------------------------------ V19D opening (variant B, section 134)
    def district_opening(self, obs: DistrictObservation) -> tuple[float, dict]:
        """V19D: how open a lit district is to managed cars, from the same fuzzy inputs per district
        as the DA (the return to normal score capped at 1, and the queue pressure) and the same low, medium and high
        memberships. Three rules: calm = min(low score, low queue) -> 1.0; very stressed = max(high score, high
        queue) -> 0.2; somewhat stressed = the rest (1 - calm - very; calm and very never fire together because low
        and high of one input do not overlap) -> 0.6. Weighted average, snapped to the nearest 10 %."""
        q_low, q_med, q_high = _membership_low_med_high(obs.queue_pressure)
        s_value, _gaps, _targets = self._stress_value(obs)
        s_low, s_med, s_high = _membership_low_med_high(s_value)
        calm = float(min(s_low, q_low))
        very = float(max(s_high, q_high))
        somewhat = float(max(0.0, 1.0 - calm - very))
        denominator = calm + somewhat + very
        raw = 1.0 if denominator <= 1e-12 else (1.0 * calm + 0.6 * somewhat + 0.2 * very) / denominator
        opening = snap_opening(raw)
        return opening, {"stress_value": float(s_value), "queue_pressure": float(obs.queue_pressure),
                         "calm": calm, "somewhat": somewhat, "very": very, "raw": float(raw)}

    def district_opening_relative(self, obs: DistrictObservation, rel: dict) -> tuple[float, dict]:
        """V19E (minimal change): the same three rules, memberships and outputs as
        district_opening, but the stress input is the district NORMAL RELATIVE excess, min(1, sum of the excesses
        over the district's normal lines; 0 inside its normal) in place of the envelope score against the controller
        thresholds file, whose UF, reliability and wait targets lie on another scale (UF 0.54 to 0.73, reliability
        0.50 to 0.75, wait 25 to 33 min against live values of 0.0 to 0.5, 0.8 to 1.0 and 0 to 17 min), so that the
        V19D opening read only yesterday's static grid gaps (inert by scaling)."""
        q_low, q_med, q_high = _membership_low_med_high(obs.queue_pressure)
        s_value = float(min(1.0, max(0.0, float(rel.get("excess", 0.0)))))
        s_low, s_med, s_high = _membership_low_med_high(s_value)
        calm = float(min(s_low, q_low))
        very = float(max(s_high, q_high))
        somewhat = float(max(0.0, 1.0 - calm - very))
        denominator = calm + somewhat + very
        raw = 1.0 if denominator <= 1e-12 else (1.0 * calm + 0.6 * somewhat + 0.2 * very) / denominator
        opening = snap_opening(raw)
        return opening, {"stress_value_relative": s_value, "queue_pressure": float(obs.queue_pressure),
                         "calm": calm, "somewhat": somewhat, "very": very, "raw": float(raw),
                         "relative": {k: rel[k] for k in sorted(rel) if not isinstance(rel[k], bool)},
                         "has_live": bool(rel.get("has_live", False))}

    # ------------------------------------------------------------ DA
    def decide_DA(self, obs: DistrictObservation, soc_class: str) -> DistrictAction:
        served, trace_info, _gaps = self._fuzzy_da_for_class(obs, soc_class)
        alpha_vec = []
        class_trace = {}
        for c in SOC_CLASSES:
            alpha, row, _ = self._fuzzy_da_for_class(obs, c)
            alpha_vec.append(float(alpha))
            class_trace[c] = row
        return DistrictAction(
            served_alpha=served,
            soc_class=soc_class,
            alpha_vector=tuple(alpha_vec),
            trace={
                "alpha_raw": trace_info["alpha_raw"],
                "alpha_quantized": trace_info["alpha_quantized"],
                "safety_floor": trace_info["safety_floor"],
                "alpha_served": trace_info["alpha_served"],
                "firing_strength_sum": trace_info["firing_strength_sum"],
                "objective": {
                    "kind": "adaptive_fuzzy_return_to_normal",
                    "terms": trace_info["return_to_normal_gaps"],
                    "class_terms": class_trace,
                },
                "solver": {
                    "type": "zero_order_sugeno_singleton_with_safety_projection",
                    "status": "defuzzified_quantized_and_safety_projected",
                    "iters": 1,
                    "feasible": True,
                },
                "controller_state": {
                    "memberships": trace_info["memberships"],
                    "rule_strengths": trace_info["rule_strengths"],
                    "return_to_normal_targets": trace_info["return_to_normal_targets"],
                },
            },
        )

    # ------------------------------------------------------------ RA
    def decide_RA(self, obs: NetworkObservation) -> NetworkAction:
        """Build the redistribution row from live reachability and the v3 normal envelope."""
        weights = np.zeros(6)
        scores = [None] * 6
        live = feasible_districts(
            origin_district=obs.origin_district,
            reachable_districts=obs.reachable_districts,
            outage_districts=obs.outage_districts,
        )
        if not live:
            raise RuntimeError(
                "Adaptive Fuzzy redistribution requires at least one live reachable district"
            )
        for d in live:
            s = obs.per_district[d]
            targets = self.thresholds[int(d)]
            score = normal_envelope_score(s, targets) + 0.5 * max(0.0, s.queue_pressure)
            if d != obs.origin_district and obs.soc_class in ("critical", "low"):
                score += 0.15
            scores[d - 1] = float(score)
            weights[d - 1] = float(np.exp(-2.0 * score))
        if weights.sum() <= 1e-9:
            weights = np.zeros(6, dtype=float)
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
                    "kind": "stress_weighted_categorical_route",
                    "ra_scores": scores,
                },
                "solver": {
                    "type": "weighted_categorical_sampling",
                    "status": "weighted_choice",
                    "iters": 1,
                    "feasible": True,
                },
                "controller_state": {
                    "return_to_normal_thresholds_loaded": True,
                },
            },
        )
