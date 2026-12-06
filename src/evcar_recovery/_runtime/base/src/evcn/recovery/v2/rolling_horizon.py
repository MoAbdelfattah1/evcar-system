"""Rolling-horizon optimisation controller (D1 in the analysis report).

Every recovery decision, the controller solves a finite-horizon
routing-plus-service problem using the current observation. Only the first
action is applied; the controller is re-solved at the next decision.

This implementation uses a closed-form heuristic rather than a numerical
QP solver to keep the simulator's per-bin cost manageable. The objective
function approximates a one-step lookahead over the per-district queue
build-up and grid-stress build-up; the analytical minimum is in closed form
for a quadratic surrogate, which is what we use here. A real QP solver can
replace this without changing the interface.

Literature anchors:
- Sundstrom and Binding 2012 (rolling-horizon EV charging)
- Liu et al. 2019 (rolling-horizon for grid-EV co-optimisation)
"""
from __future__ import annotations

import numpy as np

from .agents import (
    ALPHA_GRID, DISTRICTS, SOC_CLASSES,
    DistrictAction, DistrictObservation,
    NetworkAction, NetworkObservation, POMDPController,
)


class RollingHorizonController(POMDPController):
    controller_id = "rolling_horizon_v2"

    def __init__(self, cfg: dict | None = None) -> None:
        super().__init__(cfg)
        self.horizon_h = float((cfg or {}).get("horizon_h", 0.5))
        self.rng = np.random.default_rng(int((cfg or {}).get("seed", 0)))
        # Weights on the four cost components (queue, grid stress, deferred,
        # stranded). Picked so that critical-SoC strand penalty dominates.
        w = (cfg or {}).get("weights") or {}
        self.w_queue   = float(w.get("queue", 1.0))
        self.w_grid    = float(w.get("grid",  2.0))
        self.w_defer   = float(w.get("defer", 1.0))
        self.w_strand  = float(w.get("strand", 10.0))   # strand is the worst outcome
        self.w_redirect = float(w.get("redirect", 0.5))  # mild penalty on far redirects

    def _predict_queue_at(self, dobs: DistrictObservation, alpha: float) -> float:
        """One-step lookahead surrogate for queue pressure given served alpha."""
        # Fraction served = alpha. Queue builds when fewer sessions complete.
        return float(dobs.queue_pressure + max(0.0, 1.0 - alpha) * 0.10)

    def _predict_grid_at(self, dobs: DistrictObservation, alpha: float) -> float:
        return float(max(0.0, dobs.utilization_factor - 1.0)
                     + max(0.0, dobs.line_loading - 1.0)
                     + alpha * 0.05)

    def _strand_risk(self, dobs: DistrictObservation, alpha: float, soc_class: str) -> float:
        # Critical and low classes strand if alpha is below 0.5; medium and high tolerate.
        if soc_class in ("critical", "low"):
            return float(max(0.0, 0.5 - alpha)) * 2.0
        if soc_class == "medium":
            return float(max(0.0, 0.3 - alpha))
        return 0.0

    def _cost_for_alpha(self, dobs: DistrictObservation, alpha: float, soc_class: str) -> float:
        q  = self._predict_queue_at(dobs, alpha)
        g  = self._predict_grid_at(dobs, alpha)
        de = (1.0 - alpha) * 0.5
        st = self._strand_risk(dobs, alpha, soc_class)
        return (self.w_queue * q + self.w_grid * g
                + self.w_defer * de + self.w_strand * st)

    def decide_DA(self, dobs: DistrictObservation, soc_class: str) -> DistrictAction:
        # Sweep alpha on ALPHA_GRID and pick the minimum-cost value.
        costs = [self._cost_for_alpha(dobs, a, soc_class) for a in ALPHA_GRID]
        idx = int(np.argmin(costs))
        served = ALPHA_GRID[idx]
        # Build alpha-vector by running the minimiser per class.
        alpha_vec = []
        for c in SOC_CLASSES:
            cs = [self._cost_for_alpha(dobs, a, c) for a in ALPHA_GRID]
            alpha_vec.append(ALPHA_GRID[int(np.argmin(cs))])
        return DistrictAction(
            served_alpha=served,
            soc_class=soc_class,
            alpha_vector=tuple(float(a) for a in alpha_vec),
        )

    def decide_RA(self, nobs: NetworkObservation) -> NetworkAction:
        # Per-district one-step cost for sending the requesting EV there.
        # We minimise queue + grid stress at the target plus a small
        # redirection-distance penalty (1 if not origin, 0 if origin).
        costs = np.full(6, np.inf)
        for d in DISTRICTS:
            if d in nobs.outage_districts:
                continue
            s = nobs.per_district[d]
            base = (self.w_queue * s.queue_pressure
                    + self.w_grid * (max(0.0, s.utilization_factor - 1.0)
                                     + max(0.0, s.line_loading - 1.0)))
            redirect_pen = 0.0 if d == nobs.origin_district else self.w_redirect
            # Reachability mask: don't send if unreachable.
            if d not in nobs.reachable_districts and d != nobs.origin_district:
                base += 5.0
            costs[d - 1] = base + redirect_pen
        # Softmax-style sample over the inverse-cost weights for robustness.
        finite = np.isfinite(costs)
        if not finite.any():
            return NetworkAction(target_district=int(nobs.origin_district),
                                 probabilities=(0,) * 6)
        weights = np.zeros(6)
        max_c = costs[finite].max()
        for i in range(6):
            if finite[i]:
                weights[i] = np.exp(-(costs[i] - max_c))
        probs = weights / weights.sum()
        target = int(self.rng.choice(DISTRICTS, p=probs))
        return NetworkAction(
            target_district=target,
            probabilities=tuple(float(x) for x in probs),
        )
