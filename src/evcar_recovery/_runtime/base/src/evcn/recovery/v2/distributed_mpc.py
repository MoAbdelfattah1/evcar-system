"""Distributed Model Predictive Control (D3) for the EVCAR v2 system.

Each district agent DA_d solves its local charging-control problem; the
network-level agent RA coordinates the coupling constraints (inter-district
demand flow and shared grid limits).

The local DA_d problem is a one-step constrained minimisation over alpha in
ALPHA_GRID that respects (a) the local queue not crossing the saturation
threshold, (b) the local UF not crossing 1.0, and (c) the local TLR not
crossing 1.0. The central RA problem is a probability simplex projection
that respects the global voltage band by avoiding districts whose voltage
is closest to the lower limit.

The implementation uses analytical closed-form constrained projections
rather than a numerical QP. A real QP solver (cvxpy, scipy.optimize) can
replace these without changing the agent interface.

Literature anchors:
- Negenborn and Maestre 2014 (distributed MPC fundamentals)
- Mohamed et al. 2017 (distributed MPC for EV charging)
"""
from __future__ import annotations

import numpy as np

from .agents import (
    ALPHA_GRID, DISTRICTS, SOC_CLASSES,
    DistrictAction, DistrictObservation,
    NetworkAction, NetworkObservation, POMDPController,
)


class DistributedMPCController(POMDPController):
    controller_id = "distributed_mpc_v2"

    def __init__(self, cfg: dict | None = None) -> None:
        super().__init__(cfg)
        self.queue_constraint = float((cfg or {}).get("queue_constraint", 0.9))   # avoid > 90% queue
        self.uf_constraint    = float((cfg or {}).get("uf_constraint", 1.0))      # cap UF at 1
        self.tlr_constraint   = float((cfg or {}).get("tlr_constraint", 1.0))     # cap TLR at 1
        self.nvd_constraint   = float((cfg or {}).get("nvd_constraint", 0.03))    # IEEE-1547 band
        self.rng = np.random.default_rng(int((cfg or {}).get("seed", 0)))

    # ---------------------------------------------------------------- local DA
    def _local_feasible_alphas(self, dobs: DistrictObservation, soc_class: str) -> list[float]:
        """Return alphas in ALPHA_GRID that satisfy the local constraints."""
        feas = []
        for a in ALPHA_GRID:
            # Constraint surrogate: serving fraction adds load proportionally.
            uf_proj = dobs.utilization_factor + a * 0.02
            tlr_proj = dobs.line_loading + a * 0.02
            q_proj = dobs.queue_pressure + max(0.0, 1.0 - a) * 0.05
            # Critical agents always get a feasible-or-better; do not let
            # the projection refuse alpha=1.0 for them when they would otherwise
            # strand. We model this by relaxing the cap by 5% for critical class.
            uf_lim = self.uf_constraint * (1.05 if soc_class == "critical" else 1.0)
            tlr_lim = self.tlr_constraint * (1.05 if soc_class == "critical" else 1.0)
            if uf_proj <= uf_lim and tlr_proj <= tlr_lim and q_proj <= self.queue_constraint:
                feas.append(a)
        if not feas:
            # No alpha satisfies all constraints; fall back to the largest a
            # that still satisfies the queue constraint (avoid stranding).
            feas = [max(ALPHA_GRID, key=lambda a:
                        -(dobs.queue_pressure + max(0.0, 1.0 - a) * 0.05))]
        return feas

    def _objective_for_alpha(self, a: float, dobs: DistrictObservation, soc_class: str) -> float:
        # Minimise: -served_fraction (we want to deliver), + small strand_risk for low classes.
        served = a
        strand_risk = max(0.0, 0.5 - a) if soc_class in ("critical", "low") else 0.0
        return -served + 5.0 * strand_risk

    def decide_DA(self, dobs: DistrictObservation, soc_class: str) -> DistrictAction:
        feas = self._local_feasible_alphas(dobs, soc_class)
        # Pick the minimiser of the local objective over the feasible set.
        served = min(feas, key=lambda a: self._objective_for_alpha(a, dobs, soc_class))
        # Build alpha-vector by repeating the projection per class.
        alpha_vec = []
        for c in SOC_CLASSES:
            f = self._local_feasible_alphas(dobs, c)
            alpha_vec.append(min(f, key=lambda a: self._objective_for_alpha(a, dobs, c)))
        return DistrictAction(
            served_alpha=float(served),
            soc_class=soc_class,
            alpha_vector=tuple(float(a) for a in alpha_vec),
        )

    # ------------------------------------------------------------- central RA
    def decide_RA(self, nobs: NetworkObservation) -> NetworkAction:
        """Central RA: project the redistribution over the coupling-constraint
        feasible set. Each district's eligibility weight = inverse of its
        constraint-violation risk."""
        weights = np.zeros(6)
        for d in DISTRICTS:
            if d in nobs.outage_districts:
                continue
            s = nobs.per_district[d]
            # Combined constraint violation risk (smaller = safer to redirect to).
            risk = (
                max(0.0, s.utilization_factor - self.uf_constraint) * 5.0
                + max(0.0, s.line_loading - self.tlr_constraint) * 5.0
                + max(0.0, s.queue_pressure - self.queue_constraint) * 2.0
                + max(0.0, s.voltage_deviation - self.nvd_constraint) * 3.0
            )
            weights[d - 1] = np.exp(-2.0 * risk)
        if weights.sum() <= 1e-9:
            # All districts at constraint; fall back to uniform over live ones.
            for d in DISTRICTS:
                if d not in nobs.outage_districts:
                    weights[d - 1] = 1.0
        probs = weights / weights.sum()
        target = int(self.rng.choice(DISTRICTS, p=probs))
        return NetworkAction(
            target_district=target,
            probabilities=tuple(float(x) for x in probs),
        )
