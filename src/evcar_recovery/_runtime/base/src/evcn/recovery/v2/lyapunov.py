"""Lyapunov-inspired drift-plus-penalty controller.

Archetype: constraint-disciplined dynamic control. Constraint violations on
queue length, grid utilisation, and voltage deviation are tracked as
"virtual queues" whose backlogs grow when the constraint is violated. The
controller picks the alpha that minimises a finite-action backlog-weighted
surrogate

    V * service_cost(alpha) + Q * d_queue(alpha)
                            + G * d_grid(alpha)
                            + N * d_voltage(alpha)

where Q, G, N are virtual-queue backlogs and V trades off greedy service
against backlog pressure. The signed-residual recurrence follows Neely
(2010), but EVCAR does not inherit Neely's stability or optimality theorem:
the simulator is event driven and the local response is a bounded surrogate,
not the theorem's ordered slotted stochastic system.

The virtual-queue state is held in a process-local module-level dictionary.
Because the simulator instantiates one controller per recovery decision, the
dictionary preserves a bounded local history in a serial process. It is not a
globally ordered slot aggregator and is independently replicated by parallel
workers. Consequently this implementation is explicitly a Lyapunov-inspired
heuristic, not canonical slotted drift-plus-penalty control.

Literature anchors:
- Neely 2010 (stochastic network optimisation, drift-plus-penalty)
- Georgiadis, Neely, Tassiulas 2006 (resource allocation in stochastic
  networks)
- Huang & Neely 2011 (utility-optimal scheduling)
"""
from __future__ import annotations

import numpy as np

from .agents import (
    ALPHA_GRID, DISTRICTS, SOC_CLASSES,
    DistrictAction, DistrictObservation,
    NetworkAction, NetworkObservation, POMDPController,
)
from .full.common import (
    load_return_to_normal_thresholds,
    normal_envelope_score,
    return_to_normal_gaps,
    sample_from_probabilities,
)


# Constraint targets. The controller drives the time-averaged constraint
# violation toward zero relative to these reference levels.
QUEUE_TARGET = 0.6        # queue pressure target
UF_TARGET = 1.0           # utilisation factor target (TLR threshold)
NVD_TARGET = 0.03         # voltage band

# Module-level virtual-queue state. Keyed on (controller_id, district_id).
_VIRTUAL_QUEUES: dict[tuple[str, str, int], dict[str, object]] = {}


def _get_state(controller_id: str, case_id: str, district_id: int) -> dict[str, object]:
    key = (controller_id, str(case_id), int(district_id))
    if key not in _VIRTUAL_QUEUES:
        _VIRTUAL_QUEUES[key] = {
            "Q": 0.0, "G": 0.0, "N": 0.0, "W": 0.0,
            "last_slot": None, "nonmonotone_calls": 0,
        }
    return _VIRTUAL_QUEUES[key]


class LyapunovController(POMDPController):
    controller_id = "lyapunov_v2"

    def __init__(self, cfg: dict | None = None) -> None:
        super().__init__(cfg)
        cfg = cfg or {}
        self.V = float(cfg.get("lyapunov_V", 2.0))
        self.eta_Q = float(cfg.get("lyapunov_eta_queue", 1.0))
        self.eta_G = float(cfg.get("lyapunov_eta_grid", 1.0))
        self.eta_N = float(cfg.get("lyapunov_eta_voltage", 1.0))
        self.rng = np.random.default_rng(int(cfg.get("seed", 0)))
        self.thresholds = load_return_to_normal_thresholds(cfg)
        self.case_id = str(cfg.get("case_id", ""))
        self.slot = (int(cfg.get("day", -1)), int(cfg.get("bin_idx", -1)))

    def _queue_target(self, district_id: int) -> float:
        # The v3 table has WT, not queue pressure. Use a conservative queue
        # proxy so the virtual queue still represents return-to-normal access.
        wt = float(self.thresholds[int(district_id)]["wt_h"])
        return max(0.10, 4.0 * wt)

    def _update_queues(self, dobs: DistrictObservation, soc_class: str) -> dict[str, object]:
        state = _get_state(self.controller_id, self.case_id, dobs.district_id)
        last_slot = state.get("last_slot")
        if last_slot == self.slot:
            return state
        if last_slot is not None and self.slot < last_slot:
            state["nonmonotone_calls"] = int(state.get("nonmonotone_calls", 0)) + 1
            return state
        # Signed residual is essential: negative slack drains the backlog.
        targets = self.thresholds[int(dobs.district_id)]
        q_residual = dobs.queue_pressure - self._queue_target(dobs.district_id)
        g_residual = 0.5 * (dobs.utilization_factor - targets["uf"]) + 0.5 * (dobs.line_loading - targets["tlr"])
        n_residual = abs(dobs.voltage_deviation) - targets["nvd_abs"]
        w_residual = dobs.mean_wait_h - max(targets["wt_h"], 0.05)
        state["Q"] = max(0.0, float(state["Q"]) + self.eta_Q * q_residual)
        state["G"] = max(0.0, float(state["G"]) + self.eta_G * g_residual)
        state["N"] = max(0.0, float(state["N"]) + self.eta_N * n_residual)
        state["W"] = max(0.0, float(state.get("W", 0.0)) + self.eta_Q * w_residual)
        state["last_slot"] = self.slot
        state["last_residuals"] = {
            "queue": float(q_residual), "grid": float(g_residual),
            "voltage": float(n_residual), "wait": float(w_residual),
        }
        return state

    def _service_cost(self, alpha: float, soc_class: str) -> float:
        # Service cost penalises deviation from the safe-floor and from full top-up.
        if soc_class == "critical":
            return float((1.0 - alpha) * 5.0)
        if soc_class == "low":
            return float((1.0 - alpha) * 2.0)
        if soc_class == "medium":
            return float((1.0 - alpha) * 1.0)
        return float((1.0 - alpha) * 0.3)

    def _drift_for_alpha(self, alpha: float, dobs: DistrictObservation,
                        state: dict[str, float]) -> float:
        # Predicted increments: more alpha -> more queue pressure on local stations
        # and slightly more grid stress; less alpha -> more strand risk (penalised
        # through service_cost on the critical/low classes).
        d_queue = max(0.0, alpha * 0.1)
        d_grid = max(0.0, alpha * 0.05)
        d_volt = max(0.0, alpha * 0.005)
        d_wait = max(0.0, (1.0 - alpha) * 0.02)
        return float(
            state["Q"] * d_queue
            + state["G"] * d_grid
            + state["N"] * d_volt
            + state.get("W", 0.0) * d_wait
        )

    def decide_DA(self, dobs: DistrictObservation, soc_class: str) -> DistrictAction:
        before = dict(_get_state(self.controller_id, self.case_id, dobs.district_id))
        state = self._update_queues(dobs, soc_class)

        def total_cost(a: float, c: str) -> float:
            return self.V * self._service_cost(a, c) + self._drift_for_alpha(a, dobs, state)

        costs = [total_cost(a, soc_class) for a in ALPHA_GRID]
        served = float(ALPHA_GRID[int(np.argmin(costs))])
        alpha_vec = tuple(
            float(ALPHA_GRID[int(np.argmin([total_cost(a, c) for a in ALPHA_GRID]))])
            for c in SOC_CLASSES
        )
        return DistrictAction(
            served_alpha=served,
            soc_class=soc_class,
            alpha_vector=alpha_vec,
            trace={
                "alpha_raw": float(served),
                "objective": {
                    "kind": "lyapunov_inspired_drift_plus_penalty_surrogate",
                    "da_grid": [
                        {
                            "alpha": float(a),
                            "cost": float(total_cost(a, soc_class)),
                            "service_cost": float(self._service_cost(a, soc_class)),
                            "drift": float(self._drift_for_alpha(a, dobs, state)),
                        }
                        for a in ALPHA_GRID
                    ],
                    "terms": {
                        "V": self.V,
                        "virtual_queues": {k: v for k, v in state.items() if k in {"Q", "G", "N", "W"}},
                        "return_to_normal_gaps": return_to_normal_gaps(
                            dobs, self.thresholds[int(dobs.district_id)]
                        ),
                    },
                },
                "solver": {
                    "type": "drift_plus_penalty_grid",
                    "status": "optimal_grid",
                    "iters": 1,
                    "feasible": True,
                },
                "controller_state": {
                    "virtual_queues_before": before,
                    "virtual_queues_after": dict(state),
                    "claim_boundary": "heuristic_only_no_stability_or_optimality_guarantee",
                    "execution_contract": "event_ordered_process_local_not_global_slotted",
                    "return_to_normal_targets": dict(self.thresholds[int(dobs.district_id)]),
                    "queue_pressure_proxy_target": self._queue_target(dobs.district_id),
                },
            },
        )

    def decide_RA(self, nobs: NetworkObservation) -> NetworkAction:
        # Route to district minimising drift in the virtual queues; weight each
        # candidate district by exp(-(Q + G + N) at that district).
        weights = np.zeros(6)
        scores = [None] * 6
        for d in DISTRICTS:
            if d in nobs.outage_districts:
                continue
            if d not in nobs.reachable_districts and d != nobs.origin_district:
                continue
            state = _get_state(self.controller_id, self.case_id, d)
            score = float(state["Q"]) + float(state["G"]) + float(state["N"]) + float(state.get("W", 0.0))
            # Add local instantaneous stress for stations with no virtual-queue
            # history yet (early bins of the simulation).
            s = nobs.per_district[d]
            score += normal_envelope_score(s, self.thresholds[int(d)])
            scores[d - 1] = float(score)
            weights[d - 1] = float(np.exp(-score))
        if weights.sum() <= 1e-9:
            for d in DISTRICTS:
                if d not in nobs.outage_districts:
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
                    "kind": "lyapunov_min_virtual_queue_route",
                    "ra_scores": scores,
                },
                "solver": {
                    "type": "drift_plus_penalty_grid",
                    "status": "weighted_virtual_queue_choice",
                    "iters": 1,
                    "feasible": True,
                },
                "controller_state": {
                    "return_to_normal_thresholds_loaded": True,
                },
            },
        )
