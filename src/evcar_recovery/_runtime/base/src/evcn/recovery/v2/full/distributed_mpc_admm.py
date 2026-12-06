"""Bounded finite-horizon distributed MPC with consensus ADMM.

Districts enumerate a finite library of alpha trajectories. Consensus ADMM
couples their predicted grid-stress trajectories to a per-step budget. The
first action is applied and the horizon is solved again at the next decision.
Because the plan library is discrete and the response model is a surrogate,
convex ADMM convergence guarantees do not apply; both residuals and realized
budget feasibility are therefore reported explicitly.
"""
from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache

import numpy as np

from ..agents import (ALPHA_GRID, DISTRICTS, SOC_CLASSES, AgentObservations,
                      DistrictAction, DistrictObservation, NetworkAction,
                      POMDPController, POMDPDecision)
from .common import (SOC_URGENCY, feasible_districts,
                     load_return_to_normal_thresholds, normal_envelope_score,
                     return_to_normal_gaps, sample_from_probabilities,
                     snap_alpha, snap_opening)


def _project_budget(values: np.ndarray, radius: float) -> np.ndarray:
    """Project a vector onto {z >= 0, sum(z) <= radius}."""
    v = np.asarray(values, dtype=float)
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError("admm_grid_budget must be finite and non-negative")
    if not np.all(np.isfinite(v)):
        raise ValueError("ADMM projection values must be finite")
    if radius == 0.0:
        return np.zeros_like(v)
    positive = np.maximum(v, 0.0)
    if float(positive.sum()) <= radius:
        return positive
    ordered = np.sort(v)[::-1]
    cumulative = np.cumsum(ordered)
    indexes = np.arange(1, len(ordered) + 1, dtype=float)
    active = ordered - (cumulative - radius) / indexes > 0.0
    rho_index = int(np.nonzero(active)[0][-1])
    theta = float((cumulative[rho_index] - radius) / (rho_index + 1))
    return np.maximum(v - theta, 0.0)


def _admm_residuals(
    local: np.ndarray,
    consensus: np.ndarray,
    previous_consensus: np.ndarray,
    rho: float,
) -> tuple[float, float]:
    """Return standard scaled-form ADMM primal and dual residual norms."""
    x = np.asarray(local, dtype=float)
    z = np.asarray(consensus, dtype=float)
    previous = np.asarray(previous_consensus, dtype=float)
    if x.shape != z.shape or z.shape != previous.shape:
        raise ValueError("ADMM residual arrays must have identical shapes")
    if not np.isfinite(rho) or rho <= 0.0:
        raise ValueError("ADMM residual rho must be finite and positive")
    return float(np.linalg.norm(x - z)), float(rho * np.linalg.norm(z - previous))


class DistributedMPCADMMController(POMDPController):
    controller_id = "distributed_mpc_admm_v3"
    # Shared because the bridge constructs short-lived controller objects for
    # individual decisions.  V10 made the identity exact, which is required
    # for incoming commitments, but left this mapping unbounded.  The LRU cap
    # retains exact identity while preventing a long run from retaining every
    # historical decision state.
    _COORD_CACHE: OrderedDict[tuple, dict] = OrderedDict()

    def __init__(self, cfg: dict | None = None) -> None:
        super().__init__(cfg)
        cfg = cfg or {}
        self.iterations = max(2, min(30, int(cfg.get("admm_iterations", 12))))
        self.rho = float(cfg.get("admm_rho", 1.2))
        self.grid_budget = float(cfg.get("admm_grid_budget", 0.25))
        self.convergence_tol = float(cfg.get("admm_tol", 1e-3))
        self.horizon = max(2, min(6, int(cfg.get("mpc_horizon_steps", 3))))
        self.discount = float(cfg.get("mpc_discount", 0.95))
        self.decision_interval_minutes = float(cfg.get("decision_interval_minutes", 30.0))
        if not np.isfinite(self.rho) or self.rho <= 0.0:
            raise ValueError("admm_rho must be finite and positive")
        if not np.isfinite(self.convergence_tol) or self.convergence_tol <= 0.0:
            raise ValueError("admm_tol must be finite and positive")
        if not np.isfinite(self.discount) or not 0.0 < self.discount <= 1.0:
            raise ValueError("mpc_discount must be in (0, 1]")
        if not np.isfinite(self.grid_budget) or self.grid_budget < 0.0:
            raise ValueError("admm_grid_budget must be finite and non-negative")
        if (
            not np.isfinite(self.decision_interval_minutes)
            or self.decision_interval_minutes <= 0.0
        ):
            raise ValueError("decision_interval_minutes must be finite and positive")
        self.step_scale = self.decision_interval_minutes / 30.0
        self.step_hours = self.decision_interval_minutes / 60.0
        self.rng = np.random.default_rng(int(cfg.get("seed", 0)))
        self.thresholds = load_return_to_normal_thresholds(cfg)
        self.cache_enabled = bool(cfg.get("decision_cache_enabled", True))
        self.cache_max_entries = int(cfg.get("decision_cache_max_entries", 512))
        if not 1 <= self.cache_max_entries <= 8192:
            raise ValueError("decision_cache_max_entries must be in [1, 8192]")
        self.case_id = str(cfg.get("case_id", ""))
        self.day = int(cfg.get("day", -1))
        self.bin_idx = int(cfg.get("bin_idx", -1))
        self.ra_handoff = dict(cfg.get("ra_handoff") or {})

    @staticmethod
    def _dobs_key(dobs: DistrictObservation) -> tuple:
        """Return an exact causal observation identity for coordination caching.

        Queue pressure includes the controller's own unresolved incoming
        commitments.  Rounding that value can make the next EV reuse a plan
        computed before the preceding commitment was registered.  The cache
        therefore uses the exact simulator floats, matching the already exact
        Rolling Horizon cache boundary.
        """
        return (int(dobs.district_id), float(dobs.queue_pressure),
                float(dobs.r_conn), float(dobs.mean_wait_h),
                float(dobs.utilization_factor),
                float(dobs.line_loading),
                float(dobs.voltage_deviation), bool(dobs.outage_active))

    @staticmethod
    @lru_cache(maxsize=5)
    def _plans_for_horizon(horizon: int) -> tuple[tuple[float, ...], ...]:
        plans = set()
        for start in ALPHA_GRID:
            for end in ALPHA_GRID:
                plans.add(tuple(snap_alpha(start + (end - start) * k / (horizon - 1))
                                for k in range(horizon)))
        return tuple(sorted(plans))

    def _plans(self) -> tuple[tuple[float, ...], ...]:
        return self._plans_for_horizon(self.horizon)

    def _next(self, obs: DistrictObservation, alpha: float) -> DistrictObservation:
        alpha = float(alpha)
        uf_decay = 0.90 ** self.step_scale
        tlr_decay = 0.90 ** self.step_scale
        nvd_decay = 0.90 ** self.step_scale
        wait_decay = 0.85 ** self.step_scale
        return DistrictObservation(
            district_id=obs.district_id,
            queue_pressure=max(0.0, obs.queue_pressure + self.step_scale * 0.15 * (0.10 * alpha - 0.04)),
            r_conn=max(0.0, min(1.0, obs.r_conn + self.step_scale * (
                0.03 * (1.0 - alpha) - 0.02 * max(0.0, obs.mean_wait_h)
            ))),
            mean_wait_h=max(0.0, wait_decay * obs.mean_wait_h + (1.0 - wait_decay) * max(
                0.0, obs.queue_pressure + 0.05 * alpha
            )),
            utilization_factor=uf_decay * obs.utilization_factor + (1.0 - uf_decay) * (0.74 + 0.36 * alpha),
            line_loading=tlr_decay * obs.line_loading + (1.0 - tlr_decay) * (0.74 + 0.34 * alpha),
            voltage_deviation=nvd_decay * abs(obs.voltage_deviation) + (1.0 - nvd_decay) * (0.006 + 0.028 * alpha),
            outage_active=obs.outage_active,
            time_since_outage_h=obs.time_since_outage_h + self.step_hours)

    def _plan_row(self, obs: DistrictObservation, plan: tuple[float, ...], soc_class: str) -> dict:
        urgency = SOC_URGENCY.get(soc_class, 0.2)
        state = obs
        base = 0.0
        coupling = []
        stages = []
        for step, alpha in enumerate(plan):
            state = self._next(state, alpha)
            gaps = return_to_normal_gaps(state, self.thresholds[int(obs.district_id)])
            envelope = (5.0 * gaps["rconn"] + 2.0 * gaps["uf"] + 2.0 * gaps["tlr"]
                        + 8.0 * gaps["nvd_abs"] + 1.2 * gaps["wt_h"])
            strand = max(0.0, 0.50 - alpha) * urgency * 8.0
            if soc_class == "critical" and alpha < 0.8:
                strand += 100.0
            stage_cost = (1.0 - alpha) * urgency + strand + envelope
            base += (self.discount ** (step * self.step_scale)) * stage_cost
            # Coupling constraint represents the controllable incremental
            # charging burden, not pre-existing network stress that no alpha
            # decision can remove. Absolute stress remains in the local cost.
            grid = alpha * (
                0.04 + 0.05 * max(0.0, state.utilization_factor)
                + 0.05 * max(0.0, state.line_loading)
                + 0.50 * abs(state.voltage_deviation)
            )
            coupling.append(float(grid))
            stages.append({"step": step, "alpha": float(alpha),
                           "stage_cost": float(stage_cost),
                           "grid_coupling": float(grid), "gaps": gaps})
        return {"plan": plan, "base_cost": float(base),
                "coupling": np.asarray(coupling), "stages": stages}

    def _candidates(self, obs: DistrictObservation, soc_class: str) -> list[dict]:
        return [self._plan_row(obs, plan, soc_class) for plan in self._plans()]

    def _repair_discrete_feasibility(self, selected: dict[int, dict], candidates: dict[int, list[dict]]) -> tuple[dict[int, dict], int]:
        """Deterministically round the nonconvex ADMM result to the budget.

        Consensus ADMM can stop between discrete plans.  The coordinator then
        makes the least-cost plan substitution that reduces the active budget
        violation.  This is reported separately and is not called convergence.
        """
        chosen = dict(selected)
        substitutions = 0
        # These matrices preserve the exact candidate order used by the
        # historical scalar loop.  Vectorising the violation calculation does
        # not change the rank tuple or the selected plan; it only avoids one
        # small NumPy allocation per candidate per repair iteration.
        coupling_matrices = {
            d: np.stack([row["coupling"] for row in candidates[d]], axis=0)
            for d in DISTRICTS
        }
        base_cost_vectors = {
            d: np.asarray([row["base_cost"] for row in candidates[d]], dtype=float)
            for d in DISTRICTS
        }
        for _ in range(len(DISTRICTS) * len(self._plans())):
            total = np.sum([chosen[d]["coupling"] for d in DISTRICTS], axis=0)
            violation = np.maximum(total - self.grid_budget, 0.0)
            if float(violation.max()) <= self.convergence_tol:
                break
            best = None
            for d in DISTRICTS:
                current = chosen[d]
                candidate_totals = (
                    total[None, :]
                    - current["coupling"][None, :]
                    + coupling_matrices[d]
                )
                candidate_violations = np.maximum(
                    candidate_totals - self.grid_budget, 0.0
                ).sum(axis=1)
                gains = float(violation.sum()) - candidate_violations
                costs = np.maximum(
                    0.0, base_cost_vectors[d] - float(current["base_cost"])
                )
                for index in np.nonzero(gains > 1e-12)[0]:
                    alternative = candidates[d][int(index)]
                    gain = float(gains[index])
                    if gain <= 1e-12:
                        continue
                    cost = float(costs[index])
                    rank = (cost / gain, cost, tuple(alternative["plan"]), d)
                    if best is None or rank < best[0]:
                        best = (rank, d, alternative)
            if best is None:
                break
            chosen[best[1]] = best[2]
            substitutions += 1
        return chosen, substitutions

    def _coordinate(self, per_district: dict[int, DistrictObservation], soc_class: str) -> dict:
        obs_key = tuple(self._dobs_key(per_district[d]) for d in DISTRICTS)
        key = (self.case_id, self.day, self.bin_idx, self.horizon,
               round(self.decision_interval_minutes, 6),
               round(self.rho, 8), round(self.grid_budget, 8), soc_class, obs_key)
        if self.cache_enabled and key in self._COORD_CACHE:
            self._COORD_CACHE.move_to_end(key)
            result = dict(self._COORD_CACHE[key])
            result["cache_hit"] = True
            return result
        zero_plan = tuple(0.0 for _ in range(self.horizon))
        candidates = {
            d: (
                [self._plan_row(per_district[d], zero_plan, soc_class)]
                if per_district[d].outage_active
                else self._candidates(per_district[d], soc_class)
            )
            for d in DISTRICTS
        }
        coupling_matrices = {
            d: np.stack([row["coupling"] for row in candidates[d]], axis=0)
            for d in DISTRICTS
        }
        base_cost_vectors = {
            d: np.asarray([row["base_cost"] for row in candidates[d]], dtype=float)
            for d in DISTRICTS
        }
        z = np.full((6, self.horizon), self.grid_budget / 6.0)
        u = np.zeros_like(z)
        selected = {}
        history = []
        converged = False
        for iteration in range(1, self.iterations + 1):
            x = np.zeros_like(z)
            for i, d in enumerate(DISTRICTS):
                target = z[i] - u[i]
                scores = base_cost_vectors[d] + 0.5 * self.rho * np.sum(
                    (coupling_matrices[d] - target[None, :]) ** 2,
                    axis=1,
                )
                selected[d] = candidates[d][int(np.argmin(scores))]
                x[i] = selected[d]["coupling"]
            previous = z.copy()
            for step in range(self.horizon):
                z[:, step] = _project_budget(x[:, step] + u[:, step], self.grid_budget)
            u += x - z
            primal, dual = _admm_residuals(x, z, previous, self.rho)
            history.append({"iteration": iteration, "primal_residual": primal,
                            "dual_residual": dual,
                            "realized_by_step": [float(v) for v in x.sum(axis=0)],
                            "projected_by_step": [float(v) for v in z.sum(axis=0)]})
            if primal <= self.convergence_tol and dual <= self.convergence_tol:
                converged = True
                break
        raw_realized = np.asarray([selected[d]["coupling"] for d in DISTRICTS])
        raw_realized_by_step = raw_realized.sum(axis=0)
        raw_feasible = bool(np.all(
            raw_realized_by_step <= self.grid_budget + self.convergence_tol
        ))
        selected, repair_count = self._repair_discrete_feasibility(selected, candidates)
        realized = np.asarray([selected[d]["coupling"] for d in DISTRICTS])
        final_realized_by_step = realized.sum(axis=0)
        feasible = bool(np.all(
            final_realized_by_step <= self.grid_budget + self.convergence_tol
        ))
        if converged and raw_feasible and repair_count == 0:
            termination_status = "converged_feasible"
        elif feasible and repair_count > 0:
            termination_status = "feasible_after_discrete_repair"
        elif feasible:
            termination_status = "iteration_limit_feasible"
        else:
            termination_status = "bounded_infeasible"
        result = {"history": history, "converged": converged, "feasible": feasible,
                  "raw_feasible": raw_feasible,
                  "termination_status": termination_status,
                  "raw_realized_by_step": [float(v) for v in raw_realized_by_step],
                  "final_realized_by_step": [float(v) for v in final_realized_by_step],
                  "plans": {d: selected[d]["plan"] for d in DISTRICTS},
                  "alphas": {d: float(selected[d]["plan"][0]) for d in DISTRICTS},
                  "selected": selected, "iters": len(history),
                  "feasibility_repair_count": int(repair_count),
                  "primal_residual": history[-1]["primal_residual"],
                  "dual_residual": history[-1]["dual_residual"],
                  "cache_hit": False}
        if self.cache_enabled:
            self._COORD_CACHE[key] = result
            self._COORD_CACHE.move_to_end(key)
            while len(self._COORD_CACHE) > self.cache_max_entries:
                self._COORD_CACHE.popitem(last=False)
        return result

    def decide_DA(self, obs: DistrictObservation, soc_class: str) -> DistrictAction:
        coordinated = dict(self.ra_handoff.get("coordinated_plans") or {})
        coordinated_plan = coordinated.get(str(int(obs.district_id)))
        if coordinated_plan is None:
            coordinated_plan = coordinated.get(int(obs.district_id))
        if coordinated_plan is not None:
            plan = tuple(float(value) for value in coordinated_plan)
            if len(plan) != self.horizon:
                raise ValueError("coordinated DMPC plan length does not match horizon")
            best = self._plan_row(obs, plan, soc_class)
            vector = []
            for cls in SOC_CLASSES:
                if cls == soc_class:
                    vector.append(float(plan[0]))
                else:
                    vector.append(float(min(
                        self._candidates(obs, cls), key=lambda row: row["base_cost"]
                    )["plan"][0]))
            solver = dict(self.ra_handoff.get("solver") or {})
            return DistrictAction(
                served_alpha=float(plan[0]),
                soc_class=soc_class,
                alpha_vector=tuple(vector),
                trace={
                    "alpha_raw": float(plan[0]),
                    "objective": {
                        "kind": "bounded_finite_horizon_dmpc_admm",
                        "selected_plan": list(plan),
                        "stages": best["stages"],
                    },
                    "solver": {
                        "type": "consensus_admm_discrete_plan_library",
                        "status": str(solver.get("status", "coordinated_plan_handoff")),
                        "iters": int(solver.get("iters", 0)),
                        "feasible": bool(solver.get("feasible", False)),
                    },
                    "controller_state": {
                        "horizon_steps": self.horizon,
                        "decision_interval_minutes": self.decision_interval_minutes,
                        "horizon_hours": self.horizon * self.step_hours,
                        "primal_residual": self.ra_handoff.get("primal_residual"),
                        "dual_residual": self.ra_handoff.get("dual_residual"),
                        "feasibility_repair_count": int(
                            self.ra_handoff.get("feasibility_repair_count", 0)
                        ),
                        "coordination_handoff_applied": True,
                        "claim_boundary": "nonconvex_bounded_admm_no_global_convergence_guarantee",
                    },
                },
            )
        candidates = self._candidates(obs, soc_class)
        best = min(candidates, key=lambda row: row["base_cost"])
        vector = []
        for cls in SOC_CLASSES:
            vector.append(float(min(self._candidates(obs, cls),
                                    key=lambda row: row["base_cost"])["plan"][0]))
        return DistrictAction(
            served_alpha=float(best["plan"][0]), soc_class=soc_class,
            alpha_vector=tuple(vector),
            trace={"alpha_raw": float(best["plan"][0]),
                   "objective": {"kind": "bounded_local_finite_horizon_mpc",
                                 "selected_plan": list(best["plan"]),
                                 "stages": best["stages"]},
                   "solver": {"type": "finite_plan_enumeration",
                              "status": "optimal_over_plan_library",
                              "iters": len(candidates), "feasible": True},
                   "controller_state": {"horizon_steps": self.horizon,
                                        "decision_interval_minutes": self.decision_interval_minutes,
                                        "horizon_hours": self.horizon * self.step_hours,
                                        "plan_library_size": len(candidates),
                                        "claim_boundary": "optimal_only_over_discrete_plan_library"}})

    def district_openings(self, per_district: dict[int, DistrictObservation], lit: list[int],
                          soc_class: str) -> tuple[dict[int, float], dict]:
        """V19D: the opening of each lit district = its share of the ADMM grid budget allocated to
        extra load, i.e. the incremental charging burden (the coupling term) of its coordinated plan at the first
        step, normalised across the lit districts (the largest = 1), snapped to the nearest 10 %. The coordinated plans
        are those of the RA call (ra_handoff, coordination_only path); without a handoff the same coordination is
        computed here. All lit districts at zero burden: every lit district is the largest, opening 1."""
        coordinated = dict(self.ra_handoff.get("coordinated_plans") or {})
        plans = {}
        source = "ra_handoff"
        for d in DISTRICTS:
            plan = coordinated.get(str(int(d)), coordinated.get(int(d)))
            if plan is None:
                plans = None
                break
            plans[d] = tuple(float(v) for v in plan)
        if plans is None:
            plans = dict(self._coordinate(per_district, soc_class)["plans"])
            source = "recomputed"
        burden = {}
        for d in lit:
            if len(plans[d]) != self.horizon:
                raise ValueError("coordinated DMPC plan length does not match horizon")
            burden[int(d)] = float(self._plan_row(per_district[int(d)], plans[d], soc_class)["coupling"][0])
        top = max(burden.values()) if burden else 0.0
        out = {}
        for d, value in burden.items():
            raw = 1.0 if top <= 1e-12 else value / top
            out[d] = snap_opening(raw)
        return out, {"source": source, "burden_first_step": burden, "budget": float(self.grid_budget),
                     "plans": {int(d): list(plans[d]) for d in lit}}

    def district_openings_headroom(self, per_district: dict[int, DistrictObservation], lit: list[int],
                                   soc_class: str, relative: dict | None = None) -> tuple[dict[int, float], dict]:
        """V19E (item 1): the opening FALLS as the district's share of the coordinated grid burden
        rises. Same coordinated plans and the same first step burden as V19D (the coupling term of the district's
        ADMM plan), compared with the district's fair share of the ADMM grid budget (budget / number of lit
        districts): headroom = (fair - burden) / fair, opening = clip(1 + headroom, 0, 1) = clip(2 - burden / fair,
        0, 1), snapped to the nearest 10 %. A district inside its fair share is fully open; a district over it is
        closed in proportion to its overuse (closed at twice its fair share).

        With ``relative`` (switch openings_fixed.dmpc_relative_uf, default on) the first step burden is computed by
        the same coupling formula of the same coordinated plan, but with the district's UF measured RELATIVE TO ITS
        OWN NORMAL UF LINE (evcar_v19.district_relative_stress 'uf') in place of the absolute UF, the scale every other
        V19E opening uses. Without it a busy district that is inside its own normal (D3) carried the largest burden
        and the opening did not fall with stress in the outage (folder 112 first pass: Spearman -0.01)."""
        _values, info = self.district_openings(per_district, lit, soc_class)
        burden = dict(info["burden_first_step"])
        if relative is not None:
            from dataclasses import replace as _replace
            info = dict(info)
            info["burden_first_step_absolute_uf"] = dict(burden)
            for d in list(burden):
                rel = relative.get(int(d)) or {}
                if not rel.get("has_live", False):
                    continue
                obs_rel = _replace(per_district[int(d)], utilization_factor=float(rel.get("uf", 0.0)))
                plan = tuple(float(v) for v in info["plans"][int(d)])
                burden[d] = float(self._plan_row(obs_rel, plan, soc_class)["coupling"][0])
            info["burden_first_step"] = dict(burden)
            info["burden_uf_scale"] = "relative_to_district_normal_uf_line"
        fair = float(self.grid_budget) / float(max(1, len(lit)))
        out, raw_by = {}, {}
        for d, value in burden.items():
            if fair <= 1e-12:
                raw = 1.0 if value <= 1e-12 else 0.0
            else:
                raw = max(0.0, min(1.0, 2.0 - float(value) / fair))
            raw_by[int(d)] = float(raw)
            out[int(d)] = snap_opening(raw)
        info = dict(info)
        info.update(fair_share=fair, headroom={int(d): (float(fair - v) / fair if fair > 1e-12 else 0.0)
                                               for d, v in burden.items()}, raw=raw_by,
                    rule="clip(2 - burden / (budget / lit), 0, 1)")
        return out, info

    def _network(self, nobs, coord: dict) -> NetworkAction:
        live = feasible_districts(origin_district=nobs.origin_district,
                                  reachable_districts=nobs.reachable_districts,
                                  outage_districts=nobs.outage_districts)
        if not live:
            raise RuntimeError(
                "Distributed MPC redistribution requires at least one live reachable district"
            )
        weights = np.zeros(6)
        scores = [None] * 6
        for d in live:
            predicted = self._next(nobs.per_district[d], coord["alphas"][d])
            gaps = return_to_normal_gaps(predicted, self.thresholds[d])
            score = normal_envelope_score(nobs.per_district[d], self.thresholds[d])
            score += gaps["uf"] + gaps["tlr"] + 2.0 * gaps["nvd_abs"]
            if d != nobs.origin_district and nobs.soc_class in ("critical", "low"):
                score += 0.30
            scores[d - 1] = float(score)
            weights[d - 1] = float(np.exp(-2.0 * score))
        if weights.sum() <= 1e-12:
            for d in live:
                weights[d - 1] = 1.0
        probs = weights / float(weights.sum())
        target, draw = sample_from_probabilities(probs, self.rng)
        status = coord["termination_status"]
        return NetworkAction(target_district=target,
            probabilities=tuple(float(v) for v in probs),
            trace={"rng_draw_u01": draw, "probabilities_raw": tuple(probs),
                   "objective": {"kind": "bounded_dmpc_route_score", "ra_scores": scores},
                   "solver": {"type": "consensus_admm_discrete_plan_library",
                              "status": status, "iters": coord["iters"],
                              "feasible": coord["feasible"]},
                   "controller_state": {"admm_history": [] if coord["cache_hit"] else coord["history"],
                                        "decision_interval_minutes": self.decision_interval_minutes,
                                        "horizon_hours": self.horizon * self.step_hours,
                                        "primal_residual": coord["primal_residual"],
                                        "dual_residual": coord["dual_residual"],
                                        "residual_scope": "admm_iterate_before_discrete_feasibility_repair",
                                        "raw_feasible": coord["raw_feasible"],
                                        "raw_realized_by_step": coord["raw_realized_by_step"],
                                        "final_realized_by_step": coord["final_realized_by_step"],
                                        "feasibility_repair_count": coord["feasibility_repair_count"],
                                        "coordinated_plans": coord["plans"],
                                        "claim_boundary": "nonconvex_bounded_admm_no_global_convergence_guarantee"}})

    def decide_RA(self, nobs) -> NetworkAction:
        return self._network(nobs, self._coordinate(nobs.per_district, nobs.soc_class))

    def decide(self, obs: AgentObservations, soc_class: str) -> POMDPDecision:
        coord = self._coordinate(obs.network.per_district, soc_class)
        network = self._network(obs.network, coord)
        district_id = int(obs.district.district_id)
        served = coord["alphas"][district_id]
        vector = [self._coordinate(obs.network.per_district, cls)["alphas"][district_id]
                  for cls in SOC_CLASSES]
        row = coord["selected"][district_id]
        status = coord["termination_status"]
        district = DistrictAction(served_alpha=served, soc_class=soc_class,
            alpha_vector=tuple(float(v) for v in vector),
            trace={"alpha_raw": served,
                   "objective": {"kind": "bounded_finite_horizon_dmpc_admm",
                                 "selected_plan": list(row["plan"]),
                                 "stages": row["stages"]},
                   "solver": {"type": "consensus_admm_discrete_plan_library",
                              "status": status, "iters": coord["iters"],
                              "feasible": coord["feasible"]},
                   "controller_state": {"horizon_steps": self.horizon,
                                        "decision_interval_minutes": self.decision_interval_minutes,
                                        "horizon_hours": self.horizon * self.step_hours,
                                        "primal_residual": coord["primal_residual"],
                                        "dual_residual": coord["dual_residual"],
                                        "residual_scope": "admm_iterate_before_discrete_feasibility_repair",
                                        "raw_feasible": coord["raw_feasible"],
                                        "raw_realized_by_step": coord["raw_realized_by_step"],
                                        "final_realized_by_step": coord["final_realized_by_step"],
                                        "feasibility_repair_count": coord["feasibility_repair_count"],
                                        "claim_boundary": "nonconvex_bounded_admm_no_global_convergence_guarantee"}})
        trace = {"ra": network.trace, "da": district.trace,
                 "solver": district.trace["solver"],
                 "objective": district.trace["objective"],
                 "controller_state": district.trace["controller_state"],
                 "rng_draw_u01": network.trace.get("rng_draw_u01")}
        return POMDPDecision(controller_id=self.controller_id, active=True,
                             network=network, district=district, trace=trace)
