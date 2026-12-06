"""Approximate finite-horizon receding-horizon controller for EVCAR.

This controller applies the first action of an H-epoch surrogate plan and
re-solves when the observation changes. Identical observations within one
simulation epoch may reuse a cached plan. The finite beam is an approximation,
so this is a receding-horizon heuristic rather than a claim of global MPC
optimality.

Primary-method anchors:
- Zhang, Rossi, and Pavone (2016), DOI 10.1109/ICRA.2016.7487272, for
  repeatedly solving a finite-horizon mobility-on-demand scheduling and routing
  problem and applying the current decision.
- Miao et al. (2016), arXiv:1603.04418, for regional redistribution with live
  state updates and execution of the first receding-horizon dispatch action.

Unlike the cited exact mathematical programs, EVCAR uses an authored low-order
transition surrogate and finite beam search. It therefore makes no exact MPC,
global-optimality, stability, or system-identification claim.
"""

from __future__ import annotations

import numpy as np

from ..agents import (
    ALPHA_GRID,
    DISTRICTS,
    SOC_CLASSES,
    AgentObservations,
    DistrictAction,
    DistrictObservation,
    NetworkAction,
    POMDPController,
    POMDPDecision,
)
from .common import (
    SOC_URGENCY,
    alpha_vector_dict,
    feasible_districts,
    load_return_to_normal_thresholds,
    sample_from_probabilities,
    snap_alpha,
    softmin_probabilities,
    stress_score,
)


class RollingHorizonFullController(POMDPController):
    controller_id = "rolling_horizon_full_v3"
    _DA_CACHE: dict[tuple, dict] = {}
    _RA_CACHE: dict[tuple, dict] = {}

    def __init__(self, cfg: dict | None = None) -> None:
        super().__init__(cfg)
        cfg = cfg or {}
        self.horizon_bins = int(cfg.get("horizon_bins", cfg.get("horizon_H", 6)))
        self.horizon_bins = max(2, min(6, self.horizon_bins))
        self.beam_width = int(cfg.get("beam_width", 8))
        self.beam_width = max(2, min(32, self.beam_width))
        self.discount = float(cfg.get("discount", 0.92))
        self.rng = np.random.default_rng(int(cfg.get("seed", 0)))
        w = cfg.get("weights") or {}
        self.w_service = float(w.get("service", 1.2))
        self.w_queue = float(w.get("queue", 2.0))
        self.w_grid = float(w.get("grid", 4.0))
        self.w_voltage = float(w.get("voltage", 3.0))
        self.w_rconn = float(w.get("rconn", 5.0))
        self.w_wait = float(w.get("wait", 1.5))
        self.w_strand = float(w.get("strand", 12.0))
        self.w_redirect = float(w.get("redirect", 0.45))
        self.thresholds = load_return_to_normal_thresholds(cfg)
        self.cache_enabled = bool(cfg.get("decision_cache_enabled", True))
        self.case_id = str(cfg.get("case_id", ""))
        self.day = int(cfg.get("day", -1))
        self.bin_idx = int(cfg.get("bin_idx", -1))
        self.decision_interval_minutes = float(cfg.get("decision_interval_minutes", 30.0))
        if (
            not np.isfinite(self.decision_interval_minutes)
            or self.decision_interval_minutes <= 0.0
        ):
            raise ValueError("decision_interval_minutes must be finite and positive")
        self.step_scale = self.decision_interval_minutes / 30.0
        threshold_signature = tuple(
            (
                int(district),
                *(float(self.thresholds[district][key]) for key in ("uf", "tlr", "nvd_abs", "wt_h", "rconn")),
            )
            for district in sorted(self.thresholds)
        )
        self._policy_signature = (
            self.horizon_bins,
            self.beam_width,
            round(self.discount, 8),
            round(self.decision_interval_minutes, 6),
            *(round(x, 8) for x in (
                self.w_service, self.w_queue, self.w_grid, self.w_voltage,
                self.w_rconn, self.w_wait, self.w_strand, self.w_redirect,
            )),
            threshold_signature,
        )

    @staticmethod
    def _dobs_key(dobs: DistrictObservation) -> tuple:
        return (
            int(dobs.district_id),
            float(dobs.queue_pressure),
            float(dobs.r_conn),
            float(dobs.mean_wait_h),
            float(dobs.utilization_factor),
            float(dobs.line_loading),
            float(dobs.voltage_deviation),
            bool(dobs.outage_active),
        )

    def _base_key(self, kind: str, *parts) -> tuple:
        return (kind, self.case_id, self.day, self.bin_idx, self._policy_signature, *parts)

    def _initial_state(self, dobs: DistrictObservation) -> dict[str, float]:
        return {
            "queue": float(max(0.0, dobs.queue_pressure)),
            "uf": float(max(0.0, dobs.utilization_factor)),
            "tlr": float(max(0.0, dobs.line_loading)),
            "nvd": float(max(0.0, dobs.voltage_deviation)),
            "wt": float(max(0.0, dobs.mean_wait_h)),
            "r_conn": float(max(0.0, min(1.0, dobs.r_conn))),
            "outage": 1.0 if dobs.outage_active else 0.0,
        }

    def _transition(self, state: dict[str, float], alpha: float) -> dict[str, float]:
        alpha = float(alpha)
        outage_arrivals = 0.040 if state["outage"] > 0.5 else 0.0
        queue_arrivals = 0.025 + outage_arrivals + 0.030 * max(0.0, 1.0 - state["r_conn"])
        # Alpha is the admitted charging fraction. Lower alpha shortens charger
        # occupancy and therefore relieves, rather than increases, congestion.
        queue_relief = 0.075 * (1.0 - alpha)
        queue_next = max(
            0.0,
            state["queue"] + self.step_scale * (queue_arrivals - queue_relief),
        )
        uf_decay = 0.88 ** self.step_scale
        tlr_decay = 0.88 ** self.step_scale
        nvd_decay = 0.90 ** self.step_scale
        wait_decay = 0.82 ** self.step_scale
        uf_next = max(0.0, uf_decay * state["uf"] + (1.0 - uf_decay) * (0.78 + 0.34 * alpha))
        tlr_next = max(0.0, tlr_decay * state["tlr"] + (1.0 - tlr_decay) * (0.78 + 0.30 * alpha))
        nvd_next = max(0.0, nvd_decay * state["nvd"] + (1.0 - nvd_decay) * (0.006 + 0.026 * alpha))
        # R_Conn is an access/admission metric. Lower alpha relieves local load
        # and should help return to normal; full charging under stress should
        # not be rewarded as if it repaired access.
        r_next = max(0.0, min(1.0, state["r_conn"] + self.step_scale * (
            0.035 * (1.0 - alpha) - 0.02 * queue_next
        )))
        wt_next = max(0.0, wait_decay * state["wt"] + (1.0 - wait_decay) * queue_next * 0.5)
        return {
            "queue": queue_next,
            "uf": uf_next,
            "tlr": tlr_next,
            "nvd": nvd_next,
            "wt": wt_next,
            "r_conn": r_next,
            "outage": state["outage"],
        }

    def _stage_terms(
        self,
        state: dict[str, float],
        alpha: float,
        soc_class: str,
        targets: dict[str, float],
    ) -> dict[str, float]:
        urgency = SOC_URGENCY.get(soc_class, 0.2)
        grid_excess = (
            max(0.0, state["uf"] - targets["uf"]) ** 2
            + max(0.0, state["tlr"] - targets["tlr"]) ** 2
        )
        voltage_excess = max(0.0, state["nvd"] - targets["nvd_abs"]) ** 2
        rconn_gap = max(0.0, targets["rconn"] - state["r_conn"]) ** 2
        wait_gap = max(0.0, state["wt"] - max(targets["wt_h"], 0.05)) ** 2
        queue = state["queue"] ** 2
        service_shortfall = (1.0 - float(alpha)) * urgency
        strand = max(0.0, 0.55 - float(alpha)) ** 2 * urgency
        if soc_class == "critical" and float(alpha) < 0.8:
            strand += 25.0 * (0.8 - float(alpha))
        if soc_class == "low" and float(alpha) < 0.5:
            strand += 8.0 * (0.5 - float(alpha))
        return {
            "service_shortfall": self.w_service * service_shortfall,
            "queue": self.w_queue * queue,
            "grid": self.w_grid * grid_excess,
            "voltage": self.w_voltage * voltage_excess,
            "rconn": self.w_rconn * rconn_gap,
            "wait": self.w_wait * wait_gap,
            "strand": self.w_strand * strand,
        }

    def _optimise_alpha_sequence(self, dobs: DistrictObservation, soc_class: str) -> tuple[list[float], dict]:
        targets = self.thresholds[int(dobs.district_id)]
        beams = [{
            "state": self._initial_state(dobs),
            "cost": 0.0,
            "sequence": [],
            "terms": [],
        }]
        for step in range(self.horizon_bins):
            expanded = []
            discount = self.discount ** (step * self.step_scale)
            for beam in beams:
                for alpha in ALPHA_GRID:
                    next_state = self._transition(beam["state"], float(alpha))
                    terms = self._stage_terms(next_state, float(alpha), soc_class, targets)
                    expanded.append({
                        "state": next_state,
                        "cost": float(beam["cost"] + discount * sum(terms.values())),
                        "sequence": [*beam["sequence"], float(alpha)],
                        "terms": [*beam["terms"], terms],
                    })
            expanded.sort(key=lambda item: item["cost"])
            beams = expanded[: self.beam_width]
        best = beams[0]
        grid_cost = []
        for alpha in ALPHA_GRID:
            state = self._transition(self._initial_state(dobs), float(alpha))
            terms = self._stage_terms(state, float(alpha), soc_class, targets)
            grid_cost.append({"alpha": float(alpha), "cost": float(sum(terms.values()))})
        return list(best["sequence"]), {
            "status": "approximate_beam_solution",
            "iters": self.horizon_bins,
            "best_cost": float(best["cost"]),
            "plan": list(best["sequence"]),
            "first_step_terms": best["terms"][0] if best["terms"] else {},
            "da_grid": grid_cost,
        }

    def decide_DA(self, dobs: DistrictObservation, soc_class: str) -> DistrictAction:
        observation_key = self._dobs_key(dobs)
        cache_key = self._base_key(
            "da",
            int(dobs.district_id),
            str(soc_class),
            bool(dobs.outage_active),
            observation_key,
        )
        if self.cache_enabled and cache_key in self._DA_CACHE:
            cached = self._DA_CACHE[cache_key]
            trace = dict(cached["trace"])
            trace["cache_hit"] = True
            trace["solver"] = dict(trace.get("solver", {}))
            trace["solver"]["status"] = "cached_" + str(trace["solver"].get("status", "hit"))
            trace["current_observation_key"] = list(observation_key)
            return DistrictAction(
                served_alpha=float(cached["served_alpha"]),
                soc_class=soc_class,
                alpha_vector=tuple(float(x) for x in cached["alpha_vector"]),
                trace=trace,
            )
        sequence, plan_trace = self._optimise_alpha_sequence(dobs, soc_class)
        served = snap_alpha(sequence[0])
        alpha_vec = []
        class_plans = {}
        for cls in SOC_CLASSES:
            seq, tr = self._optimise_alpha_sequence(dobs, cls)
            alpha_vec.append(snap_alpha(seq[0]))
            class_plans[cls] = {"first_alpha": float(seq[0]), "best_cost": tr["best_cost"]}
        trace = {
            "cache_hit": False,
            "cache_key": list(cache_key[:5]),
            "cached_observation_key": list(observation_key),
            "alpha_raw": float(sequence[0]),
            "controller_state": {
                "horizon_bins": self.horizon_bins,
                    "decision_interval_minutes": self.decision_interval_minutes,
                    "horizon_hours": self.horizon_bins * self.decision_interval_minutes / 60.0,
                "beam_width": self.beam_width,
                "discount": self.discount,
                "weights": {
                    "service": self.w_service,
                    "queue": self.w_queue,
                    "grid": self.w_grid,
                    "voltage": self.w_voltage,
                    "rconn": self.w_rconn,
                    "wait": self.w_wait,
                    "strand": self.w_strand,
                    "redirect": self.w_redirect,
                },
                "return_to_normal_targets": dict(self.thresholds[int(dobs.district_id)]),
            },
            "objective": {
                "kind": "finite_horizon_surrogate_beam",
                "da_grid": plan_trace["da_grid"],
                "terms": plan_trace["first_step_terms"],
                "class_first_alpha": alpha_vector_dict(alpha_vec),
            },
            "solver": {
                "type": "finite_grid_beam_search",
                "status": plan_trace["status"],
                "iters": int(plan_trace["iters"]),
                "feasible": True,
            },
            "horizon_plan": plan_trace["plan"],
            "class_plans": class_plans,
        }
        if self.cache_enabled:
            self._DA_CACHE[cache_key] = {
                "served_alpha": float(served),
                "alpha_vector": tuple(float(a) for a in alpha_vec),
                "trace": trace,
            }
        return DistrictAction(
            served_alpha=float(served),
            soc_class=soc_class,
            alpha_vector=tuple(float(a) for a in alpha_vec),
            trace=trace,
        )

    def district_opening(self, dobs: DistrictObservation, *, extra_arrivals: float, urgency: float,
                         soc_class: str = "medium") -> tuple[float, dict]:
        """V19D: the opening of a lit district from this method's own surrogate. The existing beam is
        run once for the district (its best alpha sequence over the horizon); then one rollout per opening o in
        {0, 0.1, ... 1}: at every step o x (expected extra redistributed arrivals) cars join the district queue, each
        adding the method's own redirected arrival load (0.04 + 0.04 x urgency, as in _route_cost), and the cars not
        admitted cost the method's own service shortfall (w_service x urgency per car). The opening with the lowest
        discounted cost over the horizon is chosen (ties: the larger opening)."""
        targets = self.thresholds[int(dobs.district_id)]
        alpha_sequence, _plan = self._optimise_alpha_sequence(dobs, soc_class)
        extra = max(0.0, float(extra_arrivals))
        u = max(0.0, float(urgency))
        per_car = 0.04 + 0.04 * u
        costs = []
        for k in range(11):
            opening = k / 10.0
            state = self._initial_state(dobs)
            total = 0.0
            for step, alpha in enumerate(alpha_sequence):
                state = dict(state)
                state["queue"] = max(0.0, state["queue"] + self.step_scale * opening * extra * per_car)
                next_state = self._transition(state, float(alpha))
                terms = self._stage_terms(next_state, float(alpha), soc_class, targets)
                refused = self.w_service * self.step_scale * (1.0 - opening) * extra * u
                total += (self.discount ** (step * self.step_scale)) * (sum(terms.values()) + refused)
                state = next_state
            costs.append((float(total), -opening, opening))
        best = min(costs)
        return round(best[2], 10), {"extra_arrivals": extra, "urgency": u, "alpha_sequence": list(alpha_sequence),
                                    "cost_by_opening": [round(c[0], 9) for c in costs]}

    def _route_cost(self, dobs: DistrictObservation, target_district: int, origin_district: int, soc_class: str) -> float:
        state = self._initial_state(dobs)
        targets = self.thresholds[int(dobs.district_id)]
        total = 0.0
        urgency = SOC_URGENCY.get(soc_class, 0.2)
        route_arrival_penalty = 0.04 + 0.04 * urgency
        if target_district != origin_district:
            total += self.w_redirect * (0.5 + urgency)
        state = dict(state)
        state["queue"] = max(0.0, state["queue"] + route_arrival_penalty)
        alpha_sequence, _ = self._optimise_alpha_sequence(dobs, soc_class)
        for step, alpha in enumerate(alpha_sequence):
            next_state = self._transition(state, float(alpha))
            terms = self._stage_terms(next_state, float(alpha), soc_class, targets)
            total += (self.discount ** (step * self.step_scale)) * sum(terms.values())
            state = next_state
        return float(total)

    def decide_RA(self, nobs) -> NetworkAction:
        live = feasible_districts(
            origin_district=nobs.origin_district,
            reachable_districts=nobs.reachable_districts,
            outage_districts=nobs.outage_districts,
        )
        if not live:
            raise RuntimeError(
                "Rolling Horizon redistribution requires at least one live reachable district"
            )
        observation_key = tuple(self._dobs_key(nobs.per_district[d]) for d in DISTRICTS)
        cache_key = self._base_key(
            "ra",
            int(nobs.origin_district),
            str(nobs.soc_class),
            tuple(int(d) for d in nobs.reachable_districts),
            tuple(int(d) for d in nobs.outage_districts),
            observation_key,
        )
        cache_hit = self.cache_enabled and cache_key in self._RA_CACHE
        if cache_hit:
            cached = self._RA_CACHE[cache_key]
            probs = tuple(float(x) for x in cached["probabilities"])
            costs_list = cached["ra_scores"]
        else:
            costs = np.full(6, np.inf, dtype=float)
            for d in live:
                costs[d - 1] = self._route_cost(
                    nobs.per_district[d],
                    target_district=d,
                    origin_district=nobs.origin_district,
                    soc_class=nobs.soc_class,
                )
                costs[d - 1] += 0.15 * stress_score(nobs.per_district[d], self.thresholds[int(d)])
            probs = softmin_probabilities(costs, live, temperature=1.4)
            costs_list = [None if not np.isfinite(x) else float(x) for x in costs]
            if self.cache_enabled:
                self._RA_CACHE[cache_key] = {
                    "probabilities": tuple(float(x) for x in probs),
                    "ra_scores": costs_list,
                }
        target, draw = sample_from_probabilities(probs, self.rng)
        return NetworkAction(
            target_district=int(target),
            probabilities=tuple(float(x) for x in probs),
            trace={
                "cache_hit": bool(cache_hit),
                "cache_key": list(cache_key[:5]),
                "cached_observation_key": [list(x) for x in observation_key],
                "rng_draw_u01": float(draw),
                "probabilities_raw": tuple(float(x) for x in probs),
                "objective": {
                    "kind": "finite_horizon_route_cost",
                    "ra_scores": costs_list,
                },
                "solver": {
                    "type": "finite_grid_beam_search",
                    "status": "cached_approximate_beam_solution" if cache_hit else "approximate_beam_solution",
                    "iters": int(self.horizon_bins),
                    "feasible": True,
                },
                "controller_state": {
                    "reachable_live": list(live),
                    "horizon_bins": int(self.horizon_bins),
                    "decision_interval_minutes": self.decision_interval_minutes,
                    "horizon_hours": self.horizon_bins * self.decision_interval_minutes / 60.0,
                },
            },
        )

    def decide(self, obs: AgentObservations, soc_class: str) -> POMDPDecision:
        network = self.decide_RA(obs.network)
        district = self.decide_DA(obs.district, soc_class)
        trace = {
            "ra": network.trace,
            "da": district.trace,
            "solver": district.trace.get("solver", {}),
            "objective": {
                "ra_scores": (network.trace or {}).get("objective", {}).get("ra_scores"),
                "da_grid": (district.trace or {}).get("objective", {}).get("da_grid"),
                "terms": (district.trace or {}).get("objective", {}).get("terms"),
                "kind": "receding_horizon",
            },
            "controller_state": district.trace.get("controller_state", {}),
            "rng_draw_u01": (network.trace or {}).get("rng_draw_u01"),
        }
        return POMDPDecision(
            controller_id=self.controller_id,
            active=True,
            network=network,
            district=district,
            trace=trace,
        )
