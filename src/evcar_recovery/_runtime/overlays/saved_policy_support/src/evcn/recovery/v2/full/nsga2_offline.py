"""Offline NSGA-II policy-loader controller for EVCAR.

The policy is produced by ``scripts/nsga2_calibrate.py`` and stored as a JSON
artifact. Runtime code loads the Pareto-knee record and applies the saved
alpha vectors and district weights; no Pareto constants are baked into this
file. The calibration objectives are service delivered versus return-to-normal
backlog against the same per-district v3 normal envelope used by evaluation.

Primary algorithm anchor: Deb, Pratap, Agarwal, and Meyarivan (2002),
DOI 10.1109/4235.996017. The runtime controller does not optimize online; it
loads a fixed policy produced and accepted by the separate calibration process.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..agents import (
    SOC_CLASSES,
    AgentObservations,
    DistrictAction,
    NetworkAction,
    POMDPController,
    POMDPDecision,
)
from .common import (
    feasible_districts,
    load_return_to_normal_thresholds,
    normal_envelope_score,
    return_to_normal_gaps,
    sample_from_probabilities,
    snap_alpha,
    snap_opening,
)

# P3 NSGA hook (folder 113, 22 Oct 2026): optional policy block knee["evcar_nsga"]. Absent = V19D behaviour exactly
# (stress boundary 0.08 for the allowance vector, opening 1.0 for every lit district). The stress measure is either
# 'envelope' (the return to normal score against the controller thresholds file, as the V19D DA; works on V19D) or
# 'relative' (the V19E district stress relative to the district's own normal lines, evcar_v19.district_relative_stress
# 'excess'; needs the V19E wiring: the openings dispatcher calls district_opening_relative and the DA bridge passes
# cfg['evcar_nsga_relative_excess']). A missing wiring raises an error instead of falling back silently.
EVCAR_NSGA_HOOK_VERSION = "evcar_nsga_hook_v1"
EVCAR_NSGA_LEVELS = ("near_normal", "moderate", "heavy")
EVCAR_NSGA_MEASURES = ("envelope", "relative")


DEFAULT_POLICY_PATH = Path(__file__).resolve().parent / "artifacts" / "nsga2_policy_v3.json"


class NSGA2OfflineController(POMDPController):
    controller_id = "nsga2_offline_v3"
    evcar_nsga_hook_version = EVCAR_NSGA_HOOK_VERSION

    def __init__(self, cfg: dict | None = None) -> None:
        super().__init__(cfg)
        cfg = cfg or {}
        self.thresholds = load_return_to_normal_thresholds(cfg)
        self.policy_path = Path(cfg.get("nsga2_policy_path") or DEFAULT_POLICY_PATH)
        with self.policy_path.open(encoding="utf-8") as handle:
            self.policy = json.load(handle)
        self.allow_unvalidated_policy = bool(cfg.get("nsga2_allow_unvalidated_policy", False))
        self.allow_qa_policy = bool(cfg.get("nsga2_allow_qa_policy", False))
        self._validate_policy(
            self.policy,
            allow_unvalidated=self.allow_unvalidated_policy,
            allow_qa_scale=self.allow_qa_policy,
        )
        self.knee = self.policy["knee"]
        self.alpha_normal = tuple(snap_alpha(x) for x in self.knee["alpha_normal"])
        self.alpha_stressed = tuple(snap_alpha(x) for x in self.knee["alpha_stressed"])
        self.alpha_outage = tuple(snap_alpha(x) for x in self.knee["alpha_outage"])
        class_rows = self.knee.get("district_weights_by_soc_class")
        if class_rows is None:
            legacy = tuple(float(x) for x in self.knee["district_weights"])
            self.district_weights_by_soc_class = {soc_class: legacy for soc_class in SOC_CLASSES}
            self.routing_weight_schema = "legacy_shared_row_broadcast"
        else:
            self.district_weights_by_soc_class = {
                soc_class: tuple(float(x) for x in class_rows[soc_class])
                for soc_class in SOC_CLASSES
            }
            self.routing_weight_schema = "soc_class_specific_rows"
        self.rng = np.random.default_rng(int(cfg.get("seed", 0)))
        self.evcar_nsga = self._read_evcar_nsga_block(self.knee.get("evcar_nsga"))
        # the boundary between the near normal and the stressed allowance vector (V19D: fixed 0.08)
        self.stress_boundary_near = (0.08 if self.evcar_nsga is None
                                     else float(self.evcar_nsga["stress_boundaries"][0]))
        self.evcar_nsga_stress_measure = "envelope" if self.evcar_nsga is None else self.evcar_nsga["stress_measure"]
        rel = cfg.get("evcar_nsga_relative_excess")
        self.evcar_nsga_relative_excess = None if rel is None else float(rel)
        self.role = str(cfg.get("role", ""))

    @staticmethod
    def _read_evcar_nsga_block(block) -> dict | None:
        """The P3 NSGA hook block: two stress boundaries b1 <= b2 on the return to normal score of the district
        against its own normal targets (the same score the DA already uses) and one opening per stress level
        (near normal: score <= b1; moderate: b1 < score <= b2; heavy: score > b2), each on the 10 % grid."""
        if block is None:
            return None
        if not isinstance(block, dict) or block.get("hook_version") != EVCAR_NSGA_HOOK_VERSION:
            raise ValueError(f"NSGA-II policy evcar_nsga block must carry hook_version {EVCAR_NSGA_HOOK_VERSION!r}")
        bounds = [float(x) for x in block.get("stress_boundaries", ())]
        if len(bounds) != 2 or not all(np.isfinite(bounds)) or bounds[0] < 0.0 or bounds[1] < bounds[0]:
            raise ValueError("NSGA-II policy evcar_nsga.stress_boundaries must be two finite values 0 <= b1 <= b2")
        openings = block.get("openings_by_stress_level") or {}
        if set(openings) != set(EVCAR_NSGA_LEVELS):
            raise ValueError(f"NSGA-II policy evcar_nsga.openings_by_stress_level must contain {list(EVCAR_NSGA_LEVELS)}")
        clean = {}
        for level in EVCAR_NSGA_LEVELS:
            value = float(openings[level])
            if not (0.0 <= value <= 1.0) or abs(value * 10.0 - round(value * 10.0)) > 1e-6:
                raise ValueError(f"NSGA-II policy opening {level} is not on the 10 % grid in [0, 1]: {value!r}")
            clean[level] = snap_opening(value)
        measure = str(block.get("stress_measure", "envelope"))
        if measure not in EVCAR_NSGA_MEASURES:
            raise ValueError(f"NSGA-II policy evcar_nsga.stress_measure must be one of {EVCAR_NSGA_MEASURES}")
        return {"hook_version": EVCAR_NSGA_HOOK_VERSION, "stress_boundaries": bounds, "openings_by_stress_level": clean,
                "stress_measure": measure}

    def _evcar_nsga_level(self, stress: float) -> str:
        b1, b2 = self.evcar_nsga["stress_boundaries"]
        return "near_normal" if stress <= b1 else "moderate" if stress <= b2 else "heavy"

    @staticmethod
    def _validate_policy(
        policy: dict,
        *,
        allow_unvalidated: bool = False,
        allow_qa_scale: bool = False,
    ) -> None:
        if not isinstance(policy, dict) or not isinstance(policy.get("knee"), dict):
            raise ValueError("NSGA-II policy artifact must contain a knee record")
        acceptance_status = str(policy.get("acceptance_status", ""))
        if (
            acceptance_status == "accepted_qa_scale"
            and not allow_qa_scale
            and not allow_unvalidated
        ):
            raise ValueError(
                "NSGA-II QA-scale policy requires explicit "
                "nsga2_allow_qa_policy=true and is not a production policy"
            )
        if not acceptance_status.startswith("accepted_") and not allow_unvalidated:
            raise ValueError("NSGA-II runtime policy has not passed an acceptance gate")
        knee = policy["knee"]
        for key in ("alpha_normal", "alpha_stressed", "alpha_outage"):
            values = np.asarray(knee.get(key, ()), dtype=float)
            if values.shape != (4,) or not np.isfinite(values).all():
                raise ValueError(f"NSGA-II policy {key} must contain four finite values")
            if np.any(values < 0.0) or np.any(values > 1.0):
                raise ValueError(f"NSGA-II policy {key} must lie in [0, 1]")
            if np.any(np.diff(values) > 1e-12):
                raise ValueError(f"NSGA-II policy {key} must be non-increasing with SoC class")
        class_rows = knee.get("district_weights_by_soc_class")
        if class_rows is not None:
            if not isinstance(class_rows, dict) or set(class_rows) != set(SOC_CLASSES):
                raise ValueError(
                    "NSGA-II policy district_weights_by_soc_class must contain exactly "
                    f"{list(SOC_CLASSES)}"
                )
            for soc_class in SOC_CLASSES:
                weights = np.asarray(class_rows[soc_class], dtype=float)
                if weights.shape != (6,) or not np.isfinite(weights).all() or np.any(weights <= 0.0):
                    raise ValueError(
                        "NSGA-II policy district_weights_by_soc_class rows must each "
                        "contain six positive finite values"
                    )
        else:
            weights = np.asarray(knee.get("district_weights", ()), dtype=float)
            if weights.shape != (6,) or not np.isfinite(weights).all() or np.any(weights <= 0.0):
                raise ValueError("NSGA-II policy district_weights must contain six positive finite values")

    def _select_alpha_vector(self, dobs) -> tuple[tuple[float, ...], str, float]:
        stress = normal_envelope_score(dobs, self.thresholds[int(dobs.district_id)])
        if self.evcar_nsga_stress_measure == "relative" and not dobs.outage_active:
            if self.evcar_nsga_relative_excess is None:
                if self.role == "da":
                    raise RuntimeError("evcar_nsga stress_measure 'relative': the DA bridge did not pass "
                                       "cfg['evcar_nsga_relative_excess'] (V19E wiring missing)")
            else:
                stress = self.evcar_nsga_relative_excess
        if dobs.outage_active:
            return self.alpha_outage, "outage", float(stress)
        if stress > self.stress_boundary_near:
            return self.alpha_stressed, "stressed", float(stress)
        return self.alpha_normal, "normal", float(stress)

    def district_opening(self, dobs) -> tuple[float, dict]:
        """V19D (variant B): the opening hook of the NSGA policy. Without a evcar_nsga block in the policy: 1.0 for
        every lit district (= the fixed rules, V19C behaviour). With the block (P3 NSGA hook, folder 113): the opening
        of the district's stress level, from the same return to normal score as the DA."""
        if self.evcar_nsga is None:
            return 1.0, {"hook": "default_1_nsga_design_open"}
        if self.evcar_nsga_stress_measure != "envelope":
            raise RuntimeError("evcar_nsga stress_measure 'relative': the openings dispatcher must call "
                               "district_opening_relative (V19E wiring missing)")
        stress = float(normal_envelope_score(dobs, self.thresholds[int(dobs.district_id)]))
        return self._evcar_nsga_opening(dobs, stress, "envelope")

    def district_opening_relative(self, dobs, rel: dict) -> tuple[float, dict]:
        """P3 NSGA hook, V19E: the opening from the district's stress relative to its own normal lines
        (evcar_v19.district_relative_stress 'excess', 0 inside the normal)."""
        if self.evcar_nsga is None or self.evcar_nsga_stress_measure != "relative":
            return self.district_opening(dobs)
        return self._evcar_nsga_opening(dobs, float((rel or {}).get("excess", 0.0)), "relative",
                                    has_live=bool((rel or {}).get("has_live", False)))

    def _evcar_nsga_opening(self, dobs, stress: float, measure: str, has_live: bool = True) -> tuple[float, dict]:
        b1, b2 = self.evcar_nsga["stress_boundaries"]
        if dobs.outage_active:
            return 0.0, {"hook": EVCAR_NSGA_HOOK_VERSION, "level": "dark", "stress": stress, "measure": measure}
        level = self._evcar_nsga_level(stress)
        return (float(self.evcar_nsga["openings_by_stress_level"][level]),
                {"hook": EVCAR_NSGA_HOOK_VERSION, "level": level, "stress": stress, "measure": measure,
                 "stress_boundaries": [b1, b2], "has_live": has_live})

    def decide_DA(self, dobs, soc_class: str) -> DistrictAction:
        vec, policy_mode, stress = self._select_alpha_vector(dobs)
        idx = SOC_CLASSES.index(soc_class)
        return DistrictAction(
            served_alpha=float(vec[idx]),
            soc_class=soc_class,
            alpha_vector=tuple(float(x) for x in vec),
            trace={
                "alpha_raw": float(vec[idx]),
                "objective": {
                    "kind": "offline_nsga2_policy_lookup",
                    "terms": {
                        "policy_mode": policy_mode,
                        "normal_envelope_score": stress,
                        "evcar_nsga_stress_measure": self.evcar_nsga_stress_measure,
                    },
                },
                "solver": {
                    "type": "offline_nsga2_lookup",
                    "status": "static_lookup",
                    "iters": 0,
                    "feasible": True,
                },
                "controller_state": {
                    "policy_path": str(self.policy_path),
                    "policy_id": self.policy.get("policy_id"),
                    "knee_generation": self.knee.get("generation"),
                    "return_to_normal_targets": dict(self.thresholds[int(dobs.district_id)]),
                    "initial_gaps": return_to_normal_gaps(dobs, self.thresholds[int(dobs.district_id)]),
                },
            },
        )

    def decide_RA(self, nobs) -> NetworkAction:
        live = feasible_districts(
            origin_district=nobs.origin_district,
            reachable_districts=nobs.reachable_districts,
            outage_districts=nobs.outage_districts,
        )
        if not live:
            raise RuntimeError(
                "NSGA-II redistribution requires at least one live reachable district"
            )
        routing_soc_class = str(nobs.soc_class)
        if routing_soc_class not in self.district_weights_by_soc_class:
            raise ValueError(f"unknown routing SoC class: {routing_soc_class!r}")
        district_weights = self.district_weights_by_soc_class[routing_soc_class]
        weights = np.zeros(6, dtype=float)
        scores = [None] * 6
        for d in live:
            stress = normal_envelope_score(nobs.per_district[d], self.thresholds[int(d)])
            score = stress - np.log(max(1e-6, district_weights[d - 1]))
            scores[d - 1] = float(score)
            weights[d - 1] = float(np.exp(-1.5 * score))
        if weights.sum() <= 1e-12:
            for d in live:
                weights[d - 1] = 1.0
        probs = weights / float(weights.sum())
        target, draw = sample_from_probabilities(probs, self.rng)
        return NetworkAction(
            target_district=int(target),
            probabilities=tuple(float(x) for x in probs),
            trace={
                "rng_draw_u01": float(draw),
                "probabilities_raw": tuple(float(x) for x in probs),
                "objective": {
                    "kind": "offline_nsga2_route_lookup",
                    "ra_scores": scores,
                    "terms": {
                        "routing_soc_class": routing_soc_class,
                        "district_weights": list(district_weights),
                        "routing_weight_schema": self.routing_weight_schema,
                    },
                },
                "solver": {
                    "type": "offline_nsga2_lookup",
                    "status": "static_lookup",
                    "iters": 0,
                    "feasible": True,
                },
                "controller_state": {
                    "policy_path": str(self.policy_path),
                    "policy_id": self.policy.get("policy_id"),
                    "acceptance_status": self.policy.get("acceptance_status"),
                    "reachable_live": live,
                    "routing_soc_class": routing_soc_class,
                    "routing_weight_schema": self.routing_weight_schema,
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
                "kind": "offline_nsga2_loaded_policy",
                "ra_scores": network.trace.get("objective", {}).get("ra_scores"),
                "terms": district.trace.get("objective", {}).get("terms"),
            },
            "controller_state": {
                "policy_path": str(self.policy_path),
                "policy_id": self.policy.get("policy_id"),
                "knee_objectives": self.knee.get("objectives"),
            },
            "rng_draw_u01": network.trace.get("rng_draw_u01"),
        }
        return POMDPDecision(
            controller_id=self.controller_id,
            active=True,
            network=network,
            district=district,
            trace=trace,
        )
