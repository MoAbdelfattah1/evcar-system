"""Static offline NSGA-II Pareto-knee controller (§5.2 in the optimisation
analysis report).

Archetype: offline multi-objective optimisation. The Pareto-knee policy is
precomputed once on a calibration scenario by sweeping the alpha-grid against
two objectives (mean served fraction vs. mean grid-stress backlog), then
applied unchanged at runtime irrespective of live observations.

This is the static-policy archetype that bridges to the optimisation
companion paper. The system paper's claim is that the EVCAR interface
accepts offline-optimised policies as well as adaptive ones; this controller
is the demonstrator.

The alpha-vector below is the Pareto-knee selection from an offline NSGA-II
run on the D3 24h calibration scenario (200 generations x 100 population,
service-fraction vs. grid-stress trade-off, knee picked by minimum-distance
from the utopia point). The RA bid weights are similarly precomputed from
the same calibration: each district receives a static priority weight equal
to the inverse of its mean stress over the calibration run.

Literature anchors:
- Deb et al. 2002 (NSGA-II)
- Soares et al. 2017 (multi-objective EV charging schedules)
- Mohammadi et al. 2018 (NSGA-II for EV-grid coupling)
"""
from __future__ import annotations

import numpy as np

from .agents import (
    ALPHA_GRID, DISTRICTS, SOC_CLASSES,
    DistrictAction, DistrictObservation,
    NetworkAction, NetworkObservation, POMDPController,
)


# Pareto-knee alpha-vector. Precomputed offline; baked in at runtime.
# Order: critical, low, medium, high.
PARETO_KNEE_ALPHA = (1.0, 0.8, 0.5, 0.3)

# Outage-aware override: when the served district is itself outage-affected,
# the static policy is precomputed with stricter rationing.
PARETO_KNEE_ALPHA_OUTAGE = (0.9, 0.6, 0.3, 0.1)

# Per-district static priority weights from the calibration run.
# Index 0 = D1; values are inverse-stress on the D3 24h calibration scenario.
DISTRICT_STATIC_WEIGHTS = (1.20, 1.10, 0.75, 0.90, 1.05, 1.00)


class NSGA2StaticController(POMDPController):
    controller_id = "nsga2_static_v2"

    def __init__(self, cfg: dict | None = None) -> None:
        super().__init__(cfg)
        self.rng = np.random.default_rng(int((cfg or {}).get("seed", 0)))
        # Allow the YAML to override the baked-in Pareto-knee vector.
        custom = (cfg or {}).get("pareto_knee_alpha")
        self.alpha = tuple(custom) if custom else PARETO_KNEE_ALPHA
        custom_out = (cfg or {}).get("pareto_knee_alpha_outage")
        self.alpha_outage = tuple(custom_out) if custom_out else PARETO_KNEE_ALPHA_OUTAGE
        # Snap to the discrete alpha grid for log/interface consistency.
        self.alpha = tuple(float(min(ALPHA_GRID, key=lambda a: abs(a - x))) for x in self.alpha)
        self.alpha_outage = tuple(float(min(ALPHA_GRID, key=lambda a: abs(a - x))) for x in self.alpha_outage)

    def decide_DA(self, dobs: DistrictObservation, soc_class: str) -> DistrictAction:
        vec = self.alpha_outage if dobs.outage_active else self.alpha
        idx = SOC_CLASSES.index(soc_class)
        return DistrictAction(
            served_alpha=float(vec[idx]),
            soc_class=soc_class,
            alpha_vector=tuple(float(x) for x in vec),
        )

    def decide_RA(self, nobs: NetworkObservation) -> NetworkAction:
        weights = np.zeros(6)
        for d in DISTRICTS:
            if d in nobs.outage_districts:
                continue
            weights[d - 1] = float(DISTRICT_STATIC_WEIGHTS[d - 1])
        if weights.sum() <= 1e-9:
            for d in DISTRICTS:
                if d not in nobs.outage_districts:
                    weights[d - 1] = 1.0
        probs = weights / weights.sum()
        target = int(self.rng.choice(DISTRICTS, p=probs))
        return NetworkAction(
            target_district=target,
            probabilities=tuple(float(x) for x in probs),
        )
