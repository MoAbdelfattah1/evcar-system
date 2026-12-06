"""Agent dataclasses and observation builders for the v2 POMDP framing.

The POMDP has two agent classes:

- RA (Redistribution Agent): one global agent with full observability across
  every district. Emits a redistribution row per SoC class.
- DA_d (District Agent d): one agent per district (d in 1..6). Each agent has
  partial observability of its own district only. Emits an alpha value per SoC
  class for sessions happening in district d.

The action spaces are discretised at 0.1 resolution per the V1 decision:
- A_RA: each row in (alpha_1, ..., alpha_6) over the six districts; six values
  per SoC class, four SoC classes.
- A_DA: discrete 11-level grid per SoC class. A_DA_d = {0.0, 0.1, ..., 1.0}^4.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence
import numpy as np

# Discrete action grid the controllers and the optimiser/learning paper share.
ALPHA_GRID = tuple(round(0.1 * i, 1) for i in range(11))   # 0.0 ... 1.0
SOC_CLASSES = ("critical", "low", "medium", "high")
DISTRICTS = (1, 2, 3, 4, 5, 6)


@dataclass(frozen=True)
class DistrictObservation:
    """Per-district observation that a DA agent in that district sees.

    Components are the local-district scalars the district's CPO/DSO can
    measure in real time.
    """
    district_id: int
    queue_pressure: float           # mean queue length / number of chargers
    r_conn: float                   # Erlang-C admission probability
    mean_wait_h: float              # event-weighted mean WT in the district
    utilization_factor: float       # peak EV load / generation headroom
    line_loading: float             # local TLR (max line loading inside district)
    voltage_deviation: float        # local max delta NVD
    outage_active: bool             # is this district itself outage-affected?
    time_since_outage_h: float      # time since outage start, hours


@dataclass(frozen=True)
class NetworkObservation:
    """Global observation that the RA agent sees.

    RA has full observability: for every district it sees the same scalars a
    DA_d would see plus per-vehicle context for the requesting EV.
    """
    soc_percent: float              # SoC of the requesting EV
    soc_class: str                  # critical/low/medium/high
    origin_district: int            # current district of the requesting EV
    reachable_districts: tuple[int, ...]
    outage_districts: tuple[int, ...]
    per_district: dict[int, DistrictObservation]
    time_since_outage_h: float


@dataclass(frozen=True)
class AgentObservations:
    """Bundle of observations passed to a v2 controller per recovery decision."""
    network: NetworkObservation
    # Only the DA for the origin district matters for the DA decision.
    district: DistrictObservation


@dataclass(frozen=True)
class NetworkAction:
    """RA action: which target district to send the request to.

    The action is a sampled target district (an integer in 1..6). The
    probability row over districts that produced the sample is also stored
    so the recovery_actions.csv log can record what the agent was emitting,
    not only what was sampled.
    """
    target_district: int
    probabilities: tuple[float, ...]   # length 6, sums to 1
    trace: dict | None = None


@dataclass(frozen=True)
class DistrictAction:
    """DA action: the alpha to apply at the served session.

    Discrete in ALPHA_GRID. The vector of (alpha_critical, alpha_low,
    alpha_medium, alpha_high) is recorded for logging; the served alpha
    picked at decision time is the alpha matching the requesting EV's SoC
    class.
    """
    served_alpha: float
    soc_class: str
    alpha_vector: tuple[float, float, float, float]
    trace: dict | None = None


@dataclass(frozen=True)
class POMDPDecision:
    """Output of a v2 controller, mapped back to RecoveryDecision by the bridge."""
    controller_id: str
    active: bool
    network: NetworkAction | None
    district: DistrictAction | None
    trace: dict | None = None


class POMDPController:
    """Abstract base for v2 controllers.

    Concrete controllers override at least one of `decide_RA` and `decide_DA`.
    The default RA implementation returns a uniform redistribution row over
    live districts (identity element on A_RA). The default DA implementation
    returns alpha = 1.0 for every SoC class (identity element on A_DA).
    """
    controller_id = "abstract_pomdp"

    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = cfg or {}

    def decide_RA(self, obs: NetworkObservation) -> NetworkAction:
        live = [d for d in DISTRICTS if d not in obs.outage_districts]
        if not live:
            live = list(DISTRICTS)
        row = np.zeros(6)
        for d in live:
            row[d - 1] = 1.0 / len(live)
        return NetworkAction(
            target_district=int(np.random.choice(DISTRICTS, p=row / row.sum())),
            probabilities=tuple(float(x) for x in row),
        )

    def decide_DA(self, obs: DistrictObservation, soc_class: str) -> DistrictAction:
        alpha_vec = (1.0, 1.0, 1.0, 1.0)
        idx = SOC_CLASSES.index(soc_class)
        return DistrictAction(
            served_alpha=alpha_vec[idx],
            soc_class=soc_class,
            alpha_vector=alpha_vec,
        )

    def decide(self, obs: AgentObservations, soc_class: str) -> POMDPDecision:
        network = self.decide_RA(obs.network)
        district = self.decide_DA(obs.district, soc_class)
        trace = {}
        if network.trace:
            trace["ra"] = network.trace
        if district.trace:
            trace["da"] = district.trace
        return POMDPDecision(
            controller_id=self.controller_id,
            active=True,
            network=network,
            district=district,
            trace=trace or None,
        )


def soc_class_for_percent(soc_percent: float, boundaries: Sequence[float] = (20.0, 40.0, 70.0)) -> str:
    """SoC class lookup; identical to the v1 helper for backwards compatibility."""
    low, med, high = (float(x) for x in boundaries)
    soc = float(soc_percent)
    if soc < low:
        return "critical"
    if soc < med:
        return "low"
    if soc < high:
        return "medium"
    return "high"


def build_observations(
    *,
    soc_percent: float,
    origin_district: int,
    reachable_districts: Iterable[int],
    outage_districts: Iterable[int],
    per_district_state: dict[int, dict],
    time_since_outage_h: float,
) -> AgentObservations:
    """Construct an AgentObservations instance from raw scalars the simulator
    has on hand at each recovery decision."""
    per_district = {}
    for d in DISTRICTS:
        s = per_district_state.get(d, {})
        per_district[d] = DistrictObservation(
            district_id=d,
            queue_pressure=float(s.get("queue_pressure", 0.0)),
            r_conn=float(s.get("r_conn", 1.0)),
            mean_wait_h=float(s.get("mean_wait_h", 0.0)),
            utilization_factor=float(s.get("utilization_factor", 0.0)),
            line_loading=float(s.get("line_loading", 0.0)),
            voltage_deviation=float(s.get("voltage_deviation", 0.0)),
            outage_active=bool(d in set(outage_districts)),
            time_since_outage_h=float(time_since_outage_h),
        )
    network = NetworkObservation(
        soc_percent=float(soc_percent),
        soc_class=soc_class_for_percent(soc_percent),
        origin_district=int(origin_district),
        reachable_districts=tuple(int(d) for d in reachable_districts),
        outage_districts=tuple(int(d) for d in outage_districts),
        per_district=per_district,
        time_since_outage_h=float(time_since_outage_h),
    )
    return AgentObservations(network=network, district=per_district[int(origin_district)])
