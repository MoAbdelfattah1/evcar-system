"""EVCAR v2 controllers and agents.

This module implements the post-voice-recording-2026-05-11 controller set.

The four hand-designed fixed-policy controllers from v1 stay in place; the
controllers here are non-RL multi-agent recovery methods that plug into the
same RecoveryDecision interface.

The registry retains all historically implemented controllers for provenance
and reproducibility. The EVCAR study uses the explicit ``EVCAR_CONTROLLER_IDS`` set
below. Lyapunov remains importable but is excluded from that paper set because
its full-scale efficacy and mechanism gate failed.

- AdaptiveFuzzyController (§5.2 fuzzy + D6, Mamdani fuzzy).
- RollingHorizonController (D1, 30-min closed-form one-step lookahead).
- DistributedMPCController (D3, local DA QP + central RA QP).
- ExpertSystemController (§5.2 expert systems, operator if-then rules).
- NSGA2StaticController (§5.2 static optimisation, NSGA-II Pareto-knee).
- AuctionMarketController (§5.2 + D8, decentralised market coordination).
- LyapunovController (D5, drift-plus-penalty constraint-disciplined control).

All seven follow the agent-based POMDP framing: one RA agent with full
observability, six DA agents with per-district local observability.
"""
from __future__ import annotations

from .agents import (
    AgentObservations,
    DistrictAction,
    NetworkAction,
    POMDPController,
    build_observations,
)
from .adaptive_fuzzy import AdaptiveFuzzyController
from .rolling_horizon import RollingHorizonController
from .distributed_mpc import DistributedMPCController
from .expert_system import ExpertSystemController
from .nsga2_static import NSGA2StaticController
from .auction_market import AuctionMarketController
from .lyapunov import LyapunovController
from .full import (
    AuctionClearingController,
    DistributedMPCADMMController,
    NSGA2OfflineController,
    RollingHorizonFullController,
)

__all__ = [
    "AgentObservations",
    "DistrictAction",
    "NetworkAction",
    "POMDPController",
    "build_observations",
    "AdaptiveFuzzyController",
    "RollingHorizonController",
    "DistributedMPCController",
    "ExpertSystemController",
    "NSGA2StaticController",
    "AuctionMarketController",
    "LyapunovController",
    "RollingHorizonFullController",
    "DistributedMPCADMMController",
    "NSGA2OfflineController",
    "AuctionClearingController",
]


CONTROLLER_REGISTRY = {
    "adaptive_fuzzy_v2": AdaptiveFuzzyController,
    "rolling_horizon_v2": RollingHorizonController,
    "distributed_mpc_v2": DistributedMPCController,
    "expert_system_v2": ExpertSystemController,
    "nsga2_static_v2": NSGA2StaticController,
    "auction_market_v2": AuctionMarketController,
    "lyapunov_v2": LyapunovController,
    "rolling_horizon_full_v3": RollingHorizonFullController,
    "distributed_mpc_admm_v3": DistributedMPCADMMController,
    "nsga2_offline_v3": NSGA2OfflineController,
    "auction_clearing_v3": AuctionClearingController,
}


EVCAR_CONTROLLER_IDS = (
    "adaptive_fuzzy_v2",
    "expert_system_v2",
    "rolling_horizon_full_v3",
    "distributed_mpc_admm_v3",
    "auction_clearing_v3",
)

EVCAR_EXCLUDED_CONTROLLER_IDS = ("lyapunov_v2",)


def make_controller(controller_id, cfg=None):
    """Instantiate a v2 controller by id. Returns a POMDPController instance."""
    cls = CONTROLLER_REGISTRY.get(controller_id)
    if cls is None:
        raise KeyError("unknown v2 controller_id: " + str(controller_id))
    return cls(cfg or {})
