from __future__ import annotations

from collections.abc import Mapping

def bpr_travel_time(edge_attrs: Mapping[str, float], flow_vph: float) -> float:
    free_flow_time_h = float(edge_attrs["free_flow_time_h"])
    total_capacity_vph = float(edge_attrs["total_capacity_vph"])
    bpr_alpha = float(edge_attrs["bpr_alpha"])
    bpr_beta = float(edge_attrs["bpr_beta"])

    if total_capacity_vph <= 0.0:
        raise ValueError("total_capacity_vph must be positive for BPR travel-time evaluation.")
    if flow_vph < 0.0:
        raise ValueError("flow_vph must be non-negative.")

    return free_flow_time_h * (1.0 + bpr_alpha * (flow_vph / total_capacity_vph) ** bpr_beta)
