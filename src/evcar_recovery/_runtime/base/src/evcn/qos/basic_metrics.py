from __future__ import annotations

import math

import pandas as pd

def calculate_nvd_both(
    scenario_vm_pu: float,
    base_vm_pu: float,
    undervoltage_threshold_pu: float = 0.90,
) -> dict[str, float]:
    """Three NVD (nodal voltage deviation) flavours.

    - ``nvd_abs`` follows the published NVD definition of Tang, Liu, Zhao and
      Wang (2023, Frontiers in Energy Research 11, Article 1112169):

          NVD_i^t = ||V_i^t| - |V_i|| / |V_i|   with  |V_i| = 1.0 p.u.,

      which reduces to |V_i^t - 1.0|. The published acceptable range is
      0--0.03; values above 0.03 mark a per-bin nodal-voltage breach.
    - ``nvd_delta`` is the relative deviation from the no-EV baseline
      voltage:

          NVD_delta = |V_scenario - V_baseline| / V_baseline,

      isolating the EV-driven contribution from ambient base load.
    - ``nvd_below_floor`` is the fraction by which the voltage drops below
      the configurable undervoltage safety floor (default 0.90 p.u.),
      normalised by the floor. Zero when v_m >= threshold. Diagnostic
      only; not used in the recovery-time tipping criterion.

    ``nvd_paper`` is kept as a backwards-compatible output name aliasing
    ``nvd_abs``.
    """
    if base_vm_pu == 0.0:
        raise ValueError("base_vm_pu must be non-zero.")
    threshold = float(undervoltage_threshold_pu)
    scenario = float(scenario_vm_pu)
    nvd_abs = abs(scenario - 1.0)
    nvd_below_floor = max(0.0, (threshold - scenario) / threshold)
    return {
        "nvd_abs": nvd_abs,                              # Tang et al. (2023)
        "nvd_delta": abs(scenario - float(base_vm_pu)) / float(base_vm_pu),
        "nvd_below_floor": nvd_below_floor,
        # backwards-compat alias for downstream scripts that still read nvd_paper.
        "nvd_paper": nvd_abs,
    }

def aggregate_station_metrics_to_district(station_metrics: pd.DataFrame) -> pd.DataFrame:
    if station_metrics.empty:
        return pd.DataFrame(
            columns=[
                "district_id",
                "arrival_rate_per_h",
                "uf",
                "uf_occupied",
                "ti",
                "r_conn",
                "wt_h",
                "station_count",
                "num_chargers",
                "occupied_ports",
                "arrival_capacity_ratio",
                "port_demand_ratio",
                "connection_stress_ratio",
                "r_conn_erlang_c",
                "r_conn_erlang_b",
                "r_conn_5min",
                "r_conn_15min",
                "r_conn_stress",
            ]
        )

    rows = []
    group_keys = ["district_id"] + [
        column
        for column in ["day", "day_type", "time_bin", "hour_of_day"]
        if column in station_metrics.columns
    ]
    for key, group in station_metrics.groupby(group_keys, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        key_lookup = dict(zip(group_keys, key))
        arrival_weights = group["arrival_rate_per_h"].astype(float)
        if "num_chargers" in group:
            charger_weights = group["num_chargers"].astype(float)
        else:
            charger_weights = pd.Series([1.0] * len(group), index=group.index, dtype=float)
        if math.isclose(float(arrival_weights.sum()), 0.0, abs_tol=1e-12):
            weights = charger_weights
        else:
            weights = arrival_weights
        weights = weights / float(weights.sum())

        total_chargers = float(charger_weights.sum())
        occupied_ports = (
            float(group["occupied_ports"].astype(float).sum())
            if "occupied_ports" in group
            else float((group["uf"].astype(float) * charger_weights).sum())
        )
        service_capacity_per_h = (
            float((group["num_chargers"].astype(float) * group["service_rate_per_h"].astype(float)).sum())
            if {"num_chargers", "service_rate_per_h"}.issubset(group.columns)
            else 0.0
        )
        arrival_capacity_ratio = (
            float(group["arrival_rate_per_h"].astype(float).sum()) / service_capacity_per_h
            if service_capacity_per_h > 0.0
            else (float("inf") if float(group["arrival_rate_per_h"].astype(float).sum()) > 0.0 else 0.0)
        )
        port_demand_ratio = float(occupied_ports / max(1e-9, total_chargers))
        district_uf = float(arrival_capacity_ratio)
        district_uf_occupied = min(1.0, max(0.0, port_demand_ratio))
        connection_stress_ratio = max(float(arrival_capacity_ratio), float(port_demand_ratio))
        district_r_conn_stress = (
            1.0
            if connection_stress_ratio <= 1.0
            else 1.0 / float(connection_stress_ratio)
        )
        row = {
            "district_id": int(key_lookup["district_id"]),
            "arrival_rate_per_h": float(group["arrival_rate_per_h"].sum()),
            "uf": float(district_uf),
            "uf_occupied": float(district_uf_occupied),
            "ti": float((group["ti"] * weights).sum()),
            "r_conn": float(district_r_conn_stress),
            "wt_h": float((group["wt_h"] * weights).sum()),
            "station_count": int(len(group)),
            "num_chargers": int(total_chargers),
            "occupied_ports": float(occupied_ports),
            "arrival_capacity_ratio": float(arrival_capacity_ratio),
            "port_demand_ratio": float(port_demand_ratio),
            "connection_stress_ratio": float(connection_stress_ratio),
            "r_conn_stress": float(district_r_conn_stress),
        }
        for metric_col in ("r_conn_erlang_c", "r_conn_erlang_b", "r_conn_5min", "r_conn_15min"):
            if metric_col in group.columns:
                row[metric_col] = float((group[metric_col].astype(float) * weights).sum())
        if "r_conn_erlang_b" in row:
            row["r_conn"] = float(row["r_conn_erlang_b"])
        elif "r_conn_erlang_c" in row:
            row["r_conn"] = float(row["r_conn_erlang_c"])
        elif "r_conn" in group.columns:
            row["r_conn"] = float((group["r_conn"].astype(float) * weights).sum())
        for column in group_keys:
            if column != "district_id":
                row[column] = key_lookup[column]
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_keys).reset_index(drop=True)
