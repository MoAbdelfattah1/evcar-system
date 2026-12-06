from __future__ import annotations

import math

import pandas as pd

from evcn.queuing.erlang import erlang_b, erlang_c

def calculate_station_waiting_metrics(
    station_id: int,
    district_id: int,
    num_chargers: int,
    arrival_rate_per_h: float,
    service_rate_per_h: float,
    occupied_ports: float,
) -> dict:
    if num_chargers <= 0:
        raise ValueError("num_chargers must be positive.")
    if any(not math.isfinite(float(v)) or float(v) < 0 for v in
           (arrival_rate_per_h, service_rate_per_h, occupied_ports)):
        raise ValueError("Arrival/service rates and occupied ports must be finite and nonnegative.")
    if service_rate_per_h == 0.0:
        # Zero service with positive demand is the limiting saturated system,
        # not perfect availability. No-arrival bins retain the empty-bin rule.
        has_demand = arrival_rate_per_h > 0.0
        ti = float("inf") if has_demand else 0.0
        uf = ti
        arrival_capacity_ratio = ti
        port_demand_ratio = float(occupied_ports) / float(num_chargers)
        uf_occupied = min(1.0, max(0.0, port_demand_ratio))
        connection_stress_ratio = max(ti, port_demand_ratio)
        blocking_probability = 1.0 if has_demand else 0.0
        waiting_probability = blocking_probability
        wt_h = float("inf") if has_demand else 0.0
    else:
        offered_load = float(arrival_rate_per_h) / float(service_rate_per_h)
        ti = float(arrival_rate_per_h) / float(service_rate_per_h)
        arrival_capacity_ratio = float(arrival_rate_per_h) / (
            float(num_chargers) * float(service_rate_per_h)
        )
        port_demand_ratio = float(occupied_ports) / float(num_chargers)
        # Paper-style UF is the queueing load ratio λ/(c·μ), so it is allowed
        # to exceed 1.0 when demand exceeds service capacity. Keep the capped
        # occupied-port share separately for physical occupancy diagnostics.
        uf = float(arrival_capacity_ratio)
        uf_occupied = min(1.0, max(0.0, port_demand_ratio))
        connection_stress_ratio = max(float(arrival_capacity_ratio), float(port_demand_ratio))
        blocking_probability = erlang_b(int(num_chargers), offered_load)
        if arrival_rate_per_h >= num_chargers * service_rate_per_h:
            waiting_probability = 1.0
            wt_h = float("inf")
        else:
            waiting_probability = erlang_c(int(num_chargers), offered_load)
            wt_h = waiting_probability / (float(num_chargers) * float(service_rate_per_h) - float(arrival_rate_per_h))
    # : a momentary queue wait under a small grace
    # window should not count as a "failed connection". P(wait > t) for an M/M/c
    # queue is `waiting_probability * exp(-(c·μ - λ) · t)`. These remain
    # model diagnostics; the canonical run-level R_conn is event-observed in
    # simulation.master after charging/deferred attempts are known.
    if (
        service_rate_per_h > 0.0
        and arrival_rate_per_h < num_chargers * service_rate_per_h
        and math.isfinite(wt_h)
    ):
        margin_per_h = float(num_chargers) * float(service_rate_per_h) - float(arrival_rate_per_h)
        wait_grace_5min_h = 5.0 / 60.0
        wait_grace_15min_h = 15.0 / 60.0
        p_wait_gt_5min = float(waiting_probability) * math.exp(-margin_per_h * wait_grace_5min_h)
        p_wait_gt_15min = float(waiting_probability) * math.exp(-margin_per_h * wait_grace_15min_h)
        r_conn_5min = float(1.0 - p_wait_gt_5min)
        r_conn_15min = float(1.0 - p_wait_gt_15min)
    else:
        r_conn_5min = float(1.0 - waiting_probability)
        r_conn_15min = float(1.0 - waiting_probability)
    return {
        "station_id": int(station_id),
        "district_id": int(district_id),
        "num_chargers": int(num_chargers),
        "arrival_rate_per_h": float(arrival_rate_per_h),
        "service_rate_per_h": float(service_rate_per_h),
        "occupied_ports": float(occupied_ports),
        "blocking_probability": float(blocking_probability),
        "waiting_probability": float(waiting_probability),
        # Station-level compatibility alias. At run-output level,
        # simulation.master overwrites `r_conn` with the empirical success
        # share from actual public charging attempts.
        "r_conn": float(1.0 - blocking_probability),
        "r_conn_erlang_c": float(1.0 - waiting_probability),
        "r_conn_erlang_b": float(1.0 - blocking_probability),
        "r_conn_stress": float(1.0 if connection_stress_ratio <= 1.0 else 1.0 / connection_stress_ratio),
        "r_conn_5min": float(r_conn_5min),
        "r_conn_15min": float(r_conn_15min),
        "wt_h": float(wt_h) if math.isfinite(wt_h) else float("inf"),
        "ti": float(ti),
        "uf": float(uf),
        "uf_occupied": float(uf_occupied),
        "arrival_capacity_ratio": float(arrival_capacity_ratio),
        "port_demand_ratio": float(port_demand_ratio),
        "connection_stress_ratio": float(connection_stress_ratio),
    }

def build_state_count_frame(
    day: int,
    day_type: str,
    drive_counts: dict[int, list[float]],
    park_counts: dict[int, list[float]],
    charge_counts: dict[int, list[float]],
    stranded_counts: dict[int, list[float]],
) -> pd.DataFrame:
    rows = []
    for district_id in sorted(drive_counts):
        for time_bin, drive_value in enumerate(drive_counts[district_id]):
            rows.append(
                {
                    "day": int(day),
                    "day_type": str(day_type),
                    "district_id": int(district_id),
                    "time_bin": int(time_bin),
                    "eevd": float(drive_value),
                    "eevp": float(park_counts[district_id][time_bin]),
                    "eevc": float(charge_counts[district_id][time_bin]),
                    "stranded": float(stranded_counts[district_id][time_bin]),
                }
            )
    return pd.DataFrame(rows)
