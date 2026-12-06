"""Queueing diagnostics using only information known by each bin's end.

The historical reconstruction uses eventual successful-session durations. A
future interruption can therefore change its earlier service-rate estimate.
This module instead uses the requested uninterrupted duration, limited by the
parking window known on arrival. Outcomes and delivered energy do not enter
the rate estimate. The analytic availability estimate remains distinct from
the observed proportion of successful requests.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
import pandas as pd

from evcn.qos.enhanced_metrics import calculate_station_waiting_metrics


def build_causal_station_history_frame(
    day: int,
    day_type: str,
    charging_requests: list[dict],
    service_segments: list[dict],
    station_inventory: pd.DataFrame,
    time_bins_per_day: int,
    time_step_minutes: int,
    population_weight: float,
    initial_service_duration_h: float = 1.0,
) -> pd.DataFrame:
    """Return station diagnostics with the legacy reporting column names.

    Pass the complete request ledger, including preceding days. Within a bin,
    the service duration is the mean of its positive, known-on-arrival parking-
    limited durations. Without new requests, retain the mean of earlier such
    durations at this station. Before its first positive-duration request, use
    the explicit one-hour initial assumption. This fallback is recorded in each
    row and is never estimated from requests that occur later.

    Physical occupancy integrates actual service intervals, including sessions
    requested on previous days. It is separate from the demand/capacity ratio.
    Bin values describe the elapsed bin; they are not forecasts at its start.
    """
    dt = float(time_step_minutes) / 60.0
    if dt <= 0 or initial_service_duration_h <= 0 or population_weight <= 0:
        raise ValueError("Time step, initial duration and population weight must be positive.")
    origin = (int(day) - 1) * 24.0
    if int(day) < 1 or not math.isclose(time_bins_per_day * dt, 24.0):
        raise ValueError("Use a one-based day and a complete 24-hour reporting grid.")
    requests = defaultdict(list)
    segments = defaultdict(list)
    seen = set()
    for request in charging_requests:
        if request.get("location_kind") != "public" or request.get("station_id") is None:
            continue
        identifier = request["request_id"]
        if identifier in seen:
            raise ValueError(f"Duplicate public request: {identifier}")
        seen.add(identifier)
        when = float(request["absolute_request_h"])
        duration = float(request["parking_limited_service_duration_h"])
        if not math.isfinite(when) or not math.isfinite(duration) or duration < 0:
            raise ValueError("Public requests require finite times and nonnegative durations.")
        requests[int(request["station_id"])].append((when, duration))
    for segment in service_segments:
        if segment.get("location_kind") != "public" or segment.get("station_id") is None:
            continue
        start, end = float(segment["absolute_start_h"]), float(segment["absolute_end_h"])
        if not math.isfinite(start + end) or end < start:
            raise ValueError("Service intervals must be finite and chronological.")
        if end > origin and start < origin + 24.0:
            segments[int(segment["station_id"])].append((start, end))
    # gridfix21 (M7): each row is kept as a tuple of its values (the dict's key order is the same for every row, checked)
    # instead of the dict; pd.DataFrame(tuples, columns=keys) converts the same object array per column as
    # pd.DataFrame(dicts) (pandas to_arrays -> _finalize_columns_and_data), at about a quarter of the row memory
    rows = []
    row_keys = None
    for station in station_inventory.to_dict("records"):
        sid = int(station["station_id"])
        # gridfix18: each segment's occupancy terms only for the bins it can overlap (the other terms are exactly 0.0, and
        # adding 0.0 leaves a float sum unchanged); per bin the terms keep the segment order, so the sums are identical
        occ_terms = defaultdict(list)
        for a, b in segments[sid]:
            k0 = max(0, int(math.floor((a - origin) / dt)) - 1)
            k1 = min(time_bins_per_day - 1, int(math.floor((b - origin) / dt)) + 1)
            for k in range(k0, k1 + 1):
                bin_start = origin + k * dt
                occ_terms[k].append(max(0.0, min(bin_start + dt, b) - max(bin_start, a)) / dt)
        arrivals_by_bin = defaultdict(list)
        duration_sum = 0.0
        duration_count = 0
        for when, duration in requests[sid]:
            if when < origin:
                if duration > 0:
                    duration_sum += duration
                    duration_count += 1
            elif when < origin + 24.0:
                arrivals_by_bin[int(math.floor((when - origin) / dt))].append(duration)
        for time_bin in range(time_bins_per_day):
            start = origin + time_bin * dt
            end = start + dt
            durations = arrivals_by_bin[time_bin]
            positive = [duration for duration in durations if duration > 0]
            if positive:
                mean_duration = sum(positive) / len(positive)
                source = "current_request_durations"
            elif duration_count:
                mean_duration = duration_sum / duration_count
                source = "preceding_request_durations"
            else:
                mean_duration = float(initial_service_duration_h)
                source = "initial_duration_assumption"
            occupied = population_weight * sum(occ_terms.get(time_bin, ()))
            row = calculate_station_waiting_metrics(
                station_id=sid,
                district_id=int(station["district_id"]),
                num_chargers=int(station["num_chargers"]),
                arrival_rate_per_h=population_weight * len(durations) / dt,
                service_rate_per_h=1.0 / mean_duration,
                occupied_ports=occupied,
            )
            row.update(
                day=int(day), day_type=str(day_type), time_bin=time_bin,
                hour_of_day=time_bin * dt,
                request_count=len(durations),
                duration_request_count=len(positive),
                service_duration_h=mean_duration,
                service_duration_source=source,
                service_estimator="request_time_parking_limited_v1",
            )
            if row_keys is None:
                row_keys = tuple(row)
            elif tuple(row) != row_keys:
                raise AssertionError("gridfix21 (M7): station history rows with different keys")
            rows.append(tuple(row.values()))
            duration_sum += sum(positive)
            duration_count += len(positive)
    frame = pd.DataFrame(rows, columns=list(row_keys)) if rows else pd.DataFrame(rows)
    return frame.sort_values(["station_id", "time_bin"]).reset_index(drop=True)


def build_causal_public_request_metrics(
    day: int,
    charging_requests: list[dict],
    district_ids: list[int],
    time_bins_per_day: int,
    time_step_minutes: int,
    population_weight: float,
) -> pd.DataFrame:
    """Observed request outcomes, grouped by actual public-site arrival.

    These are retrospective outcomes at the recording horizon, not quantities
    known at request time. A request receiving any positive energy connected;
    incomplete energy targets are reported separately. Zero-delivery requests
    still waiting at the simulation horizon are censored, not failures. Queue
    delays include completed successful and failed requests; their successful-
    session-only mean is exported separately. Unknown outcomes are rejected.
    """
    dt = time_step_minutes / 60.0
    origin = (day - 1) * 24.0
    if dt <= 0 or population_weight <= 0 or day < 1:
        raise ValueError("Positive reporting interval, population weight and day required.")
    keyed = {(int(d), b): [] for d in district_ids for b in range(time_bins_per_day)}
    seen = set()
    for request in charging_requests:
        if request.get("location_kind") != "public" or request.get("station_id") is None:
            continue
        when = float(request["absolute_request_h"])
        if not origin <= when < origin + 24.0:
            continue
        identifier = request["request_id"]
        if identifier in seen:
            raise ValueError(f"Duplicate public request: {identifier}")
        seen.add(identifier)
        key = (int(request["district_id"]), int(math.floor((when - origin) / dt)))
        if key not in keyed:
            raise ValueError(f"Request {identifier} has no reporting district/bin.")
        keyed[key].append(request)
    rows = []
    for (district, time_bin), requests in keyed.items():
        count = served = censored = timed_out = 0
        waits = []
        served_waits = []
        delivered = unserved = 0.0
        for request in requests:
            outcome = request.get("outcome")
            if not outcome:
                raise ValueError("Final request diagnostics require a known outcome or horizon censoring.")
            energy = float(request["delivered_energy_kwh"])
            delivered += energy
            unserved += float(request["unserved_energy_kwh"])
            if energy <= 1e-9 and outcome == "simulation_horizon":
                censored += 1
                continue
            if energy <= 1e-9 and outcome == "evcar_v21w_m21b_free_elsewhere":
                # ENGINE V22 (accounting only): an M21d redirect is not a connection attempt; the car's attempt is the
                # request at the charger it was sent to (served or not, counted there)
                continue
            count += 1
            connected = energy > 1e-9
            served += int(connected)
            when = float(request["absolute_request_h"])
            stop = float(request["actual_service_start_h"] if connected else request["actual_end_h"])
            wait = max(0.0, stop - when)
            waits.append(wait)
            if connected:
                served_waits.append(wait)
            timed_out += int(outcome == "queue_timeout")
        failures = count - served
        share = served / count if count else 1.0
        mean = float(np.mean(waits)) if waits else 0.0
        row = dict(
            day=day, district_id=district, time_bin=time_bin,
            charging_attempts_evt=count * population_weight,
            charging_served_evt=served * population_weight,
            queue_failures_evt=failures * population_weight,
            public_requests_censored_evt=censored * population_weight,
            public_requests_total_evt=len(requests) * population_weight,
            queue_wait_gt0_events_evt=sum(w > 1e-9 for w in served_waits) * population_weight,
            queue_wait_gt5min_events_evt=sum(w > 5 / 60 for w in served_waits) * population_weight,
            queue_wait_gt15min_events_evt=sum(w > 15 / 60 for w in served_waits) * population_weight,
            queue_timeout_events_evt=timed_out * population_weight,
            no_time_after_queue_events_evt=sum(
                r.get("outcome") == "parking_deadline" and float(r["delivered_energy_kwh"]) <= 1e-9
                for r in requests) * population_weight,
            queue_wait_mean_h_evt=mean,
            queue_wait_p95_h_evt=float(np.percentile(waits, 95)) if waits else 0.0,
            queue_wait_max_h_evt=max(waits, default=0.0),
            queue_wait_mean_h_served_evt=float(np.mean(served_waits)) if served_waits else 0.0,
            r_conn_evt=share,
            r_conn_evt_5min=(served - sum(w > 5 / 60 for w in served_waits)) / count if count else 1.0,
            r_conn_evt_15min=(served - sum(w > 15 / 60 for w in served_waits)) / count if count else 1.0,
            # dev33-G5 (trust audit F5): the columns above write 1.0 for bins with no attempts (unchanged). These censored
            # variants are undefined (NaN) when nobody attempted to charge, e.g. in a dark district.
            r_conn_evt_censored=(share if count else float("nan")),
            r_conn_evt_5min_censored=((served - sum(w > 5 / 60 for w in served_waits)) / count if count else float("nan")),
            r_conn_evt_15min_censored=((served - sum(w > 15 / 60 for w in served_waits)) / count if count else float("nan")),
            public_request_delivered_kwh=delivered * population_weight,
            public_request_unserved_kwh=unserved * population_weight,
            request_outcome_basis="public_site_requests_at_recording_horizon_v1",
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["district_id", "time_bin"]).reset_index(drop=True)
