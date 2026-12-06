"""Charging episodes: connection reliability and waiting time as drivers experience them.

A charging episode starts with a driver's first attempt to charge at a stop: a
public request, or a home or work charge blocked by lost supply. Later failed
attempts at the same stop belong to the same episode. The episode ends when the
car starts charging, or when the parking stay at that stop ends without a
charge (unserved).

Connection reliability counts an episode as successful only if the car plugs in
at the chosen charger straight away, with no queue and no rerouting. Waiting
time is the charging start minus the episode start, so it includes failed
attempts, drives between stations and queueing; it is zero for an immediate
connection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRIVATE_BLOCK_REASONS = ("home_power_outage", "work_power_outage")
# A failed attempt without a recorded end of stay closes its episode at once.
FALLBACK_STOP_H = 0.0

EPISODE_COLUMNS = [
    "agent_id", "day", "start_h", "district_id", "first_attempt", "first_attempt_success",
    "attempts", "connected", "connect_h", "waiting_time_min", "unserved",
]
METRIC_COLUMNS = [
    "day", "district_id", "time_bin", "episodes", "first_attempt_successes",
    "connection_reliability", "connected_episodes", "waiting_time_min", "unserved_episodes",
]


def _num(frame: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column in frame:
        return pd.to_numeric(frame[column], errors="coerce")
    return pd.Series(default, index=frame.index, dtype=float)


def _attempts(charging_events: pd.DataFrame, deferred_events: pd.DataFrame, stranded_events: pd.DataFrame) -> pd.DataFrame:
    parts = []
    ev = charging_events if charging_events is not None else pd.DataFrame()
    if len(ev):
        day = _num(ev, "day")
        start = _num(ev, "start_time_h")
        request = _num(ev, "requested_start_time_h").fillna(start)
        service = _num(ev, "service_start_time_h").fillna(start)
        rerouted = _num(ev, "physical_reroute_h", 0.0).fillna(0.0) > 0.0
        if "original_station_id" in ev and "final_station_id" in ev:
            rerouted |= ev["original_station_id"].notna() & ev["final_station_id"].notna() & (ev["original_station_id"] != ev["final_station_id"])
        immediate = (_num(ev, "queue_wait_h", 0.0).fillna(0.0) <= 1e-9) & ~rerouted
        # Home and work sessions start when the car is plugged in; the model's
        # spread of overnight plug-in times is not waiting.
        private = ev["location_kind"].astype(str).isin(["home", "work"]) if "location_kind" in ev else pd.Series(False, index=ev.index)
        request = request.where(~private, service)
        parts.append(pd.DataFrame({
            "agent_id": ev["agent_id"].astype(int), "day": day.astype(int),
            "t": (day - 1) * 24.0 + request, "t_connect": (day - 1) * 24.0 + service,
            "stop_end": np.nan, "district_id": _num(ev, "district_id"),
            "success": True, "immediate": immediate.to_numpy(),
            "outcome": np.where(immediate, "immediate", np.where(rerouted, "rerouted", "queued")),
        }))
    for frame, private in ((deferred_events, False), (stranded_events, True)):
        if frame is None or not len(frame):
            continue
        f = frame[frame["reason"].isin(PRIVATE_BLOCK_REASONS)] if private else frame
        if not len(f):
            continue
        day = _num(f, "day")
        t = (day - 1) * 24.0 + _num(f, "requested_start_time_h").fillna(_num(f, "time_h"))
        parts.append(pd.DataFrame({
            "agent_id": f["agent_id"].astype(int), "day": day.astype(int), "t": t, "t_connect": np.nan,
            "stop_end": (day - 1) * 24.0 + _num(f, "_parking_end_h"),
            "district_id": _num(f, "district_id"), "success": False, "immediate": False,
            "outcome": f["reason"].astype(str).to_numpy(),
        }))
    if not parts:
        return pd.DataFrame(columns=["agent_id", "day", "t", "t_connect", "stop_end", "district_id", "success", "immediate", "outcome"])
    a = pd.concat(parts, ignore_index=True)
    return a.sort_values(["agent_id", "t", "success"], kind="mergesort").reset_index(drop=True)


def build_episodes(charging_events: pd.DataFrame, deferred_events: pd.DataFrame, stranded_events: pd.DataFrame) -> pd.DataFrame:
    a = _attempts(charging_events, deferred_events, stranded_events)
    if a.empty:
        return pd.DataFrame(columns=EPISODE_COLUMNS)
    rows = []
    for agent_id, g in a.groupby("agent_id", sort=False):
        episode = None
        for r in g.itertuples(index=False):
            if episode is not None and r.t > episode["stop_end"] + 1e-9:
                rows.append(episode)
                episode = None
            if episode is None:
                stop_end = r.stop_end if (not r.success and np.isfinite(r.stop_end)) else r.t + FALLBACK_STOP_H
                episode = {"agent_id": int(agent_id), "day": int(r.day), "start_h": float(r.t),
                           "district_id": r.district_id, "first_attempt": str(r.outcome),
                           "first_attempt_success": bool(r.success and r.immediate), "attempts": 0,
                           "connected": False, "connect_h": np.nan, "stop_end": float(stop_end)}
            episode["attempts"] += 1
            if r.success:
                episode["connected"] = True
                episode["connect_h"] = float(r.t_connect)
                rows.append(episode)
                episode = None
        if episode is not None:
            rows.append(episode)
    ep = pd.DataFrame(rows)
    ep["waiting_time_min"] = np.where(ep["connected"], (ep["connect_h"] - ep["start_h"]) * 60.0, np.nan)
    ep["unserved"] = ~ep["connected"]
    return ep[EPISODE_COLUMNS]


def episode_metrics(episodes: pd.DataFrame, time_step_minutes: int = 30) -> pd.DataFrame:
    if episodes is None or episodes.empty:
        return pd.DataFrame(columns=METRIC_COLUMNS)
    e = episodes.copy()
    step_h = time_step_minutes / 60.0
    hour = e["start_h"] - (e["day"] - 1) * 24.0
    from evcn.simulation.gridfix7 import bins_per_day as _bpd  # gridfix7 (S27): one bin count
    e["time_bin"] = np.clip((hour // step_h).astype(int), 0, _bpd(time_step_minutes) - 1)
    e["wait_connected"] = e["waiting_time_min"].where(e["connected"])
    g = e.groupby(["day", "district_id", "time_bin"], dropna=False)
    out = g.agg(episodes=("agent_id", "size"), first_attempt_successes=("first_attempt_success", "sum"),
                connected_episodes=("connected", "sum"), waiting_time_min=("wait_connected", "mean"),
                unserved_episodes=("unserved", "sum")).reset_index()
    out["connection_reliability"] = out["first_attempt_successes"] / out["episodes"]
    return out[METRIC_COLUMNS]
