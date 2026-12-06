"""gridfix2 (task 3): corrected legacy_daily grid coupling.

The legacy engine simulates all drivers of a day before that day's power flow. dev44 then gave the drivers of a
day the shed state left by the previous power flow (only a 23:30 shed reached them, for the whole next day) and
the previous day's relay map. gridfix2 replaces that with a per day fixed point:

  pass k: drivers (gated by the schedule G_k), post hoc scheduler, loads -> day power flow -> actual schedule S_k
  converged when S_k == G_k; otherwise G_{k+1} = S_k (Jacobi), up to a maximum number of passes.

The day power flow is the chronological grid itself (IntervalCausalGrid) driven over the day with the interval
mean loads of the day's charging events, so the legacy path gets every grid fix of the chronological engine:
signed shed trigger (gridfix1 fix 1), dispatch per connected component (fix 2), supply gate on the solved AC
voltage (fix 3), voltage collapse shedding (gridfix2 task 1), undervoltage shedding (task 2) and transformer relays
(task 4). Controls are decided at the end of each observed interval and act from that instant, exactly as in the
chronological engine; shed windows keep their configured length (dev44 legacy rounded 0.25 h to one 30 min bin).

DarkSchedule holds, per district, the absolute time windows [a, b) in which the district has no supply for a grid
reason, with the refusal reason. Scheduled outages are not in it: the legacy driver logic and outage.py already
handle them.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import math

import numpy as np
import pandas as pd

from evcn.simulation.interval_causal_grid import IntervalCausalGrid

EPS = 1e-9
# refusal reason in the legacy deferred events for each grid reason (dev44 names kept for shed and relay)
DEAD_CHARGER_REASON = {
    "load_shedding": "shed_dead_charger",
    "relay_isolation": "relay_tripped_dead_charger",
    "island_no_supply": "relay_tripped_dead_charger",
    "voltage_collapse": "voltage_collapse",
    "undervoltage": "undervoltage",
}


def _merge(windows):
    out = []
    for a, b, r in sorted(windows):
        if out and out[-1][2] == r and a <= out[-1][1] + EPS:
            out[-1] = (out[-1][0], max(out[-1][1], b), r)
        else:
            out.append((a, b, r))
    return out


class DarkSchedule:
    """Grid dark windows per district (absolute hours), merged per reason."""

    def __init__(self, windows=()):
        by_d = defaultdict(list)
        for d, a, b, r in windows:
            if b > a + EPS:
                by_d[int(d)].append((float(a), float(b), str(r)))
        self.by_d = {d: _merge(ws) for d, ws in by_d.items()}

    def windows(self):
        return sorted((d, a, b, r) for d, ws in self.by_d.items() for a, b, r in ws)

    def reason(self, district, t):
        for a, b, r in self.by_d.get(int(district), ()):
            if a - EPS <= t < b - EPS:
                return r
        return None

    def dark_at(self, t):
        out = {}
        for d in self.by_d:
            r = self.reason(d, t)
            if r is not None:
                out[d] = r
        return out

    def powered(self, district, start, duration):
        """Continuous powered time from absolute `start`, at most `duration` hours (0 if dark at start)."""
        duration = max(0.0, float(duration))
        if district is None or int(district) not in self.by_d:
            return duration
        if self.reason(district, start) is not None:
            return 0.0
        end = start + duration
        for a, b, _ in self.by_d[int(district)]:
            if start - EPS < a < end:
                end = a
        return max(0.0, end - start)

    def signature(self):
        return tuple((d, round(a, 6), round(b, 6), r) for d, a, b, r in self.windows())

    def district_hours(self):
        return sum(b - a for _, a, b, _ in self.windows())

    def difference_hours(self, other):
        """District hours in which the two schedules disagree (dark in one and not the other, or another reason)."""
        pts = sorted({x for s in (self, other) for _, a, b, _ in s.windows() for x in (a, b)})
        diff = 0.0
        for a, b in zip(pts, pts[1:]):
            m = 0.5 * (a + b)
            ds = set(self.by_d) | set(other.by_d)
            diff += (b - a) * sum(1 for d in ds if self.reason(d, m) != other.reason(d, m))
        return diff


class EventLoads:
    """Mean grid-side EV load (MW, unweighted) per district over absolute [a, b) from legacy charging events whose
    times are relative to `day` (carryover tails start at 0 of their day). Same power field as
    master._accumulate_charge_loads (grid_power_kw, else power_kw)."""

    def __init__(self, events, day, districts):
        self.t0 = (int(day) - 1) * 24.0
        self.districts = list(districts)
        rows = [(float(e["start_time_h"]), float(e["end_time_h"]), int(e["district_id"]),
                 float(e["grid_power_kw"] if "grid_power_kw" in e else e["power_kw"]) / 1000.0) for e in events]
        arr = np.array(rows, dtype=float).reshape(-1, 4)
        self.s, self.f, self.d, self.p = arr[:, 0], arr[:, 1], arr[:, 2].astype(int), arr[:, 3]

    def __call__(self, a, b):
        out = {d: 0.0 for d in self.districts}
        dur = b - a
        if dur <= EPS or not len(self.s):
            return out
        ov = np.minimum(self.f, b - self.t0) - np.maximum(self.s, a - self.t0)
        m = ov > 0.0
        if m.any():
            w = self.p[m] * ov[m] / dur
            for d, v in zip(self.d[m], w):
                if int(d) in out:
                    out[int(d)] += float(v)
        return out


class LegacyDayGrid:
    """Day power flow for the corrected legacy path, with snapshot and restore for the fixed point passes."""

    FIELDS = ("relay_since", "shed_since", "shed_end", "scheduled", "relay_dead", "blocked", "sequence", "now",
              "last_signature", "last_snapshot", "interval_start", "interval_energy", "_post_change_solve",
              "collapse", "load_estimate", "uv_shed", "uv_since", "trafo_since")

    def __init__(self, config, profile, solve, *, power_load_weight=1.0):
        self.grid = IntervalCausalGrid(config, profile, solve, power_load_weight=power_load_weight)
        self.grid.gridfix3_fixes = False  # gridfix3: legacy_daily is out of scope and keeps the gridfix2 grid exactly
        self.grid.config["execution_semantics"].update(
            engine="legacy_daily_fixed_point_v1 (gridfix2)",
            grid_coupling="interval_average (legacy day power flow driven by the day's charging events)",
            driver_gate="same day grid dark windows from the day power flow, iterated to a fixed point")
        self.carry = DarkSchedule()

    # ---- fixed point state ------------------------------------------------------------------------------------
    def snapshot(self):
        g = self.grid
        memo_r = {id(g.relay.config): g.relay.config}
        memo_s = {id(g.shed.config): g.shed.config}
        return {
            "relay": deepcopy(vars(g.relay), memo_r),
            "shed": deepcopy(vars(g.shed), memo_s),
            "fields": {k: deepcopy(getattr(g, k)) for k in self.FIELDS if hasattr(g, k)},
            "observed_snapshot": deepcopy(getattr(g, "observed_snapshot", None)),
            "n_records": len(g.records), "n_intervals": len(g.intervals), "n_obs": len(g.interval_observations),
            "carry": self.carry,
        }

    def restore(self, snap):
        g = self.grid
        memo_r = {id(g.relay.config): g.relay.config}
        memo_s = {id(g.shed.config): g.shed.config}
        g.relay.__dict__.update(deepcopy(snap["relay"], memo_r))
        g.shed.__dict__.update(deepcopy(snap["shed"], memo_s))
        for k, v in snap["fields"].items():
            setattr(g, k, deepcopy(v))
        g.observed_snapshot = deepcopy(snap["observed_snapshot"])
        del g.records[snap["n_records"]:]
        del g.intervals[snap["n_intervals"]:]
        del g.interval_observations[snap["n_obs"]:]
        self.carry = snap["carry"]
        g._publish()

    # ---- one day --------------------------------------------------------------------------------------------
    def _grid_windows(self, t, end):
        g = self.grid
        out = []
        for d in sorted(g.blocked):
            r = g.block_reason(d)
            if r != "scheduled_outage":
                out.append((d, t, end, r))
        return out

    def run_day(self, day, day_type, events):
        """Drive the grid over day `day` with the given legacy charging events (this day's sessions and carryover
        tails, times relative to the day). Returns (district frame, bus frame, line frame, actual DarkSchedule)."""
        g = self.grid
        t0 = (int(day) - 1) * 24.0
        t1 = t0 + 24.0
        districts = list(g.case.districts)
        windows = []
        loads_over = EventLoads(events, day, districts)
        t = t0
        while t < t1 - EPS:
            g.advance_clock(t)
            nxt = min(g.next_transition(t), t1)
            loads = loads_over(t, nxt)
            g.resolve(t, loads)
            windows.extend(self._grid_windows(t, nxt))
            g.integrate(t, nxt, None, loads=loads)
            t = nxt
        g.advance_clock(t1)  # observes the day's last interval; controls decided at midnight act from then on
        carry = self._grid_windows(t1, g.next_transition(t1))
        frames = g.day_frames(int(day), day_type)
        return (*frames, DarkSchedule(windows + carry), DarkSchedule(carry))

    def finalize(self, t):
        self.grid.finalize(t)


def clip_carryover_tails(tails, schedule, day, battery_by_agent):
    """Cut public carryover tails (sessions that cross midnight into `day`) at the first instant their district
    loses supply in `day` for a grid reason. Returns SoC corrections per origin day:
    {origin_day: {agent_id: {...}}} and the list of cut records."""
    corrections = defaultdict(lambda: defaultdict(lambda: {"energy_kwh": 0.0, "soc_percent": 0.0}))
    cuts = []
    t0 = (int(day) - 1) * 24.0
    for e in tails:
        s = float(e.get("start_time_h", 0.0)); f = float(e.get("end_time_h", 0.0))
        dur = f - s
        if dur <= EPS:
            continue
        powered = schedule.powered(int(e["district_id"]), t0 + s, dur)
        if powered >= dur - 1e-12:
            continue
        origin = e.get("_legacy_origin") or {}
        full_h = float(origin.get("duration_h", 0.0)) or dur
        removed_kwh = float(origin.get("energy_kwh", e.get("energy_kwh", 0.0))) * (dur - powered) / max(full_h, EPS)
        e["end_time_h"] = s + powered
        e["legacy_tail_cut_reason"] = schedule.reason(int(e["district_id"]), t0 + s + powered)
        aid = int(e.get("agent_id", -1))
        cap = float(battery_by_agent.get(aid, float("nan")))
        c = corrections[int(e.get("carried_from_day", int(day) - 1))][aid]
        c["energy_kwh"] += removed_kwh
        if math.isfinite(cap) and cap > 0:
            c["soc_percent"] += 100.0 * removed_kwh / cap
        cuts.append({"day": int(day), "agent_id": aid, "district_id": int(e["district_id"]),
                     "station_id": e.get("station_id"), "cut_at_h": s + powered, "planned_end_h": f,
                     "removed_energy_kwh": removed_kwh, "reason": e["legacy_tail_cut_reason"],
                     "origin": origin})
    return {d: dict(v) for d, v in corrections.items()}, cuts
