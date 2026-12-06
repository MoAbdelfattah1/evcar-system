"""Utility load-shedding scheduler.

When slack-bus absorption exceeds ``slack_utilization_trigger_fraction`` of the
external-grid capacity for ``persistence_min`` minutes, the utility initiates a
rolling blackout in the lowest-priority district from
``shed_district_priority_order`` for ``shed_window_h`` hours. Shedding is
applied by adding that district to the current-time-step outage set, forcing
agents at or en route to that district into the same L1/L2/L3 blackout
behaviour as a primary outage.

Typical use:

    from evcn.network.operations import LoadSheddingState
    op = LoadSheddingState(config=scenario_cfg.get("grid_reactive", {}),
                           slack_capacity_mw=<ext_grid capacity>,
                           time_step_minutes=30)
    # after pp.runpp(net):
    active_shed_districts = op.update(net, day=d, hour_in_day=h)
    # merge active_shed_districts with scenario outage_districts_at(day, h)
    # to get the effective outage set for the next decision cycle.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
from pathlib import Path
from collections import deque
import pandas as pd

@dataclass
class LoadSheddingState:
    config: dict
    slack_capacity_mw: float
    time_step_minutes: int = 30

    # internal
    _overload_bins: int = 0
    _active_shed_district: int | None = None
    _shed_end_abs_h: float | None = None
    _next_priority_idx: int = 0
    _shed_log: list[dict] = field(default_factory=list)
    _reverse_flow_log: list[dict] = field(default_factory=list)  # gridfix1: reverse flow exceedances (no shed)
    _shed_windows: list[dict] = field(default_factory=list)
    # gridfix2 (task 3): simulation.legacy_dev44_compat reproduces dev44 legacy exactly, including the abs() trigger
    dev44_compat: bool = False

    @property
    def enabled(self) -> bool:
        return bool(self.config.get("load_shedding_enabled", False))

    @property
    def trigger_fraction(self) -> float:
        return float(self.config.get("slack_utilization_trigger_fraction", 0.95))

    @property
    def shed_window_h(self) -> float:
        return max(0.0, float(self.config.get("shed_window_h", 0.25)))

    @property
    def priority_order(self) -> list[int]:
        # lowest priority first (first to shed)
        return list(self.config.get("shed_district_priority_order", [5, 6, 4, 2, 3]))

    @property
    def persistence_bins_required(self) -> int:
        persistence_min = max(0.0, float(self.config.get("shed_trigger_persistence_min", 0.0)))
        return max(1, int(math.ceil(persistence_min / max(1.0, float(self.time_step_minutes)))))

    @staticmethod
    def absolute_hour(day: int, hour_in_day: float) -> float:
        if int(day) < 1:
            raise ValueError(f"day must be one-based, got {day!r}")
        return float((int(day) - 1) * 24.0 + float(hour_in_day))

    def active_districts_at(self, absolute_time_h: float) -> set[int]:
        t = float(absolute_time_h)
        return {
            int(window["shed_district"])
            for window in self._shed_windows
            if float(window["start_abs_h"]) <= t < float(window["end_abs_h"])
        }

    def active_reason_by_district_at(self, absolute_time_h: float) -> dict[int, str]:
        return {district: "load_shedding" for district in self.active_districts_at(absolute_time_h)}

    def update(self, net, day: int, hour_in_day: float, *, solver_mode: str = "ac") -> set[int]:
        """Called once per bin after pp.runpp(). Returns the set of additionally
        blacked-out districts for this bin (empty when not shedding)."""
        if not self.enabled:
            return set()
        if str(solver_mode) != "ac":
            raise RuntimeError(
                f"load shedding requires an AC-valid decision state, got {solver_mode!r}"
            )
        now_abs_h = self.absolute_hour(day, hour_in_day)

        if self._shed_end_abs_h is not None and now_abs_h >= self._shed_end_abs_h - 1e-12:
            self._active_shed_district = None
            self._shed_end_abs_h = None

        active_now = self.active_districts_at(now_abs_h)
        if active_now:
            self._active_shed_district = next(iter(active_now))
            return active_now

        # Otherwise evaluate the slack-overload trigger
        if not hasattr(net, "res_ext_grid") or net.res_ext_grid.empty:
            return set()
        # gridfix1 (audit ENGINE_AUDIT_DEV44_20261011, note b / L1): dev44 took abs() of the slack power, so a
        # reverse flow (slack absorbing surplus generation, p_mw < 0) counted as an overload. Shedding load cannot
        # relieve a reverse flow; it deepens it. Only an import overload (slack supplying more than
        # trigger_fraction x capacity) triggers a shed; a reverse flow exceedance is logged and sheds nothing.
        raw_slack_p_mw = float(net.res_ext_grid["p_mw"].sum())
        if self.dev44_compat:  # gridfix2: before and after comparison only (dev44 operations.py:85)
            slack_p_mw = abs(raw_slack_p_mw)
        else:
            slack_p_mw = max(0.0, raw_slack_p_mw)
        utilization = slack_p_mw / max(1e-9, float(self.slack_capacity_mw))
        if raw_slack_p_mw < 0.0 and -raw_slack_p_mw / max(1e-9, float(self.slack_capacity_mw)) > self.trigger_fraction:
            self._reverse_flow_log.append({
                "day": int(day),
                "hour_in_day": float(hour_in_day),
                "slack_p_mw": raw_slack_p_mw,
                "slack_utilization_signed": raw_slack_p_mw / max(1e-9, float(self.slack_capacity_mw)),
                "trigger_fraction": self.trigger_fraction,
            })
        if utilization > self.trigger_fraction:
            self._overload_bins += 1
            if self._overload_bins >= self.persistence_bins_required:
                # Initiate shed.
                # 2026-04-30 bug fix: skip districts that are already
                # physically out-of-service (named outage). Shedding an
                # already-disconnected bus is a no-op — the bus was already
                # contributing zero to slack absorption, so the shed gives
                # no relief and just wastes the shed slot. A real DSO would
                # never re-shed an already-blacked-out feeder. We therefore
                # walk the priority ring forward until we find a district
                # whose bus is still in service. If none is available, we
                # return empty (no shed possible).
                order = self.priority_order
                if not order:
                    return set()
                bus_in_service = {}
                if hasattr(net, "bus") and not net.bus.empty:
                    for bus_idx in net.bus.index:
                        # Bus indices are 0-based; districts are 1-based.
                        district_id = int(bus_idx) + 1
                        bus_in_service[district_id] = bool(net.bus.loc[bus_idx, "in_service"])
                case_buses = net.get("_evcn_district_buses", {}) if hasattr(net, "get") else {}
                if case_buses:
                    bus_in_service = {int(d): any(bool(net.bus.loc[b, "in_service"]) for b in buses) for d, buses in case_buses.items()}
                district = None
                walked = 0
                while walked < len(order):
                    candidate = int(order[self._next_priority_idx % len(order)])
                    self._next_priority_idx += 1
                    walked += 1
                    if bus_in_service.get(candidate, True):
                        district = candidate
                        break
                if district is None:
                    # All priority districts are already outaged — no shed possible.
                    self._overload_bins = 0
                    return set()
                self._active_shed_district = district
                start_abs_h = now_abs_h + self.time_step_minutes / 60.0
                end_abs_h = start_abs_h + self.shed_window_h
                self._shed_end_abs_h = end_abs_h
                self._shed_windows.append({
                    "shed_district": int(district),
                    "start_abs_h": float(start_abs_h),
                    "end_abs_h": float(end_abs_h),
                    "cause": "positive_slack_import",
                })
                self._shed_log.append({
                    "day": int(day),
                    "hour_in_day": float(hour_in_day),
                    "shed_district": district,
                    "absolute_start_h": float(start_abs_h),
                    "absolute_end_h": float(end_abs_h),
                    "shed_window_h": float(self.shed_window_h),
                    "slack_import_mw_at_trigger": float(slack_p_mw),
                    "slack_utilization_at_trigger": utilization,
                    "solver_mode": "ac",
                    "reason": "slack_import_over_capacity",
                })
                self._overload_bins = 0
                return self.active_districts_at(now_abs_h)
        else:
            self._overload_bins = 0
        return set()

    def flush(self, results_root: Path) -> None:
        columns = [
            "day",
            "hour_in_day",
            "absolute_start_h",
            "absolute_end_h",
            "shed_district",
            "shed_window_h",
            "slack_import_mw_at_trigger",
            "slack_utilization_at_trigger",
            "solver_mode",
            "reason",
        ]
        if any("trigger_value" in row for row in self._shed_log):  # dev40-G3: voltage (p.u.) or loading at a stress trigger
            columns.append("trigger_value")
        df = pd.DataFrame(self._shed_log, columns=columns)
        out = Path(results_root) / "load_shed_events.csv"
        df.to_csv(out, index=False)
        if self._reverse_flow_log:  # gridfix1: legacy path has no grid control timeline; written only when non-empty
            pd.DataFrame(self._reverse_flow_log).to_csv(Path(results_root) / "reverse_flow_exceedances.csv", index=False)
