"""Line-overcurrent protective-relay trip model.

After each power-flow solve, any line whose ``loading_percent`` stays above the
configured trip fraction for ``relay_trip_persistence_min`` hours (tracked as
consecutive time bins at the configured step) is taken out of service. Without
``relay_reset_after_h`` it stays out for the remainder of the scenario (a static
latch: the breaker requires a manual reclose). With ``relay_reset_after_h`` the
line is put back into service unconditionally after that time (gridfix3: see
``reset_after_h``).
Tripped lines are appended to ``relay_trips.csv`` under the scenario output
directory.

Typical use:

    from evcn.network.relay_state import RelayState
    state = RelayState(config=scenario_cfg.get("grid_reactive", {}),
                       time_step_minutes=30)
    # after pp.runpp(net):
    state.update_and_trip(net, day=d, hour=h, scenario_output_dir=results_root)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import math
import pandas as pd

@dataclass
class RelayState:
    config: dict
    time_step_minutes: int = 30
    _persistence_bins: dict[int, int] = field(default_factory=dict)
    _tripped: set[int] = field(default_factory=set)
    _trip_log: list[dict] = field(default_factory=list)
    _trip_time_h: dict[int, float] = field(default_factory=dict)
    _reset_log: list[dict] = field(default_factory=list)
    # gridfix2 (task 4): transformer relays (chronological grid only), same trip and reset rule as lines.
    _tripped_trafos: set[int] = field(default_factory=set)
    _trafo_trip_time_h: dict[int, float] = field(default_factory=dict)

    @property
    def enabled(self) -> bool:
        return bool(self.config.get("relay_trip_enabled", False))

    @property
    def trip_fraction(self) -> float:
        # 1.20 = trip at 120 % of max_i_ka
        return float(self.config.get("relay_current_trip_fraction", 1.20))

    @property
    def persistence_bins_required(self) -> int:
        persistence_min = max(0.0, float(self.config.get("relay_trip_persistence_min", 0.5)))
        return max(1, int(math.ceil(persistence_min / max(1.0, float(self.time_step_minutes)))))

    @property
    def reset_after_h(self) -> float:
        """Hours after a trip at which an automatic relay reset is attempted.
        ``None`` / negative / not-configured = never reset (pure latch, original
        behaviour, the worst-case bound). gridfix5 (check S15): the earlier text
        called 4–24 hours realistic German DSO values "per VDE FNN 2023 / BNetzA
        practice"; no document supporting that range was found, so any reset time
        is an assumption for sensitivity runs, not a sourced value.

        gridfix3 (audit item 9): the reset is unconditional, in this legacy
        method and in the chronological grid (causal_grid.CausalGrid.advance_clock).
        The line is re-energised whatever its projected loading; if the overload is
        still there, the trip rule applies again from zero (persistence counted anew)
        and the relay trips again. The earlier text ("only re-energises the line if
        the projected loading is below the trip threshold") described no code. The
        unconditional reset is kept on purpose: it is how automatic reclosing works
        (IEEE C37.104-2022, Guide for Automatic Reclosing on AC Distribution and
        Transmission Lines): the breaker recloses after its dead time without a
        load test, and protection trips it again if the condition persists.
        """
        v = self.config.get("relay_reset_after_h")
        if v is None:
            return float("inf")
        try:
            f = float(v)
        except (TypeError, ValueError):
            return float("inf")
        if f <= 0:
            return float("inf")
        return f

    @staticmethod
    def absolute_hour(day: int, hour_in_day: float) -> float:
        if int(day) < 1:
            raise ValueError(f"day must be one-based, got {day!r}")
        return float((int(day) - 1) * 24.0 + float(hour_in_day))

    @staticmethod
    def source_reachable_buses(net) -> set[int]:
        if not hasattr(net, "bus") or net.bus.empty:
            raise RuntimeError("relay source reachability requires bus topology")
        if not hasattr(net, "line"):
            raise RuntimeError("relay source reachability requires line topology")
        active_buses = {
            int(bus_idx)
            for bus_idx in net.bus.index
            if bool(net.bus.loc[bus_idx].get("in_service", True))
        }
        adjacency = {bus_idx: set() for bus_idx in active_buses}
        for _, line_row in net.line.iterrows():
            if not bool(line_row.get("in_service", True)):
                continue
            left = int(line_row.get("from_bus", -1))
            right = int(line_row.get("to_bus", -1))
            if left in adjacency and right in adjacency:
                adjacency[left].add(right)
                adjacency[right].add(left)
        if not hasattr(net, "ext_grid") or net.ext_grid.empty:
            raise RuntimeError("relay source reachability requires an external-grid source")
        sources = {
            int(row["bus"])
            for _, row in net.ext_grid.iterrows()
            if bool(row.get("in_service", True)) and int(row["bus"]) in active_buses
        }
        if not sources:
            raise RuntimeError("relay source reachability found no in-service source bus")
        supplied = set(sources)
        pending = list(sources)
        while pending:
            current = pending.pop()
            for neighbor in adjacency.get(current, set()):
                if neighbor not in supplied:
                    supplied.add(neighbor)
                    pending.append(neighbor)
        return supplied

    def prepare_interval(self, *, day: int, hour_in_day: float) -> set[int]:
        """Clear configured automatic resets before constructing this interval's network."""
        if not self.enabled or self.reset_after_h == float("inf") or not self._tripped:
            return set()
        now_t_h = self.absolute_hour(day, hour_in_day)
        cleared: set[int] = set()
        for idx in sorted(self._tripped):
            trip_time = self._trip_time_h.get(idx)
            if trip_time is None or now_t_h - trip_time < self.reset_after_h - 1e-12:
                continue
            line_name = next(
                (str(record.get("line_name", "")) for record in reversed(self._trip_log)
                 if int(record.get("line_id", -1)) == int(idx)),
                "",
            )
            self._reset_log.append({
                "line_id": int(idx), "line_name": line_name,
                "day": int(day), "hour_in_day": float(hour_in_day),
                "absolute_time_h": float(now_t_h),
                "trip_age_h": float(now_t_h - trip_time),
                "reason": "configured_unconditional_reclose",
            })
            cleared.add(int(idx))
        for idx in cleared:
            self._tripped.discard(idx)
            self._trip_time_h.pop(idx, None)
            self._persistence_bins.pop(idx, None)
        return cleared

    def update_and_trip(
        self,
        net,
        day: int,
        hour_in_day: float,
        results_root: Path | None = None,
        *,
        solver_mode: str = "ac",
    ) -> set[int]:
        """Inspect line loadings, update persistence, trip offenders, and
        attempt automatic reset of any latched relay that has been tripped
        for at least ``reset_after_h`` hours.

        Returns the set of newly-tripped line indices this step (possibly empty).
        """
        if not self.enabled:
            return set()
        if str(solver_mode) != "ac":
            raise RuntimeError(
                f"relay decisions require an AC-valid decision state, got {solver_mode!r}"
            )
        if not hasattr(net, "res_line") or net.res_line.empty:
            raise RuntimeError("relay enabled but AC line results are unavailable")

        now_t_h = self.absolute_hour(day, hour_in_day)

        newly_tripped: set[int] = set()
        trip_threshold_pct = 100.0 * self.trip_fraction  # loading_percent is already %
        for idx, row in net.res_line.iterrows():
            if idx in self._tripped:
                continue
            if idx not in net.line.index:
                raise RuntimeError(f"relay line {idx} is absent from the network")
            if not bool(net.line.loc[idx, "in_service"]):
                self._persistence_bins.pop(idx, None)
                continue
            loading = float(row.get("loading_percent", float("nan")))
            if not math.isfinite(loading):
                from_bus = int(net.line.loc[idx].get("from_bus", -1))
                to_bus = int(net.line.loc[idx].get("to_bus", -1))
                try:
                    supplied = self.source_reachable_buses(net)
                except RuntimeError as exc:
                    raise RuntimeError(f"relay line {idx} has invalid AC loading") from exc
                if from_bus not in supplied and to_bus not in supplied:
                    self._persistence_bins.pop(idx, None)
                    continue
                raise RuntimeError(f"relay line {idx} has invalid AC loading")
            if loading > trip_threshold_pct:
                self._persistence_bins[idx] = self._persistence_bins.get(idx, 0) + 1
                if self._persistence_bins[idx] >= self.persistence_bins_required:
                    self._tripped.add(idx)
                    self._trip_time_h[idx] = now_t_h
                    net.line.loc[idx, "in_service"] = False
                    newly_tripped.add(idx)
                    self._trip_log.append({
                        "line_id": int(idx),
                        "line_name": str(net.line.loc[idx, "name"]) if "name" in net.line.columns else "",
                        "day": int(day),
                        "hour_in_day": float(hour_in_day),
                        "absolute_time_h": float(now_t_h),
                        "loading_percent_at_trip": loading,
                        "trip_fraction": float(self.trip_fraction),
                        "persistence_minutes_configured": float(self.config.get("relay_trip_persistence_min", 0.5)),
                        "persistence_bins_elapsed": self._persistence_bins[idx],
                        "solver_mode": "ac",
                    })
            else:
                # Loading dropped — reset persistence counter
                self._persistence_bins.pop(idx, None)
        return newly_tripped

    def flush(self, results_root: Path) -> None:
        """Write relay event logs, including empty files to avoid stale rerun logs."""
        trip_columns = [
            "line_id",
            "line_name",
            "day",
            "hour_in_day",
            "absolute_time_h",
            "loading_percent_at_trip",
            "trip_fraction",
            "persistence_minutes_configured",
            "persistence_bins_elapsed",
            "solver_mode",
        ]
        reset_columns = ["line_id", "line_name", "day", "hour_in_day", "absolute_time_h", "trip_age_h", "reason"]
        if any("element" in row for row in self._trip_log + self._reset_log):
            # gridfix2 (task 4): transformer trips present; the extra columns appear only then, so runs without
            # transformer trips keep the dev44 file layout byte for byte.
            trip_columns = trip_columns + ["element", "trafo_id"]
            reset_columns = reset_columns + ["element", "trafo_id"]
        trips = pd.DataFrame(self._trip_log, columns=trip_columns)
        resets = pd.DataFrame(self._reset_log, columns=reset_columns)
        if "element" in trip_columns:
            trips["element"] = trips["element"].fillna("line")
            resets["element"] = resets["element"].fillna("line")
        trips.to_csv(
            Path(results_root) / "relay_trips.csv",
            index=False,
        )
        resets.to_csv(
            Path(results_root) / "relay_resets.csv",
            index=False,
        )

    @property
    def tripped_line_ids(self) -> set[int]:
        return set(self._tripped)
