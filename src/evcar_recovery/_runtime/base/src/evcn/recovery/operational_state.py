"""Exact half-hour EVCAR activation state and same-seed boundaries."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class DistrictBoundary:
    uf_max: float
    wait_p95_max_min: float
    reliability_min: float
    uf_reference: float | None = None
    uf_multiplier: float = 1.40
    uf_absolute_max: float = 1.00
    tlr_max: float = 1.00
    nvd_delta_max: float = 0.057


def load_same_seed_boundaries(
    path: str | Path,
    seed: int,
    *,
    evaluation_mode: str = "per_bin",
    uf_reference_statistic: str = "p95",
) -> dict[int, DistrictBoundary]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    seed_payload = (payload.get("seeds") or {}).get(str(int(seed)))
    if not isinstance(seed_payload, dict):
        raise ValueError(f"no operational boundaries for dynamic seed {int(seed)}")
    if evaluation_mode == "rolling_distribution":
        rules = payload.get("rules") or {}
        rule_text = {
            key: str(rules.get(key, "")).lower()
            for key in ("uf_max", "wait_p95_max_min", "reliability_min")
        }
        percentile_rules = (
            "p95" in rule_text["uf_max"]
            and "p95" in rule_text["wait_p95_max_min"]
            and (
                "p5" in rule_text["reliability_min"]
                or "p05" in rule_text["reliability_min"]
            )
        )
        raw_keys = {"uf_p95_raw", "wait_p95_min_raw", "reliability_p05_raw"}
        percentile_rows = all(
            isinstance(seed_payload.get(f"D{district}"), dict)
            and raw_keys.issubset(seed_payload[f"D{district}"])
            for district in range(1, 7)
        )
        if not percentile_rules or not percentile_rows:
            raise ValueError(
                "rolling_distribution requires boundaries derived from normal "
                "UF P95, wait P95 and reliability P5 distributions; this file "
                "does not provide compatible rules and raw percentile evidence"
            )
    elif evaluation_mode == "evcar_recovery_contract":
        if uf_reference_statistic not in {"auto", "p95", "maximum"}:
            raise ValueError(
                "uf_reference_statistic must be 'auto', 'p95' or 'maximum'"
            )
    elif evaluation_mode != "per_bin":
        raise ValueError(
            "evaluation_mode must be 'per_bin', 'rolling_distribution' or "
            "'evcar_recovery_contract'"
        )
    result = {}
    for district in range(1, 7):
        row = seed_payload.get(f"D{district}")
        if not isinstance(row, dict):
            raise ValueError(f"seed {int(seed)} lacks D{district} operational boundary")
        if evaluation_mode == "evcar_recovery_contract":
            statistic = uf_reference_statistic
            if statistic == "auto":
                # The EVCAR study recovery compares the same pooled statistic on both
                # sides. ``auto`` therefore resolves to P95, never maximum.
                statistic = "p95"
            reference_key = "uf_normal_max_raw" if statistic == "maximum" else "uf_p95_raw"
            if reference_key not in row:
                raise ValueError(
                    f"seed {int(seed)} D{district} lacks unrounded {reference_key}"
                )
            reference = float(row[reference_key])
            if not math.isfinite(reference) or reference < 0.0:
                raise ValueError(
                    f"seed {int(seed)} D{district} has invalid {reference_key}"
                )
            result[district] = DistrictBoundary(
                uf_max=1.40 * reference,
                wait_p95_max_min=15.0,
                reliability_min=0.90,
                uf_reference=reference,
            )
        else:
            result[district] = DistrictBoundary(
                uf_max=float(row["uf_max"]),
                wait_p95_max_min=float(row["wait_p95_max_min"]),
                reliability_min=float(row["reliability_min"]),
            )
    return result


@dataclass
class RecoveryActivationStateMachine:
    """Control EVCAR from outage onset using exact closed half-hour bins.

    A transition observed at a bin's right edge applies to the next bin. This
    is the earliest causal transition because the bin aggregate is undefined
    until every request in that bin has reached a terminal outcome.
    """

    boundaries: Mapping[int, DistrictBoundary]
    outage_start_h: float
    restoration_h: float
    max_horizon_h: float
    bin_h: float = 0.5
    evaluation_mode: str = "per_bin"
    evaluation_window_bins: int = 48
    qualification_bins: int = 48
    off_monitor_bins: int = 48
    reactivation_bins: int = 1
    reliability_view: str = "raw"
    zero_demand_policy: str = "fail"
    monitored_districts: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    active: bool = False
    qualifying_run: int = 0
    off_monitor_run: int = 0
    reactivation_run: int = 0
    first_deactivation_h: float | None = None
    last_reactivation_h: float | None = None
    right_censored: bool = False
    recovery_confirmed: bool = False
    tau_return_h: float | None = None
    tau_confirm_h: float | None = None
    confirmation_window_start_h: float | None = None
    persistence_windows_evaluated: int = 0
    persistence_violation_windows: int = 0
    trace: list[dict] = field(default_factory=list)
    # V19 (point 4, section 53): the recovery rule. Used only with evaluation_mode
    # 'evcar_v19_recovery'; inert otherwise.
    evcar_v19_lines: dict | None = None
    evcar_v19_rule: dict | None = None
    evcar_v19_calendar: dict | None = None
    evcar_v19_confirmation_bins: int = 48
    evcar_v19_pass_streak: int = 0
    evcar_v19_streak_start_h: float | None = None
    evcar_v19_window_trace: list[dict] = field(default_factory=list)
    # V19C: item 4, the recovery reliability = free charger on arrival; item 3, the
    # gradual switch off after confirmed recovery. Both inert at their defaults (False), so V19B reproduces.
    evcar_v19c_reliability_on_arrival: bool = False
    evcar_v19c_release_enabled: bool = False
    evcar_v19c_release_step_h: float = 6.0
    evcar_v19c_release_factors: tuple = (0.6, 0.4, 0.2)
    evcar_v19c_release_start_h: float | None = None
    evcar_v19c_release_step: int = 0
    evcar_v19c_release_factor: float = 1.0
    evcar_v19c_release_trace: list[dict] = field(default_factory=list)
    _last_bin_start_h: float | None = None
    _evaluation_history: dict[int, list[dict[str, object]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.outage_start_h <= self.restoration_h < self.max_horizon_h:
            raise ValueError("require outage_start_h <= restoration_h < max_horizon_h")
        if (
            self.bin_h <= 0
            or self.evaluation_window_bins <= 0
            or self.qualification_bins <= 0
            or self.off_monitor_bins <= 0
            or self.reactivation_bins <= 0
        ):
            raise ValueError("state-machine bin and window sizes must be positive")
        if self.evaluation_mode not in {
            "per_bin", "rolling_distribution", "evcar_recovery_contract",
            "evcar_v19_recovery",
        }:
            raise ValueError(
                "evaluation_mode must be 'per_bin', 'rolling_distribution' or "
                "'evcar_recovery_contract'"
            )
        if self.reliability_view not in {"raw", "priority_aware"}:
            raise ValueError("reliability_view must be 'raw' or 'priority_aware'")
        if self.evaluation_mode == "evcar_v19_recovery":
            if not (self.evcar_v19_lines and self.evcar_v19_rule and self.evcar_v19_calendar):
                raise ValueError("evcar_v19_recovery needs the normal lines, the rule and the calendar")
            if int(self.evcar_v19_confirmation_bins) <= 0:
                raise ValueError("evcar_v19 confirmation streak must be positive")
        if self.zero_demand_policy not in {"fail", "pass"}:
            raise ValueError("zero_demand_policy must be 'fail' or 'pass'")
        missing = set(self.monitored_districts) - set(self.boundaries)
        if missing:
            raise ValueError(f"missing district boundaries: {sorted(missing)}")
        if math.isclose(self.outage_start_h, 0.0, abs_tol=1e-12):
            self.active = True

    @staticmethod
    def _percentile(values: list[float], quantile: float) -> float:
        """Return the default linear sample percentile used by pandas/numpy.

        Operational boundaries derived from normal P5/P95 values must be
        compared with the same statistic over an outage window.  Comparing a
        normal P95 boundary with every individual half-hour is a statistical
        mismatch and can reject the normal reference trajectory itself.
        """
        ordered = sorted(float(value) for value in values)
        if not ordered:
            raise ValueError("cannot evaluate a percentile of an empty sample")
        if len(ordered) == 1:
            return ordered[0]
        position = (len(ordered) - 1) * float(quantile)
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return ordered[lower]
        fraction = position - lower
        return ordered[lower] + fraction * (ordered[upper] - ordered[lower])

    def active_at(self, absolute_h: float) -> bool:
        value = float(absolute_h)
        if value < self.outage_start_h or value >= self.max_horizon_h:
            return False
        return bool(self.active or value == self.outage_start_h)

    def _qualifies(self, district_values: Mapping[int, Mapping[str, object]]) -> tuple[bool, list[int]]:
        failures = []
        for district in self.monitored_districts:
            row = district_values.get(int(district))
            boundary = self.boundaries[int(district)]
            if not isinstance(row, Mapping) or not bool(row.get("powered", True)):
                failures.append(int(district))
                continue
            try:
                uf = float(row["uf"])
                wait = float(row["wait_p95_min"])
                reliability = float(row["reliability"])
            except (KeyError, TypeError, ValueError):
                failures.append(int(district))
                continue
            if not all(math.isfinite(value) for value in (uf, wait, reliability)):
                failures.append(int(district))
                continue
            if not (
                uf <= boundary.uf_max
                and wait <= boundary.wait_p95_max_min
                and reliability >= boundary.reliability_min
            ):
                failures.append(int(district))
        return not failures, failures

    def _rolling_distribution_qualifies(
        self,
        district_values: Mapping[int, Mapping[str, object]],
    ) -> tuple[bool, bool, list[int], dict[int, dict[str, object]]]:
        """Compare a rolling outage window with percentile-derived boundaries.

        Returns ``(ready, qualifies, failing_districts, metrics)``.  A window
        is not eligible to qualify until it contains the configured number of
        causal closed bins.  Any unpowered, missing or non-finite observation
        makes that district fail rather than silently treating absent evidence
        as normal operation.
        """
        for district in self.monitored_districts:
            history = self._evaluation_history.setdefault(int(district), [])
            row = district_values.get(int(district))
            history.append(dict(row) if isinstance(row, Mapping) else {})
            if len(history) > self.evaluation_window_bins:
                del history[:-self.evaluation_window_bins]

        ready = all(
            len(self._evaluation_history[int(district)]) >= self.evaluation_window_bins
            for district in self.monitored_districts
        )
        if not ready:
            return False, False, [], {}

        failures: list[int] = []
        metrics: dict[int, dict[str, object]] = {}
        for district in self.monitored_districts:
            rows = self._evaluation_history[int(district)][-self.evaluation_window_bins :]
            reasons: list[str] = []
            powered = all(bool(row.get("powered", True)) for row in rows)
            try:
                uf_values = [float(row["uf"]) for row in rows]
                wait_values = [float(row["wait_p95_min"]) for row in rows]
                reliability_values = [float(row["reliability"]) for row in rows]
            except (KeyError, TypeError, ValueError):
                uf_values = []
                wait_values = []
                reliability_values = []

            finite = bool(uf_values and wait_values and reliability_values) and all(
                math.isfinite(value)
                for value in (*uf_values, *wait_values, *reliability_values)
            )
            if not powered:
                reasons.append("unpowered")
            if not finite:
                reasons.append("missing_or_nonfinite")
                uf_p95 = wait_p95 = reliability_p05 = math.nan
            else:
                uf_p95 = self._percentile(uf_values, 0.95)
                wait_p95 = self._percentile(wait_values, 0.95)
                reliability_p05 = self._percentile(reliability_values, 0.05)
                boundary = self.boundaries[int(district)]
                if uf_p95 > boundary.uf_max:
                    reasons.append("uf_p95")
                if wait_p95 > boundary.wait_p95_max_min:
                    reasons.append("wait_p95")
                if reliability_p05 < boundary.reliability_min:
                    reasons.append("reliability_p05")

            metrics[int(district)] = {
                "uf_p95": uf_p95,
                "wait_p95_min": wait_p95,
                "reliability_p05": reliability_p05,
                "unpowered_bins": sum(not bool(row.get("powered", True)) for row in rows),
                "reasons": reasons,
            }
            if reasons:
                failures.append(int(district))
        return True, not failures, failures, metrics

    def _evcar_contract_qualifies(
        self,
        district_values: Mapping[int, Mapping[str, object]],
    ) -> tuple[bool, bool, list[int], dict[int, dict[str, object]]]:
        """Evaluate the agreed rolling 24-hour the EVCAR study recovery contract.

        Utilisation is compared as a district-level P95 over the complete
        window against 1.40 times the district's normal P95. The separate
        physical capacity guard remains strict in every bin: UF must stay
        below 1.00. Electrical feasibility must also hold in every closed bin.
        Reliability and physical waiting are pooled across the complete window
        by the causal monitor and supplied on the newest row. A zero-demand
        window is explicit and follows the configured, auditable policy.
        """
        for district in self.monitored_districts:
            history = self._evaluation_history.setdefault(int(district), [])
            row = district_values.get(int(district))
            history.append(dict(row) if isinstance(row, Mapping) else {})
            if len(history) > self.evaluation_window_bins:
                del history[:-self.evaluation_window_bins]

        ready = all(
            len(self._evaluation_history[int(district)]) >= self.evaluation_window_bins
            for district in self.monitored_districts
        )
        if not ready:
            return False, False, [], {}

        reliability_key = (
            "window_reliability_raw"
            if self.reliability_view == "raw"
            else "window_reliability_priority_aware"
        )
        failures: list[int] = []
        metrics: dict[int, dict[str, object]] = {}
        # Chronological timestamps are accumulated in hours and converted to
        # minutes for this check.  Half-hour arithmetic can therefore produce
        # 15.00000012 for an exact 15-minute observation.  Keep the scientific
        # boundary exact while absorbing only sub-micro-minute roundoff.
        wait_roundoff_min = 5e-7
        for district in self.monitored_districts:
            rows = self._evaluation_history[int(district)][-self.evaluation_window_bins :]
            latest = rows[-1]
            boundary = self.boundaries[int(district)]
            reasons: list[str] = []

            uf_values: list[float] = []
            tlr_values: list[float] = []
            nvd_values: list[float] = []
            powered_bins = 0
            valid_pf_bins = 0
            try:
                for row in rows:
                    uf_values.append(float(row["uf"]))
                    tlr_values.append(float(row["tlr"]))
                    nvd_values.append(float(row["nvd_delta"]))
                    powered_bins += int(bool(row.get("powered", True)))
                    valid_pf_bins += int(bool(row["power_flow_valid"]))
            except (KeyError, TypeError, ValueError):
                reasons.append("missing_bin_metric")

            finite = bool(uf_values and tlr_values and nvd_values) and all(
                math.isfinite(value)
                for value in (*uf_values, *tlr_values, *nvd_values)
            )
            if not finite and "missing_bin_metric" not in reasons:
                reasons.append("nonfinite_bin_metric")
            if powered_bins != self.evaluation_window_bins:
                reasons.append("unpowered_bin")
            if valid_pf_bins != self.evaluation_window_bins:
                reasons.append("invalid_power_flow")

            relative_uf_limit = float(boundary.uf_max)
            uf_p95_observed = math.nan
            if finite:
                uf_p95_observed = self._percentile(uf_values, 0.95)
                if uf_p95_observed > relative_uf_limit + 1e-12:
                    reasons.append("uf_p95_relative_limit")
                if any(value >= float(boundary.uf_absolute_max) - 1e-12 for value in uf_values):
                    reasons.append("uf_absolute_limit")
                if any(value > float(boundary.tlr_max) + 1e-12 for value in tlr_values):
                    reasons.append("tlr_limit")
                if any(value > float(boundary.nvd_delta_max) + 1e-12 for value in nvd_values):
                    reasons.append("nvd_delta_limit")

            attempts = int(latest.get("window_public_intentions", 0) or 0)
            no_demand = bool(latest.get("window_no_demand", attempts == 0))
            reliability = latest.get(reliability_key)
            wait_p95 = latest.get("window_physical_wait_p95_min")
            if attempts == 0 or no_demand:
                if self.zero_demand_policy == "fail":
                    reasons.append("no_demand")
                reliability_value = math.nan
                try:
                    wait_value = float(wait_p95)
                except (TypeError, ValueError):
                    wait_value = math.nan
                # Physical waiting belongs to the station/district where it
                # occurred. A cross-district retry can therefore leave a wait
                # observation in a district whose end-to-end intention is
                # attributed elsewhere. Never hide that experienced wait just
                # because the reliability denominator is ``no_demand`` there.
                if math.isfinite(wait_value) and wait_value > float(
                    boundary.wait_p95_max_min
                ) + wait_roundoff_min:
                    reasons.append("physical_wait_p95")
            else:
                try:
                    reliability_value = float(reliability)
                    wait_value = float(wait_p95)
                except (TypeError, ValueError):
                    reliability_value = wait_value = math.nan
                if not math.isfinite(reliability_value):
                    reasons.append("missing_window_reliability")
                elif reliability_value < float(boundary.reliability_min) - 1e-12:
                    reasons.append(f"reliability_{self.reliability_view}")
                if not math.isfinite(wait_value):
                    reasons.append("missing_window_physical_wait")
                elif wait_value > float(
                    boundary.wait_p95_max_min
                ) + wait_roundoff_min:
                    reasons.append("physical_wait_p95")

            metrics[int(district)] = {
                "window_start_h": float(rows[0].get("bin_start_h", math.nan)),
                "window_end_h": float(latest.get("bin_end_h", math.nan)),
                "uf_reference": boundary.uf_reference,
                "uf_relative_limit": relative_uf_limit,
                "uf_p95_observed": uf_p95_observed,
                "uf_absolute_limit_strict": float(boundary.uf_absolute_max),
                "uf_max_observed": max(uf_values, default=math.nan),
                "tlr_max_observed": max(tlr_values, default=math.nan),
                "nvd_delta_max_observed": max(nvd_values, default=math.nan),
                "valid_power_flow_bins": int(valid_pf_bins),
                "powered_bins": int(powered_bins),
                "public_intentions": attempts,
                "no_demand": no_demand,
                "reliability_view": self.reliability_view,
                "reliability": reliability_value,
                "physical_wait_p95_min": wait_value,
                "reasons": reasons,
            }
            if reasons:
                failures.append(int(district))
        return True, not failures, failures, metrics

    def _evcar_v19_qualifies(
        self,
        district_values: Mapping[int, Mapping[str, object]],
    ) -> tuple[bool, bool, list[int], dict[int, dict[str, object]]]:
        """V19 (point 4, section 53): the rolling 24 h window rule, all districts together.

        Half hour values (UF, TLR, NVD delta, powered, power flow valid) come from the closed bins of the window;
        the pooled window values (attempt wait P95, waits over 30 min including the drive on, reliability by final
        district, attempts and terminal intentions) are computed by the causal monitor and carried on the newest row
        under 'evcar_v19_window'. The limits come from the normal lines (district, day type of the window).
        """
        from evcn.recovery import evcar_v19 as _v19
        for district in self.monitored_districts:
            history = self._evaluation_history.setdefault(int(district), [])
            row = district_values.get(int(district))
            history.append(dict(row) if isinstance(row, Mapping) else {})
            if len(history) > self.evaluation_window_bins:
                del history[:-self.evaluation_window_bins]
        ready = all(
            len(self._evaluation_history[int(district)]) >= self.evaluation_window_bins
            for district in self.monitored_districts
        )
        if not ready:
            return False, False, [], {}
        failures: list[int] = []
        metrics: dict[int, dict[str, object]] = {}
        for district in self.monitored_districts:
            rows = self._evaluation_history[int(district)][-self.evaluation_window_bins:]
            latest = rows[-1]
            window_start = float(rows[0].get("bin_start_h", math.nan))
            day_type = _v19.window_day_type(
                window_start, window_h=self.evaluation_window_bins * self.bin_h, bin_h=self.bin_h,
                calendar=self.evcar_v19_calendar)
            limits = (_v19.window_limits(self.evcar_v19_lines, int(district), day_type, self.evcar_v19_rule, on_arrival=True)
                      if self.evcar_v19c_reliability_on_arrival else
                      _v19.window_limits(self.evcar_v19_lines, int(district), day_type, self.evcar_v19_rule))
            pooled = dict(latest.get("evcar_v19_window") or {})
            try:
                uf_values = [float(row["uf"]) for row in rows]
                tlr_values = [float(row["tlr"]) for row in rows]
                nvd_values = [float(row["nvd_delta"]) for row in rows]
            except (KeyError, TypeError, ValueError):
                uf_values, tlr_values, nvd_values = [], [math.nan], [math.nan]
            m = {
                "uf_values": uf_values,
                "uf_p95": (_v19.percentile(uf_values, 0.95) if uf_values else math.nan),
                "tlr_max": max(tlr_values) if tlr_values else math.nan,
                "nvd_delta_max": max(nvd_values) if nvd_values else math.nan,
                "all_powered": all(bool(row.get("powered", False)) for row in rows),
                "all_power_flow_valid": all(bool(row.get("power_flow_valid", False)) for row in rows),
                "attempts": int(pooled.get("attempts", 0)),
                "terminal_intentions": int(pooled.get("terminal_intentions", 0)),
                "reliability": pooled.get("reliability"),
                "wait_a_p95_min": pooled.get("wait_a_p95_min"),
                "long_waits": int(pooled.get("long_waits", 0)),
            }
            if self.evcar_v19c_reliability_on_arrival:
                # V19C item 4: the on arrival share (the old 'served in the end' value stays reported, not tested)
                m["arrivals"] = int(pooled.get("arrivals", 0))
                m["reliability_on_arrival"] = pooled.get("reliability_on_arrival")
                reasons = _v19.evaluate_window(m, limits, self.evcar_v19_rule, reliability_on_arrival=True)
            else:
                reasons = _v19.evaluate_window(m, limits, self.evcar_v19_rule)
            out = {k: v for k, v in m.items() if k != "uf_values"}
            out.update(window_start_h=window_start, day_type=day_type, reasons=reasons,
                       sent_to_home_or_work=int(pooled.get("sent_to_home_or_work", 0)),
                       **{f"limit_{k}": v for k, v in limits.items()})
            metrics[int(district)] = out
            if reasons:
                failures.append(int(district))
        return True, not failures, failures, metrics

    def observe_closed_bin(
        self,
        bin_start_h: float,
        district_values: Mapping[int, Mapping[str, object]],
    ) -> dict:
        start = float(bin_start_h)
        end = start + self.bin_h
        if self._last_bin_start_h is not None and not math.isclose(
            start, self._last_bin_start_h + self.bin_h, abs_tol=1e-9
        ):
            raise ValueError("activation bins must be contiguous and chronological")
        self._last_bin_start_h = start

        transition = None
        qualifies = False
        evaluation_ready = True
        evaluation_metrics: dict[int, dict[str, object]] = {}
        failures: list[int] = []
        if end <= self.outage_start_h:
            self.active = math.isclose(end, self.outage_start_h, abs_tol=1e-9)
            if self.active:
                transition = "activated_at_outage_onset"
        elif start < self.restoration_h:
            if not self.active:
                transition = "activated_at_outage_onset"
            self.active = True
            self.qualifying_run = 0
            self.off_monitor_run = 0
            self.reactivation_run = 0
        elif start < self.max_horizon_h:
            if self.evaluation_mode == "evcar_v19_recovery":
                evaluation_ready, qualifies, failures, evaluation_metrics = (
                    self._evcar_v19_qualifies(district_values)
                )
                if evaluation_ready:
                    window_start = end - self.evaluation_window_bins * self.bin_h
                    self.evcar_v19_window_trace.append({
                        "window_start_h": float(window_start), "window_end_h": float(end),
                        "passes": bool(qualifies), "failing_districts": list(failures),
                    })
                    if qualifies:
                        if self.evcar_v19_pass_streak == 0:
                            self.evcar_v19_streak_start_h = float(window_start)
                        self.evcar_v19_pass_streak += 1
                    else:
                        self.evcar_v19_pass_streak = 0
                        self.evcar_v19_streak_start_h = None
                if self.recovery_confirmed:
                    self.active = False
                    if self.evcar_v19c_release_enabled and self.evcar_v19c_release_start_h is not None:
                        from evcn.recovery import evcar_v19 as _v19
                        # V19C item 3: the gradual switch off (steps of step_h, factors f); off after the last step
                        _step, _f = _v19.release_state(end - float(self.evcar_v19c_release_start_h),
                                                       step_h=float(self.evcar_v19c_release_step_h),
                                                       factors=list(self.evcar_v19c_release_factors))
                        if _step > 0:
                            self.active = True
                            if _step != self.evcar_v19c_release_step:
                                transition = f"evcar_v19c_release_step_{_step}_f_{_f:g}"
                        elif self.first_deactivation_h is None:
                            self.first_deactivation_h = end
                            transition = "evcar_v19c_release_completed_switch_off"
                        if _step != self.evcar_v19c_release_step or (_step == 0 and transition):
                            self.evcar_v19c_release_trace.append({"bin_end_h": float(end), "step": int(_step),
                                                              "factor": float(_f), "transition": transition or ""})
                        self.evcar_v19c_release_step = int(_step)
                        self.evcar_v19c_release_factor = float(_f) if _step > 0 else 0.0
                    if evaluation_ready:
                        self.persistence_windows_evaluated += 1
                        if not qualifies:
                            self.persistence_violation_windows += 1
                            transition = (transition + ";" if transition else "") + "post_confirmation_relapse_observed"
                elif (evaluation_ready and self.evcar_v19_pass_streak >= int(self.evcar_v19_confirmation_bins)
                      and self.evcar_v19c_release_enabled):
                    # V19C item 3: confirmed recovery starts the gradual switch off; EVCAR stays on with f = factors[0]
                    from evcn.recovery import evcar_v19 as _v19
                    self.recovery_confirmed = True
                    self.confirmation_window_start_h = self.evcar_v19_streak_start_h
                    self.tau_return_h = float(self.evcar_v19_streak_start_h) - self.restoration_h
                    self.tau_confirm_h = end - self.restoration_h
                    self.evcar_v19c_release_start_h = end
                    _step, _f = _v19.release_state(0.0, step_h=float(self.evcar_v19c_release_step_h),
                                                   factors=list(self.evcar_v19c_release_factors))
                    self.evcar_v19c_release_step = int(_step)
                    self.evcar_v19c_release_factor = float(_f) if _step > 0 else 0.0
                    self.active = _step > 0
                    if not self.active:
                        self.first_deactivation_h = end
                    transition = f"evcar_v19_recovery_confirmed_24h_passing_streak;evcar_v19c_release_step_{_step}_f_{_f:g}"
                    self.evcar_v19c_release_trace.append({"bin_end_h": float(end), "step": int(_step), "factor": float(_f),
                                                      "transition": transition})
                elif evaluation_ready and self.evcar_v19_pass_streak >= int(self.evcar_v19_confirmation_bins):
                    # Confirmed recovery (section 53, point 2d): 24 h of continuously passing window starts.
                    # EVCAR is withdrawn immediately and permanently at this closed bin.
                    self.active = False
                    self.recovery_confirmed = True
                    self.first_deactivation_h = end
                    self.confirmation_window_start_h = self.evcar_v19_streak_start_h
                    self.tau_return_h = float(self.evcar_v19_streak_start_h) - self.restoration_h
                    self.tau_confirm_h = end - self.restoration_h
                    transition = "evcar_v19_recovery_confirmed_24h_passing_streak"
                else:
                    self.active = True
            elif self.evaluation_mode == "evcar_recovery_contract":
                evaluation_ready, qualifies, failures, evaluation_metrics = (
                    self._evcar_contract_qualifies(district_values)
                )
                if self.recovery_confirmed:
                    self.active = False
                    if evaluation_ready:
                        self.persistence_windows_evaluated += 1
                        if not qualifies:
                            self.persistence_violation_windows += 1
                            transition = "post_confirmation_relapse_observed"
                elif evaluation_ready and qualifies:
                    self.active = False
                    self.recovery_confirmed = True
                    self.first_deactivation_h = end
                    self.confirmation_window_start_h = end - (
                        self.evaluation_window_bins * self.bin_h
                    )
                    self.tau_return_h = self.confirmation_window_start_h - self.restoration_h
                    self.tau_confirm_h = end - self.restoration_h
                    transition = "recovery_confirmed_permanent_withdrawal"
                else:
                    self.active = True
            elif self.evaluation_mode == "rolling_distribution":
                evaluation_ready, qualifies, failures, evaluation_metrics = (
                    self._rolling_distribution_qualifies(district_values)
                )
            else:
                qualifies, failures = self._qualifies(district_values)
            if self.evaluation_mode in {"evcar_recovery_contract", "evcar_v19_recovery"}:
                pass
            elif self.active:
                self.qualifying_run = (
                    self.qualifying_run + 1 if evaluation_ready and qualifies else 0
                )
                if self.qualifying_run >= self.qualification_bins:
                    self.active = False
                    self.off_monitor_run = 0
                    self.reactivation_run = 0
                    if self.first_deactivation_h is None:
                        self.first_deactivation_h = end
                    transition = (
                        "deactivated_after_rolling_distribution_qualification"
                        if self.evaluation_mode == "rolling_distribution"
                        else "deactivated_after_48_qualifying_bins"
                    )
            elif evaluation_ready and qualifies:
                self.off_monitor_run += 1
                self.reactivation_run = 0
                transition = (
                    "off_monitor_completed"
                    if self.off_monitor_run == self.off_monitor_bins
                    else None
                )
            elif evaluation_ready:
                self.off_monitor_run = 0
                self.reactivation_run += 1
                if self.reactivation_run >= self.reactivation_bins:
                    self.active = True
                    self.qualifying_run = 0
                    self.reactivation_run = 0
                    self.last_reactivation_h = end
                    transition = "reactivated_after_persistent_late_violation"

        if end >= self.max_horizon_h and not self.recovery_confirmed and self.active:
            self.right_censored = True
            transition = transition or "right_censored_at_max_horizon"

        record = {
            "bin_start_h": start,
            "bin_end_h": end,
            "active_for_next_bin": bool(self.active and end < self.max_horizon_h),
            "qualifies": bool(qualifies),
            "evaluation_mode": self.evaluation_mode,
            "evaluation_ready": bool(evaluation_ready),
            "evaluation_window_bins": int(self.evaluation_window_bins),
            "evaluation_metrics_json": json.dumps(evaluation_metrics, sort_keys=True),
            "failing_districts": ";".join(str(value) for value in failures),
            "qualifying_run_bins": int(self.qualifying_run),
            "off_monitor_run_bins": int(self.off_monitor_run),
            "reactivation_run_bins": int(self.reactivation_run),
            "transition": transition or "",
            "right_censored": bool(self.right_censored),
            "recovery_confirmed": bool(self.recovery_confirmed),
            "tau_return_h": self.tau_return_h,
            "tau_confirm_h": self.tau_confirm_h,
            "confirmation_window_start_h": self.confirmation_window_start_h,
            "persistence_windows_evaluated": int(self.persistence_windows_evaluated),
            "persistence_violation_windows": int(self.persistence_violation_windows),
        }
        if self.evaluation_mode == "evcar_v19_recovery":
            record["evcar_v19_pass_streak_bins"] = int(self.evcar_v19_pass_streak)
            record["evcar_v19_streak_start_h"] = self.evcar_v19_streak_start_h
            if self.evcar_v19c_release_enabled:
                record["evcar_v19c_release_step"] = int(self.evcar_v19c_release_step)
                record["evcar_v19c_release_factor"] = float(self.evcar_v19c_release_factor)
        self.trace.append(record)
        return record

    def snapshot(self) -> dict:
        horizon_closed = (
            self._last_bin_start_h is not None
            and self._last_bin_start_h + self.bin_h
            >= self.max_horizon_h - 1e-9
        )
        control_active = bool(self.active and not horizon_closed)
        out = {
            "evcar_active": control_active,
            "recovery_window_open": control_active,
            "qualifying_run_bins": int(self.qualifying_run),
            "off_monitor_run_bins": int(self.off_monitor_run),
            "reactivation_run_bins": int(self.reactivation_run),
            "reactivation_bins_required": int(self.reactivation_bins),
            "first_deactivation_h": self.first_deactivation_h,
            "last_reactivation_h": self.last_reactivation_h,
            "right_censored": bool(self.right_censored),
            "recovery_confirmed": bool(self.recovery_confirmed),
            "tau_return_h": self.tau_return_h,
            "tau_confirm_h": self.tau_confirm_h,
            "confirmation_window_start_h": self.confirmation_window_start_h,
            "persistence_windows_evaluated": int(self.persistence_windows_evaluated),
            "persistence_violation_windows": int(self.persistence_violation_windows),
            "reliability_view": self.reliability_view,
            "zero_demand_policy": self.zero_demand_policy,
            "runtime_application_resolution": "exact_closed_half_hour_bin",
            "evaluation_mode": self.evaluation_mode,
            "evaluation_window_bins": int(self.evaluation_window_bins),
            "monitored_districts": list(self.monitored_districts),
            "boundaries": {
                str(district): asdict(self.boundaries[district])
                for district in self.monitored_districts
            },
        }
        if self.evcar_v19c_release_enabled:
            # V19C item 3: the release step and factor the agents read (1.0 = no release running)
            out["evcar_v19c_release_step"] = int(self.evcar_v19c_release_step) if control_active else 0
            out["evcar_v19c_release_factor"] = (float(self.evcar_v19c_release_factor)
                                            if (control_active and self.evcar_v19c_release_step > 0) else 1.0)
            out["evcar_v19c_release_start_h"] = self.evcar_v19c_release_start_h
        return out
