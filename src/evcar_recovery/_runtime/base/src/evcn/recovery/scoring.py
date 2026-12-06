"""Read-only, baseline-explicit recovery and full-period scoring.

This module never launches a simulation, fills censored times, or assigns an
optimizer penalty. See RECOVERY_SCORING_CONTRACT_v18.md in the candidate root.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Iterable

import numpy as np
import pandas as pd


KEYS = ["district_id", "day_type", "time_bin"]
VALUES = ["uf", "wait_mean_min", "attempts", "served", "tlr", "nvd"]


@dataclass(frozen=True)
class ScoringConfig:
    bin_h: float = 0.5
    dwell_h: float = 24.0
    smooth_h: float = 6.0
    uf_floor: float = 0.05
    uf_recovery_band_pct: float = 40.0
    late_surge_pct: float = 100.0
    late_surge_check: bool = True
    excluded_districts: tuple[int, ...] = (1,)
    # Provisional joint-completeness tolerances, NOT a the tipping point study/2 joint rule.
    wait_tolerance_min: float = 2.0
    reliability_tolerance: float = 0.01
    tlr_limit: float = 0.89
    tlr_hard_limit: float = 1.0
    nvd_limit: float = 0.057
    min_attempt_fraction: float = 0.8
    min_service_fraction: float = 0.8
    min_attempts_per_bin: float = 1.0

    def __post_init__(self) -> None:
        positive = ("bin_h", "dwell_h", "smooth_h", "uf_floor", "uf_recovery_band_pct")
        for name in positive:
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("late_surge_pct", "wait_tolerance_min", "reliability_tolerance",
                     "tlr_limit", "tlr_hard_limit", "nvd_limit", "min_attempts_per_bin"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("min_attempt_fraction", "min_service_fraction", "reliability_tolerance"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("dwell_h", "smooth_h"):
            ratio = getattr(self, name) / self.bin_h
            if not math.isclose(ratio, round(ratio), abs_tol=1e-10):
                raise ValueError(f"{name} must be a whole number of bins")


def _validated_values(frame: pd.DataFrame, *, observed: bool) -> pd.DataFrame:
    required = KEYS + VALUES + (["time_h"] if observed else [])
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing scoring columns: {missing}")
    out = frame.copy(deep=True)
    if out[KEYS].isna().any().any():
        raise ValueError("Normal-matching keys cannot be missing")
    for col in VALUES + (["time_h"] if observed else []):
        out[col] = pd.to_numeric(out[col], errors="raise")
        if not np.isfinite(out[col].to_numpy(dtype=float)).all():
            raise ValueError(f"{col} must be finite; missing observations are not zeros")
    if (out[VALUES] < 0).any().any():
        raise ValueError("Scoring values must be nonnegative")
    if (out.served > out.attempts).any():
        raise ValueError("served cannot exceed attempted connections")
    if observed and not np.equal(out[["attempts", "served"]],
                                 np.floor(out[["attempts", "served"]])).all().all():
        raise ValueError("Observed attempts and served must be empirical integer counts")
    return out


def build_normal_profile(normal_panel: pd.DataFrame) -> pd.DataFrame:
    """Average explicitly supplied normal bins; caller selects warmup/seed scope.

    UF follows the inherited day-type/time/district mean profile. Other columns
    are NEW joint-score references. Counts are expected counts per bin, not
    summed counts across repeated days. No weekday/weekend labels are invented.
    """
    normal = _validated_values(normal_panel, observed=False)
    if normal.empty:
        raise ValueError("Normal panel is empty")
    return normal.groupby(KEYS, as_index=False, sort=True)[VALUES].mean()


def _first_window(mask: np.ndarray, start: int, n: int) -> int | None:
    for pos in range(start, len(mask) - n + 1):
        if bool(np.all(mask[pos:pos + n])):
            return pos
    return None


def _recovery_record(time: np.ndarray, start: int | None, restoration_h: float,
                     end_h: float, config: ScoringConfig, status: str) -> dict[str, Any]:
    t = None if start is None else float(time[start])
    return {
        "recovery_h": None if t is None else max(0.0, t - restoration_h),
        "censored": start is None,
        "window_start_h": t,
        "window_end_h": None if t is None else t + config.dwell_h,
        "available_post_restoration_h": max(0.0, end_h - restoration_h),
        "status": status,
    }


def score_uf_recovery(time_h: Iterable[float], twice_smoothed_pct: Iterable[float], *,
                      restoration_h: float, observation_end_h: float,
                      config: ScoringConfig | None = None) -> dict[str, Any]:
    """Apply the exact first-window and late-surge rules to an existing UF trace.

    This low-level function expects the ALREADY twice-smoothed trace. Absolute
    time inputs avoid mixing outage-relative and restoration-relative clocks.
    """
    cfg = config or ScoringConfig()
    time = np.asarray(list(time_h), dtype=float)
    values = np.asarray(list(twice_smoothed_pct), dtype=float)
    if not len(time) or len(time) != len(values):
        raise ValueError("UF time and value arrays must be nonempty and equally sized")
    if not np.isfinite(time).all() or not np.isfinite(values).all():
        raise ValueError("UF recovery cannot qualify missing or nonfinite bins")
    if (values < 0).any() or not np.allclose(np.diff(time), cfg.bin_h, atol=1e-9, rtol=0):
        raise ValueError("UF values must be nonnegative on a contiguous scoring grid")
    if not math.isclose(float(time[-1]) + cfg.bin_h, observation_end_h, abs_tol=1e-8):
        raise ValueError("observation_end_h must be the right edge of the final bin")
    n = round(cfg.dwell_h / cfg.bin_h)
    peak = int(np.argmax(values))
    first = _first_window(values < cfg.uf_recovery_band_pct, peak, n)
    p1 = _recovery_record(time, first, restoration_h, observation_end_h, cfg,
                          "right_censored" if first is None else "recovered_first_window")
    last_surge = None
    final = first
    if first is not None:
        later = np.flatnonzero(values[first + n:] > cfg.late_surge_pct)
        if len(later):
            last_surge = first + n + int(later[-1])
            final = _first_window(values < cfg.uf_recovery_band_pct, last_surge, n)
    p2 = _recovery_record(time, final, restoration_h, observation_end_h, cfg,
                          "right_censored_after_surge" if final is None and last_surge is not None
                          else "right_censored" if final is None
                          else "recovered_after_last_surge" if last_surge is not None
                          else "recovered_no_later_surge")
    p2["last_surge_h"] = None if last_surge is None else float(time[last_surge])
    return {"p1": p1, "p2": p2, "selected": p2 if cfg.late_surge_check else p1,
            "global_peak_h": float(time[peak])}


def score_recovery(panel: pd.DataFrame, normal_profile: pd.DataFrame, *,
                   outage_start_h: float, restoration_h: float, observation_end_h: float,
                   outaged_districts: Iterable[int] = (), config: ScoringConfig | None = None,
                   normal_provenance: str = "unspecified") -> dict[str, Any]:
    """Score an explicitly complete panel without imposing an optimizer penalty.

    Returns scalar ``metrics``, per-bin ``trace``, row-level ``matched_panel`` and
    a machine-readable ``contract``. Censored recovery values are Python None.
    No simulation data are read, changed or generated by this function.
    """
    cfg = config or ScoringConfig()
    clocks = (outage_start_h, restoration_h, observation_end_h)
    if not all(math.isfinite(x) for x in clocks):
        raise ValueError("Scoring clocks must be finite")
    if not outage_start_h <= restoration_h < observation_end_h:
        raise ValueError("Require onset <= restoration < observation end")
    width = (observation_end_h - outage_start_h) / cfg.bin_h
    if not math.isclose(width, round(width), abs_tol=1e-8):
        raise ValueError("Observation period must contain a whole number of bins")
    observed = _validated_values(panel, observed=True)
    normal = _validated_values(normal_profile, observed=False)
    if normal.duplicated(KEYS).any():
        raise ValueError("Normal profile must have unique district/day-type/time-bin keys")
    observed = observed[(observed.time_h >= outage_start_h)
                        & (observed.time_h < observation_end_h)
                        & (~observed.district_id.isin(cfg.excluded_districts))].copy()
    if observed.empty or observed.duplicated(["time_h", "district_id"]).any():
        raise ValueError("Observed panel is empty or has duplicate district/time bins")
    outaged = set(outaged_districts) - set(cfg.excluded_districts)
    districts = set(observed.district_id.unique())
    if not outaged <= districts:
        raise ValueError("Panel must include outage districts for joint post-restoration scoring")
    receiving = districts - outaged
    if not receiving:
        raise ValueError("At least one receiving district is required")
    times = outage_start_h + np.arange(round(width), dtype=float) * cfg.bin_h
    for district, block in observed.groupby("district_id", sort=False):
        got = np.sort(block.time_h.to_numpy(dtype=float))
        if len(got) != len(times) or not np.allclose(got, times, rtol=0, atol=1e-8):
            raise ValueError(f"District {district} does not have a complete contiguous panel")
    matched = observed.merge(normal[KEYS + VALUES], on=KEYS, how="left",
                             validate="many_to_one", suffixes=("", "_normal"), indicator=True)
    if not matched._merge.eq("both").all():
        raise ValueError("Missing matched-normal keys; no fallback profile is permitted")
    matched = matched.drop(columns="_merge").sort_values(["time_h", "district_id"])
    matched["is_receiving"] = matched.district_id.isin(receiving)
    matched["uf_relative_signed_pct"] = (
        100.0 * (matched.uf - matched.uf_normal) / matched.uf_normal.clip(lower=cfg.uf_floor)
    )
    matched["uf_excess_pct"] = matched.uf_relative_signed_pct.clip(lower=0)
    matched["uf_absolute_departure_pct"] = matched.uf_relative_signed_pct.abs()
    matched["wait_delta_min"] = matched.wait_mean_min - matched.wait_mean_min_normal
    matched["empirical_reliability"] = matched.served.div(matched.attempts.where(matched.attempts > 0))
    matched["normal_empirical_reliability"] = matched.served_normal.div(
        matched.attempts_normal.where(matched.attempts_normal > 0))
    matched["reliability_delta"] = matched.empirical_reliability - matched.normal_empirical_reliability
    rows = []
    for time, all_districts in matched.groupby("time_h", sort=True):
        r = all_districts[all_districts.is_receiving]
        attempts, served = float(r.attempts.sum()), float(r.served.sum())
        na, ns = float(r.attempts_normal.sum()), float(r.served_normal.sum())
        a, s = float(all_districts.attempts.sum()), float(all_districts.served.sum())
        a0, s0 = float(all_districts.attempts_normal.sum()), float(all_districts.served_normal.sum())
        quiet = all_districts.attempts.eq(0) & all_districts.attempts_normal.eq(0)
        reliability_ok = (all_districts.reliability_delta >= -cfg.reliability_tolerance) | quiet
        row = {
            "time_h": float(time), "uf_excess_pct": float(r.uf_excess_pct.max()),
            "utilization_departure_pct": float(r.uf_absolute_departure_pct.max()),
            "waiting_deterioration_min": max(0.0, float(r.wait_delta_min.max())),
            "attempts": attempts, "served": served, "normal_attempts": na, "normal_served": ns,
            "empirical_reliability": served / attempts if attempts else np.nan,
            "normal_empirical_reliability": ns / na if na else np.nan,
            "tlr_max": float(all_districts.tlr.max()),
            "nvd_max": float(all_districts.nvd.max()),
            "joint_uf_ok": bool((all_districts.uf_absolute_departure_pct < cfg.uf_recovery_band_pct).all()),
            "joint_wait_ok": bool((all_districts.wait_delta_min <= cfg.wait_tolerance_min).all()),
            "joint_reliability_ok": bool(reliability_ok.all()),
            "joint_tlr_ok": bool((all_districts.tlr <= cfg.tlr_limit).all()),
            "joint_tlr_hard_ok": bool((all_districts.tlr <= cfg.tlr_hard_limit).all()),
            "joint_nvd_ok": bool((all_districts.nvd <= cfg.nvd_limit).all()),
            "joint_attempt_ok": a >= max(cfg.min_attempts_per_bin, cfg.min_attempt_fraction * a0),
            "joint_service_ok": s >= cfg.min_service_fraction * s0,
            "joint_attempts": a, "joint_served": s, "joint_normal_attempts": a0,
            "joint_normal_served": s0,
        }
        row["joint_bin_complete"] = all(row[key] for key in (
            "joint_uf_ok", "joint_wait_ok", "joint_reliability_ok", "joint_tlr_ok",
            "joint_tlr_hard_ok", "joint_nvd_ok"))
        rows.append(row)
    trace = pd.DataFrame(rows)
    window = round(cfg.smooth_h / cfg.bin_h)
    trace["uf_smoothed_once_pct"] = trace.uf_excess_pct.rolling(window, center=True, min_periods=1).median().clip(lower=0)
    trace["uf_smoothed_twice_pct"] = trace.uf_smoothed_once_pct.rolling(window, center=True, min_periods=1).median().clip(lower=0)
    recovery = score_uf_recovery(trace.time_h, trace.uf_smoothed_twice_pct,
                                 restoration_h=restoration_h, observation_end_h=observation_end_h, config=cfg)
    post = trace.time_h >= restoration_h
    joint_mask = (post & trace.joint_bin_complete).to_numpy(dtype=bool)
    joint_start = _first_window(joint_mask, 0, round(cfg.dwell_h / cfg.bin_h))
    joint = _recovery_record(trace.time_h.to_numpy(), joint_start, restoration_h, observation_end_h,
                            cfg, "right_censored" if joint_start is None else "joint_recovered")
    attempts, served = float(trace.attempts.sum()), float(trace.served.sum())
    normal_attempts, normal_served = float(trace.normal_attempts.sum()), float(trace.normal_served.sum())
    reliability = served / attempts if attempts else None
    normal_reliability = normal_served / normal_attempts if normal_attempts else None
    selected = recovery["selected"]
    metrics: dict[str, Any] = {
        "utilization_departure_pct": float(trace.utilization_departure_pct.mean()),
        "utilization_departure_pct_hours": float(trace.utilization_departure_pct.sum() * cfg.bin_h),
        "utilization_excess_pct": float(trace.uf_excess_pct.mean()),
        "uf_peak_increase_pct": float(trace.uf_smoothed_once_pct.max()),
        "waiting_deterioration_min": float(trace.waiting_deterioration_min.mean()),
        "waiting_peak_deterioration_min": float(trace.waiting_deterioration_min.max()),
        "connection_reliability": reliability,
        "connection_unreliability": None if reliability is None else 1.0 - reliability,
        "normal_connection_reliability": normal_reliability,
        "connection_reliability_deterioration": None if reliability is None or normal_reliability is None
            else max(0.0, normal_reliability - reliability),
        "attempts": attempts, "served": served, "normal_attempts": normal_attempts,
        "normal_served": normal_served, "observation_duration_h": observation_end_h - outage_start_h,
        "available_post_restoration_h": observation_end_h - restoration_h,
        "T_UF_h": selected["recovery_h"], "T_UF_censored": selected["censored"],
        "T_UF_p1_h": recovery["p1"]["recovery_h"], "T_UF_p1_censored": recovery["p1"]["censored"],
        "T_UF_p2_h": recovery["p2"]["recovery_h"], "T_UF_p2_censored": recovery["p2"]["censored"],
        "T_joint_h": joint["recovery_h"], "T_joint_censored": joint["censored"],
        "joint_recovered": not joint["censored"],
        "joint_window_start_h": joint["window_start_h"], "joint_window_end_h": joint["window_end_h"],
        # Feasibility is evaluated over the registered evaluation window.
        # Request and service guards aggregate complete evidence rather than
        # rejecting valid quiet half-hours one bin at a time.
        "attempt_guard_passed": bool(
            trace.joint_attempts.sum()
            >= max(cfg.min_attempts_per_bin, cfg.min_attempt_fraction * trace.joint_normal_attempts.sum())
        ),
        "service_guard_passed": bool(
            trace.joint_served.sum()
            >= cfg.min_service_fraction * trace.joint_normal_served.sum()
        ),
        "tlr_safety_passed": bool(len(trace) and trace.tlr_max.max() <= cfg.tlr_limit),
        "tlr_hard_safety_passed": bool(
            len(trace) and trace.tlr_max.max() <= cfg.tlr_hard_limit
        ),
        "nvd_safety_passed": bool(len(trace) and trace.nvd_max.max() <= cfg.nvd_limit),
    }
    metrics["joint_constraints_passed"] = all(metrics[key] for key in (
        "attempt_guard_passed", "service_guard_passed", "tlr_safety_passed",
        "tlr_hard_safety_passed", "nvd_safety_passed"))
    metrics["joint_complete_through_observation_end"] = bool(
        joint_start is not None and trace.joint_bin_complete.iloc[joint_start:].all())
    return {"metrics": metrics, "trace": trace, "matched_panel": matched,
            "recovery": {**recovery, "joint": joint},
            "contract": {
                "version": "v18_recovery_scoring_1", "config": asdict(cfg),
                "normal_provenance": normal_provenance,
                "normal_matching_keys": KEYS.copy(), "receiving_districts": sorted(receiving),
                "joint_districts": sorted(districts), "outage_start_h": outage_start_h,
                "restoration_h": restoration_h, "observation_end_h": observation_end_h,
                "canonical_uf_parameters": (cfg.bin_h == 0.5 and cfg.dwell_h == 24.0
                    and cfg.smooth_h == 6.0 and cfg.uf_floor == 0.05
                    and cfg.uf_recovery_band_pct == 40.0 and cfg.late_surge_pct == 100.0),
                "joint_threshold_status": "provisional_explicit_configuration_not_a_published_rule",
                "reliability_source": "empirical_served_over_attempted_not_Erlang_B",
                "censoring": "None_with_explicit_flag_no_horizon_replacement",
            }}
