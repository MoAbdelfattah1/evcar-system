"""Versioned event schema for engine observability.

A "tick" event currently corresponds to one simulated *day* of output, with
per-time-bin metric arrays. The visualization frontend animates the bins
client-side at user-controlled speed.

Event types:
    "run_start"   - emitted once at the start of a run
    "tick"        - emitted at the end of each simulated day
    "run_end"     - emitted once when the run finishes
    "error"       - emitted if the engine raises before completion

All events carry:
    schema_version : int
    type           : str
    run_id         : str
    scenario_id    : str
    wall_time      : float (unix seconds)

`tick` event additional fields:
    day             : int (1-based)
    day_type        : "weekday" | "weekend"
    num_time_bins   : int
    time_step_min   : int
    bins            : list[dict]   # one per time_bin
        each: time_bin, hour_of_day, ev_load_mw, base_load_mw,
              total_load_mw, generation_capacity_mw, generation_headroom_mw,
              peak_line_tlr, max_nvd_delta, eevd, eevp, eevc, stranded
    districts       : list[dict]   # per (district_id, time_bin) summary
        each: district_id, time_bin, hour_of_day, ev_load_mw, base_load_mw,
              min_vm_pu, peak_line_tlr, n_def, n_strd
    stations        : list[dict] | None   # active charging stations summary
    soc_hist        : dict | None         # bucketed SOC histogram, day-end
    metrics_day     : dict                # day-aggregated headline metrics
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1
LOGGER = logging.getLogger(__name__)

# gridfix8 (check S42): JSON (RFC 8259, sections 3 and 6) has no NaN or infinity. dev44 to gridfix7 turned missing, NaN
# and +/-infinity into 0.0 (indistinguishable from a real zero) and invalid text into NaN (not JSON). Now every metric is
# either a finite number (real zeros kept) or JSON null; a null carries its reason in the row's "value_status" mapping
# ({field: "missing" | "nan" | "inf" | "invalid"}; an empty mapping means every value of the row is valid), and invalid
# input (text that is not a number) is also listed in the event's "diagnostics" and logged.
VALUE_STATUSES = ("ok", "missing", "nan", "inf", "invalid")


def _classify_float(x: Any) -> tuple[float | None, str]:
    """gridfix8 (check S42): (value, status). status 'ok' -> finite float (0.0 stays 0.0); otherwise value None and
    status 'missing' (None / pandas NA), 'nan', 'inf' (either sign) or 'invalid' (not convertible to a number)."""
    if x is None:
        return None, "missing"
    try:
        if pd.isna(x) and not isinstance(x, float):
            return None, "missing"
    except (TypeError, ValueError):
        pass
    if isinstance(x, (bool, np.bool_)):
        return float(x), "ok"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None, "invalid"
    if math.isnan(v):
        return None, "nan"
    if math.isinf(v):
        return None, "inf"
    return v, "ok"


def _safe_float(x: Any) -> float | None:
    """gridfix8 (check S42): finite float or None (JSON null); see _classify_float for the reason of a None."""
    return _classify_float(x)[0]


class _RowMetrics:
    """gridfix8 (check S42): collects the value status of every non-valid field of one payload row and the diagnostics of
    invalid inputs."""

    def __init__(self, row_label: str, diagnostics: list | None):
        self.status: dict[str, str] = {}
        self.row_label = row_label
        self.diagnostics = diagnostics

    def put(self, out: dict, name: str, raw: Any) -> None:
        value, status = _classify_float(raw)
        out[name] = value
        if status != "ok":
            self.status[name] = status
            if status == "invalid":
                detail = {"row": self.row_label, "field": name, "status": "invalid", "input": repr(raw)[:200]}
                LOGGER.warning("observability: invalid numeric input %s", detail)
                if self.diagnostics is not None:
                    self.diagnostics.append(detail)


def _safe_int(x: Any) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return 0


def build_run_start_event(*, run_id: str, scenario_id: str, config_data: dict) -> dict:
    sim = config_data.get("simulation", {})
    return {
        "schema_version": SCHEMA_VERSION,
        "type": "run_start",
        "run_id": run_id,
        "scenario_id": scenario_id,
        "wall_time": time.time(),
        "num_days": _safe_int(sim.get("num_days", 0)),
        "time_step_minutes": _safe_int(sim.get("time_step_minutes", 15)),
        "population_sample_size": _safe_int(config_data.get("population_sample_size", 0)),
        "outage_enabled": bool(config_data.get("outage", {}).get("enabled", False)),
    }


def build_run_end_event(*, run_id: str, scenario_id: str, status: str, output_paths: Optional[dict] = None) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "type": "run_end",
        "run_id": run_id,
        "scenario_id": scenario_id,
        "wall_time": time.time(),
        "status": status,
        "output_paths": output_paths or {},
    }


def build_error_event(*, run_id: str, scenario_id: str, error: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "type": "error",
        "run_id": run_id,
        "scenario_id": scenario_id,
        "wall_time": time.time(),
        "error": str(error)[:1000],
    }


def _system_bins(system_summary_day: pd.DataFrame, diagnostics: list | None = None) -> list[dict]:
    if system_summary_day is None or system_summary_day.empty:
        return []
    rows = []
    for _, r in system_summary_day.iterrows():
        # gridfix8 (check S42): a column that is absent is 'missing' (null), not a default 0.0
        out = {"time_bin": _safe_int(r.get("time_bin", 0))}
        rm = _RowMetrics(f"system bin {out['time_bin']}", diagnostics)
        for k_out, k_in in [("hour_of_day", "hour_of_day"), ("ev_load_mw", "system_ev_load_mw"),
                            ("base_load_mw", "system_base_load_mw"), ("total_load_mw", "system_total_load_mw"),
                            ("generation_capacity_mw", "generation_capacity_mw"),
                            ("generation_headroom_mw", "generation_headroom_mw"), ("peak_line_tlr", "peak_line_tlr"),
                            ("max_nvd_delta", "max_nvd_delta"), ("eevd", "system_eevd"), ("eevp", "system_eevp"),
                            ("eevc", "system_eevc"), ("stranded", "system_stranded")]:
            rm.put(out, k_out, r.get(k_in))
        out["value_status"] = rm.status
        rows.append(out)
    return rows


def _district_bins(merged_day: pd.DataFrame, diagnostics: list | None = None) -> list[dict]:
    if merged_day is None or merged_day.empty:
        return []
    rows = []
    cols = set(merged_day.columns)
    for _, r in merged_day.iterrows():
        out = {
            "district_id": _safe_int(r.get("district_id", 0)),
            "time_bin": _safe_int(r.get("time_bin", 0)),
        }
        # gridfix8 (check S42): absent state columns are null with status 'missing' (were a fabricated 0.0)
        rm = _RowMetrics(f"district {out['district_id']} bin {out['time_bin']}", diagnostics)
        for name in ("hour_of_day", "eevd", "eevp", "eevc", "stranded"):
            rm.put(out, name, r.get(name) if name in cols else None)
        for k_in, k_out in [
            ("min_vm_pu", "min_vm_pu"),
            ("peak_line_tlr", "peak_line_tlr"),
            ("nvd_delta", "nvd_delta"),
        ]:
            if k_in in cols:
                rm.put(out, k_out, r.get(k_in))
        for name in ("ev_load_mw", "uf", "r_conn_evt", "charging_attempts_evt", "charging_served_evt", "wt_h", "tlr"):
            if name in cols:
                rm.put(out, name, r.get(name))
        out["value_status"] = rm.status
        for name in ("power_flow_mode", "base_power_flow_mode"):
            if name in cols:
                out[name] = str(r.get(name))
        rows.append(out)
    return rows


def _soc_histogram(agents: Iterable[Any], n_buckets: int = 20, diagnostics: list | None = None) -> dict:
    """gridfix9 (check S54): the SOC histogram goes through the same finite-value classifier as every other live metric.
    Only finite SOC values in [0, 100] enter the buckets and min / max / mean (null when there is none); the others are
    counted by status in "value_status" ({"missing" | "nan" | "inf" | "invalid" | "out_of_range": count}) and reported
    once in the event's diagnostics (with up to five agent ids). gridfix8 converted every value with float(), so one
    NaN SOC made min / max / mean NaN and the event non-JSON."""
    socs: list[float] = []
    bad: dict[str, int] = {}
    examples: list = []
    for a in agents:
        value, status = _classify_float(getattr(a, "current_soc_percent", None))
        if status == "ok" and not (0.0 <= value <= 100.0):
            status = "out_of_range"
        if status != "ok":
            bad[status] = bad.get(status, 0) + 1
            if len(examples) < 5:
                examples.append(getattr(a, "agent_id", None))
            continue
        socs.append(float(value))
    if bad:
        detail = {"row": "soc_hist", "field": "current_soc_percent", "status_counts": dict(bad), "example_agent_ids": examples}
        LOGGER.warning("observability: invalid SOC values %s", detail)
        if diagnostics is not None:
            diagnostics.append(detail)
    edges = np.linspace(0.0, 100.0, n_buckets + 1)
    if not socs:
        return {"buckets": [], "min": None, "max": None, "mean": None, "n": 0, "value_status": dict(bad)}
    arr = np.asarray(socs)
    counts, _ = np.histogram(arr, bins=edges)
    return {
        "buckets": [
            {"low": float(edges[i]), "high": float(edges[i + 1]), "count": int(counts[i])}
            for i in range(n_buckets)
        ],
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "n": int(arr.size),
        "value_status": dict(bad),
    }


def build_tick_event(
    *,
    run_id: str,
    scenario_id: str,
    day: int,
    day_type: str,
    time_step_minutes: int,
    system_summary_day: Optional[pd.DataFrame],
    merged_day: Optional[pd.DataFrame],
    agents: Optional[Iterable[Any]] = None,
    deferred_events_today: Optional[list[dict]] = None,
    stranded_events_today: Optional[list[dict]] = None,
    outage_config: Optional[dict] = None,
) -> dict:
    diagnostics: list[dict] = []  # gridfix8 (check S42): invalid inputs and annotation failures, never silently dropped
    bins = _system_bins(system_summary_day, diagnostics) if system_summary_day is not None else []
    district_bins = _district_bins(merged_day, diagnostics) if merged_day is not None else []

    # Annotate per-(district, time_bin) outage flags so the dashboard can
    # render greying/lightning glyphs without re-parsing config client-side.
    # gridfix8 (check S42): dev44 to gridfix7 wrapped this in "except Exception: pass", so a malformed outage block
    # silently removed every flag. The block is now validated; a malformed block is reported in "diagnostics" (and
    # logged), outage_annotation_valid is False, and no flag is invented.
    outage_annotation_valid = True
    if outage_config:  # gridfix8 (S42): parsed whenever given (the event's outage block uses it), flagged only if enabled
        try:
            inj_day = int(outage_config.get("injection_day", 1))
            start_h = float(outage_config.get("outage_start_hour", 0.0))
            dur_h = float(outage_config.get("outage_duration_h", 0.0))
            districts = set(int(d) for d in (outage_config.get("outage_districts") or []))
            if not (math.isfinite(start_h) and math.isfinite(dur_h)):
                raise ValueError(f"non-finite outage start {start_h!r} or duration {dur_h!r}")
        except (TypeError, ValueError) as exc:
            outage_annotation_valid = False
            detail = {"row": "outage_config", "field": "outage", "status": "invalid", "input": f"{type(exc).__name__}: {exc}"[:200]}
            LOGGER.warning("observability: outage annotation skipped, %s", detail)
            diagnostics.append(detail)
        else:
            if outage_config.get("enabled") and dur_h > 0 and districts:
                start_abs = (inj_day - 1) * 24.0 + start_h
                end_abs = start_abs + dur_h
                for db in district_bins:
                    if db["hour_of_day"] is None:
                        continue  # no valid time for this row: no flag (its value_status says why)
                    if db["district_id"] in districts and (
                        start_abs <= (day - 1) * 24.0 + db["hour_of_day"] < end_abs
                    ):
                        db["in_outage"] = True

    metrics_day: dict[str, Any] = {}
    if bins:
        # gridfix8 (check S42): aggregates over the valid values only; null when no bin has a valid value
        ev = [b["ev_load_mw"] for b in bins if b["ev_load_mw"] is not None]
        tot = [b["total_load_mw"] for b in bins if b["total_load_mw"] is not None]
        metrics_day["peak_ev_mw"] = max(ev) if ev else None
        metrics_day["mean_ev_mw"] = (sum(ev) / len(ev)) if ev else None
        metrics_day["peak_total_mw"] = max(tot) if tot else None
        metrics_day["valid_bins_ev_load"] = len(ev)
    metrics_day["n_def_today"] = len(deferred_events_today or [])
    metrics_day["n_strd_today"] = len(stranded_events_today or [])
    return {
        "schema_version": SCHEMA_VERSION,
        "type": "tick",
        "run_id": run_id,
        "scenario_id": scenario_id,
        "wall_time": time.time(),
        "day": _safe_int(day),
        "day_type": str(day_type),
        "num_time_bins": len(bins),
        "time_step_min": _safe_int(time_step_minutes),
        "bins": bins,
        "districts": district_bins,
        "soc_hist": _soc_histogram(agents, diagnostics=diagnostics) if agents is not None else None,  # gridfix9 (S54)
        "metrics_day": metrics_day,
        "diagnostics": diagnostics,  # gridfix8 (check S42)
        "outage_annotation_valid": outage_annotation_valid,  # gridfix8 (check S42)
        "outage": _outage_summary(outage_config, outage_annotation_valid),
    }


def _outage_summary(outage_config: Optional[dict], valid: bool) -> dict:
    """gridfix8 (check S42): the event's outage block; a malformed block (diagnosed above) is reported as invalid
    instead of raising inside the emitter or being replaced by zeros."""
    if not outage_config:
        return {"enabled": False}
    if not valid:
        return {"enabled": bool(outage_config.get("enabled", False)), "valid": False}
    return {
        "enabled": bool(outage_config.get("enabled", False)),
        "valid": True,
        "injection_day": int(outage_config.get("injection_day", 0)),
        "start_hour": float(outage_config.get("outage_start_hour", 0.0)),
        "duration_h": float(outage_config.get("outage_duration_h", 0.0)),
        "districts": list(int(d) for d in (outage_config.get("outage_districts") or [])),
    }
