"""Shared helpers for the full-method v3 controllers."""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np

from ..agents import ALPHA_GRID, DISTRICTS, SOC_CLASSES, DistrictObservation


SOC_URGENCY = {
    "critical": 1.00,
    "low": 0.70,
    "medium": 0.35,
    "high": 0.10,
}

_DEFAULT_THRESHOLD_PATH = Path(__file__).resolve().parent / "artifacts" / "per_district_thresholds.json"


def snap_alpha(value: float) -> float:
    return float(min(ALPHA_GRID, key=lambda a: abs(float(a) - float(value))))


def snap_opening(value: float) -> float:
    """V19D: an opening on the 10 % grid, nearest step with halves rounded up (0.35 -> 0.4), within [0, 1]."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"opening must be finite, got {value!r}")
    v = max(0.0, min(1.0, v))
    return round(math.floor(v * 10.0 + 0.5 + 1e-9) / 10.0, 10)


def soc_index(soc_class: str) -> int:
    return SOC_CLASSES.index(str(soc_class))


@lru_cache(maxsize=8)
def _load_threshold_file(path: str) -> dict[int, dict[str, float]]:
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    return {int(k): {str(kk): float(vv) for kk, vv in v.items()} for k, v in raw.items()}


def load_return_to_normal_thresholds(cfg: dict | None = None) -> dict[int, dict[str, float]]:
    """Load the v3 per-district normal envelope used by writing_evcar.

    The values are copied into this isolated engine so the controller can run
    without importing from the paper folder. An explicit cfg/env path can
    override the copy for controlled experiments.
    """
    cfg = cfg or {}
    path = (
        cfg.get("return_to_normal_thresholds_path")
        or cfg.get("per_district_thresholds_path")
        or os.environ.get("EVCAR_RETURN_TO_NORMAL_THRESHOLDS")
        or str(_DEFAULT_THRESHOLD_PATH)
    )
    return _load_threshold_file(str(path))


def normal_targets_for(district_id: int, cfg: dict | None = None) -> dict[str, float]:
    thresholds = load_return_to_normal_thresholds(cfg)
    return dict(thresholds[int(district_id)])


def return_to_normal_gaps(
    dobs: DistrictObservation,
    targets: dict[str, float] | None = None,
) -> dict[str, float]:
    targets = targets or normal_targets_for(dobs.district_id)
    # `nvd_abs` is retained as the public gap-field name for controller
    # compatibility.  New matched-profile threshold files identify their
    # reference explicitly as nvd_delta_reference.
    nvd_target = float(targets.get("nvd_delta_reference", targets["nvd_abs"]))
    return {
        "rconn": max(0.0, float(targets["rconn"]) - float(dobs.r_conn)),
        "uf": max(0.0, float(dobs.utilization_factor) - float(targets["uf"])),
        "tlr": max(0.0, float(dobs.line_loading) - float(targets["tlr"])),
        "nvd_abs": max(0.0, abs(float(dobs.voltage_deviation)) - nvd_target),
        "wt_h": max(0.0, float(dobs.mean_wait_h) - max(float(targets["wt_h"]), 0.05)),
    }


def normal_envelope_score(
    dobs: DistrictObservation,
    targets: dict[str, float] | None = None,
) -> float:
    gaps = return_to_normal_gaps(dobs, targets)
    return float(
        5.0 * gaps["rconn"]
        + 2.0 * gaps["uf"]
        + 2.0 * gaps["tlr"]
        + 8.0 * gaps["nvd_abs"]
        + 1.2 * gaps["wt_h"]
    )


def stress_score(dobs: DistrictObservation, targets: dict[str, float] | None = None) -> float:
    if targets is not None:
        return normal_envelope_score(dobs, targets) + (2.50 if dobs.outage_active else 0.0)
    return float(
        0.80 * max(0.0, dobs.queue_pressure)
        + 1.20 * max(0.0, dobs.utilization_factor - 0.85)
        + 1.20 * max(0.0, dobs.line_loading - 0.85)
        + 5.00 * max(0.0, dobs.voltage_deviation - 0.02)
        + 0.80 * max(0.0, 0.95 - dobs.r_conn)
        + (2.50 if dobs.outage_active else 0.0)
    )


def feasible_districts(
    *,
    origin_district: int,
    reachable_districts: Iterable[int],
    outage_districts: Iterable[int],
) -> list[int]:
    reachable = {int(d) for d in reachable_districts}
    outages = {int(d) for d in outage_districts}
    return [d for d in DISTRICTS if d in reachable and d not in outages]


def normalise_weights(weights: Iterable[float], fallback_live: Iterable[int]) -> tuple[float, ...]:
    arr = np.asarray(list(weights), dtype=float)
    arr[~np.isfinite(arr)] = 0.0
    arr = np.maximum(arr, 0.0)
    if float(arr.sum()) <= 1e-12:
        arr = np.zeros(6, dtype=float)
        live = [int(d) for d in fallback_live]
        if not live:
            live = list(DISTRICTS)
        for d in live:
            arr[d - 1] = 1.0 / float(len(live))
    else:
        arr = arr / float(arr.sum())
    return tuple(float(x) for x in arr)


def softmin_probabilities(costs: Iterable[float], live: Iterable[int], temperature: float = 2.0) -> tuple[float, ...]:
    costs_arr = np.asarray(list(costs), dtype=float)
    live_set = {int(d) for d in live}
    finite = np.asarray([np.isfinite(costs_arr[d - 1]) and d in live_set for d in DISTRICTS])
    weights = np.zeros(6, dtype=float)
    if finite.any():
        min_c = float(costs_arr[finite].min())
        for d in DISTRICTS:
            i = d - 1
            if finite[i]:
                exponent = -float(temperature) * (float(costs_arr[i]) - min_c)
                weights[i] = math.exp(max(-60.0, min(60.0, exponent)))
    return normalise_weights(weights, live_set)


def sample_from_probabilities(probs: Iterable[float], rng: np.random.Generator) -> tuple[int, float]:
    arr = np.asarray(list(probs), dtype=float)
    if arr.shape != (6,):
        raise ValueError("redistribution probability row must have length 6")
    total = float(arr.sum())
    if total <= 0.0:
        arr = np.asarray((1.0 / 6.0,) * 6, dtype=float)
    else:
        arr = arr / total
    draw = float(rng.random())
    idx = int(np.searchsorted(np.cumsum(arr), draw, side="right"))
    idx = min(max(idx, 0), 5)
    return int(DISTRICTS[idx]), draw


def alpha_vector_dict(alpha_vector: Iterable[float]) -> dict[str, float]:
    return {SOC_CLASSES[i]: float(v) for i, v in enumerate(alpha_vector)}
