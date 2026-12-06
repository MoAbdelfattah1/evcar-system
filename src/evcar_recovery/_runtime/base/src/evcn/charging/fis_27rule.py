from __future__ import annotations

import copy
import json
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import numpy as np

from evcn.config import load_config, project_root, resolve_path

def _fis_config() -> dict:
    # gridfix8 (check S48): the run's effective rule set (evcn.config_effective), not an unkeyed process cache
    from evcn import config_effective as _cfg_eff
    return _cfg_eff.block("fis_rules")["fis_27rule"]

# dev41-F1 (switch, default = published): a scenario may override parts of the 27-rule system
# (membership parameters, output centres; gridfix7 S18: not the cost normalisation) through `fis_27rule_override`, for
# sensitivity analysis of these uncalibrated design parameters (ten Broeke et al. 2016,
# doi:10.18564/jasss.2857). Without the key, the published config/fis_rules.yaml is used unchanged.
_SCENARIO_OVERRIDE: dict | None = None


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        out[key] = _deep_merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else copy.deepcopy(value)
    return out


def _validate_override(override: dict) -> None:
    base = _fis_config()
    if "cost_normalization" in override:
        # gridfix7 (check S18): the decisions normalise the public tariff with charging_parameters.public_cost_normalization
        # (agent_day._normalize_public_cost) and pass the normalised value in; this key reached no decision, so it is refused
        raise ValueError("fis_27rule_override.cost_normalization has no effect on decisions and is refused (gridfix7, S18); "
                         "use charging_parameters.public_cost_normalization")
    allowed = {"membership_functions", "output_centers"}
    unknown = set(override) - allowed
    if unknown:
        raise ValueError(f"fis_27rule_override: unsupported keys {sorted(unknown)} (allowed: {sorted(allowed)})")
    for var, terms in (override.get("membership_functions") or {}).items():
        if var not in base["membership_functions"]:
            raise ValueError(f"fis_27rule_override: unknown input {var!r}")
        for term, params in terms.items():
            if term not in base["membership_functions"][var]:
                raise ValueError(f"fis_27rule_override: unknown term {var}.{term}")
            if isinstance(params, dict):
                if set(params) - {"a", "b", "c"}:
                    raise ValueError(f"fis_27rule_override: {var}.{term} accepts only a, b, c")
                if "a" in params and float(params["a"]) <= 0.0:
                    raise ValueError(f"fis_27rule_override: {var}.{term}.a must be positive")
    for name, centre in (override.get("output_centers") or {}).items():
        if name not in base["output_centers"] or not 0.0 <= float(centre) <= 1.0:
            raise ValueError(f"fis_27rule_override: output centre {name!r} unknown or outside [0, 1]")


def set_scenario_override(override: dict | None) -> None:
    """Install (or clear, with None) the per-run fis_27rule override; called once by master at run start."""
    global _SCENARIO_OVERRIDE
    if override:
        _validate_override(override)
    _SCENARIO_OVERRIDE = copy.deepcopy(override) if override else None
    _active_config_keyed.cache_clear()


def _active_config() -> dict:
    """The 27-rule system of the run: the effective fis_rules block with the scenario's fis_27rule_override (dev41-F1;
    production runs use it and it takes effect, unchanged). gridfix8 (S48): cached by the rule set key and the override."""
    from evcn import config_effective as _cfg_eff
    return _active_config_keyed(_cfg_eff.active_key(), json.dumps(_SCENARIO_OVERRIDE, sort_keys=True, default=str))


@lru_cache(maxsize=8)
def _active_config_keyed(_rules_key: str, _override_json: str) -> dict:
    base = _fis_config()
    return base if not _SCENARIO_OVERRIDE else _deep_merge(base, _SCENARIO_OVERRIDE)


_active_config.cache_clear = _active_config_keyed.cache_clear

def charging_probability_27rule(
    soc_fraction: float,
    parking_duration_h: float,
    normalized_cost: float,
) -> float:
    cfg = _active_config()
    clipped_soc = min(1.0, max(0.0, float(soc_fraction)))
    clipped_duration = max(0.25, float(parking_duration_h))
    clipped_cost = min(1.0, max(0.0, float(normalized_cost)))

    # Candidate C is an isolated audit option, not an empirical calibration or a
    # selected publication default.  Its 21x21x21 table is the exact monotone
    # least-squares projection documented in CANDIDATE_C_OPTION.md.  Trilinear
    # interpolation preserves every coordinate order inequality.  Scenario FIS
    # overrides retain the original Mamdani calculation below so that the
    # pre-existing sensitivity mechanism remains effective rather than being
    # silently ignored by a fixed table.
    if _SCENARIO_OVERRIDE is None:
        probability = _candidate_c_interpolate(clipped_soc, clipped_duration, clipped_cost)
        if clipped_soc <= 0.10:
            probability = max(probability, 0.81)
        elif clipped_soc >= 0.90:
            probability = min(probability, 0.19)
        return min(1.0, max(0.0, float(probability)))

    return _mamdani_probability(cfg, clipped_soc, clipped_duration, clipped_cost)


@lru_cache(maxsize=1)
def _candidate_c_table() -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Load the small projection as immutable Python data for the hot path.

    Candidate C's first implementation called ``numpy.clip`` and
    ``numpy.searchsorted`` six times and entered three nested Python loops for
    every charging opportunity.  The 35,000-EV comparison showed a 34.6%
    kernel regression.  The table is only 21^3 values, so scalar arithmetic,
    one ``bisect`` for the non-uniform dwell axis and eight direct lookups are
    both clearer and materially cheaper.
    """
    path = Path(__file__).resolve().parents[3] / "config" / "fis_candidate_c_table.json"
    payload = json.loads(path.read_text())
    soc_axis = tuple(map(float, payload["soc_axis"]))
    dwell_axis = tuple(map(float, payload["dwell_axis_h"]))
    cost_axis = tuple(map(float, payload["cost_axis"]))
    nested = payload["probability_table_soc_dwell_cost"]
    table = tuple(float(value) for soc_rows in nested for dwell_row in soc_rows for value in dwell_row)
    expected = (len(soc_axis), len(dwell_axis), len(cost_axis))
    actual = (
        len(nested),
        len(nested[0]) if nested else 0,
        len(nested[0][0]) if nested and nested[0] else 0,
    )
    if actual != expected or len(table) != expected[0] * expected[1] * expected[2]:
        raise ValueError(f"Candidate-C FIS table shape {actual!r} != axes {expected!r}")
    return soc_axis, dwell_axis, cost_axis, table


def _bracket(value: float, axis: tuple[float, ...]) -> tuple[int, int, float]:
    clipped = min(axis[-1], max(axis[0], float(value)))
    upper = bisect_right(axis, clipped)
    if upper >= len(axis):
        last = len(axis) - 1
        return last, last, 0.0
    lower = upper - 1
    fraction = (clipped - float(axis[lower])) / (float(axis[upper]) - float(axis[lower]))
    return lower, upper, float(fraction)


def _candidate_c_interpolate(soc: float, dwell: float, cost: float) -> float:
    soc_axis, dwell_axis, cost_axis, table = _candidate_c_table()
    # SOC and cost axes are the exact uniform 0.05 grid.  Avoid a binary
    # search for them while retaining the generic dwell bracket.
    soc_scaled = min(20.0, max(0.0, float(soc) * 20.0))
    si0 = min(20, int(soc_scaled))
    si1 = min(20, si0 + 1)
    st = 0.0 if si0 == si1 else soc_scaled - float(si0)
    di0, di1, dt = _bracket(dwell, dwell_axis)
    cost_scaled = min(20.0, max(0.0, float(cost) * 20.0))
    ci0 = min(20, int(cost_scaled))
    ci1 = min(20, ci0 + 1)
    ct = 0.0 if ci0 == ci1 else cost_scaled - float(ci0)

    nd = len(dwell_axis)
    nc = len(cost_axis)
    # Trilinear interpolation as seven scalar linear interpolations.
    base000 = (si0 * nd + di0) * nc
    base010 = (si0 * nd + di1) * nc
    base100 = (si1 * nd + di0) * nc
    base110 = (si1 * nd + di1) * nc
    c000, c001 = table[base000 + ci0], table[base000 + ci1]
    c010, c011 = table[base010 + ci0], table[base010 + ci1]
    c100, c101 = table[base100 + ci0], table[base100 + ci1]
    c110, c111 = table[base110 + ci0], table[base110 + ci1]
    c00 = c000 + (c001 - c000) * ct
    c01 = c010 + (c011 - c010) * ct
    c10 = c100 + (c101 - c100) * ct
    c11 = c110 + (c111 - c110) * ct
    c0 = c00 + (c01 - c00) * dt
    c1 = c10 + (c11 - c10) * dt
    return c0 + (c1 - c0) * st


def _mamdani_probability(cfg: dict, clipped_soc: float, clipped_duration: float, clipped_cost: float) -> float:

    soc_memberships = _membership_values(clipped_soc, cfg["membership_functions"]["soc"])
    duration_memberships = _membership_values(
        clipped_duration,
        cfg["membership_functions"]["parking_duration_h"],
    )
    cost_memberships = _membership_values(clipped_cost, cfg["membership_functions"]["normalized_cost"])

    output_domain = _GF18_OUTPUT_DOMAIN
    output_membership = np.zeros_like(output_domain)
    for rule in cfg["rules"]:
        strength = min(
            soc_memberships[rule["soc"]],
            duration_memberships[rule["parking_duration_h"]],
            cost_memberships[rule["normalized_cost"]],
        )
        if strength <= 0.0:
            continue
        truncated_output = np.minimum(
            strength,
            _gf18_output_bell(  # gridfix18: the same array, computed once per (a, b, c)
                float(cfg["membership_functions"]["output_probability"]["bell_a"]),
                float(cfg["membership_functions"]["output_probability"]["bell_b"]),
                float(cfg["output_centers"][rule["output"]]),
            ),
        )
        output_membership = np.maximum(output_membership, truncated_output)

    denominator = float(output_membership.sum())
    if denominator <= 0.0:
        return 0.0
    probability = float(np.dot(output_domain, output_membership) / denominator)
    # D13 states that very low SOC should remain high-probability and very high
    # SOC should remain low-probability regardless of duration/cost. The bell
    # overlaps are still used everywhere else; these guards only enforce the
    # explicit edge-case design principle from the specification.
    if clipped_soc <= 0.10:
        probability = max(probability, 0.81)
    elif clipped_soc >= 0.90:
        probability = min(probability, 0.19)
    return float(np.clip(probability, 0.0, 1.0))

def normalize_effective_cost(cost_eur_per_kwh: float) -> float:
    """Not used by the simulation (gridfix7, S18): the chronological and daily decisions normalise the public tariff
    with charging_parameters.public_cost_normalization (agent_day._normalize_public_cost). Kept for the published FIS
    reference values in config/fis_rules.yaml."""
    cfg = _active_config()["cost_normalization"]
    minimum = float(cfg["min_cost_eur_per_kwh"])
    maximum = float(cfg["max_cost_eur_per_kwh"])
    normalized = (float(cost_eur_per_kwh) - minimum) / (maximum - minimum)
    return float(np.clip(normalized, 0.0, 1.0))

def _membership_values(value: float, spec: dict[str, dict[str, float]]) -> dict[str, float]:
    return {
        name: float(
            _generalized_bell_mf(
                value,
                a=float(params["a"]),
                b=float(params["b"]),
                c=float(params["c"]),
            )
        )
        for name, params in spec.items()
    }

_GF18_OUTPUT_DOMAIN = np.linspace(0.0, 1.0, 501)
_GF18_OUTPUT_DOMAIN.setflags(write=False)
_GF18_BELL: dict = {}


def _gf18_output_bell(a: float, b: float, c: float) -> np.ndarray:
    """gridfix18: _generalized_bell_mf over the fixed 501-point output domain is a pure function of (a, b, c); it was
    recomputed for every rule of every decision. Read-only cached arrays (identical values)."""
    key = (a, b, c)
    arr = _GF18_BELL.get(key)
    if arr is None:
        arr = _generalized_bell_mf(_GF18_OUTPUT_DOMAIN, a=a, b=b, c=c)
        arr.setflags(write=False)
        _GF18_BELL[key] = arr
    return arr


def _generalized_bell_mf(x: float | np.ndarray, a: float, b: float, c: float) -> float | np.ndarray:
    return 1.0 / (1.0 + np.abs((x - c) / a) ** (2.0 * b))
