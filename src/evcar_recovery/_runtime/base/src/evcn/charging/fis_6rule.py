from __future__ import annotations

from functools import lru_cache

import numpy as np

from evcn.config import load_config, project_root, resolve_path
from evcn.charging.fis_27rule import _generalized_bell_mf

def _fis_config() -> dict:
    # gridfix8 (check S48): the run's effective rule set (evcn.config_effective), not an unkeyed process cache
    from evcn import config_effective as _cfg_eff
    return _cfg_eff.block("fis_rules")["fis_6rule"]

def charging_probability_6rule(residual_soc_fraction: float, arrival_soc_fraction: float) -> float:
    cfg = _fis_config()
    residual = _soc_memberships(float(np.clip(residual_soc_fraction, 0.0, 1.0)), cfg)
    arrival = _soc_memberships(float(np.clip(arrival_soc_fraction, 0.0, 1.0)), cfg)
    rule_strengths = {
        "H": min(residual["low"], arrival["low"]),
        "MH": min(residual["medium"], arrival["low"]),
        "M1": min(residual["medium"], arrival["medium"]),
        "M2": min(residual["high"], arrival["low"]),
        "ML": min(residual["high"], arrival["medium"]),
        "L": min(residual["high"], arrival["high"]),
    }
    center_lookup = {
        "H": float(cfg["output_centers"]["H"]),
        "MH": float(cfg["output_centers"]["MH"]),
        "M1": float(cfg["output_centers"]["M"]),
        "M2": float(cfg["output_centers"]["M"]),
        "ML": float(cfg["output_centers"]["ML"]),
        "L": float(cfg["output_centers"]["L"]),
    }
    output_domain = np.linspace(0.0, 1.0, 501)
    output_membership = np.zeros_like(output_domain)
    for rule_name, strength in rule_strengths.items():
        if strength <= 0.0:
            continue
        truncated_output = np.minimum(
            strength,
            _generalized_bell_mf(
                output_domain,
                a=float(cfg["membership_functions"]["output_probability"]["bell_a"]),
                b=float(cfg["membership_functions"]["output_probability"]["bell_b"]),
                c=center_lookup[rule_name],
            ),
        )
        output_membership = np.maximum(output_membership, truncated_output)
    denominator = float(output_membership.sum())
    if denominator <= 0.0:
        return 0.0
    return float(np.clip(np.dot(output_domain, output_membership) / denominator, 0.0, 1.0))

def _soc_memberships(value: float, cfg: dict) -> dict[str, float]:
    return {
        name: float(
            _generalized_bell_mf(
                value,
                a=float(params["a"]),
                b=float(params["b"]),
                c=float(params["c"]),
            )
        )
        for name, params in cfg["membership_functions"]["soc"].items()
    }
