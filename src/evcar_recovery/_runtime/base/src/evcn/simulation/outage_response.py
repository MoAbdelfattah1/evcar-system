"""dev40-B1: heterogeneous driver response to an outage (switch; default 'uniform' = published).

With ``outage_behaviour.response_model: 'uniform'`` (default) nothing here is used and every
driver gets the published outage behaviour. With ``'heterogeneous'`` each driver draws, once
per run, a response type and a media-awareness flag; the existing, unchanged outage
behaviours then apply only to aware drivers of a responding type.

Types and default shares (among aware drivers), with their evidence:
  passive        0.70  61-74 % kept typical travel in PSPS outages (Wong et al. 2022,
                       doi:10.1177/03611981221078569); panic is rare (Rubin & Rogers 2019,
                       doi:10.1016/j.ijdrr.2019.101226)
  precautionary  0.25  the published outage behaviour; 17-32 % changed travel (Wong et al. 2022)
  competitive    0.05  precautionary plus charging to full; over-purchasing in a crisis is a
                       minority behaviour (Bentall et al. 2021, doi:10.1371/journal.pone.0246339)
Awareness: drivers who live or work in an outage district are aware (risk perception is
local: Stein et al. 2010, doi:10.1111/j.1540-6237.2010.00721.x); others are aware with
probability ``media_awareness_share`` (an assumption; vary it in sensitivity runs).
The engine models only how drivers respond; it adds no mitigation (dev41 removed the dev40
'cooperative' part-energy type, which is an operator measure for recovery studies, not a driver trait).
"""
from __future__ import annotations

import numpy as np

TYPES = ("passive", "precautionary", "competitive")
DEFAULT_SHARES = {"passive": 0.70, "precautionary": 0.25, "competitive": 0.05}
DEFAULT_MEDIA_AWARENESS_SHARE = 0.5
_STREAM_TAG = 40_2026_0929  # separates these draws from the per-agent-day streams (seed + day*1_000_003 + id)


def settings(scenario_config: dict) -> dict | None:
    """Validated heterogeneous-response settings, or None for the published uniform model."""
    beh = scenario_config.get("outage_behaviour") or {}
    model = str(beh.get("response_model", "uniform"))
    if model == "uniform":
        return None
    if model != "heterogeneous":
        raise ValueError(f"outage_behaviour.response_model must be 'uniform' or 'heterogeneous', got {model!r}")
    if str((scenario_config.get("simulation") or {}).get("execution_mode", "")) != "chronological":
        raise NotImplementedError("response_model='heterogeneous' requires simulation.execution_mode='chronological'")
    shares = {**DEFAULT_SHARES, **(beh.get("response_type_shares") or {})}
    unknown = set(shares) - set(TYPES)
    if unknown:
        raise ValueError(f"unknown response types: {sorted(unknown)}")
    if any(float(v) < 0.0 for v in shares.values()) or abs(sum(float(v) for v in shares.values()) - 1.0) > 1e-9:
        raise ValueError(f"response_type_shares must be non-negative and sum to 1, got {shares}")
    media = float(beh.get("media_awareness_share", DEFAULT_MEDIA_AWARENESS_SHARE))
    if not 0.0 <= media <= 1.0:
        raise ValueError("media_awareness_share must lie in [0, 1]")
    if "cooperative_energy_fraction" in beh:
        raise ValueError("cooperative_energy_fraction was removed in dev41: the engine models no mitigation")
    return {"shares": {t: float(shares[t]) for t in TYPES}, "media_awareness_share": media}


def draw_traits(seed: int, agent_id: int, cfg: dict) -> dict:
    """Type and media-awareness draw for one driver, reproducible by (seed, agent_id)."""
    rng = np.random.default_rng([int(seed) % (2**63), int(agent_id), _STREAM_TAG])
    u_type, u_media = rng.random(2)
    edges = np.cumsum([cfg["shares"][t] for t in TYPES])
    kind = TYPES[min(int(np.searchsorted(edges, u_type, side="right")), len(TYPES) - 1)]
    return {"type": kind, "media_aware": bool(u_media < cfg["media_awareness_share"])}


def agent_gate(scenario_config: dict, agent, seed: int) -> dict | None:
    """Per-driver gate stored as scenario_config['_outage_response']; None under the uniform model."""
    cfg = settings(scenario_config)
    if cfg is None:
        return None
    outage = scenario_config.get("outage") or {}
    districts = {int(d) for d in (outage.get("outage_districts") or [])}
    traits = draw_traits(seed, int(agent.agent_id), cfg)
    local = int(agent.home_district) in districts or (
        getattr(agent, "work_district", None) is not None and int(agent.work_district) in districts)
    aware = bool(local or traits["media_aware"])
    responding = aware and traits["type"] in ("precautionary", "competitive")
    return {"type": traits["type"], "aware": aware, "local": bool(local),
            # the published outage behaviours (triggers, patience, retries, search, night charging, rebound)
            "window_behaviour": responding,
            "charge_to_full": aware and traits["type"] == "competitive"}


def behaviour_applies(scenario_config: dict) -> bool:
    """True under the uniform model; else whether this driver responds with the published behaviours."""
    gate = scenario_config.get("_outage_response")
    return True if gate is None else bool(gate["window_behaviour"])
