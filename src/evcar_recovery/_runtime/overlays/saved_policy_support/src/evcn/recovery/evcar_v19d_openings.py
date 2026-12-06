"""V19D (22 Oct 2026): the method openings of variant B.

Every method returns, for each lit district, an admission level ("opening") in {0, 0.1, ... 1}. The RA then
offers managed cars at most floor((free chargers - reserve) x opening) chargers in that district (evcar_v19.opening_room).
This module only dispatches to the methods' own logic, which lives in their controller classes:

    adaptive_fuzzy_v2        AdaptiveFuzzyController.district_opening        (three fuzzy rules, section 134)
    expert_system_v2         ExpertSystemController.district_opening         (first matching rule, section 134)
    rolling_horizon_full_v3  RollingHorizonFullController.district_opening   (one rollout per opening, section 134)
    distributed_mpc_admm_v3  DistributedMPCADMMController.district_openings  (ADMM budget share, section 135)
    auction_clearing_v3      AuctionClearingController.district_openings     (accepted market quantity, section 135)
    nsga2_offline_v3         NSGA2OfflineController.district_opening         (hook, default 1.0; NSGA design open)

The observations are the controller's own view at the decision (the v7 role context of the request's EVCAR decision:
per district state with the RA's commitment projection, exactly what its RA and DA read). Dark districts are closed.
Nothing here draws a random number of the run or changes engine state.
"""
from __future__ import annotations

from typing import Mapping

from evcn.recovery.v2 import make_controller
from evcn.recovery.v2.agents import DISTRICTS, build_observations

SUPPORTED = ("adaptive_fuzzy_v2", "expert_system_v2", "rolling_horizon_full_v3", "distributed_mpc_admm_v3",
             "auction_clearing_v3", "nsga2_offline_v3")
PER_DISTRICT = ("adaptive_fuzzy_v2", "expert_system_v2", "nsga2_offline_v3")


def _per_district_state(context: Mapping) -> dict[int, dict]:
    raw = context.get("per_district_state") or {}
    return {int(d): dict(raw.get(d) or raw.get(str(d)) or {}) for d in DISTRICTS}


def district_observations(context: Mapping) -> dict:
    """The controller's DistrictObservation per district, built as the bridge builds them (same masking)."""
    from evcn.recovery.v2.bridge import _mask_observations, _umbrella_observations
    lit_hint = [d for d in DISTRICTS if d not in {int(x) for x in (context.get("outage_districts") or [])}]
    obs = build_observations(
        soc_percent=float(context.get("soc_percent", 50.0)),
        origin_district=int(lit_hint[0] if lit_hint else 1),
        reachable_districts=list(DISTRICTS),
        outage_districts=[int(x) for x in (context.get("outage_districts") or [])],
        per_district_state=_per_district_state(context),
        time_since_outage_h=float(context.get("time_since_outage_h", 0.0)),
    )
    obs = _mask_observations(obs, str(context.get("observation_set", "full")))
    if str(context.get("decision_mode", "per_district")) == "umbrella":
        obs = _umbrella_observations(obs)
    return obs.network.per_district


def compute_openings(*, controller_id: str, evcar_cfg: Mapping, context: Mapping, dark, extra_arrivals_total: float,
                     urgency: float, rh_soc_class: str = "medium", case_id: str = "", day: int = -1,
                     bin_idx: int = -1, decision_interval_minutes: int = 30,
                     v19e: Mapping | None = None) -> tuple[dict[int, float], dict]:
    """Openings of all six districts (dark = 0.0) and a detail record per district.

    V19E (section 155): ``v19e`` (None = V19D exactly) carries the openings_fixed settings and, per lit district,
    the normal relative stress (``relative``: evcar_v19.district_relative_stress) and the Rolling Horizon's expected extra
    arrivals and urgency per district (``extra_by_district``, ``urgency_by_district``). A method whose V19E key is on
    uses its fixed opening; the others keep their V19D opening."""
    cid = str(controller_id)
    if cid not in SUPPORTED:
        raise ValueError(f"evcar_v19.v19d.method_openings: controller {cid!r} has no opening logic")
    dark = {int(d) for d in (dark or ())}
    lit = [d for d in DISTRICTS if d not in dark]
    per_district = district_observations(context)
    soc_class = str(context.get("soc_class", "medium"))
    cfg = dict(evcar_cfg or {})
    cfg.update(seed=0, role="opening", case_id=str(case_id), day=int(day), bin_idx=int(bin_idx),
               decision_interval_minutes=int(decision_interval_minutes),
               ra_handoff=dict(context.get("ra_handoff") or {}), decision_cache_enabled=False)
    cfg.pop("evcar_v19d_auction_no_market_cap", None)
    ctrl = make_controller(cid, cfg)
    openings = {d: 0.0 for d in DISTRICTS}
    detail: dict = {d: {"dark": True} for d in dark}
    if not lit:
        return openings, {"detail": detail, "lit": lit}
    fx = dict((v19e or {}).get("settings") or {}) if v19e is not None else {}
    rel_all = dict((v19e or {}).get("relative") or {}) if v19e is not None else {}
    fixed = None
    if v19e is not None:
        fixed = {"expert_system_v2": bool(fx.get("expert")), "adaptive_fuzzy_v2": bool(fx.get("fuzzy_relative_stress")),
                 "rolling_horizon_full_v3": bool(fx.get("rolling_horizon")),
                 "distributed_mpc_admm_v3": bool(fx.get("dmpc")), "auction_clearing_v3": bool(fx.get("auction")),
                 "nsga2_offline_v3": False}.get(cid, False)
    if fixed and cid in ("expert_system_v2", "adaptive_fuzzy_v2"):
        for d in lit:
            openings[d], detail[d] = ctrl.district_opening_relative(per_district[d], dict(rel_all.get(d) or {}))
            detail[d]["v19e"] = "relative"
    elif fixed and cid == "rolling_horizon_full_v3":
        extra_by = {int(k): float(v) for k, v in dict(v19e.get("extra_by_district") or {}).items()}
        urg_by = {int(k): float(v) for k, v in dict(v19e.get("urgency_by_district") or {}).items()}
        for d in lit:
            openings[d], detail[d] = ctrl.district_opening(per_district[d], extra_arrivals=extra_by.get(d, 0.0),
                                                           urgency=urg_by.get(d, float(urgency)),
                                                           soc_class=str(rh_soc_class))
            detail[d]["v19e"] = "per_district_arrivals"
            detail[d]["relative"] = {k: v for k, v in dict(rel_all.get(d) or {}).items() if not isinstance(v, bool)}
    elif fixed and cid == "distributed_mpc_admm_v3":
        values, info = ctrl.district_openings_headroom(
            per_district, lit, soc_class,
            relative=({int(d): dict(rel_all.get(d) or {}) for d in lit} if fx.get("dmpc_relative_uf") else None))
        for d in lit:
            openings[d] = values[d]
            detail[d] = {"burden_first_step": info["burden_first_step"][d], "plan": info["plans"][d],
                         "source": info["source"], "fair_share": info["fair_share"],
                         "headroom": info["headroom"][d], "raw": info["raw"][d], "v19e": "budget_headroom",
                         "burden_absolute_uf": (info.get("burden_first_step_absolute_uf") or {}).get(d),
                         "relative": {k: v for k, v in dict(rel_all.get(d) or {}).items() if not isinstance(v, bool)}}
    elif fixed and cid == "auction_clearing_v3":
        values, info = ctrl.district_openings_proportional(
            per_district, lit, soc_class, float(context.get("time_since_outage_h", 0.0)),
            relative=({int(d): dict(rel_all.get(d) or {}) for d in lit} if fx.get("auction_relative_scarcity") else None))
        for d in lit:
            openings[d] = values[d]
            detail[d] = {"accepted": info["accepted"].get(d, 0.0), "fallback_used": info["fallback_used"],
                         "bid": info["bids"].get(d), "clearing_price": info["clearing_price"],
                         "v19e": "proportional",
                         "relative": {k: v for k, v in dict(rel_all.get(d) or {}).items() if not isinstance(v, bool)}}
    elif (cid == "nsga2_offline_v3" and v19e is not None
          and getattr(ctrl, "evcar_nsga_stress_measure", "envelope") == "relative"):
        # P3 NSGA hook (folder 113): the calibrated policy's openings from the district's stress relative to its own
        # normal lines (the same 'relative' values as the fixed Expert and Fuzzy openings)
        for d in lit:
            openings[d], detail[d] = ctrl.district_opening_relative(per_district[d], dict(rel_all.get(d) or {}))
            detail[d]["v19e"] = "relative"
    elif cid in PER_DISTRICT:
        for d in lit:
            openings[d], detail[d] = ctrl.district_opening(per_district[d])
    elif cid == "rolling_horizon_full_v3":
        per_lit = float(extra_arrivals_total) / float(len(lit))
        for d in lit:
            openings[d], detail[d] = ctrl.district_opening(per_district[d], extra_arrivals=per_lit,
                                                           urgency=float(urgency), soc_class=str(rh_soc_class))
    elif cid == "distributed_mpc_admm_v3":
        values, info = ctrl.district_openings(per_district, lit, soc_class)
        for d in lit:
            openings[d] = values[d]
            detail[d] = {"burden_first_step": info["burden_first_step"][d], "plan": info["plans"][d],
                         "source": info["source"]}
    elif cid == "auction_clearing_v3":
        values, info = ctrl.district_openings(per_district, lit, soc_class,
                                              float(context.get("time_since_outage_h", 0.0)))
        for d in lit:
            openings[d] = values[d]
            detail[d] = {"accepted": info["accepted"].get(d, 0.0), "fallback_used": info["fallback_used"],
                         "bid": info["bids"].get(d)}
    for d, value in openings.items():
        v = float(value)
        if not (0.0 <= v <= 1.0) or abs(v * 10.0 - round(v * 10.0)) > 1e-6:
            raise ValueError(f"opening of district {d} is not on the 10 % grid: {value!r}")
        if d in dark and v != 0.0:
            raise ValueError("a dark district must stay closed")
    return openings, {"detail": detail, "lit": lit, "soc_class": soc_class}
