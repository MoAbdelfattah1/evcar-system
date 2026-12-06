"""V19 (21 Oct 2026): the EVCAR study design of points 1 to 8, as pure rules.

Sources: the EVCAR design specification of 21 Oct 2026 (RA, DA and recovery); sections in brackets below.

Switches (config block ``evcar_v19``; everything is OFF when the block is absent, so V18 reproduces exactly):

    evcar_v19:
      enabled: true          # master switch: the full design
      recovery: {...}        # point 4 (section 53): recovery rule and confirmed recovery
      ra: {...}              # point 5 (sections 60 to 88, spec 2 to 5 and 9): the Redistribution Agent
      layer1: {...}          # point 5 (section 85): the app layer for all drivers while EVCAR is active
      da: {...}              # point 6 (sections 89 to 96, spec 10 to 14): the District Agent umbrella
      measures: {...}        # point 8 (sections 97 to 101): measures and logging

A sub block may carry ``enabled`` (true or false). Without it, the sub block follows the master switch. A sub block
can therefore be switched on alone (``evcar_v19.ra.enabled: true`` with the master off) for test arms.

Nothing in this module draws a random number, reads the clock or changes engine state.

V19B (22 Oct 2026, the fixes of the independent check of V19, folder 106 INDEPENDENT_CHECK_v1.md): crowded = folder 104
definition (ii) (ra.crowded_free_view); the reserve is ONE combined count of the groups above (history_above_counts,
combined_reserve) with U1 and U2 always allowed the last free charger (district_open_for); "never 0" means energy
delivered (energy_floor_applies, min_share_for_energy, raise_share_for_energy); "private later" includes tomorrow's work
(ra.private_later_tomorrow_work); the recovery report carries a censoring flag (stays_recovered). Everything stays
inside the evcar_v19 switches: without the block the engine is V18.

V19C: six additions, each behind its own switch in the sub
block ``evcar_v19.v19c`` (see V19C_DEFAULTS and v19c_on). With every V19C switch off the engine is V19B. Items:
  long_redirect_buffer   (1) a managed car with a drive over 15 min sees a station only when its free chargers now,
                             minus every car already heading there, leave at least one extra free charger (default on)
  hold_ra_sent           (2) a charger chosen by a car the RA sent is hidden from every other car until the sent car
                             arrives or cancels, whatever the arrival order (test arm; default off)
  gradual_release        (3) after confirmed recovery 3 steps of 6 h (f = 0.6, 0.4, 0.2) before EVCAR is off; the DA
                             share = 1 - f x (1 - share after the umbrella); the RA reserve x f; layer 1 on (default on)
  reliability_on_arrival (4) the recovery test (and so the live switch off) judges reliability as the share of public
                             arrivals that plugged in without waiting and did not time out (default on)
  district_uf_limit      (5) the RA shows a managed car no charger in a district whose live half hour UF is at or above
                             1.2 x that district's normal line (same day type); U1 exempt (default on)
  energy_guard_floors    (6) the 2 kWh energy guard also for critical and low cars (default on)

V19D: variant B of sections 132 to 137.
Each method returns per lit district an opening in {0, 0.1, ... 1} (sub block ``evcar_v19.v19d``, item method_openings;
the methods' logic is in their controller classes, the dispatcher in recovery/evcar_v19d_openings.py) and the Auction DA
loses its market cap (item auction_da_no_market_cap). With every V19D item off the engine is V19C. The on arrival
normal lines with the weekend fold are a builder change (tools/build_evcar_v19_normal_lines.py), not an engine switch.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Iterable, Mapping

PARTS = ("recovery", "ra", "layer1", "da", "measures")

RECOVERY_DEFAULTS = {
    "normal_lines_path": None,
    "uf_factor": 1.2,                 # section 53: 1.2 x busiest normal; 1.4 is the recorded alternative
    "uf_absolute_max": 1.0,           # every half hour below 1
    "reliability_floor": 0.90,        # at least 0.90, or the district normal if lower
    "wait_floor_min": 15.0,           # at most the higher of 15 min and the busiest normal
    "wait_resolution_min": 0.1,       # compared to 0.1 min (section 52)
    "long_wait_threshold_min": 30.0,  # waits over 30 min, including the drive on
    "long_wait_multiplier": 1.4,      # at most the higher of 1.4 x normal ...
    "long_wait_additive": 2.0,        # ... and normal + 2
    "tlr_max": 1.0,
    "nvd_delta_max": 0.057,
    "window_h": 24.0,
    "confirmation_streak_h": 24.0,    # confirmed recovery: 24 h of continuously passing window starts
}
RA_DEFAULTS = {
    "scope": "B",                     # 5.1 = B (section 60); test arms A and C
    "crowded_drive_min": 5.0,         # section 83: no free charger at any lit station within a 5 min drive
    "reserve_history_statistic": "p95",  # OPEN value (spec 3.3): p50 or p95; p95 is the provisional default
    "empty_list_work_later_rule": True,  # see BUILD_REPORT: the work analogue of the home later rule
    "controller_ra_call": "coordination_only",  # see BUILD_REPORT: the controller's RA call keeps only its DA handoff
    "u1_never_empty": True,
    # V19B (checker R9, folder 104 definition (ii)): which free count the crowded test reads at the decision.
    # 'free_now' = chargers minus sessions in service now (folder 104, the basis of the 5 min rule);
    # 'layer1' = the layer 1 view of this car (the V19 reading).
    "crowded_free_view": "free_now",
    # V19B (author comment 173): "private later" includes the next work stop of TOMORROW's plan when no work stop is
    # left today. false = the V19 rule (a work charger only at the next stop).
    "private_later_tomorrow_work": True,
}
LAYER1_DEFAULTS: dict = {}
DA_DEFAULTS = {"floor_critical": 0.8, "floor_low": 0.5}
MEASURES_DEFAULTS: dict = {}
_DEFAULTS = {"recovery": RECOVERY_DEFAULTS, "ra": RA_DEFAULTS, "layer1": LAYER1_DEFAULTS, "da": DA_DEFAULTS,
             "measures": MEASURES_DEFAULTS}

# ---------------------------------------------------------------------------------------------- V19C switches
# Sub block evcar_v19.v19c; each item is {enabled: bool, ...values}. A missing item takes its default here. The items act
# only inside their parent part (1, 2 and 5 in the RA; 3 in the recovery rule, the RA and the DA; 4 in the recovery
# rule; 6 in the DA), so without the evcar_v19 block nothing changes (V18), and with all items off the engine is V19B.
V19C_ITEMS = ("long_redirect_buffer", "hold_ra_sent", "gradual_release", "reliability_on_arrival", "district_uf_limit",
              "energy_guard_floors")
V19C_DEFAULTS = {
    "long_redirect_buffer": {"enabled": True, "min_drive_min": 15.0, "spare_chargers": 1},
    "hold_ra_sent": {"enabled": False},
    "gradual_release": {"enabled": True, "step_h": 6.0, "factors": [0.6, 0.4, 0.2]},
    "reliability_on_arrival": {"enabled": True},
    "district_uf_limit": {"enabled": True, "factor": 1.2},
    "energy_guard_floors": {"enabled": True},
}


def v19c_settings(config: Mapping | None, item: str) -> dict:
    """The settings of one V19C item (defaults overlaid by evcar_v19.v19c.<item>)."""
    if item not in V19C_ITEMS:
        raise ValueError(f"unknown evcar_v19.v19c item {item!r}")
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in V19C_DEFAULTS[item].items()}
    sub = (block(config).get("v19c") or {})
    if not isinstance(sub, Mapping):
        raise ValueError("evcar_v19.v19c must be a mapping")
    for key in sub:
        if key not in V19C_ITEMS and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v19.v19c item {key!r}")
    raw = sub.get(item)
    if isinstance(raw, bool):
        out["enabled"] = bool(raw)
    elif isinstance(raw, Mapping):
        for key, value in raw.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v19.v19c.{item}.{key}")
            out[key] = value
    elif raw is not None:
        raise ValueError(f"evcar_v19.v19c.{item} must be a mapping or a bool")
    out["enabled"] = bool(out["enabled"])
    if item == "long_redirect_buffer":
        if not float(out["min_drive_min"]) >= 0.0 or int(out["spare_chargers"]) < 0:
            raise ValueError("evcar_v19.v19c.long_redirect_buffer: min_drive_min >= 0 and spare_chargers >= 0")
        out["min_drive_min"] = float(out["min_drive_min"]); out["spare_chargers"] = int(out["spare_chargers"])
    if item == "gradual_release":
        factors = [float(f) for f in out["factors"]]
        if not factors or any(not (0.0 <= f <= 1.0) for f in factors):
            raise ValueError("evcar_v19.v19c.gradual_release.factors must be a non empty list within [0, 1]")
        if not float(out["step_h"]) > 0.0:
            raise ValueError("evcar_v19.v19c.gradual_release.step_h must be positive")
        out["factors"] = factors; out["step_h"] = float(out["step_h"])
    if item == "district_uf_limit":
        if not float(out["factor"]) > 0.0:
            raise ValueError("evcar_v19.v19c.district_uf_limit.factor must be positive")
        out["factor"] = float(out["factor"])
    return out


def v19c_on(config: Mapping | None, item: str) -> bool:
    """True when the V19C item is switched on (its parent part is checked by the caller)."""
    return bool(v19c_settings(config, item)["enabled"])


def v19c_any_on(config: Mapping | None) -> bool:
    return any(v19c_on(config, item) for item in V19C_ITEMS)


# ---------------------------------------------------------------------------------------------- V19D switches
# Sub block evcar_v19.v19d.
# Items (each {enabled: bool, ...}); with every V19D item off the engine is V19C:
#   method_openings           every method returns, per lit district and half hour bin, an opening in {0, 0.1, ... 1};
#                             the room offered to managed cars in that district = floor((free chargers - reserve) x
#                             opening), at least 0; a district is shown when its room is at least 1 charger. Opening 1
#                             everywhere = V19C. Dark districts stay closed. U1 is never blocked (u1_exempt: the U1
#                             list ignores the opening; an empty U1 list keeps the U1 fallback). Acts in the RA only.
#   auction_da_no_market_cap  the Auction DA share = its base formula by class with scarcity, WITHOUT the market cap
#                             and WITHOUT "0 where the market placed no allocation" (section 135); the umbrella floors
#                             stay. Acts in the DA only, Auction only.
V19D_ITEMS = ("method_openings", "auction_da_no_market_cap")
V19D_DEFAULTS = {
    "method_openings": {"enabled": False, "u1_exempt": True, "rh_soc_class": "medium"},
    "auction_da_no_market_cap": {"enabled": False},
}
OPENING_STEP = 0.1


def v19d_settings(config: Mapping | None, item: str) -> dict:
    """The settings of one V19D item (defaults overlaid by evcar_v19.v19d.<item>)."""
    if item not in V19D_ITEMS:
        raise ValueError(f"unknown evcar_v19.v19d item {item!r}")
    out = dict(V19D_DEFAULTS[item])
    sub = (block(config).get("v19d") or {})
    if not isinstance(sub, Mapping):
        raise ValueError("evcar_v19.v19d must be a mapping")
    for key in sub:
        if key not in V19D_ITEMS and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v19.v19d item {key!r}")
    raw = sub.get(item)
    if isinstance(raw, bool):
        out["enabled"] = bool(raw)
    elif isinstance(raw, Mapping):
        for key, value in raw.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v19.v19d.{item}.{key}")
            out[key] = value
    elif raw is not None:
        raise ValueError(f"evcar_v19.v19d.{item} must be a mapping or a bool")
    out["enabled"] = bool(out["enabled"])
    if item == "method_openings":
        out["u1_exempt"] = bool(out["u1_exempt"])
        if str(out["rh_soc_class"]).lower() not in ("critical", "low", "medium", "high"):
            raise ValueError("evcar_v19.v19d.method_openings.rh_soc_class must be a SoC class")
        out["rh_soc_class"] = str(out["rh_soc_class"]).lower()
    return out


def v19d_on(config: Mapping | None, item: str) -> bool:
    return bool(v19d_settings(config, item)["enabled"])


def v19d_any_on(config: Mapping | None) -> bool:
    return any(v19d_on(config, item) for item in V19D_ITEMS)


# ---------------------------------------------------------------------------------------------- V19E switches
# Sub block evcar_v19.v19e.
# Agreed meaning of the opening: a district under more stress gets a SMALLER opening, a calm district a larger one.
# Items (each {enabled: bool, ...}); with every V19E item off the engine is V19D:
#   openings_fixed   acts only together with evcar_v19.v19d.method_openings. Per method key (all true by default):
#                    dmpc            opening = 1 + budget headroom = clip(2 - burden / fair share, 0, 1), fair share =
#                                    the ADMM grid budget / number of lit districts (stressed, heavy districts close)
#                    dmpc_relative_uf  the burden of that rule uses the district's UF relative to its normal UF line
#                    auction         capacity proportional partial fills at the uniform clearing price (every eligible
#                                    offer is accepted pro rata to its quantity); opening = accepted share / largest
#                    auction_relative_scarcity  the opening offers price their scarcity from the district normal
#                                    relative excess (the controller thresholds file is on another scale)
#                    expert          first matching rule on the district normal relative ratios (normal lines file:
#                                    UF line, wait line, on arrival line; grid hard limits TLR 1.0 and NVD 0.05)
#                    rolling_horizon expected extra arrivals PER DISTRICT = managed requests of the last 30 min whose
#                                    nearest free charger (the V19C list before the opening) lies in that district
#                    fuzzy_relative_stress  the fuzzy opening reads the district normal relative excess (min(1, sum of
#                                    the excesses over the normal lines)) instead of the controller thresholds score
#   layer1_tail      layer 1 (the app hides chargers another car reaches first) stays on for ``hours`` after the
#                    EVCAR switch off (first deactivation); no RA and no DA in the tail. Test arm only.
V19E_ITEMS = ("openings_fixed", "layer1_tail")
V19E_DEFAULTS = {
    "openings_fixed": {"enabled": False, "dmpc": True, "dmpc_relative_uf": True, "auction": True,
                       "auction_relative_scarcity": True, "expert": True, "rolling_horizon": True,
                       "fuzzy_relative_stress": True},
    "layer1_tail": {"enabled": False, "hours": 12.0},
}
V19E_GRID_TLR_LIMIT = 1.0
V19E_GRID_NVD_LIMIT = 0.05


def v19e_settings(config: Mapping | None, item: str) -> dict:
    """The settings of one V19E item (defaults overlaid by evcar_v19.v19e.<item>)."""
    if item not in V19E_ITEMS:
        raise ValueError(f"unknown evcar_v19.v19e item {item!r}")
    out = dict(V19E_DEFAULTS[item])
    sub = (block(config).get("v19e") or {})
    if not isinstance(sub, Mapping):
        raise ValueError("evcar_v19.v19e must be a mapping")
    for key in sub:
        if key not in V19E_ITEMS and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v19.v19e item {key!r}")
    raw = sub.get(item)
    if isinstance(raw, bool):
        out["enabled"] = bool(raw)
    elif isinstance(raw, Mapping):
        for key, value in raw.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v19.v19e.{item}.{key}")
            out[key] = value
    elif raw is not None:
        raise ValueError(f"evcar_v19.v19e.{item} must be a mapping or a bool")
    out["enabled"] = bool(out["enabled"])
    if item == "openings_fixed":
        for key in ("dmpc", "dmpc_relative_uf", "auction", "auction_relative_scarcity", "expert", "rolling_horizon",
                    "fuzzy_relative_stress"):
            out[key] = bool(out[key])
    if item == "layer1_tail":
        hours = float(out["hours"])
        if not math.isfinite(hours) or hours < 0.0:
            raise ValueError("evcar_v19.v19e.layer1_tail.hours must be finite and >= 0")
        out["hours"] = hours
    return out


def v19e_on(config: Mapping | None, item: str) -> bool:
    return bool(v19e_settings(config, item)["enabled"])


def v19e_any_on(config: Mapping | None) -> bool:
    return any(v19e_on(config, item) for item in V19E_ITEMS)


# ---------------------------------------------------------------------------------------------- V20 switches
# EXPERIMENTAL. Top level config block
# ``evcar_v20`` (NOT inside evcar_v19). Every item defaults OFF; without the block, or with every item off, the engine is the
# V19F base exactly. The items change only what EVCAR does after the physical restoration of the outage districts
# (restoration = onset + outage_duration_h, the same formula as simulation/causal_driver.py); driver behaviour and the
# elevated window are untouched. They act only where the RA or the DA already acts (EVCAR active, chronological run).
#   da_release_at_restoration       S1: from restoration the DA cut factor f goes to 0 (no cap) at once, or ramps
#                                   linearly from 1 to 0 over ``ramp_h`` hours (0 = immediate). The share after the
#                                   umbrella becomes release_share(share, f), the same algebra as the V19C gradual
#                                   release (floors, U1 minimum and energy guard unchanged: release only raises shares).
#                                   V20B: with
#                                   ``cut_factor`` set (0 to 1, ramp_h must be 0), f is that CONSTANT from restoration
#                                   instead of 0 or the ramp (gene g15 f_post: 1 = current behaviour, 0 = no cut). As in
#                                   S1, a V19C release step in force wins if smaller (min of the two factors), so the cut
#                                   never grows again when the existing release starts. cut_factor >= 1 means S1 does
#                                   not act at all (exactly the S1 off path). cut_factor null (default) = V20A S1.
#   ra_full_scope_after_restoration S2: from restoration until switch off the RA manages every public request (scope C
#                                   semantics) instead of scope B; every lit district (the restored one included) is a
#                                   candidate under the existing reserve, opening and V19C filters.
#   post_restoration_opening        S3: from restoration the RA uses ``opening`` for every lit district instead of the
#                                   method's openings (acts only with evcar_v19.v19d.method_openings on; 1.0 = V19C predicate).
#   urgency_ordered_release         S4: class specific DA cut factors f_class = clip(f x class_factors[class], 0, 1)
#                                   where f is the release factor in force (S1 ramp, V19C step, else 1). With
#                                   ``from_restoration`` the class factors already act from restoration (critical and
#                                   low released first; medium and high keep their cut until the general release).
V20_ITEMS = ("da_release_at_restoration", "ra_full_scope_after_restoration", "post_restoration_opening",
             "urgency_ordered_release")
V20_DEFAULTS = {
    "da_release_at_restoration": {"enabled": False, "ramp_h": 0.0, "cut_factor": None},
    "ra_full_scope_after_restoration": {"enabled": False},
    "post_restoration_opening": {"enabled": False, "opening": 1.0},
    "urgency_ordered_release": {"enabled": False, "from_restoration": True,
                                "class_factors": {"critical": 0.0, "low": 0.0, "medium": 1.0, "high": 1.0}},
}


def v20_block(config: Mapping | None) -> dict:
    raw = (config or {}).get("evcar_v20") if isinstance(config, Mapping) else None
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v20 must be a mapping")
    return dict(raw)


def v20_settings(config: Mapping | None, item: str) -> dict:
    """The settings of one V20 item (defaults overlaid by evcar_v20.<item>)."""
    if item not in V20_ITEMS:
        raise ValueError(f"unknown evcar_v20 item {item!r}")
    out = {k: (dict(v) if isinstance(v, Mapping) else v) for k, v in V20_DEFAULTS[item].items()}
    blk = v20_block(config)
    for key in blk:
        if key not in V20_ITEMS and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v20 item {key!r}")
    raw = blk.get(item)
    if isinstance(raw, bool):
        out["enabled"] = bool(raw)
    elif isinstance(raw, Mapping):
        for key, value in raw.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v20.{item}.{key}")
            if key == "class_factors":
                if not isinstance(value, Mapping) or any(k not in out["class_factors"] for k in value):
                    raise ValueError("evcar_v20.urgency_ordered_release.class_factors keys must be SoC classes")
                merged = dict(out["class_factors"])
                merged.update(value)
                value = merged
            out[key] = value
    elif raw is not None:
        raise ValueError(f"evcar_v20.{item} must be a mapping or a bool")
    out["enabled"] = bool(out["enabled"])
    if item == "da_release_at_restoration":
        ramp = float(out["ramp_h"])
        if not math.isfinite(ramp) or ramp < 0.0:
            raise ValueError("evcar_v20.da_release_at_restoration.ramp_h must be finite and >= 0")
        out["ramp_h"] = ramp
        # V20B: constant cut factor from restoration (None = the V20A S1 behaviour)
        cf = out.get("cut_factor")
        if cf is not None:
            if isinstance(cf, bool):
                raise ValueError("evcar_v20.da_release_at_restoration.cut_factor must be a number in [0, 1] or null")
            cf = float(cf)
            if not (math.isfinite(cf) and 0.0 <= cf <= 1.0):
                raise ValueError("evcar_v20.da_release_at_restoration.cut_factor must lie in [0, 1]")
            if ramp > 0.0:
                raise ValueError("evcar_v20.da_release_at_restoration: cut_factor and ramp_h > 0 cannot be combined")
        out["cut_factor"] = cf
    if item == "post_restoration_opening":
        op = float(out["opening"])
        if not (0.0 <= op <= 1.0):
            raise ValueError("evcar_v20.post_restoration_opening.opening must lie in [0, 1]")
        out["opening"] = op
    if item == "urgency_ordered_release":
        out["from_restoration"] = bool(out["from_restoration"])
        cf = {k: float(v) for k, v in out["class_factors"].items()}
        if any(not (0.0 <= v <= 1.0) for v in cf.values()):
            raise ValueError("evcar_v20.urgency_ordered_release.class_factors must lie in [0, 1]")
        out["class_factors"] = cf
    return out


def v20_on(config: Mapping | None, item: str) -> bool:
    return bool(v20_settings(config, item)["enabled"])


def v20_any_on(config: Mapping | None) -> bool:
    return any(v20_on(config, item) for item in V20_ITEMS)


def v20_restoration_h(config: Mapping | None) -> float | None:
    """Physical restoration time (absolute h) = onset + outage_duration_h, as simulation/causal_driver.py; None when
    the run has no enabled outage."""
    outage = (config or {}).get("outage") if isinstance(config, Mapping) else None
    if not isinstance(outage, Mapping) or not bool(outage.get("enabled", False)):
        return None
    onset = (int(outage.get("injection_day", 1)) - 1) * 24.0 + float(outage.get("outage_start_hour", 0.0))
    return onset + float(outage.get("outage_duration_h", 0.0))


def v20_post_restoration(config: Mapping | None, now_abs: float) -> bool:
    rest = v20_restoration_h(config)
    return rest is not None and float(now_abs) >= rest - 1e-9


def v20_s1_factor(now_abs: float, restoration_h: float | None, ramp_h: float,
                  cut_factor: float | None = None) -> float:
    """S1: the DA cut factor at ``now_abs``: 1 before restoration; from restoration 0 (ramp_h 0) or the linear ramp
    1 - (now - restoration) / ramp_h, at least 0. V20B: with ``cut_factor`` the constant cut_factor from
    restoration."""
    if restoration_h is None or float(now_abs) < float(restoration_h) - 1e-9:
        return 1.0
    if cut_factor is not None:
        return max(0.0, min(1.0, float(cut_factor)))
    if float(ramp_h) <= 0.0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - (float(now_abs) - float(restoration_h)) / float(ramp_h)))


def v20_da_factor(config: Mapping | None, *, now_abs: float, soc_class: str, release_step: int,
                  release_factor: float) -> tuple[float, str] | None:
    """The V20 DA cut factor for one public charge, or None when no V20 DA item acts on it (the share is then left
    exactly as V19F computes it). ``release_step``/``release_factor`` = the V19C gradual release state now."""
    s1 = v20_settings(config, "da_release_at_restoration")
    s4 = v20_settings(config, "urgency_ordered_release")
    if not (s1["enabled"] or s4["enabled"]):
        return None
    post = v20_post_restoration(config, now_abs)
    base = float(release_factor) if int(release_step) > 0 else 1.0
    tags = []
    # V20B: a constant cut_factor >= 1 leaves the cut unchanged, so S1 does not act (the S1 off path exactly)
    s1_identity = s1.get("cut_factor") is not None and float(s1["cut_factor"]) >= 1.0
    s1_acts = bool(s1["enabled"] and post and not s1_identity)
    if s1_acts:
        base = min(base, v20_s1_factor(now_abs, v20_restoration_h(config), s1["ramp_h"], s1.get("cut_factor")))
        tags.append("s1")
    s4_acts = bool(s4["enabled"] and (int(release_step) > 0 or s1_acts or (s4["from_restoration"] and post)))
    f = base
    if s4_acts:
        f = max(0.0, min(1.0, base * float(s4["class_factors"].get(str(soc_class), 1.0))))
        tags.append("s4")
    if not tags:
        return None
    return f, "+".join(tags)


def district_relative_stress(live: Mapping | None, line: Mapping | None) -> dict:
    """V19E: the stress of one lit district RELATIVE TO ITS OWN NORMAL, from the last closed half hour (``live``: uf,
    wait_p95_min, reliability, tlr, nvd_delta, as the activation monitor publishes them) and the district's normal
    lines of the same day type (``line``: uf_p95_max, wait_a_p95_max_min, reliability_on_arrival_min).

    Ratios (1 = at the district's normal line, higher = worse):
      uf     = live UF / UF line
      wait   = live wait P95 / wait line
      rel    = (1 - live reliability) / (1 - on arrival line), on arrival line = min(0.90, value) as the recovery test
      grid   = max(TLR / 1.0, NVD / 0.05) (hard limits; there is no normal grid line), counted only at or above 1
    Excesses = max(0, ratio - 1); ``excess`` = their sum (0 inside the district's normal, as the envelope gaps);
    ``ratio_max`` = the largest service ratio (with the grid ratio only when it is at least 1).
    No live value (no closed half hour yet) or no line: every ratio 0 (``has_live`` False)."""
    out = {"has_live": False, "uf": 0.0, "wait": 0.0, "rel": 0.0, "grid": 0.0, "uf_excess": 0.0,
           "wait_excess": 0.0, "rel_excess": 0.0, "grid_excess": 0.0, "excess": 0.0, "ratio_max": 0.0}
    if not isinstance(live, Mapping) or not isinstance(line, Mapping) or live.get("uf") is None:
        return out

    def _num(value, default=0.0):
        try:
            v = float(value)
        except (TypeError, ValueError):
            return default
        return v if math.isfinite(v) else default

    uf_line = max(1e-9, _num(line.get("uf_p95_max"), 1.0))
    wait_line = max(1e-9, _num(line.get("wait_a_p95_max_min"), 15.0))
    rel_line = min(0.90, _num(line.get("reliability_on_arrival_min"), 0.90))
    uf = max(0.0, _num(live.get("uf")))
    wait = max(0.0, _num(live.get("wait_p95_min")))
    reliability = min(1.0, max(0.0, _num(live.get("reliability"), 1.0)))
    tlr = max(0.0, _num(live.get("tlr")))
    nvd = abs(_num(live.get("nvd_delta")))
    out.update(has_live=True, uf=uf / uf_line, wait=wait / wait_line,
               rel=(1.0 - reliability) / max(1e-9, 1.0 - rel_line),
               grid=max(tlr / V19E_GRID_TLR_LIMIT, nvd / V19E_GRID_NVD_LIMIT))
    for key in ("uf", "wait", "rel", "grid"):
        out[f"{key}_excess"] = max(0.0, out[key] - 1.0)
    out["excess"] = out["uf_excess"] + out["wait_excess"] + out["rel_excess"] + out["grid_excess"]
    out["ratio_max"] = max(out["uf"], out["wait"], out["rel"], out["grid"] if out["grid"] >= 1.0 else 0.0)
    return {k: (float(v) if not isinstance(v, bool) else v) for k, v in out.items()}


def snap_opening(value: float) -> float:
    """An opening on the 10 % grid, nearest step with halves rounded up (0.35 -> 0.4), within [0, 1] (the same
    function as recovery.v2.full.common.snap_opening, which the methods use)."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"opening must be finite, got {value!r}")
    v = max(0.0, min(1.0, v))
    return round(math.floor(v * 10.0 + 0.5 + 1e-9) / 10.0, 10)


def opening_room(free_chargers: float, reserve: float, opening: float) -> int:
    """V19D (variant B, section 132): the room offered to managed cars in a district = (free chargers - reserve) x
    opening, rounded down, at least 0."""
    return max(0, int(math.floor((float(free_chargers) - float(reserve)) * float(opening) + 1e-9)))


def district_open_with_opening(group: str, free_chargers: float, reserve: float, opening: float, *,
                               u1_exempt: bool = True) -> bool:
    """V19D: the district is shown to a managed car of ``group`` when its room is at least one charger. Opening 1 is
    exactly the V19C predicate (district_open_for), so opening 1 everywhere = V19C. U1 ignores the opening when
    ``u1_exempt`` (U1 is never blocked)."""
    if float(opening) >= 1.0 - 1e-12 or (str(group) == "U1" and u1_exempt):
        return district_open_for(group, free_chargers, reserve)
    return opening_room(free_chargers, reserve, opening) >= 1


def spare_buffer_ok(*, free_now: int, en_route_all: int, spare_chargers: int = 1) -> bool:
    """V19C item 1: free chargers now minus EVERY car already heading to the station (whatever its
    arrival) must leave at least one extra free charger before this car takes one: free_now - en_route_all >= 1 + spare."""
    return int(free_now) - int(en_route_all) >= 1 + int(spare_chargers)


def visible_free_with_holds(ports: int, active: int, entries: Iterable[tuple[float, bool]], my_arrival_h: float) -> int:
    """V19C item 2: layer 1 with holds. ``entries`` are (arrival, held) of the other cars heading to the
    building. A plain entry counts when it arrives before this car (as visible_free); a held entry (a car the RA sent)
    counts whatever its arrival time."""
    ahead = sum(1 for t, held in entries if bool(held) or float(t) <= float(my_arrival_h) + 1e-9)
    return max(0, int(ports) - int(active) - int(ahead))


def release_state(elapsed_h: float, *, step_h: float, factors: list[float]) -> tuple[int, float]:
    """V19C item 3: (step, f) for ``elapsed_h`` hours after confirmed recovery. Step 1..n with factor factors[step-1];
    step 0 and f 0.0 once all steps are over (EVCAR off)."""
    idx = int(math.floor(float(elapsed_h) / float(step_h) + 1e-9))
    if idx < 0:
        idx = 0
    if idx >= len(factors):
        return 0, 0.0
    return idx + 1, float(factors[idx])


def release_share(alpha: float, f: float) -> float:
    """V19C item 3: the DA share during the gradual switch off, 1 - f x (1 - share after the umbrella), put UP on the 10 %
    grid (the cut is never more than f x the controller's cut). f = 1 returns the umbrella share."""
    value = 1.0 - float(f) * (1.0 - float(alpha))
    return max(float(alpha), snap_up(min(1.0, max(0.0, value))))


def district_uf_over_limit(uf_live: float | None, uf_reference: float, factor: float) -> bool:
    """V19C item 5: the district's live half hour UF is at or above factor x its normal line (same day type). No live
    value: not limited."""
    if uf_live is None:
        return False
    value = float(uf_live)
    if math.isnan(value):
        return False
    return value >= float(factor) * float(uf_reference) - 1e-12


def free_on_arrival(record: Mapping, end_h: float) -> bool | None:
    """V19C item 4: did this public arrival plug in without waiting and not time out (folder 107 recalc.py: free unless
    the service start lies more than 1e-6 h after the request or the outcome is queue_timeout; a request that ends
    without service has its end as start, as charging_requests.csv). Causal at ``end_h``: still waiting = not free."""
    requested = float(record["absolute_request_h"])
    start = record.get("actual_service_start_h")
    end = record.get("actual_end_h")
    outcome = record.get("outcome")
    if start is None and end is not None and float(end) <= float(end_h) + 1e-9:
        start = end
    if start is None or float(start) > float(end_h) + 1e-9:
        return False
    if str(outcome) == "queue_timeout":
        return False
    return (float(start) - requested) <= 1e-6


GROUPS = ("U1", "U2", "U3", "U4", "U5", "U6", "U7", "U8")
PRIVATE_LATER_GROUPS = ("U4", "U6", "U8")
ALPHA_STEP = 0.1


# ----------------------------------------------------------------------------------------------------------- switches
def block(config: Mapping | None) -> dict:
    raw = (config or {}).get("evcar_v19") if isinstance(config, Mapping) else None
    return dict(raw) if isinstance(raw, Mapping) else {}


def master_on(config: Mapping | None) -> bool:
    return bool(block(config).get("enabled", False))


def on(config: Mapping | None, part: str) -> bool:
    """True when the sub block ``part`` is on (explicit ``enabled`` wins, else the master switch)."""
    if part not in PARTS:
        raise ValueError(f"unknown evcar_v19 part {part!r}")
    blk = block(config)
    sub = blk.get(part)
    if isinstance(sub, Mapping) and sub.get("enabled") is not None:
        return bool(sub.get("enabled"))
    if isinstance(sub, bool):
        return bool(sub)
    return bool(blk.get("enabled", False))


def any_on(config: Mapping | None) -> bool:
    return any(on(config, p) for p in PARTS)


def settings(config: Mapping | None, part: str) -> dict:
    out = dict(_DEFAULTS[part])
    sub = block(config).get(part)
    if isinstance(sub, Mapping):
        for key, value in sub.items():
            if key == "enabled" or str(key).startswith("_"):
                continue
            out[key] = value
    if part == "ra":
        scope = str(out["scope"]).strip().upper()
        if scope not in {"A", "B", "C"}:
            raise ValueError("evcar_v19.ra.scope must be 'A', 'B' or 'C'")
        out["scope"] = scope
        stat = str(out["reserve_history_statistic"]).strip().lower()
        if stat not in {"p50", "p95"}:
            raise ValueError("evcar_v19.ra.reserve_history_statistic must be 'p50' or 'p95'")
        out["reserve_history_statistic"] = stat
        mode = str(out["controller_ra_call"]).strip().lower()
        if mode not in {"coordination_only", "skip"}:
            raise ValueError("evcar_v19.ra.controller_ra_call must be 'coordination_only' or 'skip'")
        out["controller_ra_call"] = mode
        view = str(out["crowded_free_view"]).strip().lower()
        if view not in {"free_now", "layer1"}:
            raise ValueError("evcar_v19.ra.crowded_free_view must be 'free_now' or 'layer1'")
        out["crowded_free_view"] = view
        if not float(out["crowded_drive_min"]) >= 0.0:
            raise ValueError("evcar_v19.ra.crowded_drive_min must be >= 0")
    if part == "da":
        for key in ("floor_critical", "floor_low"):
            if not 0.0 <= float(out[key]) <= 1.0:
                raise ValueError(f"evcar_v19.da.{key} must be within [0, 1]")
    if part == "recovery":
        if float(out["uf_factor"]) <= 0.0:
            raise ValueError("evcar_v19.recovery.uf_factor must be positive")
    return out


# ------------------------------------------------------------------------------------------------------------- groups
def ra_group(*, must_charge: bool, soc_class: str, private_later: bool) -> str:
    """U1 to U8 (spec 3.2, section 81 comment 250). The SoC classes are the engine's own (soc_class_for_percent)."""
    if must_charge:
        return "U1"
    cls = str(soc_class).lower()
    if cls == "critical":
        return "U2"
    if cls == "low":
        return "U4" if private_later else "U3"
    if cls == "medium":
        return "U6" if private_later else "U5"
    if cls == "high":
        return "U8" if private_later else "U7"
    raise ValueError(f"unknown SoC class {soc_class!r}")


def groups_above(group: str) -> tuple[str, ...]:
    return GROUPS[: GROUPS.index(str(group))]


def fallback_history_group(layer: str, soc_class: str) -> str:
    """Group of a normal run request that carries no V19 group label (provisional V16 input): the class without the
    private later split, i.e. the conservative N group. Used only by the normal lines builder."""
    return ra_group(must_charge=str(layer).startswith("L0"), soc_class=soc_class, private_later=False)


# ------------------------------------------------------------------------------------------------------------ reserve
# Point 9 hook (spec 14; coordinator correction 21 Oct 2026, item 3): a per method callable
# (group, district, context) -> factor that scales the reserve. Default 1.0 for every method. No method
# specific logic is defined here; point 9 registers its callables in this mapping (key = controller_id).
RESERVE_STRICTNESS_HOOKS: dict[str, Callable[[str, int, Mapping | None], float]] = {}


def reserve_strictness(controller_id: str | None, group: str, district: int, context: Mapping | None = None) -> float:
    hook = RESERVE_STRICTNESS_HOOKS.get(str(controller_id)) if controller_id is not None else None
    if hook is None:
        return 1.0
    value = float(hook(str(group), int(district), context))
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"reserve strictness hook of {controller_id} returned {value!r}")
    return value


def expected_by_group(*, history: Mapping[str, float] | None, live: Mapping[str, float] | None) -> dict[str, float]:
    """Expected requests in the next 30 min per group: the higher of the normal history and the live last 30 min
    count (spec 3.3), taken per group."""
    h = history or {}
    l = live or {}
    return {g: max(float(h.get(g, 0.0) or 0.0), float(l.get(g, 0.0) or 0.0)) for g in GROUPS}


def group_reserve(group: str, expected: Mapping[str, float], strictness: float = 1.0) -> float:
    """Free chargers a car of ``group`` must leave in the district: the expected requests of every group above it.
    U1 and U2 may take the last free charger (reserve 0)."""
    if group in ("U1", "U2"):
        return 0.0
    return float(strictness) * sum(float(expected.get(g, 0.0)) for g in groups_above(group))


def history_above_counts(lines: Mapping | None, statistic: str, district: int, day_type: str, half_hour: int) -> dict:
    """V19B (checker R16): the normal history of the COMBINED count of the groups above each group (spec 3.3, log 77
    and 80): per group G the statistic (P50 or P95) over the normal production days of the number of requests of all
    groups above G in one (district, day type, half hour). Written by tools/build_evcar_v19_normal_lines.py (V19B) as
    request_history_above. A file without it cannot give the combined statistic: fail closed."""
    if not lines:
        return {}
    above = lines.get("request_history_above")
    if not isinstance(above, Mapping):
        raise ValueError("evcar_v19 normal lines file has no request_history_above (the combined count of the groups "
                         "above); rebuild it with the V19B tools/build_evcar_v19_normal_lines.py")
    row = (((above.get(str(statistic)) or {}).get(str(int(district))) or {}).get(str(day_type)) or {})
    out = {}
    for g in GROUPS:
        values = row.get(g)
        if isinstance(values, (list, tuple)) and len(values) == 48:
            out[g] = float(values[int(half_hour) % 48])
    return out


def live_above_count(live_by_group: Mapping[str, float] | None, group: str) -> float:
    """The live count of the last 30 min of all groups above ``group`` (one combined count)."""
    l = live_by_group or {}
    return float(sum(float(l.get(g, 0.0) or 0.0) for g in groups_above(group)))


def combined_reserve(group: str, *, history_above: float, live_above: float, strictness: float = 1.0) -> float:
    """V19B (checker R16): the reserve of ``group`` = the expected requests of all groups above it in the next 30 min,
    as ONE combined count: the higher of the history statistic of the combined count and the live combined count of
    the last 30 min (not a sum of per group values). U1 and U2 may take the last free charger (reserve 0)."""
    if group in ("U1", "U2"):
        return 0.0
    return float(strictness) * max(float(history_above or 0.0), float(live_above or 0.0))


def district_open_for(group: str, free_chargers: float, reserve: float) -> bool:
    """V19B: the one predicate of the RA list and the DA deferral, with U1 and U2 always allowed the last free charger
    (spec 3.3), whatever the free count says."""
    if str(group) in ("U1", "U2"):
        return True
    return district_open(free_chargers, reserve)


def district_open(free_chargers: float, reserve: float) -> bool:
    """One predicate for the RA list and the DA deferral (spec 11.5: a DA deferral equals the RA's empty list): the
    car may take a charger in the district when, after taking it, at least the reserve stays free."""
    return float(free_chargers) - 1.0 >= float(reserve) - 1e-9


def visible_free(ports: int, active: int, arrivals_ahead: Iterable[float], my_arrival_h: float) -> int:
    """Layer 1 (spec 2): chargers free now minus the cars (any car) that will reach this building before this car.
    A tie in arrival time counts as ahead."""
    ahead = sum(1 for t in arrivals_ahead if float(t) <= float(my_arrival_h) + 1e-9)
    return max(0, int(ports) - int(active) - int(ahead))


# ------------------------------------------------------------------------------------------------------- DA umbrella
def snap_down(alpha: float) -> float:
    return max(0.0, min(1.0, math.floor(float(alpha) / ALPHA_STEP + 1e-9) * ALPHA_STEP))


def snap_up(alpha: float) -> float:
    return max(0.0, min(1.0, math.ceil(float(alpha) / ALPHA_STEP - 1e-9) * ALPHA_STEP))


def snap_nearest(alpha: float) -> float:
    return max(0.0, min(1.0, round(float(alpha) / ALPHA_STEP) * ALPHA_STEP))


def u1_min_alpha(*, base_soc: float, own_target_soc: float, need_soc: float) -> float:
    """Smallest share on the 10 % grid that lets a must charge car reach its next stop safely (spec 11.2): the new
    target base + alpha x (own target - base) must reach need_soc. At least 0.1 (never 0)."""
    base, target, need = float(base_soc), float(own_target_soc), float(need_soc)
    if need <= base + 1e-9:
        return ALPHA_STEP
    if target <= base + 1e-9:
        return 1.0
    return max(ALPHA_STEP, snap_up(min(1.0, (need - base) / (target - base))))


def need_soc_next_stop(*, soc_floor_percent: float, trip_energy_pp: float, safety_margin_fraction: float,
                       safety_alpha: float) -> float:
    """The SoC a must charge car needs for its next stop with the reserve: the terms of the engine's L0 rule
    (hierarchical.py gridfix23 B: class floor + trip + safety margin, at least the destination floor + trip)."""
    dest_floor_pp = 100.0 * (1.0 - float(safety_alpha))
    return min(100.0, max(float(soc_floor_percent) + float(trip_energy_pp) + 100.0 * float(safety_margin_fraction),
                          dest_floor_pp + float(trip_energy_pp)))


def da_umbrella(alpha: float, *, group: str, soc_class: str, ra_sent: bool, district_open_for_group: bool,
                u1_alpha_min: float = ALPHA_STEP, floor_critical: float = 0.8, floor_low: float = 0.5
                ) -> tuple[float, str]:
    """The DA umbrella, the same for every controller (spec 11, sections 92 to 96).

    Returns (share, rule). The controller's share is put on the 10 % grid (nearest step) and then:
    - U6 and U8 get 0 exactly when their district is below the group's reserve (not for a car the RA sent);
    - U1 at least the share that reaches the next stop safely (never 0);
    - critical at least floor_critical, low at least floor_low (all controllers);
    - a car the RA sent, U5, U7, and U6/U8 in an open district: never 0 (at least 0.1).
    """
    group = str(group)
    cls = str(soc_class).lower()
    if group in ("U6", "U8") and not ra_sent and not district_open_for_group:
        return 0.0, "u6_u8_district_below_reserve"
    value = snap_nearest(alpha)
    low = 0.0
    rules = []
    if group == "U1":
        low = max(low, float(u1_alpha_min), ALPHA_STEP)
        rules.append("u1_next_stop")
    if cls == "critical":
        low = max(low, float(floor_critical))
        rules.append("floor_critical")
    elif cls == "low":
        low = max(low, float(floor_low))
        rules.append("floor_low")
    if ra_sent:
        low = max(low, ALPHA_STEP)
        rules.append("ra_sent_never_0")
    if group in ("U5", "U7", "U6", "U8"):
        low = max(low, ALPHA_STEP)
        rules.append("never_0")
    low = snap_up(low)
    if value < low - 1e-12:
        return low, "raised:" + "+".join(rules)
    return value, "controller"


def energy_floor_applies(group: str, ra_sent: bool, soc_class: str | None = None, floors: bool = False) -> bool:
    """V19B (checker R30, R32, R33): the cases whose "never 0" must mean energy actually delivered: U1, a car the RA
    sent, U5 and U7 (spec 11.2, 11.4 and 11.5). V19C item 6 (``floors``): also the critical (0.8) and low (0.5) cars."""
    if bool(floors) and str(soc_class or "").lower() in ("critical", "low"):
        return True
    return bool(ra_sent) or str(group) in ("U1", "U5", "U7")


def min_share_for_energy(*, top_up_kwh: float, threshold_kwh: float, floor: float = ALPHA_STEP) -> float:
    """V19B: the smallest share on the 10 % grid that delivers at least the engine's public skip threshold, i.e.
    max(floor, threshold / top up), snapped up to the grid and capped at 1.0 (a top up below the threshold gives 1.0;
    the engine then skips the charge as it would without EVCAR)."""
    top_up = float(top_up_kwh)
    if top_up <= 1e-12:
        return 1.0
    return min(1.0, max(snap_up(float(floor)), snap_up(min(1.0, float(threshold_kwh) / top_up))))


def raise_share_for_energy(alpha: float, energy_at: Callable[[float], tuple[float, float]], *, threshold_kwh: float,
                           energy_floor: bool, need_soc: float | None = None) -> tuple[float, bool]:
    """V19B: the execution guard at the charger. ``energy_at(share)`` returns (target SoC, energy kWh) for a share with
    the car's exact SoC and own target (the engine's own target function). From the umbrella's share upward on the
    10 % grid, the first share that gives (a) at least ``threshold_kwh`` when ``energy_floor`` and (b) at least
    ``need_soc`` (U1: the next stop with the reserve; capped by the own target at share 1). Returns (share, raised)."""
    start = max(snap_nearest(alpha), 0.0)
    full_target = float(energy_at(1.0)[0])
    need = None if need_soc is None else min(float(need_soc), full_target)

    def ok(share: float) -> bool:
        target, energy = energy_at(share)
        if energy_floor and float(energy) < float(threshold_kwh) - 1e-9:
            return False
        if need is not None and float(target) < need - 1e-9:
            return False
        return True

    share = start
    while share < 1.0 - 1e-9 and not ok(share):
        share = min(1.0, round(share + ALPHA_STEP, 10))
    return share, bool(share > start + 1e-9)


# --------------------------------------------------------------------------------------------------------- calendar
def weekday_index(day: int, *, warmup_days: int, production_start_weekday: int) -> int:
    """outage.build_day_type_calendar: 0 Monday ... 6 Sunday."""
    day = int(day)
    if day <= int(warmup_days):
        return (day - 1) % 7
    return (int(production_start_weekday) + day - int(warmup_days) - 1) % 7


def calendar_from_config(config: Mapping) -> dict:
    dtc = config.get("day_type_calendar") or {}
    return {"warmup_days": int((config.get("simulation") or {}).get("warmup_days", 0)),
            "production_start_weekday": int(dtc.get("production_start_weekday", 0))}


def window_day_type(start_abs_h: float, *, window_h: float = 24.0, bin_h: float = 0.5, calendar: Mapping) -> str:
    """'weekend' when the window touches Saturday or Sunday (section 53), else 'weekday'."""
    first_day = int(math.floor((float(start_abs_h) + 1e-9) / 24.0)) + 1
    last_day = int(math.floor((float(start_abs_h) + float(window_h) - float(bin_h) + 1e-9) / 24.0)) + 1
    for day in range(first_day, last_day + 1):
        if weekday_index(day, **calendar) >= 5:
            return "weekend"
    return "weekday"


def day_type_of(abs_h: float, calendar: Mapping) -> str:
    day = int(math.floor((float(abs_h) + 1e-9) / 24.0)) + 1
    return "weekend" if weekday_index(day, **calendar) >= 5 else "weekday"


# --------------------------------------------------------------------------------------------------- normal lines
def load_normal_lines(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != "evcar_v19-normal-lines-1":
        raise ValueError(f"{path}: not a evcar_v19 normal lines file (schema evcar_v19-normal-lines-1)")
    districts = payload.get("recovery_lines") or {}
    for d in range(1, 7):
        for dt in ("weekday", "weekend"):
            row = ((districts.get(str(d)) or {}).get(dt))
            if not isinstance(row, Mapping):
                raise ValueError(f"{path}: missing recovery line D{d} {dt}")
            for key in ("uf_p95_max", "reliability_min", "wait_a_p95_max_min", "long_waits_max"):
                value = row.get(key)
                if value is None or not math.isfinite(float(value)):
                    raise ValueError(f"{path}: D{d} {dt} {key} missing or not finite")
    return payload


def window_limits(lines: Mapping, district: int, day_type: str, rule: Mapping, *, on_arrival: bool = False) -> dict:
    row = lines["recovery_lines"][str(int(district))][str(day_type)]
    long_max = float(row["long_waits_max"])
    out = {
        "uf_reference": float(row["uf_p95_max"]),
        "uf_p95_limit": float(rule["uf_factor"]) * float(row["uf_p95_max"]),
        "reliability_limit": min(float(rule["reliability_floor"]), float(row["reliability_min"])),
        "wait_limit_min": max(float(rule["wait_floor_min"]), float(row["wait_a_p95_max_min"])),
        "long_waits_limit": max(float(rule["long_wait_multiplier"]) * long_max, long_max + float(rule["long_wait_additive"])),
    }
    if on_arrival:
        # V19C item 4: line = min(0.90, the lowest normal window value of the district and day type)
        value = row.get("reliability_on_arrival_min")
        if value is None or not math.isfinite(float(value)):
            raise ValueError(f"evcar_v19 normal lines: D{district} {day_type} has no reliability_on_arrival_min; rebuild "
                             "the file with the V19C tools/build_evcar_v19_normal_lines.py")
        out["reliability_on_arrival_limit"] = min(float(rule["reliability_floor"]), float(value))
    return out


def check_on_arrival_lines(lines: Mapping) -> None:
    """V19C item 4: fail closed when the normal lines file has no on arrival line."""
    for d in range(1, 7):
        for dt in ("weekday", "weekend"):
            value = ((lines.get("recovery_lines") or {}).get(str(d)) or {}).get(dt, {}).get("reliability_on_arrival_min")
            if value is None or not math.isfinite(float(value)):
                raise ValueError(f"evcar_v19 normal lines: D{d} {dt} has no reliability_on_arrival_min (V19C item 4); "
                                 "rebuild the file with the V19C tools/build_evcar_v19_normal_lines.py")


def history_counts(lines: Mapping | None, statistic: str, district: int, day_type: str, half_hour: int) -> dict:
    if not lines:
        return {}
    hist = ((lines.get("request_history") or {}).get(str(statistic)) or {})
    row = ((hist.get(str(int(district))) or {}).get(str(day_type)) or {})
    out = {}
    for g in GROUPS:
        values = row.get(g)
        if isinstance(values, (list, tuple)) and len(values) == 48:
            out[g] = float(values[int(half_hour) % 48])
    return out


def _round_to(value: float, resolution: float) -> float:
    return round(float(value) / float(resolution)) * float(resolution)


def evaluate_window(metrics: Mapping, limits: Mapping, rule: Mapping, *, reliability_on_arrival: bool = False) -> list[str]:
    """Failure reasons of one district window under the rule (section 53); [] = passes.

    metrics: uf_values (every half hour), uf_p95, tlr_max, nvd_delta_max, all_powered, all_power_flow_valid,
    attempts, terminal_intentions, reliability (None without terminal intentions), wait_a_p95_min, long_waits.
    V19C item 4 (``reliability_on_arrival``): reliability is the on arrival share (metrics arrivals and
    reliability_on_arrival) against limits reliability_on_arrival_limit; a district with no arrivals is not judged on
    it; the old 'served in the end' value stays in the metrics and is not tested.
    """
    reasons = []
    if not bool(metrics.get("all_powered", False)):
        reasons.append("unpowered_bin")
    if not bool(metrics.get("all_power_flow_valid", False)):
        reasons.append("invalid_power_flow")
    tlr = float(metrics.get("tlr_max", float("nan")))
    nvd = float(metrics.get("nvd_delta_max", float("nan")))
    if not (math.isfinite(tlr) and tlr <= float(rule["tlr_max"]) + 1e-12):
        reasons.append("tlr_limit")
    if not (math.isfinite(nvd) and nvd <= float(rule["nvd_delta_max"]) + 1e-12):
        reasons.append("nvd_delta_limit")
    no_requests = int(metrics.get("attempts", 0)) == 0 and int(metrics.get("terminal_intentions", 0)) == 0
    if no_requests:
        return reasons  # section 53: no requests, judged on the grid line only
    uf_values = [float(v) for v in (metrics.get("uf_values") or [])]
    if not uf_values or not all(math.isfinite(v) for v in uf_values):
        reasons.append("uf_missing")
    else:
        if any(v >= float(rule["uf_absolute_max"]) - 1e-12 for v in uf_values):
            reasons.append("uf_half_hour_at_1")
        if float(metrics["uf_p95"]) > float(limits["uf_p95_limit"]) + 1e-12:
            reasons.append("uf_p95_relative_limit")
    if reliability_on_arrival:
        rel = metrics.get("reliability_on_arrival")
        if int(metrics.get("arrivals", 0)) > 0:
            if rel is None or not math.isfinite(float(rel)):
                reasons.append("reliability_on_arrival_missing")
            elif float(rel) < float(limits["reliability_on_arrival_limit"]) - 1e-12:
                reasons.append("reliability_on_arrival")
    else:
        rel = metrics.get("reliability")
        if int(metrics.get("terminal_intentions", 0)) > 0:
            if rel is None or not math.isfinite(float(rel)):
                reasons.append("reliability_missing")
            elif float(rel) < float(limits["reliability_limit"]) - 1e-12:
                reasons.append("reliability")
    wait = metrics.get("wait_a_p95_min")
    if wait is not None and math.isfinite(float(wait)):
        res = float(rule["wait_resolution_min"])
        if _round_to(float(wait), res) > _round_to(float(limits["wait_limit_min"]), res) + 1e-9:
            reasons.append("wait_attempt")
    if float(metrics.get("long_waits", 0)) > float(limits["long_waits_limit"]) + 1e-9:
        reasons.append("long_waits")
    return reasons


def percentile(values: Iterable[float], q: float) -> float:
    """Linear percentile, identical to evcar_activation._percentile and folder 101 common.pct."""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return float("nan")
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * float(q)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (1.0 - (pos - lo)) + ordered[hi] * (pos - lo)


def stays_recovered(window_trace: list[Mapping], restoration_h: float, *, confirmation_windows: int = 48,
                    step_h: float = 0.5) -> dict:
    """Recovery time reported (section 53): the first window start after which every window to the run end passes,
    read from the run afterwards. A run whose last window fails is 'not recovered within run'.

    V19B (censoring flag): the recovery is confirmed only when the passing streak after the last failure holds at least
    ``confirmation_windows`` consecutive window starts. A streak is 48 window starts: 24 h of starts at half hour steps
    (the same streak that switches EVCAR off). When the run ends before such a streak completes, the status is
    'not confirmed recovered within the run' (censored), even when the last windows pass; the start of that open
    streak is reported only as unconfirmed."""
    rows = sorted(window_trace, key=lambda r: float(r["window_start_h"]))
    streak_def = (f"{int(confirmation_windows)} consecutive passing window starts ({int(confirmation_windows)} x "
                  f"{float(step_h):g} h = {int(confirmation_windows) * float(step_h):g} h of starts) after the last failure")
    base = {"confirmation_windows": int(confirmation_windows), "streak_definition": streak_def}
    if not rows:
        return {**base, "status": "no_window_evaluated", "censored": None, "confirmed_within_run": False,
                "stays_recovered_start_h": None, "stays_recovered_after_restoration_h": None,
                "first_pass_after_restoration_h": None, "final_passing_streak_windows": 0,
                "unconfirmed_streak_start_h": None}
    first_pass = next((r for r in rows if r["passes"]), None)
    first_pass_rel = None if first_pass is None else float(first_pass["window_start_h"]) - float(restoration_h)
    if not rows[-1]["passes"]:
        return {**base, "status": "not recovered within run", "censored": False, "confirmed_within_run": False,
                "stays_recovered_start_h": None, "stays_recovered_after_restoration_h": None,
                "first_pass_after_restoration_h": first_pass_rel, "final_passing_streak_windows": 0,
                "unconfirmed_streak_start_h": None}
    last_fail = max((i for i, r in enumerate(rows) if not r["passes"]), default=-1)
    start = float(rows[last_fail + 1]["window_start_h"])
    streak = len(rows) - (last_fail + 1)
    span = int(round((float(rows[-1]["window_start_h"]) - start) / float(step_h))) + 1
    if streak != span:
        raise ValueError("evcar_v19 window trace has a gap in the final passing streak")
    if streak < int(confirmation_windows):
        return {**base, "status": "not confirmed recovered within the run", "censored": True,
                "confirmed_within_run": False, "stays_recovered_start_h": None,
                "stays_recovered_after_restoration_h": None, "first_pass_after_restoration_h": first_pass_rel,
                "final_passing_streak_windows": int(streak), "unconfirmed_streak_start_h": start,
                "unconfirmed_streak_start_after_restoration_h": start - float(restoration_h)}
    return {**base, "status": "recovered", "censored": False, "confirmed_within_run": True,
            "stays_recovered_start_h": start, "stays_recovered_after_restoration_h": start - float(restoration_h),
            "first_pass_after_restoration_h": first_pass_rel, "final_passing_streak_windows": int(streak),
            "unconfirmed_streak_start_h": None}


# ---------------------------------------------------------------------------------------------- V21 switches
# EXPERIMENTAL. Top level
# config block ``evcar_v21`` (NOT inside evcar_v19 or evcar_v20). Every item defaults OFF; without the block, or with every item
# off, the engine is engine_v20b_postoutage exactly (and, without evcar_v20 too, the V19F base). The items change only the
# District Charging Agent's share of a public charge (management of charging); no driver rule, no admission list, no
# recovery rule and no release schedule changes. A share is only ever RAISED (a U6/U8 reserve deferral, share 0, is
# never raised; floors, the U1 minimum and the energy guard are unchanged).
#   da_repayment_topup        M1: a car whose public charge got a DA share below 1 during the outage (onset <= t <
#                             restoration) gets share 1 at its next ``charges`` distinct public requests from
#                             restoration (0 = every request) while t < restoration + ``horizon_h``.
#   da_release_inside_normal  M2: from restoration, a public charge in a lit district whose relative stress against its
#                             own normal lines (district_relative_stress of the last closed half hour, the V19E quantity
#                             of the controller and the openings) is at most ``max_excess`` gets share 1. Without a live
#                             value the cut stays (``require_live`` true) or is released (false).
#   da_outage_spare_release   M3: during the outage (onset <= t < restoration), a public charge in a lit district whose
#                             free chargers (the DA's own free count) are at least ``min_free_share`` of its chargers
#                             gets share 1.
#   da_outage_public_debt     M4 (engine_v21b, debt aware DA during the outage): during the outage, a public charge of
#                             a car WITHOUT a private (home or work) charging option later (the request's private later
#                             flag of the RA groups, spec 3.2: U3, U5, U7, and U1/U2 cars without private later) gets
#                             share 1, so a car that can only repay publicly carries no cut; cars with a private option
#                             later keep the policy's cut. ``soc_classes`` limits it to the listed SoC classes.
V21_ITEMS = ("da_repayment_topup", "da_release_inside_normal", "da_outage_spare_release", "da_outage_public_debt")
V21_DEFAULTS = {
    "da_repayment_topup": {"enabled": False, "charges": 1, "horizon_h": 72.0},
    "da_release_inside_normal": {"enabled": False, "max_excess": 0.0, "require_live": True},
    "da_outage_spare_release": {"enabled": False, "min_free_share": 0.5},
    "da_outage_public_debt": {"enabled": False, "soc_classes": ["critical", "low", "medium", "high"]},
}


def v21_block(config: Mapping | None) -> dict:
    raw = (config or {}).get("evcar_v21") if isinstance(config, Mapping) else None
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21 must be a mapping")
    return dict(raw)


def _v21_number(item: str, key: str, value, lo: float, hi: float | None = None, integer: bool = False):
    if isinstance(value, bool) or value is None:
        raise ValueError(f"evcar_v21.{item}.{key} must be a number")
    v = float(value)
    if not math.isfinite(v) or v < lo or (hi is not None and v > hi):
        raise ValueError(f"evcar_v21.{item}.{key} must lie in [{lo}, {hi if hi is not None else 'inf'}]")
    if integer:
        if v != int(v):
            raise ValueError(f"evcar_v21.{item}.{key} must be an integer")
        return int(v)
    return v


def v21_settings(config: Mapping | None, item: str) -> dict:
    """The settings of one V21 item (defaults overlaid by evcar_v21.<item>); strict keys and ranges."""
    if item not in V21_ITEMS:
        raise ValueError(f"unknown evcar_v21 item {item!r}")
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in V21_DEFAULTS[item].items()}
    blk = v21_block(config)
    for key in blk:
        if key not in V21_ITEMS and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21 item {key!r}")
    raw = blk.get(item)
    if isinstance(raw, bool):
        out["enabled"] = bool(raw)
    elif isinstance(raw, Mapping):
        for key, value in raw.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v21.{item}.{key}")
            out[key] = value
    elif raw is not None:
        raise ValueError(f"evcar_v21.{item} must be a mapping or a bool")
    if not isinstance(out["enabled"], bool):
        raise ValueError(f"evcar_v21.{item}.enabled must be a bool")
    if item == "da_repayment_topup":
        out["charges"] = _v21_number(item, "charges", out["charges"], 0, None, integer=True)
        out["horizon_h"] = _v21_number(item, "horizon_h", out["horizon_h"], 0.0)
    elif item == "da_release_inside_normal":
        out["max_excess"] = _v21_number(item, "max_excess", out["max_excess"], 0.0)
        if not isinstance(out["require_live"], bool):
            raise ValueError("evcar_v21.da_release_inside_normal.require_live must be a bool")
    elif item == "da_outage_spare_release":
        out["min_free_share"] = _v21_number(item, "min_free_share", out["min_free_share"], 0.0, 1.0)
    elif item == "da_outage_public_debt":
        cl = out["soc_classes"]
        if not isinstance(cl, list) or not cl or any(c not in ("critical", "low", "medium", "high") for c in cl):
            raise ValueError("evcar_v21.da_outage_public_debt.soc_classes must be a non empty list of SoC classes")
        out["soc_classes"] = [str(c) for c in cl]
    return out


def v21_on(config: Mapping | None, item: str) -> bool:
    return bool(v21_settings(config, item)["enabled"])


def v21_any_on(config: Mapping | None) -> bool:
    if not v21_block(config):
        return False
    return any(v21_on(config, item) for item in V21_ITEMS)


def v21_onset_h(config: Mapping | None) -> float | None:
    """Outage onset (absolute h) = (injection_day - 1) x 24 + outage_start_hour, the formula of v20_restoration_h."""
    rest = v20_restoration_h(config)
    if rest is None:
        return None
    return rest - float(((config or {}).get("outage") or {}).get("outage_duration_h", 0.0))


def v21_phase(config: Mapping | None, now_abs: float) -> str:
    """'none' (no enabled outage), 'before', 'outage' (onset <= t < restoration) or 'post' (t >= restoration)."""
    rest = v20_restoration_h(config)
    if rest is None:
        return "none"
    onset = v21_onset_h(config)
    t = float(now_abs)
    if t >= rest - 1e-9:
        return "post"
    if t >= onset - 1e-9:
        return "outage"
    return "before"


def v21_da_share(*, alpha: float, phase: str, now_abs: float, restoration_h: float | None,
                 topup: dict | None = None, inside_normal: dict | None = None, spare: dict | None = None,
                 agent_capped_in_outage: bool = False, topups_used: int = 0, request_already_topped: bool = False,
                 relative_excess: float | None = None, free_chargers: float | None = None,
                 district_chargers: float | None = None, public_debt: dict | None = None,
                 private_later: bool | None = None, soc_class: str | None = None) -> tuple[float, list[str]]:
    """The V21 share for one public charge (pure). ``alpha`` = the share after the umbrella, the V19C release and
    V20. Returns (share, tags of the items that raised it). Only raises; a share of 0 (reserve deferral) stays 0.
    ``topup``/``inside_normal``/``spare`` = the settings of an item that is ON (None = off)."""
    a = float(alpha)
    if a <= 1e-12 or a >= 1.0 - 1e-12:
        return a, []
    tags = []
    if phase == "post" and restoration_h is not None:
        if topup is not None and agent_capped_in_outage and float(now_abs) < float(restoration_h) + float(topup["horizon_h"]) - 1e-9:
            if request_already_topped or int(topup["charges"]) == 0 or int(topups_used) < int(topup["charges"]):
                tags.append("m1_topup")
        if inside_normal is not None:
            if relative_excess is None:
                if not bool(inside_normal["require_live"]):
                    tags.append("m2_no_live")
            elif float(relative_excess) <= float(inside_normal["max_excess"]) + 1e-12:
                tags.append("m2_inside_normal")
    elif phase == "outage":
        if spare is not None and free_chargers is not None and district_chargers:
            if float(free_chargers) >= float(spare["min_free_share"]) * float(district_chargers) - 1e-9:
                tags.append("m3_spare")
        if public_debt is not None and private_later is False and str(soc_class) in public_debt["soc_classes"]:
            tags.append("m4_public_debt")
    if tags:
        return 1.0, tags
    return a, []


# ---------------------------------------------------------------------------------------------- V21D switches
# EXPERIMENTAL (folder 175 solutions_v2, 
# 26 Oct 2026). Top level config block ``evcar_v21d`` (NOT inside evcar_v19, evcar_v20 or evcar_v21). Every item defaults OFF; without
# the block, or with every item off, the engine is engine_v21c_postoutage_solutions exactly. One item:
#   ra_repayment_routing  M6, managed repayment routing after restoration (Redistribution Agent, RA). From restoration
#                         until the controller's existing withdrawal (the RA is called only while EVCAR's recovery
#                         decision is active), a public request of an eligible car is offered the chargers of
#                         DESTINATION districts, by the existing RA machinery: the existing candidate list (reachable
#                         with the safety margin, lit, compatible, the Layer 1 view of free chargers, failed chargers
#                         excluded), the existing group reserve predicate of each district (district_open_for), and the
#                         existing choice rule (the driver takes the nearest charger shown). Extra rule: the one way
#                         drive to the offered charger may exceed the drive to the car's own choice by at most
#                         ``max_extra_min`` minutes. An empty offer changes nothing (the base RA decision follows): no
#                         denial of service, no time shifting, no share change.
#     eligible car (scope "cohort"): a car of the outage cut decision cohort (a DA share below 1 for one of its public
#                         charges during the outage, the M1 definition of engine_v21c; registered by this item even when
#                         M1 is off) whose own charger lies in a lit district that is not a destination.
#     eligible car (scope "all"): the cohort cars as above, plus any public request whose own charger lies in a lit
#                         district other than the restored one whose live relative UF (district_relative_stress 'uf':
#                         last closed half hour UF / the district's own normal line uf_p95_max of the day type, the V19E
#                         quantity of the controller) is above ``source_rel_uf``.
#     destination district: lit, not the car's own district, and (a) a restored district (an outage district, lit
#                         again) when ``include_restored``, with relative UF at most ``spare_rel_uf`` or no live value,
#                         or (b) any other lit district with a live relative UF at most ``spare_rel_uf`` when
#                         ``include_spare``.
#   Nothing reads the figure measure, its normal base, its 0.05 floor, its receiving set or the time of day.
#   ra_restored_shortlist (engine v21e,  v19 section 4; the PRIMARY M6 arm, "M6r") a conditional shortlist
#                         preference for the outage cut decision cohort only: after restoration, while EVCAR is active,
#                         at a decision with an ordinary destination (the car's own station), when the ordinary
#                         destination lies in a lit, non restored district classified stressed by the policy's own
#                         classification (district_relative_stress 'excess' of the last closed half hour above the
#                         policy's near normal boundary b1, the NSGA hook's level rule) and a restored district is
#                         classified near normal (excess <= b1, live value required), the RA shows ONLY the restored
#                         stations that (i) keep at least one free charger in the car's Layer 1 view, (ii) pass the
#                         existing group reserve predicate and the existing openings (method openings, with the P3
#                         V20 S3 post restoration opening when the policy has it), (iii) add at most
#                         ``max_extra_rt_min`` minutes of ROUND TRIP drive against the ordinary destination (engine
#                         network lookups) and (iv) have a forecast net attainable energy no lower than the ordinary
#                         destination (attainable CHARGE energy min(energy to the public target, power x (remaining
#                         dwell - round trip) x efficiency); the extra drive energy is bounded by the travel gate and
#                         logged; no DA call, the share is the same decision for both).
#                         The driver takes the nearest station of that shortlist. Empty shortlist: the base RA decision
#                         follows unchanged (fallback). Every evaluated decision is logged to
#                         evcar_v21d_m6r_decisions.jsonl in the run folder.
V21D_ITEMS = ("ra_repayment_routing", "ra_restored_shortlist")
V21D_SCOPES = ("cohort", "all")
V21D_DEFAULTS = {
    "ra_repayment_routing": {"enabled": False, "scope": "cohort", "spare_rel_uf": 0.5, "source_rel_uf": 1.0,
                             "max_extra_min": 10.0, "include_restored": True, "include_spare": True},
    "ra_restored_shortlist": {"enabled": False, "max_extra_rt_min": 5.0},
}


def v21d_block(config: Mapping | None) -> dict:
    raw = (config or {}).get("evcar_v21d") if isinstance(config, Mapping) else None
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21d must be a mapping")
    return dict(raw)


def v21d_settings(config: Mapping | None, item: str) -> dict:
    """The settings of one V21D item (defaults overlaid by evcar_v21d.<item>); strict keys, types and ranges."""
    if item not in V21D_ITEMS:
        raise ValueError(f"unknown evcar_v21d item {item!r}")
    out = dict(V21D_DEFAULTS[item])
    blk = v21d_block(config)
    for key in blk:
        if key not in V21D_ITEMS and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21d item {key!r}")
    raw = blk.get(item)
    if isinstance(raw, bool):
        out["enabled"] = bool(raw)
    elif isinstance(raw, Mapping):
        for key, value in raw.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v21d.{item}.{key}")
            out[key] = value
    elif raw is not None:
        raise ValueError(f"evcar_v21d.{item} must be a mapping or a bool")
    if not isinstance(out["enabled"], bool):
        raise ValueError(f"evcar_v21d.{item}.enabled must be a bool")
    if item == "ra_restored_shortlist":
        out["max_extra_rt_min"] = _v21_number(item, "max_extra_rt_min", out["max_extra_rt_min"], 0.0, 120.0)
        return out
    for key in ("include_restored", "include_spare"):
        if not isinstance(out[key], bool):
            raise ValueError(f"evcar_v21d.{item}.{key} must be a bool")
    if out["scope"] not in V21D_SCOPES:
        raise ValueError(f"evcar_v21d.{item}.scope must be one of {V21D_SCOPES}")
    out["spare_rel_uf"] = _v21_number(item, "spare_rel_uf", out["spare_rel_uf"], 0.0)
    out["source_rel_uf"] = _v21_number(item, "source_rel_uf", out["source_rel_uf"], 0.0)
    out["max_extra_min"] = _v21_number(item, "max_extra_min", out["max_extra_min"], 0.0, 120.0)
    if not (out["include_restored"] or out["include_spare"]):
        raise ValueError(f"evcar_v21d.{item}: include_restored and include_spare cannot both be false")
    return out


def v21d_on(config: Mapping | None, item: str) -> bool:
    return bool(v21d_settings(config, item)["enabled"])


def v21d_any_on(config: Mapping | None) -> bool:
    if not v21d_block(config):
        return False
    return any(v21d_on(config, item) for item in V21D_ITEMS)


def v21d_outage_districts(config: Mapping | None) -> set[int]:
    """The configured outage districts (they are the restored districts after restoration)."""
    outage = (config or {}).get("outage") if isinstance(config, Mapping) else None
    if not isinstance(outage, Mapping) or not bool(outage.get("enabled", False)):
        return set()
    return {int(d) for d in (outage.get("outage_districts") or [])}


def v21d_is_destination(district: int, *, own_district: int, dark: Iterable[int], restored: Iterable[int],
                        rel_uf: float | None, settings: Mapping) -> bool:
    """M6 destination test (pure). ``rel_uf`` = live relative UF of the district (None = no live value)."""
    d = int(district)
    if d == int(own_district) or d in {int(x) for x in dark}:
        return False
    spare = float(settings["spare_rel_uf"])
    if d in {int(x) for x in restored}:
        if not bool(settings["include_restored"]):
            return bool(settings["include_spare"]) and rel_uf is not None and float(rel_uf) <= spare + 1e-12
        return rel_uf is None or float(rel_uf) <= spare + 1e-12
    return bool(settings["include_spare"]) and rel_uf is not None and float(rel_uf) <= spare + 1e-12


def v21d_eligibility(*, phase: str, in_cohort: bool, own_district: int, dark: Iterable[int], restored: Iterable[int],
                     own_rel_uf: float | None, own_is_destination: bool, settings: Mapping) -> str | None:
    """M6 eligibility of one public request (pure): 'cohort', 'above_line' or None. Only after restoration; never for a
    car whose own charger lies in a dark district (the base RA manages it) or in a destination district."""
    if phase != "post":
        return None
    if int(own_district) in {int(x) for x in dark} or bool(own_is_destination):
        return None
    if in_cohort:
        return "cohort"
    if settings["scope"] == "all" and int(own_district) not in {int(x) for x in restored}:
        if own_rel_uf is not None and float(own_rel_uf) > float(settings["source_rel_uf"]) + 1e-12:
            return "above_line"
    return None


def v21d_within_travel(*, drive_h: float, own_drive_h: float, settings: Mapping) -> bool:
    """M6 travel limit (pure): the one way drive to the offered charger exceeds the drive to the car's own choice by at
    most max_extra_min minutes."""
    return float(drive_h) - float(own_drive_h) <= float(settings["max_extra_min"]) / 60.0 + 1e-9


def v21e_level(excess: float, b1: float) -> str:
    """The policy's own near normal / stressed split (NSGA hook level rule: near_normal when excess <= b1)."""
    return "near_normal" if float(excess) <= float(b1) + 1e-12 else "stressed"


def v21e_attainable_kwh(*, need_kwh: float, power_kw: float, dwell_h: float, round_trip_h: float, round_trip_km: float,
                        consumption_kwh_per_km: float, efficiency: float) -> float:
    """M6r forecast NET attainable energy at one station (pure): the energy to the public target, limited by the power
    over the dwell left after the round trip, minus the round trip drive energy."""
    charge = min(max(0.0, float(need_kwh)),
                 max(0.0, float(power_kw)) * max(0.0, float(dwell_h) - float(round_trip_h)) * max(0.0, float(efficiency)))
    return charge - max(0.0, float(round_trip_km)) * max(0.0, float(consumption_kwh_per_km))


# ---------------------------------------------------------------------------------------------- V21F switch
# EXPERIMENTAL (folder 175 solutions_v2, coordinator order 26 Oct 2026 under log sections 583/603). Top level block
# ``evcar_v21f`` (default OFF; absent = engine_v21e exactly). One item:
#   da_outage_budget_neutral  M4b, budget neutral need based allocation by the District Charging Agent (DA) DURING
#                             THE OUTAGE (onset <= now < restoration). It changes only the DA share of public charges
#                             in lit districts, after the umbrella, the V19C release, V20 and the V21 items:
#     reference energy of a decision  = base share a x E, E = energy to the car's public target at the decision
#                                       ((target SoC - SoC) x battery capacity; target = the decision's L0 target or the
#                                       public fast charger target);
#     ledger (per lit service district, over the outage, on the causal runtime): R = sum of reference energies,
#                                       A = sum of allocated energies (share actually returned x E); always A <= R;
#     debt bound car (planned information, the M4 flag: no private (home/work) charging option later,
#                     req['private_later'] False), class low/medium/high, not U1, a in (0, 1): share raised to
#                     min(1, a + credit / E) snapped DOWN to the 0.1 grid, credit = R - A before this decision;
#     car with a private option later, class low/medium/high, not U1, a > 0: share lowered by
#                     r x (a - lo), snapped UP to the grid, where lo = max(the base policy's lowest class share
#                     ``floor_share`` (read from the policy, see agent_day), 0.5 for the low class (the umbrella floor),
#                     0.1) and r = min(1, D / S) with D = the district's cumulative raise demand of debt bound cars so far
#                     (sum (1 - a) E) and S = its cumulative reducible energy of private later cars so far
#                     (sum (a - lo) E, this car included): the reduction follows the observed need for credit;
#     critical class, U1 (must charge), shares 0 (reserve deferrals) and shares of 1 for debt bound cars: untouched.
#   So the district's allowed public energy over the outage never exceeds the base policy's (budget neutral or
#   lower), and it is moved from cars that can charge privately later to cars that can only repay publicly.
V21F_DEFAULTS = {"da_outage_budget_neutral": {"enabled": False}}


def v21f_on(config: Mapping | None) -> bool:
    raw = (config or {}).get("evcar_v21f") if isinstance(config, Mapping) else None
    if raw is None:
        return False
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21f must be a mapping")
    for key in raw:
        if key not in V21F_DEFAULTS and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21f item {key!r}")
    item = raw.get("da_outage_budget_neutral")
    if item is None:
        return False
    if isinstance(item, bool):
        return item
    if not isinstance(item, Mapping):
        raise ValueError("evcar_v21f.da_outage_budget_neutral must be a mapping or a bool")
    for key in item:
        if key != "enabled" and not str(key).startswith("_"):
            raise ValueError(f"unknown key evcar_v21f.da_outage_budget_neutral.{key}")
    if not isinstance(item.get("enabled", False), bool):
        raise ValueError("evcar_v21f.da_outage_budget_neutral.enabled must be a bool")
    return bool(item.get("enabled", False))


def v21f_m4b_share(*, alpha: float, energy_kwh: float, soc_class: str, group: str, private_later: bool | None,
                   floor_share: float, ledger: dict) -> tuple[float, str | None]:
    """M4b share for one outage decision (pure apart from updating ``ledger`` = {'R','A','D','S'} in kWh).
    Returns (share, tag or None)."""
    a = float(alpha)
    e = max(0.0, float(energy_kwh))
    ledger["R"] = float(ledger.get("R", 0.0)) + a * e
    cls = str(soc_class).lower()
    untouched = (cls == "critical" or str(group) == "U1" or a <= 1e-12 or e <= 1e-9 or private_later is None)
    if untouched:
        ledger["A"] = float(ledger.get("A", 0.0)) + a * e
        return a, None
    if private_later is False:
        if a >= 1.0 - 1e-12:
            ledger["A"] = float(ledger.get("A", 0.0)) + a * e
            return a, None
        credit = max(0.0, (ledger["R"] - a * e) - float(ledger.get("A", 0.0)))
        ledger["D"] = float(ledger.get("D", 0.0)) + (1.0 - a) * e
        new = min(1.0, a + credit / e)
        new = max(a, math.floor(new * 10.0 + 1e-9) / 10.0)
        ledger["A"] = float(ledger.get("A", 0.0)) + new * e
        return new, ("m4b_raised" if new > a + 1e-12 else None)
    lo = max(float(floor_share), 0.5 if cls == "low" else 0.0, ALPHA_STEP)
    if a <= lo + 1e-12:
        ledger["A"] = float(ledger.get("A", 0.0)) + a * e
        return a, None
    ledger["S"] = float(ledger.get("S", 0.0)) + (a - lo) * e
    r = min(1.0, float(ledger.get("D", 0.0)) / float(ledger["S"])) if ledger["S"] > 1e-12 else 0.0
    new = a - r * (a - lo)
    new = min(a, max(lo, math.ceil(new * 10.0 - 1e-9) / 10.0))
    ledger["A"] = float(ledger.get("A", 0.0)) + new * e
    return new, ("m4b_lowered" if new < a - 1e-12 else None)


# ---------------------------------------------------------------------------------------------- V21H switches
# EXPERIMENTAL (folder 175 solutions_v2, coordinator order 26 Oct 2026 after the D5 anatomy). Top level block
# ``evcar_v21h`` with three items, each default OFF (absent block = engine_v21g exactly):
#   m7_need_floor   M7, need aware outage floor (DA, outage phase only): for a car WITHOUT home charging
#                   (agent.has_home_charging False; planned information), class not critical, share in (0, 1): the
#                   share is raised to at least the smallest 0.1 grid share whose charge reaches the SoC needed for the
#                   car's planned trips up to its next planned daytime public charging opportunity (the next later stop,
#                   today or in tomorrow's plan, that is not a home stop and whose planned arrival falls in 08:00 to
#                   18:00), plus the existing reserve (SoC floor + safety margin, the private later floor). Cars with
#                   home charging keep the base cut.
#   m1_targeted     M1t: M1's post restoration top up (evcar_v21.da_repayment_topup, which must be on) only for cohort cars
#                   WITHOUT home charging. The cohort is registered on the FINAL outage share of every decision
#                   (after every V21/V21F/V21H rule), including any car cut by the base policy.
#   m8_ra_limit     M8, post restoration RA limit: after restoration, an RA list never shows a charger in another lit,
#                   non restored district whose live relative stress against its own normal lines
#                   (district_relative_stress 'excess', last closed half hour) is above 0 (above its own line).
#                   Chargers in the car's own district and in districts at or below their line stay; an empty list
#                   follows the existing empty list path (driver's own rule / nearest reachable).
V21H_ITEMS = ("m7_need_floor", "m1_targeted", "m8_ra_limit")


def v21h_on(config: Mapping | None, item: str) -> bool:
    if item not in V21H_ITEMS:
        raise ValueError(f"unknown evcar_v21h item {item!r}")
    raw = (config or {}).get("evcar_v21h") if isinstance(config, Mapping) else None
    if raw is None:
        return False
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21h must be a mapping")
    for key in raw:
        if key not in V21H_ITEMS and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21h item {key!r}")
    v = raw.get(item)
    if v is None:
        return False
    if isinstance(v, Mapping):
        for key in v:
            if key != "enabled" and not str(key).startswith("_"):
                raise ValueError(f"unknown key evcar_v21h.{item}.{key}")
        v = v.get("enabled", False)
    if not isinstance(v, bool):
        raise ValueError(f"evcar_v21h.{item} must be a bool or {{'enabled': bool}}")
    return v


def v21h_any_on(config: Mapping | None) -> bool:
    return any(v21h_on(config, i) for i in V21H_ITEMS)


def v21h_m7_min_share(*, soc: float, need_soc: float, target_soc: float) -> float:
    """M7 (pure): the smallest 0.1 grid share whose charge (share x (target - soc)) reaches need_soc; 0 when the car
    already has it, 1 when even a full charge does not."""
    if float(need_soc) <= float(soc) + 1e-9:
        return 0.0
    room = float(target_soc) - float(soc)
    if room <= 1e-9:
        return 1.0
    return min(1.0, math.ceil((float(need_soc) - float(soc)) / room * 10.0 - 1e-9) / 10.0)


# ---------------------------------------------------------------------------------------------- V21I switches
# EXPERIMENTAL (folder 175 solutions_v2, sweep order 26 Oct 2026). Top level block ``evcar_v21i`` (absent = engine_v21h):
#   m7  {"enabled", "mult"}: M7 of v21h with the planned trip energy multiplied by ``mult`` (1.0 = v21h M7).
#   m8  {"enabled", "factor", "window_h"}: after restoration, for RA list chargers in ANOTHER lit, non restored district
#       whose live relative stress excess is above 0 (above its own normal line): the opening used for that district is
#       factor x the base opening (the method opening of the bin, the V20 S3 post restoration opening when the policy
#       has it, else 1); a charger stays only when floor((free - reserve) x factor x base opening) >= 1 (factor 0 =
#       never). Active for ``window_h`` hours after restoration (0 = until the controller's withdrawal).
#   m9  {"enabled", "max_extra_min", "also_outage"}: home proximal redirect (RA). For a cohort car (outage cut decision
#       cohort, final share registration) WITHOUT home charging whose own charger lies in a lit, non restored district
#       above its own normal line (excess > 0): the RA shows only chargers in the car's HOME district when that district
#       is lit and at or below its own line (excess <= 0), with a visible free charger, open under the existing group
#       reserve, and at most ``max_extra_min`` minutes more ONE WAY drive than the own choice; nearest wins; empty =
#       base decision. After restoration; with ``also_outage`` also during the outage (cohort membership so far).
V21I_DEFAULTS = {"m7": {"enabled": False, "mult": 1.0},
                 "m8": {"enabled": False, "factor": 0.0, "window_h": 0.0},
                 "m9": {"enabled": False, "max_extra_min": 20.0, "also_outage": False}}


def v21i_settings(config: Mapping | None, item: str) -> dict:
    if item not in V21I_DEFAULTS:
        raise ValueError(f"unknown evcar_v21i item {item!r}")
    out = dict(V21I_DEFAULTS[item])
    raw = (config or {}).get("evcar_v21i") if isinstance(config, Mapping) else None
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21i must be a mapping")
    for key in raw:
        if key not in V21I_DEFAULTS and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21i item {key!r}")
    v = raw.get(item)
    if isinstance(v, bool):
        out["enabled"] = v
    elif isinstance(v, Mapping):
        for key, value in v.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v21i.{item}.{key}")
            out[key] = value
    elif v is not None:
        raise ValueError(f"evcar_v21i.{item} must be a mapping or a bool")
    if not isinstance(out["enabled"], bool):
        raise ValueError(f"evcar_v21i.{item}.enabled must be a bool")
    if item == "m7":
        out["mult"] = _v21_number(item, "mult", out["mult"], 0.0, 5.0)
    elif item == "m8":
        out["factor"] = _v21_number(item, "factor", out["factor"], 0.0, 1.0)
        out["window_h"] = _v21_number(item, "window_h", out["window_h"], 0.0)
    else:
        out["max_extra_min"] = _v21_number(item, "max_extra_min", out["max_extra_min"], 0.0, 240.0)
        if not isinstance(out["also_outage"], bool):
            raise ValueError("evcar_v21i.m9.also_outage must be a bool")
    return out


def v21i_on(config: Mapping | None, item: str) -> bool:
    return bool(v21i_settings(config, item)["enabled"])


def v21i_any_on(config: Mapping | None) -> bool:
    return any(v21i_on(config, i) for i in V21I_DEFAULTS)


# ---------------------------------------------------------------------------------------------- V21J switches
# EXPERIMENTAL (folder 175 solutions_v2,  v21 section 2 options A1, A2, B1). Top level block ``evcar_v21j``:
#   a1  {"enabled", "mult"}: post restoration need allowance. After restoration, for a public charge of an outage cut
#       cohort car WITHOUT home charging with a DA share in (0, 1), not critical: the share is raised only to the
#       smallest 0.1 grid share covering the planned trips to the next planned daytime public opportunity (x mult) plus
#       the existing reserve (the M7 forecast of v21h), never above 1. A need based alternative to M1's full share.
#   a2  {"enabled", "max_excess"}: headroom conditioned M1: M1's top up applies only when the service district's live
#       relative stress excess (last closed half hour) is at most max_excess (eligibility AND headroom).
#   b1  {"enabled", "factor"}: cohort specific receiving gate: M8's opening rule (v21i m8, factor, until withdrawal)
#       applied only to RA lists of outage cut cohort cars WITHOUT home charging; other cars' lists unchanged.
#   a3  {"enabled", "max_extra_rt_min"}: capacity aware nearby routing for outage cut cohort cars WITHOUT home charging
#       after restoration: when the car's own station shows no free charger in its Layer 1 view (a predicted queue),
#       the RA shows the nearest candidate station that has a visible free charger, is open under the existing group
#       reserve and adds at most max_extra_rt_min minutes of ROUND TRIP drive (engine network lookups) against the own
#       station; none: the base decision (route kept).
#   b3  {"enabled"}: M1 eligibility restricted to cars with no credible planned private opportunity at the decision
#       (the request's planned private later flag is False; home or work).
#   b5  {"enabled", "ramp_h"}: post phase allowance ramp while the controller is active: from restoration the DA cut
#       shrinks linearly to 0 over ramp_h hours (share = 1 - f (1 - a), f = max(0, 1 - (t - restoration) / ramp_h));
#       only raises; zero shares untouched.
V21J_DEFAULTS = {"a1": {"enabled": False, "mult": 1.0}, "a2": {"enabled": False, "max_excess": 0.0},
                 "b1": {"enabled": False, "factor": 0.0}, "a3": {"enabled": False, "max_extra_rt_min": 10.0},
                 "b3": {"enabled": False}, "b5": {"enabled": False, "ramp_h": 12.0}}


def v21j_settings(config: Mapping | None, item: str) -> dict:
    if item not in V21J_DEFAULTS:
        raise ValueError(f"unknown evcar_v21j item {item!r}")
    out = dict(V21J_DEFAULTS[item])
    raw = (config or {}).get("evcar_v21j") if isinstance(config, Mapping) else None
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21j must be a mapping")
    for key in raw:
        if key not in V21J_DEFAULTS and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21j item {key!r}")
    v = raw.get(item)
    if isinstance(v, bool):
        out["enabled"] = v
    elif isinstance(v, Mapping):
        for key, value in v.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v21j.{item}.{key}")
            out[key] = value
    elif v is not None:
        raise ValueError(f"evcar_v21j.{item} must be a mapping or a bool")
    if not isinstance(out["enabled"], bool):
        raise ValueError(f"evcar_v21j.{item}.enabled must be a bool")
    key = {"a1": "mult", "a2": "max_excess", "b1": "factor", "a3": "max_extra_rt_min", "b5": "ramp_h", "b3": None}[item]
    if key is not None:
        hi = {"a1": 5.0, "a2": 10.0, "b1": 1.0, "a3": 240.0, "b5": 240.0}[item]
        out[key] = _v21_number(item, key, out[key], 0.0 if item != "b5" else 1e-6, hi)
    return out


def v21j_on(config: Mapping | None, item: str) -> bool:
    return bool(v21j_settings(config, item)["enabled"])


def v21j_any_on(config: Mapping | None) -> bool:
    return any(v21j_on(config, i) for i in V21J_DEFAULTS)


# ---------------------------------------------------------------------------------------------- V21K switch
# EXPERIMENTAL (folder 175 solutions_v2, author idea log section 639). Top level block ``evcar_v21k``:
#   m10 {"enabled", "max_extra_min", "prefer_home"}: post restoration diversion (RA). From restoration, while the
#       controller is active (the RA is called only then), a lit, non restored district whose live UF of the last closed
#       half hour is above its own normal line (district_relative_stress 'uf' ratio > 1, the line uf_p95_max) is CLOSED
#       to new public charging:
#       (a) a public request whose own station lies in a closed district is offered the chargers of lit districts at or
#           below their own line (ratio <= 1, the restored district and D1 included; no live value = not offered) that
#           show a free charger in the car's Layer 1 view, pass the existing group reserve and add at most
#           max_extra_min minutes of ONE WAY drive against the own station (candidates are reachable with the safety
#           margin); the driver takes the nearest, or with prefer_home the nearest in its home district when one is
#           offered;
#       (b) every other RA list after restoration drops the chargers of closed districts (the car's own excepted when
#           (a) found no alternative).
#       Safety: a critical SoC request or a must charge (U1) request is never diverted; when no alternative passes, the
#       base decision (local service) follows; no request is denied.
def v21k_settings(config: Mapping | None) -> dict:
    out = {"enabled": False, "max_extra_min": 20.0, "prefer_home": False}
    raw = (config or {}).get("evcar_v21k") if isinstance(config, Mapping) else None
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21k must be a mapping")
    for key in raw:
        if key != "m10" and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21k item {key!r}")
    v = raw.get("m10")
    if isinstance(v, bool):
        out["enabled"] = v
    elif isinstance(v, Mapping):
        for key, value in v.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v21k.m10.{key}")
            out[key] = value
    elif v is not None:
        raise ValueError("evcar_v21k.m10 must be a mapping or a bool")
    for key in ("enabled", "prefer_home"):
        if not isinstance(out[key], bool):
            raise ValueError(f"evcar_v21k.m10.{key} must be a bool")
    out["max_extra_min"] = _v21_number("m10", "max_extra_min", out["max_extra_min"], 0.0, 240.0)
    return out


def v21k_on(config: Mapping | None) -> bool:
    return bool(v21k_settings(config)["enabled"])


# ---------------------------------------------------------------------------------------------- V21L switch
# EXPERIMENTAL: ``evcar_v21l.m11`` {"enabled", "district", "phase"}:
#   the RA never redirects a request INTO ``district`` (default 5): every RA list (and the M6/M6r/M9/M10/A3 offers)
#   drops that district's chargers unless the car's own station (at a retry: the district where it stands) lies in it.
#   Native requests of that district are unchanged; the U1 nearest reachable fallback and the empty list path are
#   unchanged. ``phase``: 'outage' (onset <= t < restoration), 'post' (t >= restoration) or 'both'.
def v21l_settings(config: Mapping | None) -> dict:
    out = {"enabled": False, "district": 5, "phase": "both"}
    raw = (config or {}).get("evcar_v21l") if isinstance(config, Mapping) else None
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21l must be a mapping")
    for key in raw:
        if key != "m11" and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21l item {key!r}")
    v = raw.get("m11")
    if isinstance(v, bool):
        out["enabled"] = v
    elif isinstance(v, Mapping):
        for key, value in v.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v21l.m11.{key}")
            out[key] = value
    elif v is not None:
        raise ValueError("evcar_v21l.m11 must be a mapping or a bool")
    if not isinstance(out["enabled"], bool):
        raise ValueError("evcar_v21l.m11.enabled must be a bool")
    if out["phase"] not in ("outage", "post", "both"):
        raise ValueError("evcar_v21l.m11.phase must be outage, post or both")
    out["district"] = _v21_number("m11", "district", out["district"], 1, 6, integer=True)
    return out


def v21l_blocked_district(config: Mapping | None, now_abs: float):
    """The district M11 closes to redirects at ``now_abs`` (None when off or outside its phase)."""
    s = v21l_settings(config)
    if not s["enabled"]:
        return None
    ph = v21_phase(config, now_abs)
    if ph not in ("outage", "post"):
        return None
    if s["phase"] != "both" and s["phase"] != ph:
        return None
    return int(s["district"])


# ---------------------------------------------------------------------------------------------- V21M switch
# EXPERIMENTAL (folder 175 solutions_v2; cause in folder 179 WHO_v1: the engine's driver rule
# outage_behaviour.emergency_night_charging sends a car that STARTS ITS DAY below trigger_soc_percent (50 %) inside the
# elevated outage window on a night trip to its "other" place, which is in D5). ``evcar_v21m.m12``
# {"enabled", "floor_soc", "scope"}: next day floor of the District Charging Agent. From the outage onset until the end
# of the engine's elevated window (onset + duration + multiplier x duration, the rule's own window; day 6 04:48 for a
# 24 h outage), a public charge with a DA share in (0, 1) of a car without a home charger (scope "no_home", main) or of
# any car (scope "all") is raised to the smallest 0.1 grid share whose charge (share x (target - SoC)) lets the car
# reach floor_soc PLUS the planned energy of the rest of today's plan legs (planned information, the request's own
# stops), capped at the driver's target (share <= 1). The base cap applies above the floor; zero shares (reserve
# deferrals) are untouched. The driver rule itself is unchanged.
def v21m_settings(config: Mapping | None) -> dict:
    out = {"enabled": False, "floor_soc": 50.0, "scope": "no_home"}
    raw = (config or {}).get("evcar_v21m") if isinstance(config, Mapping) else None
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21m must be a mapping")
    for key in raw:
        if key != "m12" and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21m item {key!r}")
    v = raw.get("m12")
    if isinstance(v, bool):
        out["enabled"] = v
    elif isinstance(v, Mapping):
        for key, value in v.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v21m.m12.{key}")
            out[key] = value
    elif v is not None:
        raise ValueError("evcar_v21m.m12 must be a mapping or a bool")
    if not isinstance(out["enabled"], bool):
        raise ValueError("evcar_v21m.m12.enabled must be a bool")
    if out["scope"] not in ("no_home", "all"):
        raise ValueError("evcar_v21m.m12.scope must be no_home or all")
    out["floor_soc"] = _v21_number("m12", "floor_soc", out["floor_soc"], 0.0, 100.0)
    return out


def v21m_on(config: Mapping | None) -> bool:
    return bool(v21m_settings(config)["enabled"])


# ---------------------------------------------------------------------------------------------- V21N switches
# EXPERIMENTAL (folder 175 solutions_v2, author design log section 649). Top level block ``evcar_v21n``. Both items act
# only after restoration, only inside the engine's elevated (night rule) window, and only at clock 22:00-08:00:
#   m13a {"enabled", "margin_soc"}: "not now" (DA). A public request whose current SoC covers the planned energy to
#        the next planned daytime charging opportunity (the next later non home stop with planned arrival 08:00-18:00,
#        today or tomorrow, the M7 planned distance) plus the SoC floor plus margin_soc gets the DA's existing zero
#        share deferral (no charge now; the car keeps its plan and its existing retry behaviour). Exempt: critical
#        class, U1 (must charge), cars below that level.
#   m13b {"enabled", "max_extra_min"}: "spread" (RA). A public request (not critical, not U1) whose own station lies
#        in a lit district above its own normal UF line is shown, among districts at or below their own line, the
#        stations of the district with the largest free capacity per already spread car in this half hour
#        (free chargers in the Layer 1 view / (1 + M13b sends to it in the bin), ties by distance); within it the
#        nearest; at most max_extra_min minutes more one way drive than the own station; reserve predicate kept;
#        none: local service.
V21N_DEFAULTS = {"m13a": {"enabled": False, "margin_soc": 10.0}, "m13b": {"enabled": False, "max_extra_min": 15.0}}


def v21n_settings(config: Mapping | None, item: str) -> dict:
    if item not in V21N_DEFAULTS:
        raise ValueError(f"unknown evcar_v21n item {item!r}")
    out = dict(V21N_DEFAULTS[item])
    raw = (config or {}).get("evcar_v21n") if isinstance(config, Mapping) else None
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21n must be a mapping")
    for key in raw:
        if key not in V21N_DEFAULTS and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21n item {key!r}")
    v = raw.get(item)
    if isinstance(v, bool):
        out["enabled"] = v
    elif isinstance(v, Mapping):
        for key, value in v.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v21n.{item}.{key}")
            out[key] = value
    elif v is not None:
        raise ValueError(f"evcar_v21n.{item} must be a mapping or a bool")
    if not isinstance(out["enabled"], bool):
        raise ValueError(f"evcar_v21n.{item}.enabled must be a bool")
    k = "margin_soc" if item == "m13a" else "max_extra_min"
    out[k] = _v21_number(item, k, out[k], 0.0, 100.0 if item == "m13a" else 240.0)
    return out


def v21n_on(config: Mapping | None, item: str) -> bool:
    return bool(v21n_settings(config, item)["enabled"])


def v21n_any_on(config: Mapping | None) -> bool:
    return any(v21n_on(config, i) for i in V21N_DEFAULTS)


def v21n_night(now_abs: float) -> bool:
    h = float(now_abs) % 24.0
    return h >= 22.0 - 1e-9 or h < 8.0 - 1e-9


# ---------------------------------------------------------------------------------------------- V21O switch
# EXPERIMENTAL DRIVER INFORMATION VARIANT (folder 175 solutions_v2). It CHANGES DRIVER
# BEHAVIOUR in EVCAR runs only: ``evcar_v21o.m14`` {"enabled", "trigger_soc", "mode", "compliance"}. For a day whose
# start (00:00) lies after restoration and (mode "active") EVCAR is live at that moment, or (mode "window") the day
# start lies inside the engine's elevated window, the SoC threshold of outage_behaviour.emergency_night_charging is
# trigger_soc (instead of trigger_soc_percent, 50) for the compliant drivers; compliance = share of drivers who respond,
# drawn once per driver with a keyed generator (run seed, agent id). Runs without EVCAR (evcar.enabled false) are never
# affected; the rule's probabilities, hours and window are unchanged.
def v21o_settings(config: Mapping | None) -> dict:
    # ENGINE V22 (folder 186, final system, author log 700+): M14 ON by default (window mode, 20 %), EVCAR runs only
    out = {"enabled": True, "trigger_soc": 20.0, "mode": "window", "compliance": 1.0}
    raw = (config or {}).get("evcar_v21o") if isinstance(config, Mapping) else None
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21o must be a mapping")
    for key in raw:
        if key != "m14" and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21o item {key!r}")
    v = raw.get("m14")
    if isinstance(v, bool):
        out["enabled"] = v
    elif isinstance(v, Mapping):
        for key, value in v.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v21o.m14.{key}")
            out[key] = value
    elif v is not None:
        raise ValueError("evcar_v21o.m14 must be a mapping or a bool")
    if not isinstance(out["enabled"], bool):
        raise ValueError("evcar_v21o.m14.enabled must be a bool")
    if out["mode"] not in ("active", "window"):
        raise ValueError("evcar_v21o.m14.mode must be active or window")
    out["trigger_soc"] = _v21_number("m14", "trigger_soc", out["trigger_soc"], 0.0, 100.0)
    out["compliance"] = _v21_number("m14", "compliance", out["compliance"], 0.0, 1.0)
    return out


def v21o_on(config: Mapping | None) -> bool:
    return bool(v21o_settings(config)["enabled"])


# ---------------------------------------------------------------------------------------------- V21Q switches
# EXPERIMENTAL FIRST MORNING LEVERS (folder 182 test batch, author log section 696), EVCAR runs only, default OFF.
# Both act only in the FIRST MORNING after restoration: from the first day start (00:00) at or after restoration until
# 13:00 of that day (a restoration exactly at 00:00 makes that midnight the first day start), and only for public
# requests of NON CRITICAL cars (soc_class != "critical").
# ``evcar_v21q.m16`` {"enabled", "headroom_pct", "factor", "scope"}: grid aware District Charging Agent limit. When the live
#   system import (slack import of the last solved grid state / the 40 MW slack capacity) is at or above
#   (100 - headroom_pct) % of the limit, the DA multiplies the allowance share of the decision by ``factor`` (never below
#   ALPHA_STEP, a share of 0 stays 0), in the districts of ``scope``: "slack" = lit districts fed by the external grid
#   (the districts whose load sets the import and which the import limit sheds); "shed_order" = only the districts of
#   the grid shedding priority list. Share only lowered; no deferral, no denial.
# ``evcar_v21q.m17`` {"enabled", "own_rel_uf", "dest_rel_uf", "max_extra_min"}: first morning spread by the Redistribution
#   Agent. A request whose own charger lies in a lit district whose live relative UF (last closed half hour / its own
#   normal line) is above ``own_rel_uf`` is offered the chargers with free ports in lit districts whose live relative
#   UF is at most ``dest_rel_uf`` (headroom), within ``max_extra_min`` minutes extra one way drive and open under the
#   existing reserve rule; the driver takes the nearest shown (as every RA list). No offer = base RA decision unchanged.
V21Q_DEFAULTS = {
    "m16": {"enabled": False, "headroom_pct": 10.0, "factor": 0.5, "scope": "slack", "until_hour": 13.0},
    "m17": {"enabled": False, "own_rel_uf": 1.0, "dest_rel_uf": 0.8, "max_extra_min": 15.0, "until_hour": 13.0},
}


def v21q_settings(config: Mapping | None, item: str) -> dict:
    if item not in V21Q_DEFAULTS:
        raise ValueError(f"unknown evcar_v21q item {item!r}")
    out = dict(V21Q_DEFAULTS[item])
    raw = (config or {}).get("evcar_v21q") if isinstance(config, Mapping) else None
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21q must be a mapping")
    for key in raw:
        if key not in V21Q_DEFAULTS and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21q item {key!r}")
    v = raw.get(item)
    if isinstance(v, bool):
        out["enabled"] = v
    elif isinstance(v, Mapping):
        for key, value in v.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v21q.{item}.{key}")
            out[key] = value
    elif v is not None:
        raise ValueError(f"evcar_v21q.{item} must be a mapping or a bool")
    if not isinstance(out["enabled"], bool):
        raise ValueError(f"evcar_v21q.{item}.enabled must be a bool")
    out["until_hour"] = _v21_number(item, "until_hour", out["until_hour"], 0.0, 24.0)
    if item == "m16":
        out["headroom_pct"] = _v21_number(item, "headroom_pct", out["headroom_pct"], 0.0, 100.0)
        out["factor"] = _v21_number(item, "factor", out["factor"], 0.0, 1.0)
        if out["scope"] not in ("slack", "shed_order"):
            raise ValueError("evcar_v21q.m16.scope must be slack or shed_order")
    else:
        out["own_rel_uf"] = _v21_number(item, "own_rel_uf", out["own_rel_uf"], 0.0, 100.0)
        out["dest_rel_uf"] = _v21_number(item, "dest_rel_uf", out["dest_rel_uf"], 0.0, 100.0)
        out["max_extra_min"] = _v21_number(item, "max_extra_min", out["max_extra_min"], 0.0, 600.0)
    return out


def v21q_on(config: Mapping | None, item: str) -> bool:
    return bool(v21q_settings(config, item)["enabled"])


def v21q_any_on(config: Mapping | None) -> bool:
    return any(v21q_on(config, i) for i in V21Q_DEFAULTS)


def v21q_first_morning(now_abs: float, restoration_h: float | None, until_hour: float) -> bool:
    """First morning after restoration (pure): from the first day start at or after restoration to until_hour."""
    if restoration_h is None:
        return False
    first = math.ceil(float(restoration_h) / 24.0 - 1e-9) * 24.0
    return first - 1e-9 <= float(now_abs) < first + float(until_hour) - 1e-9


def v21q_m16_share(alpha: float, factor: float) -> float:
    """M16 lowered share (pure): alpha x factor, never below ALPHA_STEP; a share of 0 stays 0; never raised."""
    a = float(alpha)
    if a <= 1e-12:
        return a
    return min(a, max(ALPHA_STEP, a * float(factor)))


# ---------------------------------------------------------------------------------------------- V21R switch
# EXPERIMENTAL DRIVER INFORMATION ON THE VOLUNTARY TOP UP (folder 182 test batch 2, coordinator relay of DIAG_120H_v1),
# EVCAR runs only, default OFF, owned by the Redistribution Agent as M14. ``evcar_v21r.m18`` {"enabled"}: from restoration to
# the end of the engine's elevated post outage window, the voluntary public top up decision (L3) of an informed driver
# uses the normal trigger (charging_parameters.voluntary_public_charging_trigger_soc_percent, 50) instead of the post
# outage trigger (outage_public_charging_trigger_soc_percent, 80). During the outage nothing changes; patience, the
# window and every other rule are unchanged.
def v21r_settings(config: Mapping | None) -> dict:
    # V21V (folder 184, short outage fix): "min_duration_h" = M18 acts only when the outage lasts at least this long
    # (default 0 = every outage, as v21r)
    # ENGINE V22: M18 ON by default for outages of at least 12 h, EVCAR runs only
    out = {"enabled": True, "min_duration_h": 12.0}
    raw = (config or {}).get("evcar_v21r") if isinstance(config, Mapping) else None
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21r must be a mapping")
    for key in raw:
        if key != "m18" and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21r item {key!r}")
    v = raw.get("m18")
    if isinstance(v, bool):
        out["enabled"] = v
    elif isinstance(v, Mapping):
        for key, value in v.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v21r.m18.{key}")
            out[key] = value
    elif v is not None:
        raise ValueError("evcar_v21r.m18 must be a mapping or a bool")
    if not isinstance(out["enabled"], bool):
        raise ValueError("evcar_v21r.m18.enabled must be a bool")
    out["min_duration_h"] = _v21_number("m18", "min_duration_h", out["min_duration_h"], 0.0, 10000.0)
    return out


def v21r_on(config: Mapping | None) -> bool:
    return bool(v21r_settings(config)["enabled"])


# ---------------------------------------------------------------------------------------------- V21S switches
# EXPERIMENTAL (folder 184 step 2, coordinator relay of author log section 700 and DIAG_M18_FLAGS_v1), EVCAR runs only,
# default OFF, owned by the Redistribution Agent as M14 / M18.
# ``evcar_v21s.m18x`` {"enabled"}: the M18 information (evcar_v21r.m18) continues through the patience decay day after the
#   elevated window (elevated window end + charging_parameters.queue_wait_decay_h when queue_wait_smooth_decay).
# ``evcar_v21s.m20`` {"enabled", "mode"}: information on queues. From restoration to the end of the elevated window and its
#   patience decay, an informed driver keeps normal operation patience: mode "normal" = the normal operation cap
#   (queue_wait_max_h, 0.25 h, as outside the window); mode "bands_no_boost" = the SoC band draw without the x 1.5
#   outage factor and without the decay ramp. During the outage nothing changes.
V21S_DEFAULTS = {"m18x": {"enabled": False}, "m20": {"enabled": False, "mode": "normal"}}


def v21s_settings(config: Mapping | None, item: str) -> dict:
    if item not in V21S_DEFAULTS:
        raise ValueError(f"unknown evcar_v21s item {item!r}")
    out = dict(V21S_DEFAULTS[item])
    raw = (config or {}).get("evcar_v21s") if isinstance(config, Mapping) else None
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21s must be a mapping")
    for key in raw:
        if key not in V21S_DEFAULTS and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21s item {key!r}")
    v = raw.get(item)
    if isinstance(v, bool):
        out["enabled"] = v
    elif isinstance(v, Mapping):
        for key, value in v.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v21s.{item}.{key}")
            out[key] = value
    elif v is not None:
        raise ValueError(f"evcar_v21s.{item} must be a mapping or a bool")
    if not isinstance(out["enabled"], bool):
        raise ValueError(f"evcar_v21s.{item}.enabled must be a bool")
    if item == "m20" and out["mode"] not in ("normal", "bands_no_boost"):
        raise ValueError("evcar_v21s.m20.mode must be normal or bands_no_boost")
    return out


def v21s_on(config: Mapping | None, item: str) -> bool:
    return bool(v21s_settings(config, item)["enabled"])


# ---------------------------------------------------------------------------------------------- V21U switch
# EXPERIMENTAL FREE CHARGER INFORMATION (folder 184, coordinator decision after step 2), EVCAR runs only, default OFF,
# owned by the Redistribution Agent as M14 / M18. ``evcar_v21u.m21`` {"enabled"}: from restoration to the end of the engine's
# elevated window plus the patience decay (queue_wait_decay_h when queue_wait_smooth_decay), a driver whose chosen
# public charger has no free port at the driver's arrival (predicted wait above 0, the engine's own arrival evaluation)
# is told the nearest charger (drive time) that has a free port at the driver's own arrival there, among the chargers
# the engine's relocation already allows (not blocked, allowed districts, within the relocation reach, reachable above
# the battery floor, feasible in the window); the driver goes there instead of queueing. No such charger: the driver
# queues as before. Patience, abandonment and every other rule are unchanged.
def v21u_settings(config: Mapping | None) -> dict:
    out = {"enabled": False}
    raw = (config or {}).get("evcar_v21u") if isinstance(config, Mapping) else None
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21u must be a mapping")
    for key in raw:
        if key != "m21" and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21u item {key!r}")
    v = raw.get("m21")
    if isinstance(v, bool):
        out["enabled"] = v
    elif isinstance(v, Mapping):
        for key, value in v.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v21u.m21.{key}")
            out[key] = value
    elif v is not None:
        raise ValueError("evcar_v21u.m21 must be a mapping or a bool")
    if not isinstance(out["enabled"], bool):
        raise ValueError("evcar_v21u.m21.enabled must be a bool")
    return out


def v21u_on(config: Mapping | None) -> bool:
    return bool(v21u_settings(config)["enabled"])


# ---------------------------------------------------------------------------------------------- V21W switches
# EXPERIMENTAL (folder 184, coordinator after the first M21 test), EVCAR runs only, default OFF.
# ``evcar_v21w.m21b`` {"enabled"}: free charger information AT THE CHARGER (Redistribution Agent). From restoration to the
#   end of the elevated window plus the patience decay day, a public request that reaches a charger with every port
#   taken (sessions plus turnover at or above the ports) leaves that charger at once, but only when another charger of
#   the same district has a free port at that moment; the engine's existing search on a busy charger (secondary search,
#   choice rule nearest with a free charger) then takes the car there. No free port elsewhere in the district: the car
#   queues as before. Patience is not changed. (v21u M21 acted on the pre travel evaluation, which never sees a taken
#   charger under the current state selection; it had no effect.)
# ``evcar_v21w.s4`` {"enabled", "free_fraction"}: cap only when busy. During the outage, the DA's share applies only when the
#   service district's free port fraction at the decision (free ports now / ports, lit stations) is below free_fraction;
#   otherwise a positive share becomes 1 (the full request). A share of 0 (reserve deferral) is not changed.
# V21Y (M21c): evcar_v21w.m21b.window "restoration" (v21w: restoration to the end of the decay day) or "decay_only"
# (only from the end of the elevated window to the end of the patience decay day)
# V21Z (M21d): evcar_v21w.m21b.no_repeat_h > 0 = a car redirected once is not redirected again within no_repeat_h hours
# (it keeps its place in the queue of the charger it was sent to); 0 = no limit (v21w / v21y)
# ENGINE V22: M21d ON by default (M21b in the patience decay day only, no second redirect within 2 h), EVCAR runs only
# ENGINE V22B: M21d also only for outages of at least 12 h (min_duration_h), as M18
V21W_DEFAULTS = {"m21b": {"enabled": True, "window": "decay_only", "no_repeat_h": 2.0, "min_duration_h": 12.0},
                 "s4": {"enabled": False, "free_fraction": 0.3}}


def v21w_settings(config: Mapping | None, item: str) -> dict:
    if item not in V21W_DEFAULTS:
        raise ValueError(f"unknown evcar_v21w item {item!r}")
    out = dict(V21W_DEFAULTS[item])
    raw = (config or {}).get("evcar_v21w") if isinstance(config, Mapping) else None
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21w must be a mapping")
    for key in raw:
        if key not in V21W_DEFAULTS and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21w item {key!r}")
    v = raw.get(item)
    if isinstance(v, bool):
        out["enabled"] = v
    elif isinstance(v, Mapping):
        for key, value in v.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v21w.{item}.{key}")
            out[key] = value
    elif v is not None:
        raise ValueError(f"evcar_v21w.{item} must be a mapping or a bool")
    if not isinstance(out["enabled"], bool):
        raise ValueError(f"evcar_v21w.{item}.enabled must be a bool")
    if item == "s4":
        out["free_fraction"] = _v21_number(item, "free_fraction", out["free_fraction"], 0.0, 1.0)
    if item == "m21b" and out["window"] not in ("restoration", "decay_only"):
        raise ValueError("evcar_v21w.m21b.window must be restoration or decay_only")
    if item == "m21b":
        out["no_repeat_h"] = _v21_number(item, "no_repeat_h", out["no_repeat_h"], 0.0, 1000.0)
        out["min_duration_h"] = _v21_number(item, "min_duration_h", out["min_duration_h"], 0.0, 10000.0)
    return out


def v21w_on(config: Mapping | None, item: str) -> bool:
    return bool(v21w_settings(config, item)["enabled"])


# ---------------------------------------------------------------------------------------------- V21X switch
# EXPERIMENTAL (folder 184, DIAG_STRANDING_v2), EVCAR runs only, default OFF. ``evcar_v21x.s5`` {"enabled"}: make up charge
# off the peak (District Charging Agent, outage only). Every DA decision of the outage with a share below 1 adds the
# withheld energy ((1 - share) x the car's top up to the public target at the decision) to a credit of that car. When a
# later public charge of the car in the outage is decided in a half hour in which the service district is at the
# policy's own low stress level (near normal: relative stress excess at or below the policy's first boundary, the level
# rule of the NSGA hook, as M6r), a share below 1 becomes 1 and the credit drops by the energy this adds. No change at
# moderate or heavy stress.
def v21x_settings(config: Mapping | None) -> dict:
    out = {"enabled": False}
    raw = (config or {}).get("evcar_v21x") if isinstance(config, Mapping) else None
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        raise ValueError("evcar_v21x must be a mapping")
    for key in raw:
        if key != "s5" and not str(key).startswith("_"):
            raise ValueError(f"unknown evcar_v21x item {key!r}")
    v = raw.get("s5")
    if isinstance(v, bool):
        out["enabled"] = v
    elif isinstance(v, Mapping):
        for key, value in v.items():
            if str(key).startswith("_"):
                continue
            if key not in out:
                raise ValueError(f"unknown key evcar_v21x.s5.{key}")
            out[key] = value
    elif v is not None:
        raise ValueError("evcar_v21x.s5 must be a mapping or a bool")
    if not isinstance(out["enabled"], bool):
        raise ValueError("evcar_v21x.s5.enabled must be a bool")
    return out


def v21x_on(config: Mapping | None) -> bool:
    return bool(v21x_settings(config)["enabled"])
