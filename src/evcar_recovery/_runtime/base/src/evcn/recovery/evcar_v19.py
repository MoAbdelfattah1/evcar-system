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
