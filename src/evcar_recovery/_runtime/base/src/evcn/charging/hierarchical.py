from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from evcn.charging.fis_27rule import charging_probability_27rule
from evcn.charging.fis_6rule import charging_probability_6rule
from evcn.config import load_config, project_root, resolve_path

@dataclass(frozen=True)
class ChargingProfile:
    current_soc_percent: float
    battery_capacity_kwh: float
    energy_consumption_kwh_100km: float
    max_charge_power_ac_kw: int
    soc_floor_percent: float
    has_home_charging: bool
    has_work_charging: bool
    home_charging_trigger_soc_percent: float = 70.0

@dataclass(frozen=True)
class ChargingContext:
    is_home_node: bool
    is_work_node: bool
    parking_duration_h: float
    normalized_public_cost: float
    nearest_public_station_id: int | None
    next_charging_opportunity_distance_km: float
    next_trip_distance_km: float
    next_trip_in_h: float
    outage_active: bool
    decision_random_draw: float
    phase: str = "phase2"
    # Optional behavioural-stress context (defaults match the off state).
    home_in_outage: bool = False
    outage_imminent_h: float | None = None
    post_outage_rebound_active: bool = False
    behaviour_cfg: dict | None = None
    # gridfix7 (check S22): a home or work intent needs a target above the current SOC; False = the gridfix5 rule
    # (legacy switch home_intent_unbounded_alpha), where alpha could be negative
    private_intent_guard: bool = True
    # gridfix8 (check S33): home AC power = min(home EVSE power, the car's onboard AC limit); False = the gridfix5 rule
    # (legacy switch ac_power_ignores_vehicle_limit), where home charging ran at the site power whatever the car accepts
    ac_vehicle_limit: bool = True
    # gridfix23 (A): the workplace district is in a known outage (the workplace charger cannot serve the safety charge)
    work_in_outage: bool = False
    # gridfix28: a known, later home stop with usable home charging.  This is
    # not a reservation and it does not predict public-station demand.  It is
    # the driver's own trip plan and own declared home-charging access.
    future_home_charging_available: bool = False
    distance_to_future_home_km: float = 0.0
    # gridfix34: optional public charging may be deferred to that later home
    # stop only when the already-known plan proves that the home opportunity
    # can deliver the energy needed for the movement after it.  These fields
    # are deliberately about the driver's own itinerary and charger; they do
    # not expose another driver's schedule or create a reservation.
    future_home_parking_duration_h: float = 0.0
    future_home_following_trip_distance_km: float = 0.0
    future_home_capacity_guaranteed: bool = False
    # gridfix34b: explicit finite/shared home sites provide a declared managed
    # capacity share rather than an all-or-nothing "guaranteed port".  The
    # effective power already accounts for connector competition, aggregate
    # site power and the vehicle AC limit.  None preserves direct-call
    # compatibility with the earlier dedicated-access context above.
    future_home_managed_capacity_fraction: float | None = None
    future_home_effective_power_kw: float | None = None
    future_home_capacity_model: str | None = None
    future_home_information_source: str | None = None


def _gf23_private_safety_feasible(profile: ChargingProfile, context: ChargingContext, cfg: dict, target_soc: float,
                                  power_kw: float, need_soc: float) -> bool:
    """gridfix23 (A): the private charger (home or work) satisfies the mandatory safety charge: its target is at least the
    SOC the next known trip needs with the established reserve (need_soc, the level at which L0 no longer fires), and its
    power over the parking window delivers that energy (energy = power x hours x charge_efficiency, as every session).
    Otherwise the public safety charge is the fallback."""
    if target_soc < need_soc - 1e-9:
        return False
    need_kwh = max(0.0, need_soc - profile.current_soc_percent) / 100.0 * profile.battery_capacity_kwh
    deliverable_kwh = (float(power_kw) * max(0.0, float(context.parking_duration_h))
                       * float(cfg.get("charge_efficiency", 0.90)))
    return deliverable_kwh >= need_kwh - 1e-9

def ac_session_power_kw(evse_kw: float, vehicle_ac_kw: float, control_limit_kw: float | None = None) -> float:
    """gridfix8 (check S33): power of an AC charging session = min(EVSE / site power, the car's onboard AC limit, a grid
    or control limit when one applies). Every AC path (home, overnight home, work, public AC chargers) uses it. The car
    converts AC with its onboard charger, so the session cannot exceed that limit (IEC 61851-1:2017).
    gridfix24 (vehicles): unchanged. A single-phase rule (a one-phase car gets at most the point's per-phase power) is
    NOT applied: no station row (Berlin district_stations.csv: art, power_kw, charger_class; six district: rating only)
    and no home / work setting says whether a point is one- or three-phase, and the rule is not guessed from the rating."""
    terms = [float(evse_kw), float(vehicle_ac_kw)]
    if control_limit_kw is not None:
        terms.append(float(control_limit_kw))
    out = min(terms)
    if not out > 0.0:
        raise ValueError(f"AC charging power must be positive (EVSE {evse_kw}, vehicle AC {vehicle_ac_kw}, "
                         f"control {control_limit_kw})")
    return out


def _normalized_tariff(cfg: dict, tariff_eur_per_kwh: float) -> float:
    """Put home, work and public prices on the same FIS input scale."""
    bounds=cfg.get("public_cost_normalization") or {}
    minimum=float(bounds.get("min_eur_per_kwh",0.25))
    maximum=float(bounds.get("max_eur_per_kwh",0.85))
    if maximum<=minimum:
        raise ValueError("public_cost_normalization maximum must exceed minimum")
    return min(1.0,max(0.0,(float(tariff_eur_per_kwh)-minimum)/(maximum-minimum)))


def _voluntary_probability(profile: ChargingProfile, context: ChargingContext, normalized_cost: float) -> float:
    """One literature-grounded three-input voluntary decision at every location.

    The inputs retain their published meanings: present SOC (urgency), useful
    parked time (opportunity), and normalized price.  Safety and physical
    feasibility remain outside this probability and are handled as hard rules.
    """
    return charging_probability_27rule(
        soc_fraction=profile.current_soc_percent/100.0,
        parking_duration_h=context.parking_duration_h,
        normalized_cost=normalized_cost,
    )


def _charging_config() -> dict:
    """Fallback for direct calls without charging_cfg (every engine path passes the run's effective charging_parameters).
    gridfix8 (check S48): cached by the file's modification time and size, not an unkeyed process cache."""
    st = resolve_path("config/charging.yaml", project_root()).stat()
    return _charging_config_keyed(int(st.st_mtime_ns), int(st.st_size))


@lru_cache(maxsize=4)
def _charging_config_keyed(_mtime_ns: int, _size: int) -> dict:
    return load_config(resolve_path("config/charging.yaml", project_root()))["charging"]

def make_hierarchical_charging_decision(
    profile: ChargingProfile,
    context: ChargingContext,
    charging_cfg: dict | None = None,
) -> dict:
    cfg = charging_cfg or _charging_config()

    # L0 safety threshold uses the agent's class-specific SOC floor plus the
    # configured reserve margin and the energy required to reach the next
    # charging opportunity.
    required_soc_percent = (
        profile.soc_floor_percent
        + 100.0
        * (profile.energy_consumption_kwh_100km / 100.0)
        * context.next_charging_opportunity_distance_km
        / profile.battery_capacity_kwh
        + 100.0 * float(cfg["safety_margin_fraction_of_battery"])
    )
    # L0 also fires when the predicted SOC at the next destination would fall
    # below the safety_alpha complement (the unreserved fraction of battery).
    _safety_alpha = float(cfg.get("safety_alpha", 0.90))
    _dest_floor_pp = 100.0 * (1.0 - _safety_alpha)  # default 10 %
    _energy_to_dest_kwh = (
        (profile.energy_consumption_kwh_100km / 100.0)
        * float(getattr(context, "next_trip_distance_km", 0.0) or 0.0)
    )
    _predicted_soc_at_dest = profile.current_soc_percent - 100.0 * (
        _energy_to_dest_kwh / max(profile.battery_capacity_kwh, 1e-9)
    )
    _l0_destination_low = _predicted_soc_at_dest <= _dest_floor_pp
    if profile.current_soc_percent < required_soc_percent or _l0_destination_low:
        # gridfix23 (B): the SOC the next known trip needs with the established reserve (class floor + trip energy +
        # safety_margin_fraction_of_battery, the L0 trigger's own terms; at least the destination floor of safety_alpha):
        # the level at which L0 no longer fires. It decides whether a private charger is enough (A) and, above the public
        # cap, the public safety charge's target (B).
        _trip_pp = 100.0 * _energy_to_dest_kwh / max(profile.battery_capacity_kwh, 1e-9)
        _need_soc = min(100.0, max(required_soc_percent,
                                   profile.soc_floor_percent + _trip_pp + 100.0 * float(cfg["safety_margin_fraction_of_battery"]),
                                   _dest_floor_pp + _trip_pp))
        _public_cap = float(cfg.get("fast_charger_target_soc_percent", 80.0))
        _l0_public_target = min(100.0, max(_public_cap, _need_soc))
        # gridfix22 (fix 8): the safety charge of a car that stands at home with its own charger is made at home
        # (L1_home power, up to the home target), unless its home is in a known outage or it is already at or above the
        # home target (then home charging cannot add energy). dev44 to gridfix21 checked L0 before the home layer and sent
        # such a car to a public charger.
        # gridfix23 (A): the same for a car at work with workplace charging (L2_work power, up to the work target); and
        # for both, the private charger is used only when it is enough: its target reaches the SOC the next trip needs
        # with the reserve and its power delivers that energy within the parking window (_gf23_private_safety_feasible).
        # Otherwise the public safety charge is the fallback (gridfix22 used home even when it could not deliver).
        _home_target = float(cfg["home_target_soc_percent"])
        if (context.is_home_node and profile.has_home_charging and not context.home_in_outage
                and _home_target > profile.current_soc_percent + 1e-9):
            _home_kw = (ac_session_power_kw(float(cfg["home_charge_power_kw"]), profile.max_charge_power_ac_kw)
                        if context.ac_vehicle_limit else float(cfg["home_charge_power_kw"]))
            if _gf23_private_safety_feasible(profile, context, cfg, _home_target, _home_kw, _need_soc):
                _alpha_home = min(1.0, max(0.0, (_home_target - profile.current_soc_percent)
                                           / max(1e-9, 100.0 - profile.current_soc_percent)))
                return {"will_charge": True, "layer": "L1_home", "alpha": _alpha_home, "charge_power_kw": _home_kw,
                        "station_id": None, "_gf22_l0_at_home": True, "_gf23_l0_target_soc_percent": _l0_public_target}
            _private_short = "home"
        elif (context.is_work_node and profile.has_work_charging and not context.work_in_outage
                and float(cfg["work_target_soc_percent"]) > profile.current_soc_percent + 1e-9):
            _work_target = float(cfg["work_target_soc_percent"])
            _work_kw = (ac_session_power_kw(float(cfg["work_charge_power_kw"]), profile.max_charge_power_ac_kw)
                        if context.ac_vehicle_limit else
                        min(int(profile.max_charge_power_ac_kw), float(cfg["work_charge_power_kw"])))
            if _gf23_private_safety_feasible(profile, context, cfg, _work_target, _work_kw, _need_soc):
                _alpha_work = min(1.0, max(0.0, (_work_target - profile.current_soc_percent)
                                           / max(1e-9, 100.0 - profile.current_soc_percent)))
                return {"will_charge": True, "layer": "L2_work", "alpha": _alpha_work, "charge_power_kw": _work_kw,
                        "station_id": None, "_gf23_l0_at_work": True, "_gf23_l0_target_soc_percent": _l0_public_target}
            _private_short = "work"
        else:
            _private_short = None
        if context.nearest_public_station_id is None:
            return {"will_charge": False, "layer": "L0_stranded"}
        # safety_alpha < 1.0 caps the L0 top-up below 100 % SOC. The
        # EVCN_SAFETY_ALPHA env var takes precedence so a scenario can override
        # per-run without touching the cached YAML; workers spawned by master.py
        # inherit the value at fork/spawn time.
        # gridfix23 (B): safety_alpha is the trigger only (its complement is the destination floor above); it is no longer
        # also the charge fraction. dev44 to gridfix22 returned it as alpha (90 % of the deficit to 100 %: about 93 %
        # from 29 %) while the public cap applied to L3_public only. A public safety charge now charges to the public cap
        # (fast_charger_target_soc_percent, the L3 cap), or to what the next known trip needs with the reserve when that is
        # more, up to 100 %: alpha 1 (no fraction) and the target _gf23_l0_target_soc_percent, applied by the executor.
        # (EVCN_SAFETY_ALPHA, the per-run override of the old charge fraction, therefore no longer changes the target.)
        out = {
            "will_charge": True,
            "layer": "L0_safety",
            "alpha": 1.0,
            "charge_power_kw": None,
            "station_id": context.nearest_public_station_id,
            "_gf23_l0_target_soc_percent": _l0_public_target,
        }
        if _private_short is not None:
            out["_gf23_private_insufficient"] = _private_short
        return out

    # Behavioural-stress knobs (read once; empty dict when not active).
    # gridfix7 (check S22): the names below were contradictory: panic_home_trigger_drop_pp is ADDED to the agent's home
    # trigger (a higher trigger SOC, so the driver charges sooner; "drop" refers to the SOC at which charging starts being
    # reached earlier), and rebound_trigger_increase_pp raises it too.
    _beh = context.behaviour_cfg or {}
    _panic_drop_pp = float(_beh.get("panic_home_trigger_drop_pp", 0.0)) if _beh else 0.0
    _hoard_amp    = float(_beh.get("hoarding_fis_amplifier", 1.0))     if _beh else 1.0
    _rebound_pp   = float(_beh.get("rebound_trigger_damping_pp", 0.0)) if _beh else 0.0
    # Effective trigger SOC for L1_home — panic lowers threshold (=more likely to charge),
    # rebound raises it (=less likely to charge, damping the post-outage surge).
    _trigger_eff = float(profile.home_charging_trigger_soc_percent)
    # Panic: announced outage in next few hours or outage already active → lower threshold
    if (context.outage_imminent_h is not None and float(context.outage_imminent_h) <= 4.0) or context.outage_active:
        _trigger_eff = _trigger_eff + _panic_drop_pp  # drop_pp is positive → lower threshold
    # Inside the post-outage rebound window agents charge MORE (higher trigger
    # SOC) — fear of a repeat outage drives the top-up. The legacy
    # `rebound_trigger_damping_pp` key is honoured as a fallback; the modern
    # `rebound_trigger_increase_pp` takes precedence and adds to the trigger.
    _rebound_increase_pp = float(_beh.get("rebound_trigger_increase_pp",
                                              -float(_beh.get("rebound_trigger_damping_pp", 0.0))))
    if context.post_outage_rebound_active and _rebound_increase_pp != 0.0:
        _trigger_eff = _trigger_eff + _rebound_increase_pp  # POSITIVE → easier to trigger

    # L1 home: the hard checks say only whether this opportunity is physically
    # usable.  The voluntary choice itself uses the same SOC/opportunity/price
    # fuzzy probability used at work and at public charging.
    if (
        context.is_home_node
        and profile.has_home_charging
        and not context.home_in_outage
        and context.parking_duration_h >= float(cfg["home_min_parking_h"])
        and profile.current_soc_percent < _trigger_eff
    ):
        if context.private_intent_guard and float(cfg["home_target_soc_percent"]) <= profile.current_soc_percent + 1e-9:
            # gridfix7 (check S22): the panic or rebound raise can lift the trigger above the home target; a car already
            # at or above its home target has nothing to charge. dev44 to gridfix6 returned will_charge with a negative
            # alpha (SOC 95 %, target 90 %: alpha -1), later turned into a zero energy skip (and, at a home in outage,
            # into a public fallback). Now an explicit no-charge decision.
            return {"will_charge": False, "layer": "L1_home_skip", "skip_reason": "home_target_not_above_current_soc",
                    "home_target_soc_percent": float(cfg["home_target_soc_percent"])}
        _home_probability=_voluntary_probability(
            profile,context,_normalized_tariff(cfg,float(cfg.get("home_charge_tariff_eur_per_kwh",0.32))))
        if context.decision_random_draw < _home_probability:
            _raw_alpha = ((float(cfg["home_target_soc_percent"])-profile.current_soc_percent)
                          / max(1e-9,100.0-profile.current_soc_percent))
            alpha = min(1.0,max(0.0,_raw_alpha)) if context.private_intent_guard else _raw_alpha
            _home_kw=(ac_session_power_kw(float(cfg["home_charge_power_kw"]),profile.max_charge_power_ac_kw)
                      if context.ac_vehicle_limit else float(cfg["home_charge_power_kw"]))
            return {"will_charge":True,"layer":"L1_home","alpha":alpha,
                    "charge_power_kw":_home_kw,"station_id":None,
                    "charge_probability":_home_probability,
                    "decision_random_draw":float(context.decision_random_draw),
                    "decision_inputs":{"soc_percent":float(profile.current_soc_percent),
                        "parking_duration_h":float(context.parking_duration_h),
                        "normalized_cost":_normalized_tariff(cfg,float(cfg.get("home_charge_tariff_eur_per_kwh",0.32)))}}
        return {"will_charge":False,"layer":"L1_home_skip","charge_probability":_home_probability,
                "decision_random_draw":float(context.decision_random_draw),"skip_reason":"fis_declined",
                "decision_inputs":{"soc_percent":float(profile.current_soc_percent),
                    "parking_duration_h":float(context.parking_duration_h),
                    "normalized_cost":_normalized_tariff(cfg,float(cfg.get("home_charge_tariff_eur_per_kwh",0.32)))}}

    # gridfix27/gridfix30: preserve the declared private-before-public hierarchy.
    # Previously the workplace trigger was 40% while the
    # voluntary public trigger was 50%, so a vehicle parked at a workplace
    # where it had guaranteed charging access could bypass that charger and
    # request a public top-up at 40-50% SOC.  The effective workplace trigger
    # is therefore at least the voluntary-public trigger in every phase.  The
    # earlier gridfix27 normal-only gate made unaffected workplace users switch
    # from private to public solely because another district was out, which
    # confounded the physical outage effect with a rule change.  If this work
    # site is actually without power, the existing private-outage fallback
    # records the failed private intent and searches public supply.
    _work_trigger_soc = max(
        float(cfg.get("work_charging_trigger_soc_percent",60.0)),
        float(cfg.get("voluntary_public_charging_trigger_soc_percent",
                      cfg.get("fast_charger_target_soc_percent",80.0))),
    )
    if (
        context.is_work_node
        and profile.has_work_charging
        and not context.work_in_outage
        and context.parking_duration_h >= float(cfg["work_min_parking_h"])
        and profile.current_soc_percent < _work_trigger_soc
    ):
        if context.private_intent_guard and float(cfg["work_target_soc_percent"]) <= profile.current_soc_percent + 1e-9:
            # gridfix7 (S22): the same rule at work (a work trigger above the work target)
            return {"will_charge": False, "layer": "L2_work_skip", "skip_reason": "work_target_not_above_current_soc",
                    "work_target_soc_percent": float(cfg["work_target_soc_percent"])}
        _work_probability=_voluntary_probability(
            profile,context,_normalized_tariff(cfg,float(cfg.get("work_charge_tariff_eur_per_kwh",0.30))))
        if context.decision_random_draw < _work_probability:
            _raw_alpha=((float(cfg["work_target_soc_percent"])-profile.current_soc_percent)
                        / max(1e-9,100.0-profile.current_soc_percent))
            alpha=min(1.0,max(0.0,_raw_alpha)) if context.private_intent_guard else _raw_alpha
            return {"will_charge":True,"layer":"L2_work","alpha":alpha,
                    "charge_power_kw": (ac_session_power_kw(float(cfg["work_charge_power_kw"]),profile.max_charge_power_ac_kw)
                                        if context.ac_vehicle_limit else
                                        min(int(profile.max_charge_power_ac_kw),float(cfg["work_charge_power_kw"]))),
                    "station_id":None,"charge_probability":_work_probability,
                    "decision_random_draw":float(context.decision_random_draw),
                    "decision_inputs":{"soc_percent":float(profile.current_soc_percent),
                        "parking_duration_h":float(context.parking_duration_h),
                        "normalized_cost":_normalized_tariff(cfg,float(cfg.get("work_charge_tariff_eur_per_kwh",0.30)))}}
        return {"will_charge":False,"layer":"L2_work_skip","charge_probability":_work_probability,
                "decision_random_draw":float(context.decision_random_draw),"skip_reason":"fis_declined",
                "decision_inputs":{"soc_percent":float(profile.current_soc_percent),
                    "parking_duration_h":float(context.parking_duration_h),
                    "normalized_cost":_normalized_tariff(cfg,float(cfg.get("work_charge_tariff_eur_per_kwh",0.30)))}}

    # gridfix28/gridfix30 introduced future-home private priority, but proved
    # only that home was reachable.  gridfix34 retains the sequential hierarchy
    # and makes the deferral claim physically complete: the later stop must
    # have a known usable dwell, a guaranteed private position (dedicated or at
    # least one position per assigned vehicle), enough AC energy before
    # departure, and a target high enough for the following required trip plus
    # reserve.  Partial charging is sufficient; a full battery is not required.
    # Mandatory L0 above is never suppressed.  A physically unavailable home
    # or a finite shared site without a guaranteed position cannot be used as a
    # deterministic reason to skip public charging.
    _to_home_kwh = (
        profile.energy_consumption_kwh_100km / 100.0
        * max(0.0, float(context.distance_to_future_home_km))
    )
    _soc_at_home = profile.current_soc_percent - 100.0 * _to_home_kwh / max(profile.battery_capacity_kwh, 1e-9)
    _home_arrival_floor = (
        profile.soc_floor_percent
        + 100.0 * float(cfg.get("safety_margin_fraction_of_battery", 0.10))
    )
    _future_trip_kwh = (
        profile.energy_consumption_kwh_100km / 100.0
        * max(0.0, float(context.future_home_following_trip_distance_km))
    )
    _future_trip_pp = 100.0 * _future_trip_kwh / max(profile.battery_capacity_kwh, 1e-9)
    _dest_floor_pp = 100.0 * (1.0 - float(cfg.get("safety_alpha", 0.90)))
    _future_required_departure_soc = min(
        100.0,
        max(
            profile.soc_floor_percent
            + _future_trip_pp
            + 100.0 * float(cfg.get("safety_margin_fraction_of_battery", 0.10)),
            _dest_floor_pp + _future_trip_pp,
        ),
    )
    _future_home_target = float(cfg.get("home_target_soc_percent", 90.0))
    _future_home_kw = (
        ac_session_power_kw(float(cfg["home_charge_power_kw"]), profile.max_charge_power_ac_kw)
        if context.ac_vehicle_limit
        else float(cfg["home_charge_power_kw"])
    )
    _future_needed_kwh = (
        max(0.0, _future_required_departure_soc - _soc_at_home)
        / 100.0
        * profile.battery_capacity_kwh
    )
    _future_effective_kw = (
        _future_home_kw
        if context.future_home_effective_power_kw is None
        else max(0.0, float(context.future_home_effective_power_kw))
    )
    _future_capacity_usable = bool(
        context.future_home_capacity_guaranteed
        if context.future_home_effective_power_kw is None
        else _future_effective_kw > 0.0
    )
    _future_deliverable_kwh = (
        _future_effective_kw
        * max(0.0, float(context.future_home_parking_duration_h))
        * float(cfg.get("charge_efficiency", 0.90))
    )
    _future_home_adequate = bool(
        context.future_home_charging_available
        and _future_capacity_usable
        and float(context.future_home_parking_duration_h) > 0.0
        and _future_home_target >= _future_required_departure_soc - 1e-9
        and _future_deliverable_kwh >= _future_needed_kwh - 1e-9
    )
    if (
        _future_home_adequate
        and profile.has_home_charging
        and not context.is_home_node
        and not context.home_in_outage
        and _soc_at_home >= _home_arrival_floor - 1e-9
    ):
        return {
            "will_charge": False,
            "layer": "L3_skip",
            "charge_probability": 0.0,
            "skip_reason": "future_home_private_first",
            "distance_to_future_home_km": float(context.distance_to_future_home_km),
            "predicted_home_arrival_soc_percent": float(_soc_at_home),
            "future_home_parking_duration_h": float(context.future_home_parking_duration_h),
            "future_home_following_trip_distance_km": float(context.future_home_following_trip_distance_km),
            "future_home_required_departure_soc_percent": float(_future_required_departure_soc),
            "future_home_needed_energy_kwh": float(_future_needed_kwh),
            "future_home_deliverable_energy_kwh": float(_future_deliverable_kwh),
            "future_home_capacity_guaranteed": bool(context.future_home_capacity_guaranteed),
            "future_home_managed_capacity_fraction": context.future_home_managed_capacity_fraction,
            "future_home_effective_power_kw": float(_future_effective_kw),
            "future_home_capacity_model": context.future_home_capacity_model,
            "future_home_information_source": context.future_home_information_source,
        }

    if context.nearest_public_station_id is None:
        return {
            "will_charge": False,
            "layer": "L3_skip",
            "charge_probability": 0.0,
            "skip_reason": "no_public_station",
        }

    # Voluntary L3 is a public top-up decision, not a reason to plug in at 80+
    # SOC. L0 safety above has already handled genuine range-risk cases.
    if context.outage_active or context.post_outage_rebound_active:
        public_trigger_soc=float(cfg.get("outage_public_charging_trigger_soc_percent",
                                         cfg.get("fast_charger_target_soc_percent",80.0)))
    else:
        public_trigger_soc=float(cfg.get("voluntary_public_charging_trigger_soc_percent",
                                         cfg.get("fast_charger_target_soc_percent",80.0)))
    min_deficit_pp = max(0.0, float(cfg.get("voluntary_public_min_soc_deficit_percent", 0.0)))
    public_target_soc = float(cfg.get("fast_charger_target_soc_percent", 80.0))
    max_public_soc = min(public_trigger_soc,public_target_soc-min_deficit_pp)
    if profile.current_soc_percent >= max_public_soc:
        return {
            "will_charge": False,
            "layer": "L3_skip",
            "charge_probability": 0.0,
            "skip_reason": "public_soc_above_trigger",
            "public_soc_trigger_percent": float(max_public_soc),
        }

    charge_probability = _voluntary_probability(profile,context,context.normalized_public_cost)
    # Hoarding behaviour: during an outage, agents whose home district (or
    # current district) is blacked out are more likely to top up at a public
    # station when one is available. Multiply the FIS probability, cap at 1.0.
    if context.outage_active and context.home_in_outage and _hoard_amp > 1.0:
        charge_probability = min(1.0, charge_probability * _hoard_amp)

    one_trip_reserve_percent = (
        100.0
        * (profile.energy_consumption_kwh_100km / 100.0)
        * context.next_trip_distance_km
        / profile.battery_capacity_kwh
    )
    # disable_l3b_wait: when True, the L3b "voluntarily defer because the next
    # trip is short and price is high" branch is bypassed during outage. Field
    # evidence shows that real users panic-charge instead of deferring, so the
    # default L3b logic understates the outage QoS impact.
    _disable_l3b = bool(_beh.get("disable_l3b_wait", False)) if _beh else False
    if (
        not _disable_l3b
        and context.outage_active
        and charge_probability < float(cfg["l3b_probability_threshold"])
        and profile.current_soc_percent > profile.soc_floor_percent + one_trip_reserve_percent
        and context.next_trip_in_h <= float(cfg["l3b_next_trip_threshold_h"])
    ):
        return {
            "will_charge": False,
            "layer": "L3b_wait",
            "charge_probability": charge_probability,
            "decision_random_draw": float(context.decision_random_draw),
            "decision_inputs": {"soc_percent": float(profile.current_soc_percent),
                "parking_duration_h": float(context.parking_duration_h),
                "normalized_cost": float(context.normalized_public_cost)},
        }

    if context.decision_random_draw < charge_probability:
        return {
            "will_charge": True,
            "layer": "L3_public",
            "alpha": 1.0,
            "charge_power_kw": None,
            "station_id": context.nearest_public_station_id,
            "charge_probability": charge_probability,
            "decision_random_draw": float(context.decision_random_draw),
            "decision_inputs": {"soc_percent": float(profile.current_soc_percent),
                "parking_duration_h": float(context.parking_duration_h),
                "normalized_cost": float(context.normalized_public_cost)},
        }
    return {
        "will_charge": False,
        "layer": "L3_skip",
        "charge_probability": charge_probability,
        "decision_random_draw": float(context.decision_random_draw),
        "decision_inputs": {"soc_percent": float(profile.current_soc_percent),
            "parking_duration_h": float(context.parking_duration_h),
            "normalized_cost": float(context.normalized_public_cost)},
    }


def evcar_v19_future_home_rule_holds(
    profile: ChargingProfile,
    *,
    is_home_node: bool,
    home_powered_at_arrival: bool,
    future_home_charging_available: bool,
    distance_to_future_home_km: float,
    future_home_parking_duration_h: float,
    future_home_following_trip_distance_km: float,
    future_home_capacity_guaranteed: bool,
    future_home_effective_power_kw: float | None,
    charging_cfg: dict | None = None,
) -> dict:
    """V19 (spec 3.4, log sections 74 and 236): the driver's existing "charge later at home" rule
    (``future_home_private_first`` in make_hierarchical_charging_decision, gridfix34), evaluated with the power of the
    home charger at the ARRIVAL time (the system knows the outage end time and tells the driver in the app) instead of
    "home not in a known outage now". Every other condition and number is the existing rule's, unchanged. The
    decision function above is not modified; this helper is called only when the V19 RA gives an empty list.
    Returns {'holds': bool, ...the rule's terms}."""
    cfg = charging_cfg or _charging_config()
    _to_home_kwh = (profile.energy_consumption_kwh_100km / 100.0 * max(0.0, float(distance_to_future_home_km)))
    _soc_at_home = profile.current_soc_percent - 100.0 * _to_home_kwh / max(profile.battery_capacity_kwh, 1e-9)
    _home_arrival_floor = (profile.soc_floor_percent
                           + 100.0 * float(cfg.get("safety_margin_fraction_of_battery", 0.10)))
    _future_trip_kwh = (profile.energy_consumption_kwh_100km / 100.0
                        * max(0.0, float(future_home_following_trip_distance_km)))
    _future_trip_pp = 100.0 * _future_trip_kwh / max(profile.battery_capacity_kwh, 1e-9)
    _dest_floor_pp = 100.0 * (1.0 - float(cfg.get("safety_alpha", 0.90)))
    _required = min(100.0, max(
        profile.soc_floor_percent + _future_trip_pp + 100.0 * float(cfg.get("safety_margin_fraction_of_battery", 0.10)),
        _dest_floor_pp + _future_trip_pp))
    _target = float(cfg.get("home_target_soc_percent", 90.0))
    _home_kw = ac_session_power_kw(float(cfg["home_charge_power_kw"]), profile.max_charge_power_ac_kw)
    _needed_kwh = max(0.0, _required - _soc_at_home) / 100.0 * profile.battery_capacity_kwh
    _effective_kw = (_home_kw if future_home_effective_power_kw is None
                     else max(0.0, float(future_home_effective_power_kw)))
    _capacity_usable = bool(future_home_capacity_guaranteed if future_home_effective_power_kw is None
                            else _effective_kw > 0.0)
    _deliverable_kwh = _effective_kw * max(0.0, float(future_home_parking_duration_h)) * float(cfg.get("charge_efficiency", 0.90))
    _adequate = bool(future_home_charging_available and _capacity_usable
                     and float(future_home_parking_duration_h) > 0.0
                     and _target >= _required - 1e-9
                     and _deliverable_kwh >= _needed_kwh - 1e-9)
    holds = bool(_adequate and profile.has_home_charging and not is_home_node and home_powered_at_arrival
                 and _soc_at_home >= _home_arrival_floor - 1e-9)
    return {"holds": holds, "predicted_home_arrival_soc_percent": float(_soc_at_home),
            "future_home_required_departure_soc_percent": float(_required),
            "future_home_needed_energy_kwh": float(_needed_kwh),
            "future_home_deliverable_energy_kwh": float(_deliverable_kwh),
            "home_powered_at_arrival": bool(home_powered_at_arrival)}
