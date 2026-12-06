from __future__ import annotations
import math
import heapq

from collections import defaultdict
import hashlib

import networkx as nx
import numpy as np

from evcn.agents.ev_agent import EVAgentState
from evcn.agents.trip_chain import (
    apply_outage_travel_behaviour,
    inject_night_activity,
    sample_chain_type,
    sample_parking_duration,
    sample_start_time,
    sample_trip_count,
)
from evcn.charging.fis_6rule import charging_probability_6rule
from evcn.charging.fis_27rule import charging_probability_27rule
from evcn.charging.hierarchical import ChargingContext, ChargingProfile, make_hierarchical_charging_decision
from evcn.charging.station_selection import select_station_normal, select_station_outage
from evcn.charging.eligibility import station_is_eligible
from evcn.queuing.station_queue import StationQueue
from evcn.simulation.optional_control import (
    build_recovery_decision,
    decorate_payload_with_recovery,
    is_evcar_enabled,
    redistribution_applies_after_failure,
    redistribution_applies_before_station_search,
    service_alpha,
    update_service_for_district,
)
from evcn.simulation.outage import (
    outage_districts_at,
    outage_districts_overlapping_interval,
    available_service_window,
)
from evcn.simulation import outage_response as _outage_response
from evcn.case_studies.road_context import get_access, select_site
from evcn.simulation.causal_events import pause_at, ChargeRequest, DriveRequest, drain_legacy
from evcn.simulation import gridfix7 as _gf7
from evcn.simulation import gridfix12 as _gf12
from evcn.charging import dc_curves as _dcc  # gridfix24 (vehicles): per model DC curves, usable charger power

_EMERGENCY_NIGHT_RNG_SALT = 0x5EED5AFE


def _telemetry_district_id(value) -> int | None:
    """Keep a legitimate no-destination action blank; normalize real IDs."""
    return None if value is None else int(value)


def _terminal_audit_destination(
    *,
    decision_layer: str,
    terminal_event: dict | None,
    selected_station: dict | None,
    service_district: int | None,
    destination_district: int,
) -> tuple[int | None, int | None]:
    """Return the actual or intended destination for terminal telemetry.

    A nearest public station is computed before the charging layer is chosen.
    It is therefore not a service destination for an L1 home or L2 work
    request that terminates without an event, including a minimum-energy skip.
    """
    if isinstance(terminal_event, dict):
        station_id = terminal_event.get("station_id")
        district_id = terminal_event.get("district_id")
        return (
            None if station_id is None else int(station_id),
            None if district_id is None else int(district_id),
        )
    if decision_layer in {"L0_safety", "L3_public"} and selected_station is not None:
        return (
            int(selected_station["station_id"]),
            int(selected_station["district_id"]),
        )
    return (
        None,
        int(service_district)
        if service_district is not None
        else int(destination_district),
    )


def _record_charging_decision(runtime, row: dict) -> None:
    """Append an audit decision when the caller's runtime exposes that log.

    Small direct unit-test runtimes predate the optional decision timeline and
    intentionally omit it.  Charging physics must not depend on whether an
    audit sink is present.
    """
    sink = getattr(runtime, "decisions", None)
    if sink is not None:
        sink.append(row)


def _lookup_symmetric(
    lookup: dict[tuple[int, int], float] | None,
    origin_node: int,
    destination_node: int,
) -> float | None:
    if lookup is None:
        return None
    value = lookup.get((int(origin_node), int(destination_node)))
    if value is None:
        value = lookup.get((int(destination_node), int(origin_node)))
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _distance_to_next_home_km(stops: list[dict], current_index: int, distance_lookup) -> float | None:
    """Distance along the already sampled plan from the current activity to the next home activity.

    gridfix28 uses this only to decide whether an *optional* public top-up may
    be deferred to the driver's own future home charger.  It does not alter a
    trip, choose a charger or reveal another driver's state.  MATSim-provided
    leg distances are retained; otherwise the same node/OD fallbacks used by
    the ordinary trip executor are used.
    """
    if not (0 <= int(current_index) < len(stops)):
        return None
    home_index = next(
        (i for i in range(int(current_index) + 1, len(stops)) if str(stops[i].get("label")) == "H"),
        None,
    )
    if home_index is None:
        return None
    total = 0.0
    for i in range(int(current_index), int(home_index)):
        origin, destination = stops[i], stops[i + 1]
        planned = origin.get("leg_dist_km_to_next")
        if planned is not None:
            total += max(0.0, float(planned))
            continue
        onode, dnode = int(origin["node"]), int(destination["node"])
        if onode != dnode:
            found = _lookup_symmetric(distance_lookup, onode, dnode)
            if found is None:
                return None
            total += max(0.0, float(found))
            continue
        ax, ay = origin.get("x"), origin.get("y")
        bx, by = destination.get("x"), destination.get("y")
        if None not in (ax, ay, bx, by):
            total += ((float(bx) - float(ax)) ** 2 + (float(by) - float(ay)) ** 2) ** 0.5 / 1000.0 * 1.3
    return float(total)


def _planned_leg_distance_km(origin: dict, destination: dict, distance_lookup) -> float | None:
    """Distance of one already-declared itinerary leg without sampling state."""
    planned = origin.get("leg_dist_km_to_next")
    if planned is not None:
        return max(0.0, float(planned))
    onode, dnode = int(origin["node"]), int(destination["node"])
    if onode != dnode:
        found = _lookup_symmetric(distance_lookup, onode, dnode)
        return None if found is None else max(0.0, float(found))
    ax, ay = origin.get("x"), origin.get("y")
    bx, by = destination.get("x"), destination.get("y")
    if None not in (ax, ay, bx, by):
        return ((float(bx) - float(ax)) ** 2 + (float(by) - float(ay)) ** 2) ** 0.5 / 1000.0 * 1.3
    return 0.0


def _future_home_plan(
    stops: list[dict],
    current_index: int,
    distance_lookup,
    *,
    agent,
    day: int,
    scenario_config: dict,
    using_population_daily_plan: bool,
) -> dict | None:
    """Return only the future-home facts the driver's own plan establishes.

    The result is intentionally conservative.  A MATSim plan can establish an
    exact future-home dwell from its arrival/departure times.  A terminal
    synthetic home stop has the engine's declared overnight minimum.  A
    non-terminal synthetic home dwell is sampled only on arrival, so it is not
    treated as known in advance and cannot deterministically suppress a public
    opportunity.
    """
    if not (0 <= int(current_index) < len(stops)):
        return None
    home_index = next(
        (i for i in range(int(current_index) + 1, len(stops)) if str(stops[i].get("label")) == "H"),
        None,
    )
    if home_index is None:
        return None
    distance_home = _distance_to_next_home_km(stops, int(current_index), distance_lookup)
    if distance_home is None:
        return None
    terminal = home_index == len(stops) - 1
    home = stops[home_index]
    dwell_h = None
    following_km = None
    information_source = None
    if not terminal:
        if using_population_daily_plan:
            arrival_h = home.get("arrival_time_h")
            departure_h = home.get("departure_time_h")
            if arrival_h is not None and departure_h is not None:
                dwell_h = max(0.0, float(departure_h) - float(arrival_h))
                information_source = "population_plan_exact_home_dwell"
        following_km = _planned_leg_distance_km(home, stops[home_index + 1], distance_lookup)
    elif using_population_daily_plan:
        arrival_h = home.get("arrival_time_h")
        first_departure_h = stops[0].get("departure_time_h") if stops else None
        if arrival_h is not None and first_departure_h is not None:
            dwell_h = max(0.0, 24.0 - float(arrival_h) + float(first_departure_h))
            information_source = "population_plan_terminal_overnight"
        if len(stops) >= 2:
            reposition_km = _planned_leg_distance_km(home, stops[0], distance_lookup)
            first_leg_km = _planned_leg_distance_km(stops[0], stops[1], distance_lookup)
            if reposition_km is not None and first_leg_km is not None:
                following_km = float(reposition_km) + float(first_leg_km)
    else:
        # The terminal-home rule guarantees this minimum beyond midnight.  We
        # use only that lower bound, never an invented exact future arrival or
        # another driver's schedule.
        dwell_h = max(
            0.0,
            float((scenario_config.get("charging_parameters") or {}).get(
                "terminal_overnight_extension_h", 6.0
            )),
        )
        following_km = _gf22_next_day_first_trip_km(
            agent, int(day), scenario_config, int(home["node"]), distance_lookup
        )
        information_source = "synthetic_terminal_minimum_overnight"
    if dwell_h is None or following_km is None:
        return None
    return {
        "distance_to_home_km": float(distance_home),
        "parking_duration_h": float(dwell_h),
        "following_trip_distance_km": float(following_km),
        "information_source": str(information_source),
        "home_index": int(home_index),
    }


def _future_home_capacity_profile(scenario_config: dict, agent, charging_cfg: dict) -> dict:
    """Conservative usable share of a driver's own future home facility.

    This is a declared managed-share planning proxy, not knowledge of another
    driver's movements and not a port reservation.  Dedicated access receives
    the vehicle-limited home power.  At an explicit shared site, the planning
    power is bounded by both the connector share (ports/members) and any
    aggregate site-power share (site kW/members).  The real arrival still uses
    the chronological finite-resource runtime and can start later.
    """
    base_power_kw = min(
        float(charging_cfg.get("home_charge_power_kw", 11.0)),
        float(getattr(agent, "max_charge_power_ac_kw", charging_cfg.get("home_charge_power_kw", 11.0))),
    )
    site = getattr(agent, "home_site_id", None)
    if site is None:
        return {
            "capacity_fraction": 1.0,
            "effective_power_kw": float(base_power_kw),
            "capacity_guaranteed": True,
            "capacity_model": "dedicated_access",
        }
    key = f"home:{site}"
    members = (scenario_config.get("_private_capacity_members") or {}).get(key)
    ports = getattr(agent, "home_site_ports", None)
    if members is None or ports is None:
        return {
            "capacity_fraction": 0.0,
            "effective_power_kw": 0.0,
            "capacity_guaranteed": False,
            "capacity_model": "unknown_explicit_site_capacity",
        }
    members = int(members)
    ports = int(ports)
    if members <= 0 or ports <= 0:
        return {
            "capacity_fraction": 0.0,
            "effective_power_kw": 0.0,
            "capacity_guaranteed": False,
            "capacity_model": "unusable_explicit_site_capacity",
        }
    connector_fraction = min(1.0, float(ports) / float(members))
    effective_power_kw = float(base_power_kw) * connector_fraction
    site_power_kw = getattr(agent, "home_site_power_kw", None)
    if site_power_kw is not None:
        effective_power_kw = min(effective_power_kw, float(site_power_kw) / float(members))
    return {
        "capacity_fraction": float(connector_fraction),
        "effective_power_kw": max(0.0, float(effective_power_kw)),
        "capacity_guaranteed": bool(ports >= members and site_power_kw is None),
        "capacity_model": (
            "fully_connected_shared_power"
            if site_power_kw is not None
            else "finite_connectors_managed_share"
            if ports < members
            else "dedicated_or_fully_connected"
        ),
    }


def _future_home_capacity_guaranteed(scenario_config: dict, agent) -> bool:
    """Backward-compatible dedicated-position predicate used by older tests."""
    site = getattr(agent, "home_site_id", None)
    if site is None:
        return True
    key = f"home:{site}"
    members = (scenario_config.get("_private_capacity_members") or {}).get(key)
    ports = getattr(agent, "home_site_ports", None)
    return bool(members is not None and ports is not None and int(ports) >= int(members) > 0)


def _private_capacity_id(scenario_config: dict, agent, location_kind: str) -> int | None:
    """Finite private-site resource, or None for the established dedicated abstraction."""
    kind = str(location_kind)
    site = getattr(agent, f"{kind}_site_id", None) if kind in {"home", "work"} else None
    if site is None:
        return None
    return (scenario_config.get('_private_capacity_ids') or {}).get(f"{kind}:{site}")


def _overnight_refusal_event(agent, day: int, requested_h: float, start_h: float, end_h: float, result: dict,
                             energy_needed_kwh: float) -> dict:
    """gridfix3 (review C1): deferral row for an overnight home request the runtime refused at 0 kWh, in the form of
    the runtime refusal rows of _execute_charge_steps (same keys, same order; station_id None, home district/node)."""
    return {'agent_id': int(agent.agent_id), 'day': int(day),
            'time_h': float(end_h), 'arrival_time_h': float(end_h),
            'requested_start_time_h': float(requested_h), 'station_arrival_time_h': float(requested_h),
            'service_start_time_h': float(start_h), 'station_id': None,
            'district_id': int(agent.home_district), 'node_id': int(agent.home_node),
            'reason': result['interruption_reason'], 'failure_stage': 'runtime',
            # A home car is parked while a managed shared position is assigned. This is
            # coordination/scheduling delay, not a driver standing in a physical public
            # queue. Keep the generic resource delay for audits, but do not publish it as
            # queue waiting.
            'queue_wait_h': 0.0,
            'soc_percent': float(agent.current_soc_percent), 'energy_needed_kwh': float(energy_needed_kwh),
            'private_scheduling_delay_h': max(0., float(start_h) - float(requested_h)),
            'resource_wait_h': max(0., float(start_h) - float(requested_h)),
            **_empty_reroute_fields(None, None)}


def _retry_fresh_state(scenario_config: dict, day: int, arrival_time_h: float, shed_lookup) -> tuple:
    """gridfix3 (review C4): the clock and supply sets a secondary search retry would see now in the chronological
    runtime: (time in day, shed districts, grid dead districts, physical outage districts, perceived outage districts)."""
    rt = scenario_config['_causal_runtime']
    now = max(float(arrival_time_h), rt.now - (int(day) - 1) * 24.)
    shed = ({int(shed_lookup._active_shed_district)} if shed_lookup is not None and getattr(shed_lookup, '_active_shed_district', None) is not None else set())
    return (now, shed, set(rt.grid.grid_dead()), set(outage_districts_at(int(day), now, scenario_config['outage'])),
            set(perceived_outage_districts_at(scenario_config, int(day), now)))


def _stable_uniform_h(key_parts: tuple, low_h: float, high_h: float) -> float:
    low = float(low_h)
    high = float(high_h)
    if high <= low:
        return max(0.0, low)
    raw = "|".join(str(part) for part in key_parts).encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    unit = int.from_bytes(digest[:8], "big") / float(2**64 - 1)
    return low + (high - low) * unit


def _causal_access_mode(charging_cfg: dict | None) -> str:
    """gridfix6 (check S16): 'free' (drive to the public charger and back, the six district rule from gridfix6),
    'free_legacy' (the gridfix5 rule: the charger is treated as if at the activity) or 'physical' (exact road access,
    Berlin). Chronological runs must state it (master._check_causal_access_mode); direct calls default to 'physical' as
    dev44 to gridfix5 did."""
    return str((charging_cfg or {}).get('causal_access_mode', 'physical')).lower()


def _gf6_access_legs(registry, agent_id: int, day: int, station: dict, activity_node: int, charging_cfg: dict) -> dict:
    """gridfix6: the drive from the activity node to a public charger and back, as the engine will execute it.

    Road legs: the route registry's directed shortest free flow time route each way (RouteRegistry.metrics returns the
    distance and time of exactly the route between() registers for the drive, without registering candidates). A charger
    on the activity's own node costs the dev29-N1 same node access of the physical mode: a stable draw in
    [same_node_station_transfer_min_h, ..._max_h] keyed (agent, day, station, 'access') and same_node_access_km, the same
    both ways."""
    sid = int(station['station_id']); snode = int(station['node']); anode = int(activity_node)
    sn_km = float(charging_cfg.get('same_node_access_km', 2.0))
    if snode == anode and sn_km > 0.0:
        h = _stable_uniform_h((int(agent_id), int(day), sid, 'access'),
                              float(charging_cfg.get('same_node_station_transfer_min_h', 8.0 / 60.0)),
                              float(charging_cfg.get('same_node_station_transfer_max_h', 12.0 / 60.0)))
        return {'out_h': float(h), 'out_km': sn_km, 'back_h': float(h), 'back_km': sn_km, 'same_node': True}
    # gridfix21 (S3): the road legs depend only on (activity node, charger node): the registry's fastest route each way on
    # the run's static graph (RouteRegistry.metrics / between give the same distance and time for a pair whenever they
    # are asked); memoised per registry, so the relocation ranking does not recompute them for every candidate
    memo = registry.__dict__.setdefault('_gf21_legs', {})
    hit = memo.get((anode, snode))
    if hit is None:
        metrics = getattr(registry, 'metrics', None)
        out = metrics(anode, snode) if metrics is not None else registry.between(anode, snode)[1]
        back = metrics(snode, anode) if metrics is not None else registry.between(snode, anode)[1]
        hit = memo[(anode, snode)] = (float(out['travel_time_h']), float(out['distance_km']),
                                      float(back['travel_time_h']), float(back['distance_km']))
    return {'out_h': hit[0], 'out_km': hit[1], 'back_h': hit[2], 'back_km': hit[3], 'same_node': False}


def _ra_vehicle_feasible_public_districts(
    *,
    agent,
    day: int,
    activity_node: int,
    parking_duration_h: float,
    station_inventory_by_node: dict[int, list[dict]],
    scenario_config: dict,
    unavailable_districts: set[int],
) -> tuple[set[int], dict[int, dict]]:
    """Return districts this EV can physically use during this stop.

    This is a hard action-space check for the central Redistribution Agent,
    not information exposed to the driver.  For the synthetic ``free`` access
    model, every eligible public point is evaluated with the exact access and
    return legs the engine would execute.  A district is feasible only when at
    least one point can be reached with the current battery, can return to the
    parked activity, and can deliver the configured minimum public energy
    before the parking deadline.

    The check deliberately does *not* inspect future queue releases, other
    independently travelling EVs, or station reservations.  Those remain
    unknown and physical station admission remains arrival-FCFS.
    """
    charging_cfg = scenario_config.get("charging_parameters") or {}
    mode = _causal_access_mode(charging_cfg)
    blocked = {int(d) for d in (unavailable_districts or set())}

    # The EVCAR study currently uses the synthetic free-access model.  Exact-road
    # (Berlin) candidate construction is already delegated to select_site and
    # must not be approximated here by the synthetic graph rule.
    if mode != "free":
        districts = {
            int(station.get("district_id", -1))
            for rows in station_inventory_by_node.values()
            for station in rows
            if int(station.get("district_id", -1)) not in blocked
            and station_is_eligible(agent, station)
        }
        return {d for d in districts if d > 0}, {}

    registry = scenario_config["_route_registry"]
    current_energy_kwh = max(
        0.0,
        float(agent.current_soc_percent) / 100.0 * float(agent.battery_capacity_kwh),
    )
    consumption_kwh_per_km = max(
        1e-9, float(agent.energy_consumption_kwh_100km) / 100.0
    )
    efficiency = max(1e-9, float(charging_cfg.get("charge_efficiency", 0.90)))
    minimum_energy_kwh = max(
        0.0,
        float(
            charging_cfg.get(
                "public_min_charge_energy_kwh",
                charging_cfg.get("min_charge_energy_kwh", 0.0),
            )
        ),
    )
    feasible: set[int] = set()
    audit: dict[int, dict] = {}

    for rows in station_inventory_by_node.values():
        for station in rows:
            district = int(station.get("district_id", -1))
            if district <= 0 or district in blocked or not station_is_eligible(agent, station):
                continue
            legs = _gf6_access_legs(
                registry,
                int(agent.agent_id),
                int(day),
                station,
                int(activity_node),
                charging_cfg,
            )
            outbound_energy = float(legs["out_km"]) * consumption_kwh_per_km
            if outbound_energy > current_energy_kwh + 1e-9:
                continue
            return_energy = float(legs["back_km"]) * consumption_kwh_per_km
            charging_window_h = max(
                0.0,
                float(parking_duration_h)
                - float(legs["out_h"])
                - float(legs["back_h"]),
            )
            power_kw = max(0.0, float(_public_power_kw(agent, station, charging_cfg)))
            deliverable_energy = charging_window_h * power_kw * efficiency
            energy_needed_to_return = max(
                0.0, return_energy - (current_energy_kwh - outbound_energy)
            )
            required_energy = max(minimum_energy_kwh, energy_needed_to_return)
            if deliverable_energy + 1e-9 < required_energy:
                continue
            feasible.add(district)
            prior = audit.get(district)
            row = {
                "station_id": int(station["station_id"]),
                "outbound_h": float(legs["out_h"]),
                "return_h": float(legs["back_h"]),
                "outbound_km": float(legs["out_km"]),
                "return_km": float(legs["back_km"]),
                "charging_window_h": charging_window_h,
                "deliverable_energy_kwh": deliverable_energy,
                "required_energy_kwh": required_energy,
            }
            if prior is None or (
                row["outbound_h"] + row["return_h"], -row["deliverable_energy_kwh"]
            ) < (
                prior["outbound_h"] + prior["return_h"], -prior["deliverable_energy_kwh"]
            ):
                audit[district] = row
    return feasible, audit


def _gf7_transfer_leg(registry, agent_id: int, day: int, from_station_id, from_node: int, station: dict, charging_cfg: dict) -> dict:
    """gridfix7 (fix 1): the drive from the charger where the car stands (after a failed attempt) to the next charger:
    the route registry's directed fastest free flow time route, as every gridfix6 leg; two chargers on one node cost the
    dev29-N1 same node access (a stable draw in [same_node_station_transfer_min_h, ..._max_h] keyed (agent, day, from
    station, to station, 'transfer'), same_node_access_km). Returns the out leg fields of _gf6_access_legs."""
    sid = int(station['station_id']); snode = int(station['node'])
    sn_km = float(charging_cfg.get('same_node_access_km', 2.0))
    if snode == int(from_node) and sn_km > 0.0:
        h = _stable_uniform_h((int(agent_id), int(day), -1 if from_station_id is None else int(from_station_id), sid, 'transfer'),
                              float(charging_cfg.get('same_node_station_transfer_min_h', 8.0 / 60.0)),
                              float(charging_cfg.get('same_node_station_transfer_max_h', 12.0 / 60.0)))
        return {'out_h': float(h), 'out_km': sn_km, 'same_node': True}
    m = registry.metrics(int(from_node), snode)
    return {'out_h': float(m['travel_time_h']), 'out_km': float(m['distance_km']), 'same_node': False}


def _gf7_supply_first(scenario_config: dict, payload: dict) -> dict:
    """gridfix7 (check S11): a pre-submit refusal at a charger whose district (or, stepwise, feeder) is without supply at
    that moment carries the supply reason (scheduled_outage, load_shedding, relay_isolation, island_no_supply,
    voltage_collapse, undervoltage); the time or parking gate reason that came first in the code (queue_timeout,
    no_time_after_queue, missed_parking_window) is kept in time_gate_reason. One row, one failure, as before; only the
    label changes. Chronological runs only (home and work rows carry no station); legacy switch
    time_gate_masks_supply_reason keeps the gridfix5 label."""
    row = payload.get("deferred_event") if isinstance(payload, dict) else None
    if (not isinstance(row, dict) or not scenario_config.get('_causal_enabled') or row.get("station_id") is None
            or _gf7.legacy(scenario_config, "time_gate_masks_supply_reason")):
        return payload
    reason = _gf7.supply_reason_at_charger(scenario_config, row.get("district_id"), row.get("station_id"), row.get("node_id"))
    if reason is not None:
        row["time_gate_reason"] = row.get("reason")
        row["reason"] = reason
    return payload


def _gf6_window_reason(scenario_config: dict, charging_cfg: dict, arrival_time_h: float) -> str:
    """gridfix6: reason of a charging attempt with no time at the charger, by the rule of the existing 'window too short'
    path of _execute_charge_steps_core (deferral_event_policy; strict outside the elevated window when
    deferral_strict_queue_timeout_only)."""
    return _gf26_deferral_window_reason(charging_cfg)


def _gf26_deferral_window_reason(charging_cfg: dict) -> str:
    """Return one phase-invariant label for a parking-window miss."""
    raw = charging_cfg.get("deferral_event_policy")
    if raw is None:
        strict = bool(charging_cfg.get("deferral_strict_queue_timeout_only", False))
        return "missed_parking_window" if strict else "no_time_after_queue"
    policy = str(raw).strip().lower()
    if policy in {"strict_queue_timeout_only", "strict_all_phases", "missed_parking_window_all_phases"}:
        return "missed_parking_window"
    if policy in {"legacy_all_deferred", "no_time_after_queue_all_phases"}:
        return "no_time_after_queue"
    raise ValueError(
        "charging_parameters.deferral_event_policy must be phase-invariant: "
        "strict_queue_timeout_only or legacy_all_deferred"
    )


def _empty_reroute_fields(
    original_station: dict | None,
    final_station: dict | None,
) -> dict:
    return {
        "original_station_id": None if original_station is None else int(original_station["station_id"]),
        "original_node": None if original_station is None else int(original_station["node"]),
        "original_station_district": None if original_station is None else int(original_station["district_id"]),
        "final_station_id": None if final_station is None else int(final_station["station_id"]),
        "final_node": None if final_station is None else int(final_station["node"]),
        "final_station_district": None if final_station is None else int(final_station["district_id"]),
        "reroute_tier": 0,
        "reroute_distance_km": 0.0,
        "reroute_travel_time_h": 0.0,
        "same_node_station_transfer_time_h": 0.0,
        "physical_reroute_h": 0.0,
        "reroute_soc_drain_percent": 0.0,
        "reroute_energy_kwh": 0.0,
        "reroute_distance_imputed": False,
        "reroute_rejected_reason": "",
    }


def _physical_reroute_fields(
    *,
    agent_id: int,
    day: int,
    original_station: dict | None,
    final_station: dict | None,
    charging_cfg: dict,
    distance_lookup: dict[tuple[int, int], float] | None,
    travel_time_lookup: dict[tuple[int, int], float] | None,
    current_soc_percent: float,
    battery_capacity_kwh: float,
    consumption_kwh_per_km: float,
    depleted_tow_available: bool = False,
) -> tuple[dict, str | None]:
    fields = _empty_reroute_fields(original_station, final_station)
    if original_station is None or final_station is None:
        return fields, None
    original_station_id = int(original_station["station_id"])
    final_station_id = int(final_station["station_id"])
    exact_access = get_access(charging_cfg)
    exact_route = None
    if exact_access is not None:
        origin = original_station.get("_access_origin")
        exact_route = (exact_access.route_to_station(origin[0], origin[1], final_station_id)
                       if origin else exact_access.route_between_sites(original_station_id, final_station_id))
    if original_station_id == final_station_id and exact_route is None:
        return fields, None

    original_node = int(original_station["node"])
    final_node = int(final_station["node"])
    fields["final_station_id"] = final_station_id
    fields["final_node"] = final_node
    fields["final_station_district"] = int(final_station["district_id"])

    if original_node == final_node and exact_route is None:
        transfer_h = _stable_uniform_h(
            (
                int(agent_id),
                int(day),
                original_station_id,
                final_station_id,
            ),
            float(charging_cfg.get("same_node_station_transfer_min_h", 8.0 / 60.0)),
            float(charging_cfg.get("same_node_station_transfer_max_h", 12.0 / 60.0)),
        )
        fields.update(
            {
                "reroute_tier": 2,
                "same_node_station_transfer_time_h": float(transfer_h),
                "physical_reroute_h": float(transfer_h),
            }
        )
        return fields, None

    distance_km = exact_route.distance_km if exact_route is not None else _lookup_symmetric(distance_lookup, original_node, final_node)
    travel_time_h = exact_route.travel_time_h if exact_route is not None else _lookup_symmetric(travel_time_lookup, original_node, final_node)
    if distance_km is None or travel_time_h is None or not math.isfinite(distance_km) or not math.isfinite(travel_time_h):
        fields["reroute_rejected_reason"] = "reroute_lookup_missing"
        return fields, "reroute_lookup_missing"

    distance_km = max(0.0, float(distance_km))
    travel_time_h = max(0.0, float(travel_time_h))
    reroute_energy_kwh = distance_km * max(1e-9, float(consumption_kwh_per_km))
    drain_percent = 100.0 * reroute_energy_kwh / max(1e-9, float(battery_capacity_kwh))
    stranded_floor = float(charging_cfg.get("stranded_soc_floor_percent", 5.0))
    # dev20-L3: a car already at or below the floor cannot power any reroute, so this check deferred it for good (the lock
    # again, when its first charger was busy). Where the chronological physical-access tow exists (dev9-G2 access leg,
    # dev16 depleted tow), the reroute is allowed: the car drives until empty and is towed the rest of the way.
    if (float(current_soc_percent) - float(drain_percent) < stranded_floor - 1e-9
            and not (depleted_tow_available and float(current_soc_percent) <= stranded_floor + 1e-9)):
        fields.update(
            {
                "reroute_tier": 3,
                "reroute_distance_km": float(distance_km),
                "reroute_travel_time_h": float(travel_time_h),
                "physical_reroute_h": float(travel_time_h),
                "reroute_soc_drain_percent": float(drain_percent),
                "reroute_energy_kwh": float(reroute_energy_kwh),
                "reroute_rejected_reason": "reroute_drained_unreachable",
            }
        )
        return fields, "reroute_drained_unreachable"

    fields.update(
        {
            "reroute_tier": 3,
            "reroute_distance_km": float(distance_km),
            "reroute_travel_time_h": float(travel_time_h),
            "physical_reroute_h": float(travel_time_h),
            "reroute_soc_drain_percent": float(drain_percent),
            "reroute_energy_kwh": float(reroute_energy_kwh),
        }
    )
    return fields, None


def _emergency_night_rng(scenario_config: dict, day: int, agent_id: int) -> np.random.Generator:
    master_seed = int(scenario_config.get("seed", 0))
    key = (
        master_seed * 1_000_003
        + int(day) * 97_409
        + int(agent_id) * 65_537
        + _EMERGENCY_NIGHT_RNG_SALT
    ) & 0xFFFFFFFF
    return np.random.default_rng(key)


def _dev15_at_planned_origin(position, stop):
    """dev15-P1: True when the car stands at the planned origin activity, not at a charger or elsewhere."""
    if str(position.get('label')) == 'public_station':
        return False
    if int(position.get('node', -1)) != int(stop['node']):
        return False
    px, py, sx, sy = position.get('x'), position.get('y'), stop.get('x'), stop.get('y')
    if px is None or sx is None:
        return px is None and sx is None
    return abs(float(px) - float(sx)) < 1.0 and abs(float(py) - float(sy)) < 1.0


# ---------------------------------------------------------------------------------------------------------- gridfix22
# gridfix22 (FIX_gridfix22). Line numbers refer to this version.

def _gf22_agent_day_rng(seed: int, day: int, agent_id: int) -> np.random.Generator:
    """gridfix22 (fix 5): the random stream of one agent-day of a chronological run (causal_driver.run_causal_drivers seeds
    every agent-day with it; the terminal look-ahead below opens a second, independent generator on the next day's seed to
    preview that day's first trip without drawing from any stream the simulation uses)."""
    return np.random.default_rng(int(seed) + int(day) * 1_000_003 + int(agent_id))


# ---------------------------------------------------------------------------------------------------------- V18
# The EVCAR study V18, point 7: tied random numbers (common random
# numbers with synchronisation) for the driver's random choices. Switch randomness.keyed_driver_draws (absent or false
# = V17 exactly: one generator per agent day, every choice takes the next number). True: every random choice opens its
# OWN generator from a SHA-256 hash of (seed, version tag, purpose label, agent id, day, stop index, attempt index) and
# draws from it with the same method as before (random, uniform, choice, normal), so the distributions are unchanged
# and a choice gets the same number in every run in which the same driver makes the same choice at the same stop of the
# same day, whatever happened before. Same pattern as the controllers (recovery/interface.py deterministic_role_seed).
# stop index = the leg index of the day (0 = first trip; day level choices use 0); attempt index = 0 (no driver draw
# sits inside a retry loop: secondary search retries draw no random number). The labels are stable; changing one
# changes the numbers of that purpose.
EVCAR_V18_KEY_TAG = bytes.fromhex("70337631382d6472697665722d647261772d7631").decode("ascii")  # fixed seed key of release 1.0.0 (UTF-8 bytes in hex)
EVCAR_V18_DRIVER_DRAW_PURPOSES = {
    "plan_first_departure": "first departure of the synthetic day plan (trip_chain.sample_start_time: bucket choice, uniform)",
    "plan_trip_count": "trip count of the day plan (trip_chain.sample_trip_count: choice)",
    "plan_chain_type": "chain type of the day plan (trip_chain.sample_chain_type: choice)",
    "plan_night_activity": "night activity floor (trip_chain.inject_night_activity: random, uniform)",
    "outage_trip_change_day_start": "outage trip change at day start, non chronological runs (apply_outage_travel_behaviour: random)",
    "substitute_destination_district": "district of a substituted O stop, non chronological runs (choice)",
    "overnight_home_charge_start": "start of the overnight home session inside its slack (uniform)",
    "outage_trip_change_at_departure": "outage trip change at the first departure, chronological runs (apply_outage_travel_behaviour: random)",
    "parking_duration": "parking duration at the destination of leg i (trip_chain.sample_parking_duration: normal)",
    "parking_duration_work_as_other": "fallback parking duration of a W stop sampled as O, population plans only (normal)",
    "charging_decision": "the charging decision die roll at leg i (27 rule FIS draw, or the 6 rule draw when the hierarchy is off)",
    "session_above_cap": "per session draw for charging above the 80 % cap at leg i (random)",
}
_EVCAR_V18_TRACE = {"fh": None, "pid": None}


def _evcar_v18_keyed_on(scenario_config) -> bool:
    """True when randomness.keyed_driver_draws is set true (absent or false = V17 behaviour)."""
    return bool((scenario_config.get("randomness") or {}).get("keyed_driver_draws", False))


def _evcar_v18_seed(scenario_config) -> int:
    return int(scenario_config.get("_gf22_seed", scenario_config.get("seed", 0)))


def _evcar_v18_trace_write(key: tuple, method: str, value, die=None, args: str = "") -> None:
    import os
    root = os.environ.get("EVCAR_V18_DRAW_TRACE", "").strip()
    if not root:
        return
    pid = os.getpid()
    if _EVCAR_V18_TRACE["fh"] is None or _EVCAR_V18_TRACE["pid"] != pid:
        from pathlib import Path as _P
        import atexit
        d = _P(root); d.mkdir(parents=True, exist_ok=True)
        path = d / f"draws_{pid}.csv"
        new = not path.exists()
        _EVCAR_V18_TRACE["fh"] = path.open("a", encoding="utf-8", buffering=1 << 20)
        _EVCAR_V18_TRACE["pid"] = pid
        if new:
            _EVCAR_V18_TRACE["fh"].write("purpose,agent_id,day,stop_index,attempt_index,method,value,die,args\n")
        atexit.register(lambda fh=_EVCAR_V18_TRACE["fh"]: fh.close() if not fh.closed else None)
    if isinstance(value, (float, np.floating)):
        v = repr(float(value))
    elif isinstance(value, (int, np.integer)):
        v = str(int(value))
    else:
        v = str(value)
    d = "" if die is None else repr(float(die))
    _EVCAR_V18_TRACE["fh"].write(f"{key[0]},{key[1]},{key[2]},{key[3]},{key[4]},{method},{v},{d},{args}\n")


class _EVCAR_V18TracedGenerator:
    """Test logging only (environment variable EVCAR_V18_DRAW_TRACE = a folder): passes every call to the keyed generator
    and writes the returned value with its key, the arguments of the call (the situation) and the die: the standard
    number behind the value (standard_normal for normal, random for every other method), taken from a copy of the
    generator state before the call. The keyed generator itself is not touched by the copy, so the returned values
    are exactly those without the trace."""
    __slots__ = ("_g", "_key")

    def __init__(self, g, key):
        self._g = g; self._key = key

    def __getattr__(self, name):
        attr = getattr(self._g, name)
        if not callable(attr):
            return attr
        def call(*a, **k):
            bg = self._g.bit_generator
            clone = np.random.Generator(type(bg)())
            clone.bit_generator.state = bg.state
            v = attr(*a, **k)
            die = clone.standard_normal() if name == "normal" else clone.random()
            parts = []
            for x in list(a) + [f"{kk}={vv}" for kk, vv in k.items()]:
                if isinstance(x, np.ndarray):
                    x = np.round(x.astype(float), 9).tolist() if x.dtype.kind in "fiu" else x.tolist()
                parts.append(str(x))
            args = " ".join(parts).replace(",", ";").replace("\n", " ")[:300]
            _evcar_v18_trace_write(self._key, name, v, die, args)
            return v
        return call


class _EVCAR_V18NoStreamGuard:
    """Keyed mode only: stands in for the agent day stream, so a driver draw that is not keyed stops the run."""
    __slots__ = ()

    def __getattr__(self, name):
        raise RuntimeError(f"V18 keyed_driver_draws: an untied draw from the agent day stream ({name}); every driver "
                           "draw must use _evcar_v18_keyed_rng")


def _evcar_v18_keyed_rng(scenario_config, purpose: str, agent_id: int, day: int, stop_index: int = 0, attempt_index: int = 0):
    """The generator of one driver choice, seeded by SHA-256 of seed|tag|purpose|agent|day|stop|attempt (128 bits)."""
    if purpose not in EVCAR_V18_DRIVER_DRAW_PURPOSES:
        raise ValueError(f"unknown V18 draw purpose {purpose!r}")
    key = (purpose, int(agent_id), int(day), int(stop_index), int(attempt_index))
    raw = "|".join([str(_evcar_v18_seed(scenario_config)), EVCAR_V18_KEY_TAG, *[str(p) for p in key]]).encode("utf-8")
    g = np.random.default_rng(int.from_bytes(hashlib.sha256(raw).digest()[:16], "big"))
    import os
    if os.environ.get("EVCAR_V18_DRAW_TRACE", "").strip():
        return _EVCAR_V18TracedGenerator(g, key)
    return g


def _evcar_v18_draw_rng(scenario_config, rng, keyed: bool, purpose: str, agent_id: int, day: int, stop_index: int = 0,
                    attempt_index: int = 0):
    """V17 (keyed False): the agent day stream itself. V18 (keyed True): the keyed generator of this choice."""
    if not keyed:
        return rng
    return _evcar_v18_keyed_rng(scenario_config, purpose, agent_id, day, stop_index, attempt_index)


def _gf22_sample_synthetic_day(agent, day: int, day_type: str, scenario_config: dict, rng) -> tuple[str, float, int]:
    """gridfix22 (fix 5): the synthetic (six district) day plan draws of process_agent_day_steps, moved here unchanged and in
    the same order (first departure, weekend work hash, trip count, chain type, night activity), so that the day itself and
    the previous evening's look-ahead generate the same plan from the same seed. Returns (chain_type, first departure h,
    trip count).
    V18: with randomness.keyed_driver_draws each of the four draws uses its own keyed generator (the rng argument is
    then not used), so the day and the look-ahead still generate the same plan."""
    _trip_chain_cfg = scenario_config.get("trip_chain", {}) or {}
    _evcar_v18_k = _evcar_v18_keyed_on(scenario_config)
    _evcar_v18_a = int(agent.agent_id)
    current_time_h = float(sample_start_time(agent.occupation, day_type,
                                             rng=_evcar_v18_draw_rng(scenario_config, rng, _evcar_v18_k, "plan_first_departure", _evcar_v18_a, day)))
    # dev38-W1 (2026-09-11; MiD 2023 Tabelle B P34.3: work activity on 14 % of Saturdays and 9 % of Sundays against
    # 73 % of weekdays): the RBTS chain tables ignore the day type, so 91 % of agents "worked" on the simulated weekend.
    # With trip_chain.weekend_work_probability = {saturday: p, sunday: q}, a full- or part-time worker keeps a work chain on
    # that day with probability p (q); otherwise the day's trip count and chain come from the non-work table. The draw is a
    # stable hash of (agent, day), so the random stream and every weekday are unchanged. Stays keep the person's own
    # weekend parameters. No effect on Berlin (population daily plans) or when the key is absent.
    _chain_occ = agent.occupation
    _wwp = _trip_chain_cfg.get("weekend_work_probability")
    if (isinstance(_wwp, dict) and day_type in ("saturday", "sunday")
            and str(agent.occupation) in ("full-time", "part-time")):
        if _stable_uniform_h((int(agent.agent_id), int(day), "weekend_work"), 0.0, 1.0) >= float(_wwp.get(day_type, 1.0)):
            _chain_occ = "unemployed"
    num_trips = sample_trip_count(_chain_occ, day_type=day_type,
                                  rng=_evcar_v18_draw_rng(scenario_config, rng, _evcar_v18_k, "plan_trip_count", _evcar_v18_a, day))
    # optional D5 traffic boost via O-chain probability multiplier.
    _o_chain_mult = float(_trip_chain_cfg.get("o_chain_probability_multiplier", 1.0))
    chain_type = sample_chain_type(
        _chain_occ, num_trips, day_type=day_type,
        rng=_evcar_v18_draw_rng(scenario_config, rng, _evcar_v18_k, "plan_chain_type", _evcar_v18_a, day),
        o_chain_probability_multiplier=_o_chain_mult,
    )
    # night activity floor for non-workers (scenario-configurable).
    _night_cfg = scenario_config.get("night_activity") or {}
    if _night_cfg:
        chain_type, current_time_h = inject_night_activity(
            chain_type=chain_type,
            occupation=str(agent.occupation),
            current_start_time_h=float(current_time_h),
            rng=_evcar_v18_draw_rng(scenario_config, rng, _evcar_v18_k, "plan_night_activity", _evcar_v18_a, day),
            night_cfg=_night_cfg,
        )
    return chain_type, current_time_h, num_trips


def _gf22_next_day_first_trip_km(agent, day: int, scenario_config: dict, origin_node: int, distance_lookup) -> float | None:
    """gridfix22 (fix 5): distance of the next plan day's actual first trip of a synthetic (six district) plan, from the
    node where the car stays overnight (origin_node) to that day's first destination. The next day's plan is generated
    with its own seed (_gf22_agent_day_rng), its day type from the run's calendar (causal_driver stores both in the run
    configuration as _gf22_seed / _gf22_day_types), and the draws of _gf22_sample_synthetic_day: exactly the plan the next
    day will drive, unless outage information arriving overnight re-plans it (outage travel behaviour, emergency night
    trips; the departure check and the departure guard of process_agent_day_steps cover those). None when the run did not
    store the calendar (direct calls of process_agent_day_steps outside a chronological run): the caller keeps the
    gridfix21 rule there."""
    day_types = scenario_config.get("_gf22_day_types")
    seed = scenario_config.get("_gf22_seed")
    if day_types is None or seed is None or int(day) >= len(day_types):
        return None
    nxt = int(day) + 1
    chain_type, _start_h, _n = _gf22_sample_synthetic_day(agent, nxt, str(day_types[nxt - 1]), scenario_config,
                                                          _gf22_agent_day_rng(int(seed), nxt, int(agent.agent_id)))
    labels = _chain_to_stops(chain_type)
    # the first drive that moves the car: legs to the node the car stands on (a night activity 'HH' leg, 0 km on the node
    # network) are skipped
    dest_node = next((int(agent.node_for_label(str(lb))) for lb in labels[1:]
                      if int(agent.node_for_label(str(lb))) != int(origin_node)), None)
    if dest_node is None:
        return 0.0
    value = distance_lookup.get((int(origin_node), dest_node))
    if value is None or not math.isfinite(float(value)):
        raise ValueError(f"terminal look-ahead: no distance for {(int(origin_node), dest_node)} (agent {agent.agent_id}, day {day})")
    return float(value)


def _gf22_record_depletion(scenario_config: dict, agent, soc_before: float, time_h: float, district, node, label: str,
                           leg: str, reason: str = "battery_depleted", **extra) -> bool:
    """gridfix22 (fix 4): a stranding is the physical transition of the battery from a positive SOC to 0 %. One row in
    stranded_events.csv (soc_percent 0, the leg on which it happened in depletion_leg, the SOC when that leg began in
    soc_before_percent) and one count in the day's trace (stranded_events, battery_depleted_events) per transition. A car
    that is already empty (a tow, a recovery, a drive that cannot start) makes no transition and records nothing; the 5 %
    floor is a charging and safety trigger and a critical state (_gf22_note_critical), not a stranding. Uses the agent-day
    recording context process_agent_day_steps registers (scenario_config['_gf22_day']); False when there was no
    transition or no context (direct calls of the charging helpers)."""
    if not (float(soc_before) > 1e-9 and float(agent.current_soc_percent) <= 1e-9):
        return False
    ctx = scenario_config.get("_gf22_day")
    if ctx is None:
        return False
    trace = ctx["trace"]
    row = {"agent_id": int(agent.agent_id), "day": int(ctx["day"]), "time_h": float(time_h),
           "district_id": int(district), "node_id": int(node), "location_label": str(label),
           "reason": str(reason), "soc_percent": 0.0, "depletion_leg": str(leg), "soc_before_percent": float(soc_before)}
    row.update(extra)
    ctx["stranded"].append(row)
    trace["stranded_events"] = int(trace.get("stranded_events", 0)) + 1
    trace["battery_depleted_events"] = int(trace.get("battery_depleted_events", 0)) + 1
    return True


def _gf22_note_critical(trace: dict, soc_before: float, soc_after: float, floor: float) -> None:
    """gridfix22 (fix 4): the critical state (below the configured stranded_soc_floor_percent, default 5 %) stays recorded,
    in the day's trace: critical_state_reached_today = 1 and critical_soc_events + 1 the first time on a plan day the SOC
    is taken below the floor (the rule gridfix21 used for its battery_critical_* rows, which are no longer strandings)."""
    if float(soc_after) < float(floor) and not trace.get("critical_state_reached_today"):
        trace["critical_state_reached_today"] = 1
        trace["critical_soc_events"] = int(trace.get("critical_soc_events", 0)) + 1


def _gf22_trip_infeasible(agent, energy_kwh: float) -> bool:
    """gridfix22 (fix 1): a drive the engine has proved the car cannot finish: it needs at least the energy left in the
    battery (it would end at 0 % or run empty on the way). An already empty car is included (it cannot drive at all)."""
    available = max(0.0, float(agent.current_soc_percent)) * float(agent.battery_capacity_kwh) / 100.0
    return float(energy_kwh) > 1e-12 and float(energy_kwh) >= available - 1e-9


def _gf22_departure_blocked(agent, energy_kwh: float) -> bool:
    """gridfix22 (fix 1): the departure guard. A car with energy left does not start a drive it cannot finish (that drive
    would knowingly take it to 0 %). A car that is already empty cannot be driven into depletion: its leg stays the
    recovery transport (tow) of gridfix21, which records no new stranding (fix 4)."""
    return float(agent.current_soc_percent) > 1e-9 and _gf22_trip_infeasible(agent, energy_kwh)


def _gf22_charger_exists(agent, scenario_config: dict, station_inventory_by_node, day: int, time_h: float) -> bool:
    """gridfix22 (fix 1): whether the car can charge at all from where it stands: Berlin (exact road access): the charger
    search of the safety layer (road_context.select_site, with its tow-to-the-nearest-charger fallback) finds a charger;
    a node network: the network has chargers (the safety charge falls back to the nearest one regardless of range). A
    deferral waits for a charge; where none is possible (Berlin plan stops outside the network, which has no chargers there)
    deferring would immobilise the car for good, so the departure guard does not apply and the trip is driven as in
    gridfix21 (counted in the trace as infeasible_trips_driven_no_charger)."""
    charging_cfg = scenario_config["charging_parameters"]
    if get_access(charging_cfg) is None:
        return any(rows for rows in station_inventory_by_node.values())
    perceived = set(perceived_outage_districts_at(scenario_config, int(day), float(time_h)))
    pos = dict(scenario_config['_causal_position'])
    if select_site(charging_cfg, pos, agent, station_inventory_by_node, perceived) is not None:
        return True
    # gridfix23 (C): select_site no longer falls back to an out-of-range site for a car with energy left; the network
    # still has a charger for this stop when it is inside Berlin (the question here is whether charging is possible at
    # all from this stop, not whether it is reachable now; the latter is the immobilised state)
    return (not pos.get("outside_berlin") and pos.get("x") is not None
            and bool(get_access(charging_cfg).candidates(float(pos["x"]), float(pos["y"]), blocked_districts=perceived, limit=1)))


def _gf22_trip_deferral(agent, day: int, time_h: float, origin: dict, destination: dict, distance_km: float,
                        energy_kwh: float, leg: str) -> dict:
    """gridfix22 (fix 1): deferred_events.csv row of a trip that is not started because the car cannot finish it."""
    return {"agent_id": int(agent.agent_id), "day": int(day), "time_h": float(time_h),
            "district_id": int(origin["district"]), "node_id": int(origin["node"]),
            "location_label": str(origin.get("label")), "reason": "trip_deferred_insufficient_energy",
            "failure_stage": "pre_departure", "soc_percent": float(agent.current_soc_percent),
            "required_trip_energy_kwh": float(energy_kwh),
            "available_battery_energy_kwh": max(0.0, float(agent.current_soc_percent)) * float(agent.battery_capacity_kwh) / 100.0,
            "planned_destination_district": int(destination["district"]), "planned_destination_node": int(destination["node"]),
            "planned_destination_label": str(destination.get("label")), "planned_trip_distance_km": float(distance_km),
            "deferred_leg": str(leg)}


# ---------------------------------------------------------------------------------------------------------- gridfix23
# gridfix23 (FIX_gridfix23): C, never drive toward a charger the battery cannot reach. Line numbers refer to this version.

def _gf23_leg_km_h(registry, from_node: int, to_node: int, charging_cfg: dict) -> tuple[float, float]:
    """gridfix23 (C): distance and time of the drive from from_node to a charger on to_node as the engine drives it: the
    route registry's fastest route (RouteRegistry.metrics, the route of the access drive, _gf6_access_legs), or the
    same-node access (same_node_access_km, the middle of the 8 to 12 min draw for the ranking) on the car's own node."""
    sn_km = float(charging_cfg.get('same_node_access_km', 2.0))
    if int(to_node) == int(from_node) and sn_km > 0.0:
        return sn_km, 0.5 * (float(charging_cfg.get('same_node_station_transfer_min_h', 8.0 / 60.0))
                             + float(charging_cfg.get('same_node_station_transfer_max_h', 12.0 / 60.0)))
    memo = registry.__dict__.setdefault('_gf23_legs', {})
    hit = memo.get((int(from_node), int(to_node)))
    if hit is None:
        metrics = getattr(registry, 'metrics', None)
        out = metrics(int(from_node), int(to_node)) if metrics is not None else registry.between(int(from_node), int(to_node))[1]
        hit = memo[(int(from_node), int(to_node))] = (float(out['distance_km']), float(out['travel_time_h']))
    return hit


def _gf23_reachable_station_node(agent, scenario_config: dict, from_node: int, station_inventory_by_node, outage_districts,
                                 excluded_nodes=None, allowed_districts=None, excluded_station_ids=None) -> int | None:
    """gridfix23 (C): the charger node nearest by drive time that the car can physically reach: the drive there (the
    route the car drives, same-node access included) needs less energy than the battery holds. The reserve-keeping
    selector (reachability_margin_fraction_of_battery) is asked first; this is used when no charger keeps the reserve,
    so any physically reachable charger is acceptable. None when none is reachable (the car then stays where it is).
    gridfix22 (fix 7) admitted every charger within the full remaining energy on the selector's path table, which
    included the same-node charger at distance 0 although its access is a 2 km drive, and paths other than the one
    driven (D); 10 normal day 3 strandings were such same-node access drives."""
    charging_cfg = scenario_config['charging_parameters']
    registry = scenario_config['_route_registry']
    available_kwh = max(0.0, float(agent.current_soc_percent)) * float(agent.battery_capacity_kwh) / 100.0
    per_km = float(agent.energy_consumption_kwh_100km) / 100.0
    blocked = {int(d) for d in (outage_districts or ())}
    excluded_nodes = {int(n) for n in (excluded_nodes or ())}
    excluded_ids = {int(x) for x in (excluded_station_ids or ())}
    best = None
    for node, rows in station_inventory_by_node.items():
        if not rows or int(node) in excluded_nodes:
            continue
        eligible_rows = [r for r in rows
                         if int(r['station_id']) not in excluded_ids and station_is_eligible(agent, r)]
        if not eligible_rows:
            continue
        district = int(eligible_rows[0].get('district_id', eligible_rows[0].get('district', -1)))
        if district in blocked or (allowed_districts and district not in allowed_districts):
            continue
        km, h = _gf23_leg_km_h(registry, int(from_node), int(node), charging_cfg)
        if km * per_km >= available_kwh - 1e-9:
            continue  # the car would run empty on the way (or arrive at exactly 0 %)
        key = (h, km, int(node))
        if best is None or key < best:
            best = key
    return None if best is None else best[2]


def _gf23_berlin_reachable_site(charging_cfg: dict, stop: dict, agent, inventory_by_node, blocked=(), allowed=None,
                                excluded_station_ids=()):
    """gridfix23 (C): Berlin (exact road access): the road-nearest site the car can physically reach (its whole remaining
    energy, no reserve), or None."""
    from evcn.case_studies.road_context import select_site as _ss
    return _ss(charging_cfg, stop, agent, inventory_by_node, blocked, allowed, (), excluded_station_ids, _gf23_physical_only=True)


def _gf23_reachable_exists(agent, scenario_config: dict, position: dict, station_inventory_by_node, outage_districts) -> bool:
    """gridfix23 (C): whether any charger is physically reachable from the car's position (the immobilised state is a car
    that can neither make its next trip nor reach a charger)."""
    charging_cfg = scenario_config['charging_parameters']
    if get_access(charging_cfg) is not None:
        return _gf23_berlin_reachable_site(charging_cfg, position, agent, station_inventory_by_node, set(outage_districts or ())) is not None
    return _gf23_reachable_station_node(agent, scenario_config, int(position['node']), station_inventory_by_node,
                                        outage_districts) is not None


def _gf23_no_reachable_row(agent, day: int, time_h: float, position: dict, layer: str, stage: str) -> dict:
    """gridfix23 (C): deferred_events.csv row of a charging intent that found no physically reachable charger (a failed
    intent, counted like no_station_available; the car stays where it is, it is not a stranding while SOC > 0)."""
    return {"agent_id": int(agent.agent_id), "day": int(day), "time_h": float(time_h),
            "district_id": int(position.get("district", -1)), "node_id": int(position.get("node", -1)),
            "location_label": str(position.get("label")), "reason": "no_reachable_charger", "failure_stage": stage,
            "layer": str(layer), "soc_percent": float(agent.current_soc_percent), "gf23_stage": stage}


def _causal_tow(scenario_config, agent, day, remaining_km, remaining_h, origin, dest_node, dest_district,
                dest_label, route_id, reason, route_fraction_start=0.0):
    """dev9-G1/G2: explicit roadside recovery of a battery-depleted vehicle along the rest of its
    route (recorded movement 'recovery_tow' and vehicle_recoveries.csv row; no energy credited).
    Replaces the earlier permanent immobilisation (brief C06/C07). Returns the absolute end time."""
    from evcn.simulation.causal_events import WaitUntil
    runtime=scenario_config['_causal_runtime'];horizon=float(scenario_config['_causal_horizon_h'])
    request_start=float(runtime.now);start=request_start
    _tow_cfg=scenario_config.get('towing_service') or {}
    _tow_enabled=bool(_tow_cfg.get('enabled',False))
    _dispatch_h=_hookup_h=_resource_wait_h=0.0
    if _tow_enabled:
        _fleet=int(_tow_cfg.get('fleet_size',0))
        _dispatch_h=float(_tow_cfg.get('dispatch_delay_h',0.0))
        _hookup_h=float(_tow_cfg.get('hookup_time_h',0.0))
        if _fleet<=0 or _dispatch_h<0.0 or _hookup_h<0.0:
            raise ValueError('enabled towing_service requires positive fleet_size and non-negative dispatch/hookup times')
        _state=runtime.__dict__.get('_gf28_tow_units')
        if _state is None:
            _state=[0.0]*_fleet;heapq.heapify(_state);runtime.__dict__['_gf28_tow_units']=_state
        elif len(_state)!=_fleet:
            raise ValueError('towing_service.fleet_size cannot change within a run')
        _unit_free=heapq.heappop(_state)
        _dispatch_start=max(request_start,float(_unit_free))
        _resource_wait_h=max(0.0,_dispatch_start-request_start)
        start=_dispatch_start+_dispatch_h+_hookup_h
        _planned_end=start+max(0.,float(remaining_h))
        heapq.heappush(_state,_planned_end)
    end=min(horizon,start+max(0.,float(remaining_h)))
    if end>request_start+1e-12:
        yield WaitUntil(end)
    end=float(runtime.now);offset=(int(day)-1)*24.
    # gridfix10 (check S58): the tow starts at the roadside point where the car stopped (route_fraction_start of
    # the route), so its origin node / district and the recovery row's from_* follow the one position convention of
    # gridfix8.RouteDistricts.at_fraction (district of the route piece at that fraction, its reference node, the route
    # point's coordinates). gridfix9 and earlier used the departure node / district of the route (and the activity's
    # coordinates) although the car had already driven part of it. Legacy: drive_counted_in_destination_district.
    _rd10 = scenario_config.get('_gf10_route_districts')
    _orig_node, _orig_district, _orig_x, _orig_y = int(origin['node']), int(origin['district']), origin.get('x'), origin.get('y')
    if _rd10 is not None and route_id is not None and str(route_id) in _rd10.registry.routes:
        _orig_district, _ref10 = _rd10.at_fraction(route_id, origin['district'], dest_district, float(route_fraction_start),
                                                   fallback_node=origin['node'])
        _orig_node = int(_ref10) if _ref10 is not None else _orig_node
        from evcn.simulation.causal_positions import route_point as _route_point10
        _orig_x, _orig_y = _route_point10(_rd10.registry.routes[str(route_id)], float(route_fraction_start))
        if _rd10.registry.access is not None:
            from pyproj import Transformer as _T10
            _orig_x, _orig_y = _T10.from_crs('EPSG:4326', 'EPSG:25832', always_xy=True).transform(_orig_x, _orig_y)
    _travel_elapsed=max(0.0,end-start)
    share=(1.0 if float(remaining_h)<=0.0 and start<=horizon+1e-12
           else min(1.0,_travel_elapsed/max(float(remaining_h),1e-12)))
    if share>0.0:
        ev={'agent_id':int(agent.agent_id),'day':int(day),'origin_node':_orig_node,'origin_district':_orig_district,
            'destination_node':int(dest_node),'destination_district':int(dest_district),'origin_label':'immobilised_roadside',
            'destination_label':str(dest_label),'distance_km':float(remaining_km)*share,'route_id':route_id,
            'soc_start_percent':float(agent.current_soc_percent),'reason':'recovery_tow','start_time_h':start-offset,
            'end_time_h':end-offset,'absolute_start_h':start,'absolute_end_h':end,'energy_kwh':0.0,'travel_time_h':end-start,
            'route_fraction_start':float(route_fraction_start),  # dev21-B1: the tow starts where the car stopped on this route
            # gridfix9 (check S56): a tow cut by the horizon ends part way: its recorded route fraction and outcome say so
            # (gridfix8 and earlier wrote fraction 1.0 and outcome recovery_tow); legacy: drive_counted_in_destination_district
            'route_fraction_end':(1.0 if (_gf7.legacy(scenario_config,'drive_counted_in_destination_district') or share>=1.-1e-9)
                                  else float(route_fraction_start)+(1.-float(route_fraction_start))*share),
            'planned_arrival_absolute_h':start+max(0.,float(remaining_h)),
            'movement_outcome':('recovery_tow' if (_gf7.legacy(scenario_config,'drive_counted_in_destination_district') or share>=1.-1e-9)
                                else 'simulation_horizon'),
            'soc_end_percent':float(agent.current_soc_percent)}
        runtime.movements.append(ev);runtime.movements_by_agent_day[(int(agent.agent_id),int(day))].append(ev)
    # gridfix23 (E): the tow's start, duration and distance (the movement row's chronology) are written in the recovery
    # row too; gridfix22 and earlier left them empty for these roadside tows (recording only)
    _tow_share = float(share)
    runtime.recovery_events.append({'agent_id':int(agent.agent_id),'day_ended':int(day),'absolute_time_h':end,
        'from_label':'immobilised_roadside','from_node':_orig_node,'from_district':_orig_district,'from_x':_orig_x,'from_y':_orig_y,
        'to_label':str(dest_label),'to_node':int(dest_node),'to_district':int(dest_district),'to_x':None,'to_y':None,
        'soc_percent':float(agent.current_soc_percent),'reason':reason,'energy_credited_kwh':0.0,
        'tow_request_absolute_h':float(request_start),'tow_resource_wait_h':float(_resource_wait_h),
        'tow_dispatch_delay_h':float(_dispatch_h),'tow_hookup_time_h':float(_hookup_h),
        'tow_start_absolute_h':float(start),'tow_duration_h':float(end-start),'tow_distance_km':float(remaining_km)*_tow_share,
        'tow_fleet_size':(int(_tow_cfg.get('fleet_size')) if _tow_enabled else None)})
    return end


def _dev39_recovery_charge(scenario_config, agent, day, node, district, charging_events, trace):
    """dev39-F2 (switch, default off): a battery-depleted vehicle towed to its destination or plan start receives a roadside
    recovery charge up to charging_parameters.recovery_charge_target_soc_percent (mobile charger, no grid load). Without the
    switch a towed car arrives empty and, at stops where it cannot charge (outside Berlin), is towed again on every leg.
    Recorded as a charging event (location_kind 'recovery') for the energy balance, as a battery adjustment for the
    per-step state, and as energy_credited_kwh on the recovery row."""
    target = (scenario_config.get("charging_parameters") or {}).get("recovery_charge_target_soc_percent")
    if target is None:
        return 0.0
    soc0 = float(agent.current_soc_percent); target = float(target)
    if soc0 >= target - 1e-9:
        return 0.0
    kwh = (target - soc0) / 100.0 * float(agent.battery_capacity_kwh)
    runtime = scenario_config['_causal_runtime']; now = float(runtime.now); t = now - (int(day) - 1) * 24.0
    agent.current_soc_percent = target
    charging_events.append({"agent_id": int(agent.agent_id), "day": int(day), "district_id": int(district), "station_id": None,
        "node": int(node), "start_time_h": t, "end_time_h": t, "energy_kwh": float(kwh), "power_kw": 0.0, "grid_power_kw": 0.0,
        "location_kind": "recovery", "layer": "recovery_roadside", "tariff_eur_per_kwh": 0.0, "service_start_time_h": t,
        "requested_start_time_h": t, "queue_wait_h": 0.0, "available_charge_window_h": 0.0, "target_soc_percent": target,
        "energy_needed_kwh": float(kwh), "soc_before_charge_percent": soc0, "soc_after_charge_percent": target})
    trace["charged_energy_kwh"] += float(kwh)
    runtime.battery_adjustments.append({'agent_id': int(agent.agent_id), 'day': int(day), 'absolute_time_h': now,
        'reason': 'recovery_roadside_charge', 'soc_before_percent': soc0, 'soc_after_percent': target,
        'energy_removed_kwh': -float(kwh), 'idle_depletion_pp': 0.0})
    if runtime.recovery_events:
        runtime.recovery_events[-1]['energy_credited_kwh'] = float(kwh)
    return float(kwh)


def _gf8_idle_busy_intervals(runtime, agent_id: int, day: int, lo: float, hi: float) -> list[tuple[float, float]]:
    """gridfix8 (S40): the agent's driving (movements, tows included), charging (runtime service segments) and mobile
    recovery charging (S39) intervals that overlap [lo, hi], absolute hours, merged and sorted."""
    out = []
    for d in (int(day) - 1, int(day)):
        key = (int(agent_id), d)
        for m in runtime.movements_by_agent_day.get(key, ()):
            a, b = float(m['absolute_start_h']), float(m['absolute_end_h'])
            if b > lo and a < hi:
                out.append((max(a, lo), min(b, hi)))
        for sgm in runtime.service_segments_by_agent_day.get(key, ()):
            a, b = float(sgm['absolute_start_h']), float(sgm['absolute_end_h'])
            if b > lo and a < hi:
                out.append((max(a, lo), min(b, hi)))
        for sgm in getattr(runtime, '_gf8_mobile_by_agent_day', {}).get(key, ()):
            a, b = float(sgm[0]), float(sgm[1])
            if b > lo and a < hi:
                out.append((max(a, lo), min(b, hi)))
    out.sort()
    merged: list[list[float]] = []
    for a, b in out:
        if merged and a <= merged[-1][1] + 1e-12:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _gf8_idle_accrue(scenario_config: dict, agent, day: int, trace: dict, stranded_events: list, rate_pp_per_h: float,
                     final: bool = False) -> None:
    """gridfix8 (check S40): idle battery loss accrued over each actual idle interval, before the next decision
    or departure.

    The interval since the agent's last accrual (absolute hours, runtime._gf8_idle_mark; 0 at the start of the run) up
    to the present is split into idle pieces: the parts where the car neither drives (movements, tows included) nor
    charges (runtime service segments, mobile recovery charging), cut again at every calendar day boundary. Each piece
    removes rate x duration percentage points (clamped at 0 % SOC) and is written to battery_adjustments.csv
    (reason 'idle_depletion_interval', absolute_start_h / absolute_end_h of the piece, absolute_time_h = its end). When
    the idle loss takes the SOC below the stranded floor during a piece and the day has no critical event yet, the idle
    critical event is recorded at the moment the floor is crossed and at the car's actual position. A car that is
    already below the floor when an idle piece starts did not reach the critical state by idling: as before, a later
    drive of the day records its in-trip event; if the day ends without any critical event, the idle critical event is
    recorded at the end of the day's plan with the time and position of the first idle moment below the floor (dev44 to
    gridfix7 recorded it at 24 h at the day's first stop). dev44 to gridfix7 subtracted the whole day's idle loss once,
    after the plan's last trip and every charging decision. Called before every drive, at the start of every charging
    attempt, at the start of the day's plan and at its end (final=True)."""
    runtime = scenario_config['_causal_runtime']
    marks = runtime.__dict__.setdefault('_gf8_idle_mark', {})
    aid = int(agent.agent_id)
    lo = float(marks.get(aid, 0.0)); hi = float(runtime.now)
    if hi <= lo + 1e-12 or rate_pp_per_h <= 0.0:
        marks[aid] = max(lo, hi)
        if final:
            _gf8_idle_flush_below_floor(agent, day, trace, stranded_events)
        return
    marks[aid] = hi
    busy = _gf8_idle_busy_intervals(runtime, aid, day, lo, hi)
    pieces, t = [], lo
    for a, b in busy + [(hi, hi)]:
        if a > t + 1e-12:
            pieces.append((t, a))
        t = max(t, b)
    floor = float((scenario_config.get("charging_parameters") or {}).get("stranded_soc_floor_percent", 5.0))
    offset = (int(day) - 1) * 24.0
    cap = float(agent.battery_capacity_kwh)
    for a, b in pieces:
        cuts = [a] + [24.0 * k for k in range(int(math.floor(a / 24.0)) + 1, int(math.ceil(b / 24.0))) if a < 24.0 * k < b] + [b]
        for p0, p1 in zip(cuts[:-1], cuts[1:]):
            dur = p1 - p0
            if dur <= 1e-12:
                continue
            soc0 = float(agent.current_soc_percent)
            pre = soc0 - rate_pp_per_h * dur
            new = max(0.0, pre)
            removed = soc0 - new
            agent.current_soc_percent = new
            trace["idle_depletion_pp"] = float(trace.get("idle_depletion_pp", 0.0)) + removed
            trace["actual_idle_duration_h"] = float(trace.get("actual_idle_duration_h", 0.0)) + dur
            if new < trace["min_soc_percent_during_day"]:
                trace["min_soc_percent_during_day"] = float(new)
            runtime.battery_adjustments.append({
                'agent_id': aid, 'day': int(day), 'absolute_time_h': float(p1),
                'reason': 'idle_depletion_interval', 'soc_before_percent': soc0, 'soc_after_percent': new,
                'energy_removed_kwh': removed * cap / 100.0, 'idle_depletion_pp': removed,
                'absolute_start_h': float(p0), 'absolute_end_h': float(p1)})
            runtime.__dict__.setdefault('_gf10_idle_pieces', {}).setdefault((aid, int(day)), []).append(
                (float(p0), float(p1), soc0, new))  # gridfix10 (S60): for the state segment endpoints
            pos = scenario_config.get('_causal_position') or {}
            # gridfix22 (fix 4): crossing the 5 % floor while parked is the critical state (trace), not a stranding; the
            # stranding is the idle loss taking a positive SOC to 0 % (one row, at the moment the battery is empty).
            # gridfix8 to gridfix21 wrote a battery_critical_idle stranding row at the floor crossing, and a row at the end
            # of the plan day for a car that was already below the floor (_gf8_below_floor), on every later day again.
            _gf22_note_critical(trace, soc0, new, floor)
            if soc0 > 1e-9 and pre <= 1e-9:
                t_zero = p0 + soc0 / rate_pp_per_h
                stranded_events.append({
                    "agent_id": aid, "day": int(day), "time_h": float(t_zero) - offset,
                    "district_id": int(pos.get('district', agent.home_district)),
                    "node_id": int(pos.get('node', agent.home_node)),
                    "location_label": str(pos.get('label', 'idle')),
                    "reason": "battery_depleted_idle", "soc_percent": 0.0,
                    "depletion_leg": "idle", "soc_before_percent": float(soc0),
                    "idle_interval_start_h": float(p0) - offset, "idle_interval_end_h": float(p1) - offset,
                })
                trace["stranded_events"] += 1
                trace["battery_depleted_events"] += 1
    if final:
        _gf8_idle_flush_below_floor(agent, day, trace, stranded_events)


def _gf8_idle_flush_below_floor(agent, day, trace, stranded_events) -> None:
    """gridfix8 (S40); gridfix22 (fix 4): end of the day's plan. gridfix8 to gridfix21 wrote a stranding row here for a car
    that idled below the floor with no critical event that day (also an already empty car, again on every later day). A
    stranding is now only the transition to 0 % (_gf8_idle_accrue records it when idling causes it), and the critical state
    is recorded in the trace when the SOC is taken below the floor; nothing is left to flush. The marker is no longer set;
    a stale one is dropped."""
    trace.pop("_gf8_below_floor", None)


def _gf8_retract_stranding(stranded_events: list, row: dict, trace: dict) -> None:
    """gridfix8 (check S44): one atomic retraction of a rescued leg's stranding: the row is found by identity wherever it
    is in the list (the panic attempt may have appended rows after it) and removed together with its count; a missing row
    or a zero counter is an inconsistent state and raises."""
    idx = next((i for i in range(len(stranded_events) - 1, -1, -1) if stranded_events[i] is row), None)
    if idx is None:
        raise RuntimeError(f"panic redirect rescue: stranding row of agent {row.get('agent_id')} day {row.get('day')} not found")
    if int(trace["stranded_events"]) < 1:
        raise RuntimeError("panic redirect rescue: stranding counter already zero")
    del stranded_events[idx]
    trace["stranded_events"] = int(trace["stranded_events"]) - 1


class _GF21Discard(list):
    """gridfix21 (M1): a list that keeps nothing (append stores nothing; iteration, len and truth are those of an empty
    list). Used for the per-day records the chronological driver layer never reads (process_agent_day_steps)."""
    __slots__ = ()

    def append(self, item) -> None:
        return None


class _GF21KeepLast(list):
    """gridfix21 (M1): a list that keeps only the record appended last (process_agent_day_steps reads it back through
    [-1] to complete it); used for the day's planned movement records, which the chronological driver layer replaces by
    the kernel's executed movements."""
    __slots__ = ()

    def append(self, item) -> None:
        list.clear(self)
        list.append(self, item)


def _gf10_sync_state_segments(state_segments: list, pieces: list, offset: float) -> None:
    """gridfix10 (check S60): the causal 'parking' state segments get their SOC endpoints from the idle adjustment ledger
    (the battery state at the segment's start and end, interpolated linearly inside the idle piece that covers each
    instant); gridfix8 / gridfix9 wrote one instantaneous SOC at both ends while idle loss was being debited. gridfix11
    (S61): waiting_for_charger segments too (the runtime now debits the queue wait before admission, so the ledger has
    the wait's piece at its real time). Segments or instants without an idle piece (idle rate 0) keep their values. The authoritative ledger stays battery_adjustments.csv; the chronological exporter rebuilds the
    exported intervals from it."""
    if not pieces:
        return
    pieces = sorted(pieces)

    def soc_at(t, side):
        for p0, p1, s0, s1 in pieces:
            if p0 - 1e-9 <= t <= p1 + 1e-9:
                if side == "start" and abs(t - p1) <= 1e-9 and p1 > p0:
                    continue  # an instant at a piece end that starts the next piece belongs to the next piece
                return s0 if p1 <= p0 else s0 + (s1 - s0) * (min(max(t, p0), p1) - p0) / (p1 - p0)
        return None

    for seg in state_segments:
        if str(seg.get("state")) not in ("parking", "waiting_for_charger"):  # gridfix11 (S61): queue waits too
            continue
        a = offset + float(seg["start_time_h"]); b = offset + float(seg["end_time_h"])
        sa = soc_at(a, "start"); sb = soc_at(b, "end")
        if sa is not None:
            seg["soc_start_percent"] = float(sa)
        if sb is not None:
            seg["soc_end_percent"] = float(sb)


def _gf8_idle_on(scenario_config: dict) -> bool:
    """gridfix8 (S40): causal idle accrual active (chronological run, not under the legacy switch)."""
    return bool(scenario_config.get('_causal_enabled')) and not _gf7.legacy(scenario_config, "idle_loss_lumped_at_day_end")


def _gf8_idle_hook(scenario_config: dict, agent, day=None) -> None:
    """gridfix8 (S40): accrual from places without the day's trace in scope (charging attempts, drives in helpers). Uses the
    per-agent-day context registered by process_agent_day_steps (runtime._gf8_idle_ctx)."""
    if not _gf8_idle_on(scenario_config):
        return
    runtime = scenario_config['_causal_runtime']
    ctx = getattr(runtime, '_gf8_idle_ctx', {}).get(int(agent.agent_id))
    if ctx is None:
        return
    ctx.setdefault('cfg', scenario_config)  # gridfix11 (S61)
    _gf11_install_idle_sync(runtime)
    _gf8_idle_accrue(scenario_config, agent, ctx['day'], ctx['trace'], ctx['stranded'], ctx['rate'])


def _gf11_install_idle_sync(runtime) -> None:
    """gridfix11 (check S61): give the chronological runtime the agent's idle-ledger accrual, so that the runtime
    brings a paused (queued) car's idle loss up to the present at the submission of its request, at its admission to a
    charger (before the energy to the target is fixed and before any charge is credited) and at every exit from the
    queue (queue timeout, parking deadline, supply refusal, horizon). Installed only when per-interval idle accrual is
    on (gridfix8 S40; the legacy switch idle_loss_lumped_at_day_end never reaches here)."""
    if getattr(runtime, 'idle_sync', None) is None:
        runtime.idle_sync = lambda agent, _rt=runtime: _gf11_idle_sync(_rt, agent)


def _gf11_idle_sync(runtime, agent) -> None:
    """gridfix11 (S61): the runtime-triggered accrual; the same ledger, rules and agent-day context as _gf8_idle_hook."""
    ctx = getattr(runtime, '_gf8_idle_ctx', {}).get(int(agent.agent_id))
    if ctx is None or ctx.get('cfg') is None:
        return
    _gf8_idle_accrue(ctx['cfg'], agent, ctx['day'], ctx['trace'], ctx['stranded'], ctx['rate'])


def _gf9_validate_recovery_target(target) -> float:
    """gridfix9 (check S52): charging_parameters.recovery_charge_target_soc_percent must be a number in [0, 100]."""
    from evcn.simulation import gridfix17 as _g17  # gridfix17 (S70): the typed field schema
    if _g17.parse(target, _g17.Field("soc"))[1]:
        raise ValueError(f"charging_parameters.recovery_charge_target_soc_percent must be a number in [0, 100] (got {target!r})")
    t = float(target)
    if not (math.isfinite(t) and 0.0 <= t <= 100.0):
        raise ValueError(f"charging_parameters.recovery_charge_target_soc_percent must be in [0, 100] (got {target!r})")
    return t


def _gf8_recovery_charge(scenario_config, agent, day, node, district, charging_events, trace):
    """gridfix8 (check S39): the optional roadside recovery charge (charging_parameters
    .recovery_charge_target_soc_percent, off in every production config) is a finite power mobile charging service with
    an external energy source, not an instantaneous credit.

    After the tow, a mobile charger at charging_parameters.recovery_charge_power_kw (default 20 kW, the order of a van
    mounted mobile DC charger; an assumption, set it per study) with charging_parameters.charge_efficiency charges the
    car up to the target. The car is unavailable meanwhile (the program waits until the service ends; the horizon cuts
    it, and only the energy of the elapsed time is credited). Recorded as a charging event (location_kind
    'recovery_mobile', its real start and end, power_kw = the mobile charger's power, grid_power_kw 0: no grid load,
    external_energy_kwh = battery energy / efficiency drawn from the mobile charger), as a battery adjustment
    ('recovery_mobile_charge', absolute_start_h / absolute_end_h) and as energy_credited_kwh on the recovery row. The
    interval is charging time for the idle loss (S40). dev39-F2 to gridfix7 credited the energy at zero power in zero
    time (_dev39_recovery_charge; legacy switch recovery_charge_instant)."""
    if _gf7.legacy(scenario_config, "recovery_charge_instant"):
        return _dev39_recovery_charge(scenario_config, agent, day, node, district, charging_events, trace)
    cfg = scenario_config.get("charging_parameters") or {}
    target = cfg.get("recovery_charge_target_soc_percent")
    if target is None:
        return 0.0
    from evcn.simulation.causal_events import WaitUntil
    soc0 = float(agent.current_soc_percent)
    target = _gf9_validate_recovery_target(target)  # gridfix9 (check S52): a target outside [0, 100] is refused
    if soc0 >= target - 1e-9:
        return 0.0
    service_kw = float(cfg.get("recovery_charge_power_kw", 20.0)); eff = float(cfg.get("charge_efficiency", 0.90))
    _site_v = cfg.get("recovery_charge_site_limit_kw")
    if not (math.isfinite(service_kw) and service_kw > 0.0 and 0.0 < eff <= 1.0
            and (_site_v is None or (math.isfinite(float(_site_v)) and float(_site_v) > 0.0))):  # gridfix10 (S59): finite
        raise ValueError(f"recovery_charge_power_kw must be > 0 and charge_efficiency in (0, 1] (got {service_kw}, {eff})")
    # gridfix9 (check S52): the mobile (DC) service runs at min(service power, the car's DC acceptance limit,
    # an optional site / control limit charging_parameters.recovery_charge_site_limit_kw); gridfix8 used the service
    # power alone (a 10 kW DC car at 20 kW). A car without DC acceptance (limit 0) gets no mobile charge (counted).
    _site = cfg.get("recovery_charge_site_limit_kw")
    power = min([service_kw, float(getattr(agent, "max_charge_power_dc_kw", service_kw))] + ([float(_site)] if _site is not None else []))
    if not power > 0.0:
        trace["recovery_charge_not_possible_no_dc_acceptance"] = int(trace.get("recovery_charge_not_possible_no_dc_acceptance", 0)) + 1
        return 0.0
    cap = float(agent.battery_capacity_kwh)
    need = (target - soc0) / 100.0 * cap
    runtime = scenario_config['_causal_runtime']; horizon = float(scenario_config['_causal_horizon_h'])
    start = float(runtime.now); duration = need / (power * eff)
    end = min(horizon, start + duration)
    if end > start + 1e-12:
        yield WaitUntil(end)
    end = float(runtime.now)
    kwh = need * (1.0 if duration <= 0 else min(1.0, max(0.0, (end - start) / duration)))
    soc1 = soc0 + 100.0 * kwh / cap
    agent.current_soc_percent = soc1
    off = (int(day) - 1) * 24.0
    charging_events.append({"agent_id": int(agent.agent_id), "day": int(day), "district_id": int(district), "station_id": None,
        "node": int(node), "start_time_h": start - off, "end_time_h": end - off, "energy_kwh": float(kwh), "power_kw": power,
        "grid_power_kw": 0.0, "location_kind": "recovery_mobile", "layer": "recovery_mobile_charge", "tariff_eur_per_kwh": 0.0,
        "service_start_time_h": start - off, "requested_start_time_h": start - off, "queue_wait_h": 0.0,
        "available_charge_window_h": end - start, "target_soc_percent": target, "energy_needed_kwh": float(need),
        "soc_before_charge_percent": soc0, "soc_after_charge_percent": soc1,
        "external_energy_source": "mobile_charger", "external_energy_kwh": float(kwh) / eff,
        "service_power_kw": service_kw, "vehicle_dc_limit_kw": float(getattr(agent, "max_charge_power_dc_kw", service_kw)),
        "effective_power_kw": power,
        "interruption_reason": ("target_reached" if kwh >= need - 1e-9 else "simulation_horizon")})
    trace["charged_energy_kwh"] += float(kwh)
    runtime.battery_adjustments.append({'agent_id': int(agent.agent_id), 'day': int(day), 'absolute_time_h': end,
        'reason': 'recovery_mobile_charge', 'soc_before_percent': soc0, 'soc_after_percent': soc1,
        'energy_removed_kwh': -float(kwh), 'idle_depletion_pp': 0.0, 'absolute_start_h': start, 'absolute_end_h': end})
    runtime.__dict__.setdefault('_gf8_mobile_by_agent_day', defaultdict(list))[(int(agent.agent_id), int(day))].append((start, end))
    if runtime.recovery_events:
        runtime.recovery_events[-1]['energy_credited_kwh'] = float(kwh)
    return float(kwh)


def process_agent_day(*args, **kwargs):
    """Legacy reference entry point; causal runs use the same policy continuation."""
    return drain_legacy(process_agent_day_steps(*args, **kwargs))


def process_agent_day_steps(
    agent: EVAgentState,
    day: int,
    day_type: str,
    graph: nx.DiGraph,
    distance_lookup: dict[tuple[int, int], float],
    travel_time_lookup: dict[tuple[int, int], float],
    station_inventory_by_node: dict[int, list[dict]],
    node_queue_view: dict[int, StationQueue],
    station_queues: dict[int, StationQueue],
    station_end_times: dict[int, list[float]],
    scenario_config: dict,
    rng: np.random.Generator,
) -> dict:
    causal = bool(scenario_config.get("_causal_enabled"))
    # V18 (point 7): with randomness.keyed_driver_draws every driver choice below draws from its own keyed generator
    # (_evcar_v18_draw_rng); the agent day stream is replaced by a guard that stops the run if any draw is not keyed.
    _evcar_v18_keyed = _evcar_v18_keyed_on(scenario_config)
    if _evcar_v18_keyed:
        rng = _EVCAR_V18NoStreamGuard()
    # gridfix2 (task 3): corrected legacy_daily: this day's grid dark windows (shed, relay isolation, island without
    # supply, voltage collapse, undervoltage) from the day power flow fixed point; None in chronological runs and in
    # simulation.legacy_dev44_compat runs (then the dev44 gates below apply unchanged).
    _legacy_dark = None if causal else scenario_config.get("_legacy_dark")
    # dev10-A: 'free' = the published engine's abstraction (charging at a chosen station costs no
    # access drive; the car stays at its activity; no outgoing/terminal station legs). 'physical' = dev9.
    # gridfix6 (check S16): 'free' is now the six district rule "drive to the charger and back" (_drive_free_day; the car
    # still anchors at its activity between drives, so the free mode branches below keep applying); the gridfix5 rule is
    # 'free_legacy' (reproduces the production runs). Station choice in 'free': nearest reachable charger by drive time.
    _free_access_day = causal and _causal_access_mode(scenario_config.get('charging_parameters')) in ('free', 'free_legacy')
    _drive_free_day = causal and _causal_access_mode(scenario_config.get('charging_parameters')) == 'free'
    if _free_access_day and get_access(scenario_config.get('charging_parameters') or {}) is not None:
        raise ValueError("causal_access_mode='free' is the RBTS abstraction of the published engine; Berlin (exact road access) uses 'physical'")  # dev11-H2
    charging_policy = scenario_config["charging_policy"]
    phase = str(charging_policy.get("phase", "phase2"))
    hierarchy_enabled = bool(charging_policy.get("hierarchy_enabled", True))
    partial_charge_alpha = float(charging_policy.get("partial_charge_alpha", 1.0))
    charging_cfg = scenario_config["charging_parameters"]
    _public_information_mode = _public_selection_information_mode(charging_cfg)
    _p1_current_state = bool(causal and _public_information_mode == "current_state_only")
    _evcar_v16_rule = _evcar_v16_free_charger_rule(scenario_config)  # V16 (point 1); False = V15
    time_step_minutes = int(scenario_config.get("simulation", {}).get("time_step_minutes", 30))
    emit_timestep_states = bool(
        scenario_config.get("observability", {}).get("emit_agent_timestep_states", False)
    )
    _evcar_chronological = bool(scenario_config.get("_evcar_chronological_mode", False))
    _evcar_event_sequence = 0
    # V19 (points 5, 6, 8; 21 Oct 2026): switches of the design (all False without a evcar_v19 block = V18)
    from evcn.recovery import evcar_v19 as _v19
    _v19_any = bool(causal and _v19.any_on(scenario_config))
    _v19_ra_part = bool(_v19_any and _v19.on(scenario_config, "ra"))
    _v19_da_part = bool(_v19_any and _v19.on(scenario_config, "da"))
    _v19_meas = bool(_v19_any and _v19.on(scenario_config, "measures"))
    _v19_evcar = bool(is_evcar_enabled(scenario_config))
    _v19_ra_on = bool(_v19_ra_part and _v19_evcar and bool(
        ((scenario_config.get("evcar") or {}).get("redistribution_control") or {}).get("enabled", True)))
    # V19B (checker R35): the DA umbrella only when the District Agent itself is on (evcar.service_control.enabled, the
    # engine's default true); an RA only arm has no DA deferral
    _v19_da_on = bool(_v19_da_part and _v19_evcar and bool(
        ((scenario_config.get("evcar") or {}).get("service_control") or {}).get("enabled", True)))
    # idle depletion. Default 0.0 (backward-compat). Realistic: 0.05-0.10 %/h.
    idle_depletion_pct_per_h = float(charging_cfg.get("idle_depletion_percent_per_hour", 0.0))
    _gf8_ac_legacy = _gf7.legacy(scenario_config, "ac_power_ignores_vehicle_limit")  # gridfix8 (S33)
    _gf8_overnight_legacy_fields = _gf7.legacy(scenario_config, "overnight_request_fields_from_midnight")  # gridfix8 (S35)

    start_soc_percent = float(agent.current_soc_percent)
    _trip_chain_cfg = scenario_config.get("trip_chain", {}) or {}
    planned_stops = _population_daily_plan_stops(agent, scenario_config)
    using_population_daily_plan = planned_stops is not None
    if using_population_daily_plan:
        stops = planned_stops
        current_time_h = float(stops[0].get("departure_time_h", 0.0) or 0.0)
        num_trips = max(0, len(stops) - 1)
        chain_type = _stops_to_chain_type(stops)
    else:
        # gridfix22 (fix 5): the plan draws (first departure, weekend work hash, trip count, chain type, night activity)
        # are in _gf22_sample_synthetic_day, unchanged and in the same order, shared with the previous evening's look-ahead
        chain_type, current_time_h, num_trips = _gf22_sample_synthetic_day(agent, int(day), day_type, scenario_config, rng)

    # v4 NightCharging: emergency overnight HO-OH trip during the elevated
    # outage window for low-SoC agents. Models the real-world urgency where
    # a desperate-to-charge driver will use an unusual hour. Without this,
    # the simulator produces UF≈0 every night during the elevated window
    # because nobody is on the road. Configured via outage_behaviour.emergency_night_charging.
    _enc_cfg = (scenario_config.get("outage_behaviour") or {}).get("emergency_night_charging") or {}
    # dev9-G5 (= E4FIX-F2): no re-planning of the outage-onset day before the outage is known (brief 8.3)
    if (_enc_cfg and not using_population_daily_plan and scenario_config["outage"].get("enabled", False)
            and is_in_elevated_window(scenario_config, int(day), 0.0)
            and _outage_behaviour_applies(scenario_config)):  # dev40-B1 gate (always True under the published uniform model)
        def _gf8_enc():
            from evcn.agents.trip_chain import inject_emergency_night_charging
            _in_elev = is_in_elevated_window(scenario_config, int(day), float(current_time_h))
            return inject_emergency_night_charging(
                chain_type=chain_type,
                current_start_time_h=float(current_time_h),
                current_soc_percent=float(agent.current_soc_percent),
                has_home_charging=bool(agent.has_home_charging),
                in_elevated_window=bool(_in_elev),
                rng=_emergency_night_rng(scenario_config, int(day), int(agent.agent_id)),
                cfg=_evcar_v21o_enc_cfg(scenario_config, _enc_cfg, int(day), agent),
                sampled_time_allowed=lambda sampled_h: is_in_elevated_window(
                    scenario_config, int(day), float(sampled_h)
                ),
            )
        if _gf7.legacy(scenario_config, "decision_fallbacks_silent"):
            try:
                chain_type, current_time_h, _ = _gf8_enc()
            except Exception:
                pass
        else:
            # gridfix8 (check S44): no broad catch. The settings are validated before the run
            # (master._gf8_validate_decision_inputs: emergency_night_charging types and ranges), so an exception here is
            # a programming or data fault and fails the run; dev44 to gridfix7 swallowed every exception and silently
            # dropped the emergency night trip.
            chain_type, current_time_h, _ = _gf8_enc()

    # travel-behaviour change during outage. Active only if scenario declares
    # `outage_behaviour` block AND an outage is active at day-start for any district.
    # We check at day-start (current_time_h) because that is when the agent learns of
    # the outage for unannounced events (awareness_lead_h=0). For announced events,
    # an extended time window check would be plumbed via outage_config.awareness_lead_h
    # (not yet wired; default 0 matches current s13 mental model).
    outage_behaviour_cfg = scenario_config.get("outage_behaviour") or {}
    if not causal and outage_behaviour_cfg and not using_population_daily_plan and scenario_config["outage"].get("enabled", False):
        day_start_outage = sorted(_trip_adaptation_outage_districts(
            scenario_config=scenario_config,
            day=int(day),
            hour_in_day=float(current_time_h),
        ))
        if day_start_outage:
            chain_type = apply_outage_travel_behaviour(
                chain_type=chain_type,
                occupation=str(agent.occupation),
                work_district=None if agent.work_district is None else int(agent.work_district),
                home_district=int(agent.home_district),
                outage_districts=set(day_start_outage),
                outage_behaviour_cfg=outage_behaviour_cfg,
                rng=_evcar_v18_draw_rng(scenario_config, rng, _evcar_v18_keyed, "outage_trip_change_day_start",
                                    int(agent.agent_id), int(day)),
            )
    # substitute-destination redirect. The "O*" marker
    # set by trip_chain.apply_outage_travel_behaviour signals the O stop
    # should be redirected to a NON-outage district.
    resampled_o = "O*" in chain_type
    if resampled_o and not using_population_daily_plan:
        chain_type = chain_type.replace("O*", "O")
        outage_districts_set = set()
        outage_cfg2 = scenario_config.get("outage") or {}
        if outage_cfg2.get("enabled", False):
            outage_districts_set = set(int(d) for d in outage_cfg2.get("outage_districts", []))
        if outage_districts_set:
            non_outage_districts = [d for d in [1, 2, 3, 4, 5, 6] if d not in outage_districts_set]
            if non_outage_districts:
                chosen = int(_evcar_v18_draw_rng(scenario_config, rng, _evcar_v18_keyed, "substitute_destination_district",
                                             int(agent.agent_id), int(day)).choice(non_outage_districts))
                # Override the agent's shop_district so node_for_label("O")
                # picks a node in the chosen non-outage district. This is
                # transient — only applies to this day's chain.
                agent.shop_district = chosen
    if not using_population_daily_plan:
        stops = _labels_to_stop_dicts(_chain_to_stops(chain_type), agent)

    # pre-trip distance-aware trigger adjustment.
    # Sum the planned daily distance from the (chain → stops) sequence using the
    # already-built `distance_lookup`. Bump the agent's effective home-charging
    # trigger by `extra_pp_per_km × max(0, expected_km - threshold_km)` when the
    # day's distance is unusually long so long-day agents charge more proactively.
    # .
    _pretrip_cfg = scenario_config.get("pretrip_distance_aware") or {}
    if bool(_pretrip_cfg.get("enabled", False)):
        expected_km = 0.0
        for prev_stop, next_stop in zip(stops[:-1], stops[1:]):
            planned_distance = prev_stop.get("leg_dist_km_to_next")
            if planned_distance is not None:
                expected_km += max(0.0, float(planned_distance))
                continue
            prev, nxt = int(prev_stop["node"]), int(next_stop["node"])
            if prev != nxt:
                expected_km += float(distance_lookup.get((prev, nxt), 0.0))
        threshold_km = float(_pretrip_cfg.get("threshold_km", 30.0))
        coef_pp_per_km = float(_pretrip_cfg.get("extra_pp_per_km", 0.5))
        ceiling_pp = float(_pretrip_cfg.get("max_extra_pp", 25.0))
        extra_pp = min(ceiling_pp, max(0.0, coef_pp_per_km * (expected_km - threshold_km)))
        if _gf7.legacy(scenario_config, "pretrip_trigger_accumulates"):
            if extra_pp > 0.0:
                agent.home_charging_trigger_soc_percent = min(
                    100.0,
                    float(agent.home_charging_trigger_soc_percent) + extra_pp,
                )
        else:
            # gridfix8 (check S36): the raise is for this day's planned distance only. The effective trigger of
            # the day is base + extra from the agent's immutable base trigger (kept in _gf8_home_trigger_base the first
            # time the feature runs for the agent); dev44 to gridfix7 wrote base + extra back into the agent, so two
            # identical 100 km days moved a 50 % trigger to 75 % and then 100 %.
            _base_trig = getattr(agent, "_gf8_home_trigger_base", None)
            if _base_trig is None:
                _base_trig = float(agent.home_charging_trigger_soc_percent)
                agent._gf8_home_trigger_base = _base_trig
            agent.home_charging_trigger_soc_percent = min(100.0, float(_base_trig) + float(extra_pp))

    # gridfix21 (M1): in a chronological run the driver layer (causal_driver.run_causal_drivers, which sets
    # _gf21_discard_day_records) never reads three of the day's lists: it replaces movement_events by the kernel's executed
    # movements, drops parking_events and state_segments (AgentDayStore.add; the in-memory export rebuilds the stationary
    # intervals with export_position_intervals), and the day loop takes its parking intervals from the kernel's records
    # (master: calendar_intervals of day_stationary / stationary_intervals). Those lists are then not kept while the day
    # runs: every append's arguments are still evaluated as before; state_segments and parking_events store nothing
    # (_GF21Discard), movement_events keeps only its last record (read back through movement_events[-1] below,
    # _GF21KeepLast). A direct call without the flag (tests, the daily engine) keeps the full lists.
    _gf21_discard = causal and bool(dict.get(scenario_config, "_gf21_discard_day_records", False))
    movement_events = _GF21KeepLast() if _gf21_discard else []
    parking_events = _GF21Discard() if _gf21_discard else []
    charging_events = []
    stranded_events = []
    deferred_events = []
    recovery_actions = []
    state_segments = _GF21Discard() if _gf21_discard else []  # gridfix21 (M1)
    trace = {
        "agent_id": int(agent.agent_id),
        "day": int(day),
        "day_type": str(day_type),
        "occupation": str(agent.occupation),
        "vehicle_class": str(agent.vehicle_class),
        "start_soc_percent": start_soc_percent,
        "distance_km": 0.0,
        "driving_energy_kwh": 0.0,
        "charged_energy_kwh": 0.0,
        "public_charges": 0,
        "home_charges": 0,
        "work_charges": 0,
        "stranded_events": 0,
        "min_soc_percent_during_day": float(start_soc_percent),
        "battery_depleted_events": 0,
        "critical_state_reached_today": 0,
        "deferred_events": 0,
        "skipped_charge_events": 0,
        "trip_count": int(num_trips),
        "chain_type": str(chain_type),
        "first_departure_time_h": float(current_time_h),
        # gridfix22 (fix 4): plan days on which the SOC went below the stranded floor (the critical state; gridfix21 wrote
        # these as battery_critical_* stranding rows); (fix 1): trips not started because the car could not finish them
        "critical_soc_events": 0,
        "range_safety_trip_deferrals": 0,
        "predeparture_safety_checks": 0,
        # gridfix22 (fix 7): arrivals where the margin-limited selector found no charger and the remaining-energy
        # search found one (the case gridfix21 left without a charging attempt) / found none either
        "low_soc_reachable_search": 0,
        "low_soc_no_charger_in_range": 0,
        # gridfix22 (fix 8): L0 safety charges made at home (gridfix21: at a public charger)
        "l0_safety_home_charges": 0,
        "terminal_lookahead_km": None,  # gridfix22 (fix 5): the distance the terminal decision assumed for the next first trip
        # gridfix23: (A) L0 safety charges made with the workplace charger; L0 cases where the home / work charger could not
        # deliver the needed energy in the parking window (public fallback); (C) charging intents that found no physically
        # reachable charger, of which at the first choice; reserve-less reachable choices; access drives refused before
        # departure; car-days immobilised (a deferred trip while no charger is physically reachable)
        "l0_safety_work_charges": 0, "l0_private_insufficient_public": 0,
        "gf23_no_reachable_charger": 0, "gf23_reachable_fallback": 0, "gf23_access_guard": 0, "gf23_immobilised": 0,
        "predeparture_no_charger": 0, "infeasible_trips_driven_no_charger": 0,  # gridfix22 (fix 1): no charger reachable
        # gridfix28: optional public-charge decisions suppressed because the
        # driver's next real home stop has a usable private charger and enough
        # reachable energy.  L0 safety charging is evaluated before this rule.
        "future_home_private_first_skips": 0,
    }
    # gridfix26 check A6: mandatory L0 and private-outage fallback sessions
    # remain included in public_charges, but do not consume a limit explicitly
    # named max_voluntary_public_charges_per_day.
    voluntary_public_charges = 0
    # gridfix22 (fix 4): the agent-day recording context of _gf22_record_depletion (helpers that drive the car receive this
    # agent-day's scenario view, not its trace)
    scenario_config['_gf22_day'] = {'trace': trace, 'stranded': stranded_events, 'day': int(day)}

    if causal:
        current_time_h = max(current_time_h, float(scenario_config.get("_causal_day_start_h", 0.)))
    initial_stop = dict(scenario_config.get('_causal_position',stops[0])) if causal else stops[0]
    if causal:
        scenario_config['_causal_position']=dict(initial_stop)
        if int(day)==1:scenario_config['_causal_runtime'].initial_positions[int(agent.agent_id)]=dict(initial_stop)
        if scenario_config.get('_causal_immobilised',False):
            stops=[initial_stop];current_time_h=max(24.,current_time_h)
            trace['trip_count']=0;trace['chain_type']='immobilised';trace['first_departure_time_h']=None
    initial_label = str(initial_stop["label"])
    initial_node = int(initial_stop["node"])
    initial_district = int(initial_stop["district"])
    _gf8_idle = _gf8_idle_on(scenario_config)  # gridfix8 (S40): idle loss accrued over actual idle intervals
    if _gf8_idle:
        trace["idle_depletion_pp"] = 0.0
        trace["actual_idle_duration_h"] = 0.0
        scenario_config['_causal_runtime'].__dict__.setdefault('_gf8_idle_ctx', {})[int(agent.agent_id)] = {
            'day': int(day), 'trace': trace, 'stranded': stranded_events, 'rate': float(idle_depletion_pct_per_h),
            'cfg': scenario_config}  # gridfix11 (S61): the agent-day config, for accruals the runtime triggers
        _gf11_install_idle_sync(scenario_config['_causal_runtime'])
        _gf8_idle_accrue(scenario_config, agent, int(day), trace, stranded_events, float(idle_depletion_pct_per_h))

    # CL BUG-8 / overnight home charging: agents start each day at home (chain
    # constraint). CO's trip-anchored loop never fires charging for the [0,
    # first_departure] window, so agents wake up at whatever SOC they went to
    # bed at. With an outage in the agent's home district, refuse the charge.
    # Concurrency detail: a naïve "all start at t=0" schedule produces an
    # artificial midnight peak of N_home-chargers × 11 kW because every
    # triggered agent plugs in at the same instant. Real arrivals are spread
    # across the previous evening. Model this by sampling a uniform "plug-in
    # time" so that charging ENDS by current_time_h (first trip) and STARTS
    # somewhere in [0, current_time_h - charge_duration]. Deterministic per
    # agent via the caller's rng.
    overnight_home_charge_start_h = 0.0
    overnight_home_charge_end_h = 0.0
    from evcn.simulation.causal_positions import is_physically_home
    overnight_location_valid = not causal or (not scenario_config.get('_causal_immobilised',False) and is_physically_home(initial_stop,agent))
    if current_time_h > 0.0 and initial_label == "H" and agent.has_home_charging and overnight_location_valid:
        # separate trigger threshold for the OVERNIGHT branch.
        # Default falls back to the per-agent home_charging_trigger (legacy
        # behaviour). When `overnight_home_trigger_soc_percent` is explicitly set
        # (e.g. 50.0), the agent only plugs in overnight if returning home with
        # SOC < that threshold — avoids the "every agent ends at 100 %" pattern.
        _overnight_trig_override = charging_cfg.get("overnight_home_trigger_soc_percent")
        if _overnight_trig_override is not None:
            home_trigger_soc = float(_overnight_trig_override)
        else:
            home_trigger_soc = float(agent.home_charging_trigger_soc_percent)
        home_target_soc = float(charging_cfg.get("home_target_soc_percent", 90.0))
        # v5 PARTIAL CHARGING: probe at the END of the overnight window — by
        # the time the agent unplugs and leaves, were they aware of the outage?
        # If yes, they would have pre-emptively stopped at the cap. The probe
        # at hour `current_time_h` represents the awareness state when the
        # agent finishes the overnight charge (and before they start the day).
        home_target_soc = apply_partial_charging_cap(
            float(home_target_soc),
            float(agent.current_soc_percent),
            scenario_config,
            int(day),
            (0.0 if causal else max(0.0, float(current_time_h) - 1e-3)),
        )
        home_power_kw = float(charging_cfg.get("home_charge_power_kw", 11.0))
        if not _gf8_ac_legacy:
            # gridfix8 (check S33): the overnight home session also runs at min(home EVSE power, the car's AC
            # limit); dev44 to gridfix7 used the site power alone
            from evcn.charging.hierarchical import ac_session_power_kw as _ac_kw
            home_power_kw = _ac_kw(home_power_kw, float(agent.max_charge_power_ac_kw))
        charge_efficiency_overnight = float(charging_cfg.get("charge_efficiency", 0.90))
        # 2026-04-30 OVERNIGHT DEAD-CHARGER GATE:
        # The overnight charge spans [0, current_time_h]. Block the charge if
        # the home district is dead at *any* point in that window from the
        # configured outage (physical truth — the bus had no electricity).
        # 2026-05-01 FIX 1: load-shed events are unannounced 15-min rolling
        # windows; the agent has no advance knowledge and so should not have
        # their willingness to plug in overnight conditioned on the shed
        # oracle. Live shed bins are still honoured at the execute-phase via
        # `current_shed_districts → shed_dead_charger`.
        outage_on_home = int(agent.home_district) in outage_districts_overlapping_interval(
            int(day), 0.0, float(current_time_h), scenario_config.get("outage") or {}
        )
        # gridfix9 (check S53): with causal idle accrual the plug-in decision is taken at the sampled plug-in
        # time with the SOC of that moment. A car is a candidate when its SOC could be below the trigger by then
        # (day start SOC < trigger + the largest idle loss before departure); the plug-in time is sampled as before
        # (from the day start need), the idle loss up to it is debited, and the trigger test and the energy need use
        # the SOC at plug-in (below, _gf9_on_*). gridfix8 tested and requested with the day start SOC and debited the
        # pre-plug-in idle loss only after the charge. Legacy: idle_loss_lumped_at_day_end (S40 switch).
        _gf9_on = bool(causal and _gf8_idle)
        _gf9_on_margin = (float(idle_depletion_pct_per_h) * max(0.0, float(current_time_h) - float(scenario_config.get("_causal_day_start_h", 0.0)))
                          if _gf9_on else 0.0)
        _gf9_on_skip = False
        _overnight_tariff=float(charging_cfg.get("home_charge_tariff_eur_per_kwh",0.32))
        _overnight_normalized_cost=_normalize_public_cost(_overnight_tariff,charging_cfg)
        _overnight_probability=charging_probability_27rule(
            soc_fraction=float(agent.current_soc_percent)/100.0,
            parking_duration_h=float(current_time_h),
            normalized_cost=_overnight_normalized_cost,
        )
        _overnight_seed=int(scenario_config.get('_gf22_seed',scenario_config.get('seed',0)))
        _overnight_key=(f'{_overnight_seed}|{int(day)}|{int(agent.agent_id)}|'
                        'overnight_home_willingness').encode('utf-8')
        _overnight_draw=int.from_bytes(hashlib.sha256(_overnight_key).digest()[:8],'big')/(2**64-1)
        _overnight_hard_eligible=((causal or not outage_on_home)
            and float(agent.current_soc_percent)<home_trigger_soc+_gf9_on_margin)
        if causal and _overnight_hard_eligible:
            _record_charging_decision(scenario_config['_causal_runtime'], {
                'time_h':(int(day)-1)*24.0,
                'agent_id':int(agent.agent_id),'kind':'charging_opportunity',
                'candidate_layer':'L1_home_overnight','mandatory':False,
                'district_id':int(agent.home_district),'station_id':None,
                'soc_percent':float(agent.current_soc_percent),
                'parking_duration_h':float(current_time_h),'tariff_eur_per_kwh':_overnight_tariff,
                'normalized_cost':_overnight_normalized_cost,
                'charge_probability':_overnight_probability,'decision_random_draw':_overnight_draw,
                'accepted':bool(_overnight_draw<_overnight_probability),
                'decision_reason':('fis_accepted' if _overnight_draw<_overnight_probability else 'fis_declined'),
            })
        if _overnight_hard_eligible and _overnight_draw>=_overnight_probability:
            trace["overnight_home_fis_declines"]=int(trace.get("overnight_home_fis_declines",0))+1
        if _overnight_hard_eligible and _overnight_draw<_overnight_probability:
            available_energy_kwh = current_time_h * home_power_kw * charge_efficiency_overnight
            needed_soc = max(0.0, home_target_soc - float(agent.current_soc_percent))
            needed_energy_kwh = (needed_soc / 100.0) * float(agent.battery_capacity_kwh)
            delivered_kwh = min(available_energy_kwh, needed_energy_kwh)
            if delivered_kwh > 0.01:
                soc_before_overnight = float(agent.current_soc_percent)
                if not causal:
                    agent.current_soc_percent = min(
                        100.0, soc_before_overnight + 100.0 * delivered_kwh / float(agent.battery_capacity_kwh))
                overnight_charge_duration_h = delivered_kwh / (
                    home_power_kw * charge_efficiency_overnight
                )
                # Stagger within [0, current_time_h - duration] so the load is
                # spread across the overnight window rather than all concentrated
                # at t=0. Seeded by the caller's agent_rng -> deterministic.
                slack_h = max(0.0, float(current_time_h) - float(overnight_charge_duration_h))
                overnight_home_charge_start_h = float(_evcar_v18_draw_rng(
                    scenario_config, rng, _evcar_v18_keyed, "overnight_home_charge_start", int(agent.agent_id), int(day)
                ).uniform(0.0, slack_h)) if slack_h > 0.0 else 0.0
                overnight_home_charge_end_h = min(
                    float(current_time_h),
                    overnight_home_charge_start_h + float(overnight_charge_duration_h),
                )
                if _legacy_dark is not None:
                    # gridfix2 (task 3): the overnight home session stops when the home district loses supply
                    _on_abs = (int(day) - 1) * 24.0 + float(overnight_home_charge_start_h)
                    _on_dur = float(overnight_home_charge_end_h) - float(overnight_home_charge_start_h)
                    _on_pw = _legacy_dark.powered(int(agent.home_district), _on_abs, _on_dur)
                    if _on_pw < _on_dur - 1e-12:
                        _on_reason = _legacy_dark.reason(int(agent.home_district), _on_abs + _on_pw)
                        delivered_kwh = float(delivered_kwh) * (_on_pw / _on_dur if _on_dur > 0 else 0.0)
                        overnight_home_charge_end_h = float(overnight_home_charge_start_h) + _on_pw
                        agent.current_soc_percent = min(
                            100.0, soc_before_overnight + 100.0 * delivered_kwh / float(agent.battery_capacity_kwh))
                        if _on_pw <= 1e-9:
                            from evcn.simulation.legacy_grid import DEAD_CHARGER_REASON as _DCR
                            deferred_events.append({
                                "agent_id": int(agent.agent_id), "day": int(day),
                                "time_h": float(overnight_home_charge_start_h),
                                "district_id": int(agent.home_district), "node_id": int(agent.home_node),
                                "location_label": "H", "layer": "L1_home_overnight",
                                "reason": _DCR.get(_on_reason, "relay_tripped_dead_charger"),
                                "soc_percent": float(soc_before_overnight),
                            })
                            trace["deferred_events"] += 1
                overnight_causal_result = None
                _on_requested_h = float(overnight_home_charge_start_h)  # gridfix8 (S35): the sampled plug-in time
                if causal:
                    overnight_home_charge_start_h = max(overnight_home_charge_start_h, float(scenario_config.get("_causal_day_start_h", 0.)))
                    yield from pause_at(scenario_config, overnight_home_charge_start_h)
                    if _gf9_on:
                        # gridfix9 (S53): idle loss up to the plug-in time, then the decision with the SOC of that moment
                        _gf8_idle_accrue(scenario_config, agent, int(day), trace, stranded_events, float(idle_depletion_pct_per_h))
                        soc_before_overnight = float(agent.current_soc_percent)
                        needed_energy_kwh = max(0.0, home_target_soc - soc_before_overnight) / 100.0 * float(agent.battery_capacity_kwh)
                        if not (soc_before_overnight < home_trigger_soc and needed_energy_kwh > 0.01):
                            _gf9_on_skip = True
                    offset = (int(day)-1)*24.
                    overnight_causal_result = None if _gf9_on_skip else (yield ChargeRequest(
                        agent, int(day), offset+overnight_home_charge_start_h,
                        offset+current_time_h, int(agent.home_district), None,
                        int(agent.home_node), home_power_kw, charge_efficiency_overnight,
                        needed_energy_kwh, None, 'home', 'L1_home_overnight',
                        capacity_id=_private_capacity_id(scenario_config, agent, 'home')))
                if _gf9_on_skip:
                    # gridfix9 (S53): at plug-in time the car is not below its trigger (or needs nothing): no request
                    delivered_kwh = 0.0; overnight_home_charge_start_h = 0.0; overnight_home_charge_end_h = 0.0
                    trace["overnight_plugin_declined_at_plugin_time"] = int(trace.get("overnight_plugin_declined_at_plugin_time", 0)) + 1
                elif causal:
                    if _gf21_discard:
                        # gridfix21 (M4): this result is held for the rest of the plan day; its copy of the session's
                        # service rows ('segments') is never read (the rows are in the runtime's records)
                        overnight_causal_result.pop('segments', None)
                    delivered_kwh = float(overnight_causal_result['energy_kwh'])
                    _on_requested_h = float(overnight_home_charge_start_h)
                    overnight_home_charge_start_h = float(overnight_causal_result['start_h'])-offset
                    overnight_home_charge_end_h = float(overnight_causal_result['end_h'])-offset
                    # The runtime debits idle consumption while a shared private position
                    # is being coordinated and recomputes the energy needed to the chosen
                    # target at admission. Record that true service-start SOC/need. The
                    # old row retained the request-time SOC, which made a correct session
                    # look as if delivered energy had vanished in the energy checker.
                    if overnight_causal_result.get('soc_at_service_start_percent') is not None:
                        soc_before_overnight = float(overnight_causal_result['soc_at_service_start_percent'])
                    if overnight_causal_result.get('service_energy_needed_kwh') is not None:
                        needed_energy_kwh = float(overnight_causal_result['service_energy_needed_kwh'])
                    if delivered_kwh <= 1e-9:
                        # gridfix3 (review C1, check F12): an overnight home request the runtime refused at 0 kWh left no
                        # record (the event below is kept only above 1e-9 kWh). It is now written as a deferral in the
                        # same form as every other runtime refusal of a home request (_execute_charge_steps, causal
                        # branch), with the runtime's reason (scheduled_outage, load_shedding, relay_isolation,
                        # island_no_supply, voltage_collapse, undervoltage, ...), so failure counts include it.
                        deferred_events.append(_overnight_refusal_event(agent, int(day), _on_requested_h,
                            float(overnight_home_charge_start_h), float(overnight_home_charge_end_h),
                            overnight_causal_result, float(needed_energy_kwh)))
                        trace["deferred_events"] += 1
                if not _gf9_on_skip:  # gridfix9 (S53): nothing to record when the plug-in was declined
                    overnight_home_charge_event = {
                        "agent_id": int(agent.agent_id),
                        "day": int(day),
                        "district_id": int(agent.home_district),
                        "station_id": None,
                        "node": int(agent.home_node),
                        "start_time_h": float(overnight_home_charge_start_h),
                        "end_time_h": float(overnight_home_charge_end_h),
                        "energy_kwh": float(delivered_kwh),
                        "power_kw": float(home_power_kw),
                        "grid_power_kw": float(home_power_kw),
                        "location_kind": "home",
                        "layer": "L1_home_overnight",
                        # home charging is NOT free. Apply the household
                        # tariff knob so cost accounting is correct. Default 0.0
                        # for back-compat; scenarios should set
                        # `home_charge_tariff_eur_per_kwh` (e.g. 0.30 €/kWh).
                        "tariff_eur_per_kwh": float(charging_cfg.get("home_charge_tariff_eur_per_kwh", 0.0)),
                        "charge_probability": float(_overnight_probability),
                        "decision_random_draw": float(_overnight_draw),
                        "decision_soc_percent": float(soc_before_overnight),
                        "decision_parking_duration_h": float(current_time_h),
                        "decision_normalized_cost": float(_overnight_normalized_cost),
                        "service_start_time_h": float(overnight_home_charge_start_h),
                        "requested_start_time_h": (0.0 if _gf8_overnight_legacy_fields else float(_on_requested_h)),
                        "station_arrival_time_h": (0.0 if _gf8_overnight_legacy_fields else float(_on_requested_h)),
                        # Managed private allocation is deliberately separate from public
                        # physical queue waiting. resource_wait_h preserves the underlying
                        # finite-capacity delay for diagnostics.
                        "queue_wait_h": 0.0,
                        "private_scheduling_delay_h": (0.0 if overnight_causal_result is None else
                                                       max(0.0, float(overnight_home_charge_start_h) - float(_on_requested_h))),
                        "resource_wait_h": (0.0 if overnight_causal_result is None else
                                            max(0.0, float(overnight_home_charge_start_h) - float(_on_requested_h))),
                        "available_charge_window_h": (float(current_time_h) if _gf8_overnight_legacy_fields
                                                      else max(0.0, float(current_time_h) - float(overnight_home_charge_start_h))),
                        "target_soc_percent": float(home_target_soc),
                        "energy_needed_kwh": float(needed_energy_kwh),
                        "soc_before_charge_percent": float(soc_before_overnight),
                        "soc_after_charge_percent": float(agent.current_soc_percent),
                    }
                    if overnight_causal_result is not None:
                        overnight_home_charge_event.update(
                            interruption_reason=overnight_causal_result['interruption_reason'],
                            unserved_energy_kwh=overnight_causal_result['unserved_energy_kwh'],
                            service_energy_needed_kwh=overnight_causal_result.get('service_energy_needed_kwh'),
                            idle_loss_before_service_pp=overnight_causal_result.get('idle_loss_before_service_pp'),
                            request_revised=overnight_causal_result.get('request_revised') is True,
                        )
                    if not _gf8_overnight_legacy_fields:
                        # gridfix8 (check S35): the row carries the real request (the sampled plug-in time), service start
                        # (the runtime's admission) and deadline (the first departure). dev44 to gridfix7 wrote request 0.0
                        # and the whole interval from midnight as the window, although 99 % of sessions start later.
                        overnight_home_charge_event["parking_deadline_h"] = float(current_time_h)
                    if delivered_kwh > 1e-9:
                        charging_events.append(overnight_home_charge_event)
                    trace["charged_energy_kwh"] += float(delivered_kwh)
                    if delivered_kwh > 1e-9 or _gf7.legacy(scenario_config, "home_charge_counted_at_request"):
                        # gridfix8 (check S35): a home charge counts only after positive delivery; a refused request
                        # (0 kWh) is a deferral row (gridfix3) and a failed private intent in reliability, not a charge.
                        # dev44 to gridfix7 counted it in home_charges as well (normal full test: 94 extra, D4: 188).
                        trace["home_charges"] += 1
                    start_soc_percent = float(agent.current_soc_percent)
                    if not causal:
                        trace["start_soc_percent"] = start_soc_percent
                    if overnight_home_charge_start_h > 1e-9:
                        _append_state_segment(
                            state_segments,
                            start_time_h=0.0,
                            end_time_h=float(overnight_home_charge_start_h),
                            state="parking",
                            district_id=int(agent.home_district),
                            node_id=int(agent.home_node),
                            location_label=str(initial_label),
                            soc_start_percent=float(soc_before_overnight),
                            soc_end_percent=float(soc_before_overnight),
                        )
                        parking_events.append(
                            {
                                "agent_id": int(agent.agent_id),
                                "day": int(day),
                                "district_id": int(initial_district),
                                "node_id": int(initial_node),
                                "location_label": str(initial_label),
                                "start_time_h": 0.0,
                                "end_time_h": float(overnight_home_charge_start_h),
                            }
                        )
                    _append_state_segment(
                        state_segments,
                        start_time_h=float(overnight_home_charge_start_h),
                        end_time_h=float(overnight_home_charge_end_h),
                        state="charging",
                        district_id=int(agent.home_district),
                        node_id=int(agent.home_node),
                        location_label=str(initial_label),
                        soc_start_percent=float(soc_before_overnight),
                        soc_end_percent=float(agent.current_soc_percent),
                    )

    if current_time_h > 0.0:
        # Parking segment covers any remaining time after overnight charging.
        if overnight_home_charge_end_h < current_time_h - 1e-9:
            parking_events.append(
                {
                    "agent_id": int(agent.agent_id),
                    "day": int(day),
                    "district_id": int(initial_district),
                    "node_id": int(initial_node),
                    "location_label": str(initial_label),
                    "start_time_h": float(overnight_home_charge_end_h),
                    "end_time_h": float(current_time_h),
                }
            )
            _append_state_segment(
                state_segments,
                start_time_h=float(overnight_home_charge_end_h),
                end_time_h=float(current_time_h),
                state="parking",
                district_id=int(initial_district),
                node_id=int(initial_node),
                location_label=str(initial_label),
                soc_start_percent=float(agent.current_soc_percent),
                soc_end_percent=float(agent.current_soc_percent),
            )

    _gf22_skip_plan = False  # gridfix22 (fix 1): the first drive of the day was deferred; the car stays where it is
    if causal and len(stops) >= 2 and not scenario_config.get('_causal_immobilised', False):
        # gridfix22 (fix 1, fix 5): the day's actual first trip, from where the car is (Berlin: the drive back to the plan's
        # first stop when the car is elsewhere, then the plan's first leg; six district: the position to the first
        # destination of this day's plan). If the car cannot finish it, it makes the mandatory safety charge
        # (_gf22_predeparture_safety_charge) in the time left before it would leave; the departure guards below defer the
        # drive if it still cannot. gridfix21 drove it (and ran empty).
        _p22 = dict(scenario_config['_causal_position'])
        _rt22 = scenario_config['_causal_runtime']; _off22 = (int(day) - 1) * 24.
        _back22_h = 0.0
        if using_population_daily_plan:
            _at0 = _dev15_at_planned_origin(_p22, stops[0])
            _ret22 = bool((scenario_config.get('trip_chain') or {}).get('return_to_plan_start', True))
            if _at0 or _ret22:
                _km22 = 0.0
                if not _at0:
                    _r22 = scenario_config['_route_registry'].between(
                        _p22['node'], int(stops[0]['node']),
                        None if _p22.get('x') is None else (_p22['x'], _p22['y']),
                        None if stops[0].get('x') is None else (stops[0]['x'], stops[0]['y']))[1]
                    _km22 += float(_r22['distance_km']); _back22_h = float(_r22['travel_time_h'])
                if stops[0].get("leg_dist_km_to_next") is not None:
                    _km22 += max(0.0, float(stops[0]["leg_dist_km_to_next"]))
                else:
                    _km22 += float(scenario_config['_route_registry'].between(
                        int(stops[0]['node']), int(stops[1]['node']),
                        None if stops[0].get('x') is None else (stops[0]['x'], stops[0]['y']),
                        None if stops[1].get('x') is None else (stops[1]['x'], stops[1]['y']))[1]['distance_km'])
            else:
                _km22 = float(scenario_config['_route_registry'].between(
                    _p22['node'], int(stops[1]['node']),
                    None if _p22.get('x') is None else (_p22['x'], _p22['y']),
                    None if stops[1].get('x') is None else (stops[1]['x'], stops[1]['y']))[1]['distance_km'])
        else:
            # the first drive that moves the car (a 0 km leg to the node it stands on is skipped)
            _n0 = int(_p22['node'])
            _n1 = next((int(st['node']) for st in stops[1:] if int(st['node']) != _n0), _n0)
            _v22 = 0.0 if _n0 == _n1 else distance_lookup.get((_n0, _n1))
            _km22 = None if _v22 is None else float(_v22)  # (no table entry: the trip itself reads its route as before)
        _e22 = 0.0 if _km22 is None else (float(agent.energy_consumption_kwh_100km) / 100.0) * _km22
        if _gf22_trip_infeasible(agent, _e22):
            _now22 = max(float(scenario_config.get('_causal_day_start_h', 0.)), float(_rt22.now) - _off22)
            _win22 = float(current_time_h) - _back22_h - _now22
            trace["predeparture_safety_checks"] = int(trace.get("predeparture_safety_checks", 0)) + 1
            if _win22 > 1e-9 and _off22 + _now22 < float(scenario_config['_causal_horizon_h']) - 1e-9:
                _pl22 = yield from _gf22_predeparture_safety_charge(
                    agent=agent, day=int(day), scenario_config=scenario_config, arrival_h=_now22, window_h=_win22,
                    graph=graph, node_queue_view=node_queue_view, station_inventory_by_node=station_inventory_by_node,
                    station_queues=station_queues, station_end_times=station_end_times, distance_lookup=distance_lookup,
                    travel_time_lookup=travel_time_lookup, partial_charge_alpha=partial_charge_alpha, trip_energy_kwh=_e22,
                    **({"evcar_v19_stops": stops, "evcar_v19_population_plan": bool(using_population_daily_plan)}
                       if _v19_any else {}))
                if _pl22 is not None and _pl22.get("gf23_no_reachable"):
                    trace["gf23_no_reachable_charger"] += 1  # gridfix23 (C): chargers exist, none physically reachable
                if _pl22 is None:
                    # no charger the car can use from here (Berlin stops outside the network): nothing to attempt
                    trace["predeparture_no_charger"] += 1
                elif _pl22.get("deferred"):
                    _row22 = dict(_pl22["deferred_event"]); _row22["predeparture_safety"] = True
                    deferred_events.append(_row22); trace["deferred_events"] += 1
                    if _pl22.get("halt"):
                        _gf22_skip_plan = True  # the horizon cut the access drive
                elif "event" in _pl22:
                    _ev22 = _pl22["event"]; _ev22["predeparture_safety"] = True
                    _record_physical_reroute_trace(trace, _ev22)
                    charging_events.append(_ev22)
                    trace["charged_energy_kwh"] += float(_ev22["energy_kwh"])
                    if _ev22.get("location_kind") == "public":
                        trace["public_charges"] += 1
                elif _pl22.get("skipped"):
                    trace["skipped_charge_events"] += 1
                if _pl22 is not None and _pl22.get("_evcar_v19_predeparture") is not None:
                    # V19B (checker R7): the safety charge before the first trip went through the RA and the DA;
                    # with the measures on it has its own RA and DA row (it is not a public intention in any arm)
                    _evcar_v19_predeparture_record(scenario_config=scenario_config, agent=agent, day=int(day), payload=_pl22,
                                               recovery_actions=(recovery_actions if _v19_meas else None),
                                               distance_lookup=distance_lookup, travel_time_lookup=travel_time_lookup)
                if _back22_h <= 0.0:  # (the drive back to the plan's first stop leaves from the present time itself)
                    current_time_h = max(float(current_time_h), float(_rt22.now) - _off22)

    if (causal and using_population_daily_plan and len(stops) >= 2 and not scenario_config.get('_causal_immobilised', False)
            and not _gf22_skip_plan
            and bool((scenario_config.get('trip_chain') or {}).get('return_to_plan_start', True))
            and not _dev15_at_planned_origin(scenario_config['_causal_position'], stops[0])):
        # dev18-C1: a plan that ended the previous day away from its first stop (usually home) left the car there, and the
        # first leg then skipped the plan's first stop (3.8% of present-day plans; for 0.6% the car never re-entered Berlin).
        # The car now drives back to the plan's first stop first, timed to arrive by the plan's first departure (never
        # before the day's start); if it runs empty it is towed the rest of the way (recorded like other tows).
        _pos = dict(scenario_config['_causal_position']); _first = stops[0]
        _rid, _route = scenario_config['_route_registry'].between(
            _pos['node'], int(_first['node']),
            None if _pos.get('x') is None else (_pos['x'], _pos['y']),
            None if _first.get('x') is None else (_first['x'], _first['y']))
        _km, _tt = float(_route['distance_km']), float(_route['travel_time_h'])
        _runtime = scenario_config['_causal_runtime']; _offset = (int(day) - 1) * 24.
        _horizon = float(scenario_config['_causal_horizon_h'])
        _dep = max(_runtime.now - _offset, float(current_time_h) - _tt)
        if (_km > 0. or _tt > 0.) and _offset + _dep < _horizon - 1e-9:
            yield from pause_at(scenario_config, _dep)
            if _gf8_idle:  # gridfix8 (S40): idle loss up to this departure
                _gf8_idle_accrue(scenario_config, agent, int(day), trace, stranded_events, float(idle_depletion_pct_per_h))
            _e_ret = (agent.energy_consumption_kwh_100km / 100.0) * _km
            if _gf22_departure_blocked(agent, _e_ret) and not _gf22_charger_exists(agent, scenario_config, station_inventory_by_node, int(day), _dep):
                trace["infeasible_trips_driven_no_charger"] += 1
            elif _gf22_departure_blocked(agent, _e_ret):
                # gridfix22 (fix 1): the car cannot finish this drive; it stays where it is (no plan today)
                _row22r = _gf22_trip_deferral(agent, int(day), _dep, _pos, _first, _km, _e_ret, 'return_to_plan_start')
                if not _gf23_reachable_exists(agent, scenario_config, _pos, station_inventory_by_node,
                                              perceived_outage_districts_at(scenario_config, int(day), float(_dep))):
                    _row22r["immobilised_no_reachable_charger"] = True  # gridfix23 (C): the immobilised state
                    trace["gf23_immobilised"] = 1
                deferred_events.append(_row22r)
                trace["deferred_events"] += 1
                trace["range_safety_trip_deferrals"] += 1
                _gf22_skip_plan = True
        if (_km > 0. or _tt > 0.) and _offset + _dep < _horizon - 1e-9 and not _gf22_skip_plan:
            _soc0 = float(agent.current_soc_percent)
            _dr = yield DriveRequest(agent, int(day), _offset + _dep, _offset + _dep + _tt,
                (agent.energy_consumption_kwh_100km / 100.0) * _km,
                {'agent_id': int(agent.agent_id), 'day': int(day), 'origin_node': int(_pos['node']),
                 'origin_district': int(_pos['district']), 'destination_node': int(_first['node']),
                 'destination_district': int(_first['district']), 'origin_label': str(_pos.get('label')),
                 'destination_label': str(_first['label']), 'distance_km': _km, 'route_id': _rid,
                 'soc_start_percent': _soc0, 'reason': 'return_to_plan_start'})
            _arr = float(_dr['end_h']) - _offset
            # gridfix22 (fix 4): the stranding is the drive's transition to 0 % (time: when the battery ran empty; place: the
            # stop it was driving to, as before); the 5 % floor is the critical state. gridfix21 wrote one row for a SOC
            # below 5 % at the arrival (towed or not), once per plan day.
            _gf22_record_depletion(scenario_config, agent, _soc0, _arr, _first['district'], _first['node'], str(_first['label']),
                                   'return_to_plan_start', route_fraction_at_depletion=float(_dr['fraction']))
            _gf22_note_critical(trace, _soc0, float(agent.current_soc_percent),
                                float(scenario_config.get("charging_parameters", {}).get("stranded_soc_floor_percent", 5.0)))
            if _dr['fraction'] >= 1. - 1e-9:
                scenario_config['_causal_position'] = dict(_first)
            elif _dr.get('outcome') != 'simulation_horizon' and _runtime.now < _horizon - 1e-9:
                _rest = 1. - float(_dr['fraction'])
                _tow_end = yield from _causal_tow(scenario_config, agent, int(day), _km * _rest, _tt * _rest, _pos,
                    int(_first['node']), int(_first['district']), str(_first['label']), _rid,
                    'battery_depleted_towed_to_plan_start', route_fraction_start=float(_dr['fraction']))
                _arr = _tow_end - _offset; scenario_config['_causal_position'] = dict(_first)
                yield from _gf8_recovery_charge(scenario_config, agent, int(day), int(_first['node']), int(_first['district']), charging_events, trace)
            current_time_h = max(float(current_time_h), _arr)
    yield from pause_at(scenario_config, current_time_h)
    if causal and outage_behaviour_cfg and not using_population_daily_plan:
        known = _trip_adaptation_outage_districts(scenario_config, int(day), float(current_time_h))
        if known:
            chain_type = apply_outage_travel_behaviour(chain_type=chain_type, occupation=str(agent.occupation),
                work_district=None if agent.work_district is None else int(agent.work_district),
                home_district=int(agent.home_district), outage_districts=set(known),
                outage_behaviour_cfg=outage_behaviour_cfg,
                rng=_evcar_v18_draw_rng(scenario_config, rng, _evcar_v18_keyed, "outage_trip_change_at_departure",
                                    int(agent.agent_id), int(day)))
            _gf8_sub = '*' in chain_type and not _gf7.legacy(scenario_config, "substitution_marker_erased")
            chain_type = chain_type.replace('O*', 'O')
            stops = _labels_to_stop_dicts(_chain_to_stops(chain_type), agent)
            trace['chain_type'] = chain_type
            if _gf8_sub:
                # gridfix8 (check S38): the redirect is carried into the stop builder; the day's O activity moves
                # to a reachable node outside the outage districts the driver knows of now (_gf8_substitute_o_stops);
                # the legs then drive the real route with its time and energy. dev44 to gridfix7 erased the O* marker
                # here, so the substitution was a no-op in chronological runs.
                stops = _gf8_substitute_o_stops(scenario_config, stops, set(known), trace)
    next_departure_station = None
    for leg_idx, (origin_stop, destination_stop) in enumerate(zip(stops[:-1], stops[1:])):
        if _gf22_skip_plan:
            break  # gridfix22 (fix 1): the day's first drive was deferred (the car cannot finish it)
        events_before_stop = len(charging_events)
        origin_label = str(origin_stop["label"])
        destination_label = str(destination_stop["label"])
        origin_node = int(origin_stop["node"])
        destination_node = int(destination_stop["node"])
        origin_district = int(origin_stop["district"])
        destination_district = int(destination_stop["district"])
        if causal:
            current_time_h=max(current_time_h,scenario_config['_causal_runtime'].now-(int(day)-1)*24.)
        yield from pause_at(scenario_config, current_time_h)
        if causal and scenario_config['_causal_runtime'].now>=float(scenario_config['_causal_horizon_h'])-1e-9:
            break  # dev14-H4: no new leg at or after the simulation horizon (the day returns its truncated result)
        if causal and _gf8_idle:  # gridfix8 (S40): idle loss up to this departure, before the leg's SOC is read
            _gf8_idle_accrue(scenario_config, agent, int(day), trace, stranded_events, float(idle_depletion_pct_per_h))
        departure_soc_percent = float(agent.current_soc_percent)

        planned_distance = origin_stop.get("leg_dist_km_to_next")
        planned_travel_time = origin_stop.get("leg_travel_time_h_to_next")
        if planned_distance is not None:
            distance_km = max(0.0, float(planned_distance))
            travel_time_h = (
                max(0.0, float(planned_travel_time))
                if planned_travel_time is not None
                else distance_km / 30.0
            )
        elif origin_node == destination_node:
            # Berlin same-district fix: when origin and destination collapse
            # to the same PGR-center node, the OD lookup is 0 km — but the
            # agent has real per-activity coords (home_x/y, work_x/y, shop_x/y)
            # from MATSim. Fall back to Euclidean × 1.3 detour.
            ax = origin_stop.get("x", getattr(agent, f"{origin_label.lower()}_x", None))
            ay = origin_stop.get("y", getattr(agent, f"{origin_label.lower()}_y", None))
            bx = destination_stop.get("x", getattr(agent, f"{destination_label.lower()}_x", None))
            by = destination_stop.get("y", getattr(agent, f"{destination_label.lower()}_y", None))
            if ax is not None and ay is not None and bx is not None and by is not None:
                distance_km = ((bx - ax)**2 + (by - ay)**2) ** 0.5 / 1000.0 * 1.3
                # 30 km/h average city speed for the intra-district fallback
                travel_time_h = distance_km / 30.0
            else:
                distance_km = 0.0
                travel_time_h = 0.0
        else:
            distance_km = float(distance_lookup[(origin_node, destination_node)])
            travel_time_h = float(travel_time_lookup[(origin_node, destination_node)])
        departure_route_id = None
        departure_origin = dict(origin_stop)
        if causal:
            departure_origin = dict(scenario_config.get('_causal_position', origin_stop))
            if next_departure_station is not None:
                station = next(s for rows in station_inventory_by_node.values() for s in rows if int(s['station_id'])==int(next_departure_station))
                departure_origin = {'node':int(station['node']), 'district':int(station['district_id']), 'label':'public_station'}
                if get_access(charging_cfg) is not None:
                    site=get_access(charging_cfg).sites[int(next_departure_station)]
                    departure_origin.update(x=float(site['x_25832']),y=float(site['y_25832']))
            departure_route_id, actual_route = scenario_config['_route_registry'].between(
                departure_origin['node'], destination_node,
                None if departure_origin.get('x') is None else (departure_origin['x'],departure_origin['y']),
                None if destination_stop.get('x') is None else (destination_stop['x'],destination_stop['y']))
            if planned_distance is not None and _dev15_at_planned_origin(departure_origin, origin_stop):
                pass  # dev15-P1: the car is at the planned origin, so the activity trip keeps the plan's leg distance and time (MATSim-routed, as the original Berlin engine); the route is geometry only
            else:
                distance_km, travel_time_h = actual_route['distance_km'], actual_route['travel_time_h']
            next_departure_station = None
        if next_departure_station is not None and get_access(charging_cfg) is not None:
            outgoing = get_access(charging_cfg).route_from_station(
                next_departure_station, destination_stop["x"], destination_stop["y"])
            if not math.isfinite(outgoing.distance_km):
                raise ValueError("No directed route from charging site to next activity")
            distance_km, travel_time_h = outgoing.distance_km, outgoing.travel_time_h
            next_departure_station = None
        arrival_time_h = current_time_h + travel_time_h if causal else min(24.0, current_time_h + travel_time_h)
        energy_driving_kwh = (agent.energy_consumption_kwh_100km / 100.0) * distance_km
        _gf22_blocked = causal and _gf22_departure_blocked(agent, energy_driving_kwh)
        if _gf22_blocked and not _gf22_charger_exists(agent, scenario_config, station_inventory_by_node, int(day), current_time_h):
            _gf22_blocked = False  # no charge is possible from here: driven as in gridfix21
            trace["infeasible_trips_driven_no_charger"] += 1
        if _gf22_blocked:
            # gridfix22 (fix 1): the engine has proved the car cannot finish this trip (it needs at least the energy left in
            # the battery): the trip is deferred instead of driven into depletion. This follows a mandatory safety charge
            # (L0, which now waits in the queue until served or until the planned departure) that could not be made, or a
            # look-ahead that did not know this trip. The car stays where it is; the rest of the day's plan is not driven
            # (the next plan day starts here, with the pre-departure safety check). gridfix21 started the trip.
            _row22 = _gf22_trip_deferral(agent, int(day), current_time_h, departure_origin, destination_stop,
                                         distance_km, energy_driving_kwh, 'activity_trip')
            # gridfix23 (C): the immobilised state: the car can neither finish this trip nor physically reach a charger
            if not _gf23_reachable_exists(agent, scenario_config, departure_origin, station_inventory_by_node,
                                          perceived_outage_districts_at(scenario_config, int(day), float(current_time_h))):
                _row22["immobilised_no_reachable_charger"] = True
                trace["gf23_immobilised"] = 1
            deferred_events.append(_row22)
            trace["deferred_events"] += 1
            trace["range_safety_trip_deferrals"] += 1
            break
        _towed=False
        if causal:
            offset=(int(day)-1)*24.
            _planned_km,_planned_h=float(distance_km),float(arrival_time_h-current_time_h)
            drive_result = yield DriveRequest(agent,int(day),offset+current_time_h,offset+arrival_time_h,
                energy_driving_kwh,{'agent_id':int(agent.agent_id),'day':int(day),
                    'origin_node':int(departure_origin['node']),'origin_district':int(departure_origin['district']),
                    'destination_node':destination_node,'destination_district':destination_district,
                    'origin_label':str(departure_origin['label']),'destination_label':destination_label,
                    'distance_km':distance_km,'route_id':departure_route_id,
                    'soc_start_percent':float(agent.current_soc_percent),'reason':'activity_trip'})
            distance_km*=float(drive_result['fraction'])
            energy_driving_kwh=float(drive_result['energy_kwh'])
            arrival_time_h=float(drive_result['end_h'])-offset
            travel_time_h=arrival_time_h-current_time_h
            pre_clamp_soc=float(agent.current_soc_percent)
            # gridfix22 (fix 4): the drive's transition to 0 % (recorded before a tow; place: the destination, as before)
            _gf22_record_depletion(scenario_config,agent,departure_soc_percent,arrival_time_h,destination_district,destination_node,
                                   destination_label,'activity_trip',route_fraction_at_depletion=float(drive_result['fraction']))
            if drive_result['fraction']>=1.-1e-9:scenario_config['_causal_position']=dict(destination_stop)
            elif drive_result.get('outcome')!='simulation_horizon' and scenario_config['_causal_runtime'].now<float(scenario_config['_causal_horizon_h'])-1e-9:
                # dev9-G1: recovered to the planned destination instead of immobilised forever
                _rest=1.-float(drive_result['fraction'])
                _tow_end=yield from _causal_tow(scenario_config,agent,int(day),_planned_km*_rest,_planned_h*_rest,
                    departure_origin,destination_node,destination_district,destination_label,departure_route_id,
                    'battery_depleted_towed_to_destination',route_fraction_start=float(drive_result['fraction']))
                arrival_time_h=_tow_end-offset;scenario_config['_causal_position']=dict(destination_stop);_towed=True
                yield from _gf8_recovery_charge(scenario_config,agent,int(day),int(destination_node),int(destination_district),charging_events,trace)
        else:
            soc_drop_percent = 100.0 * energy_driving_kwh / agent.battery_capacity_kwh
            pre_clamp_soc = float(agent.current_soc_percent) - soc_drop_percent
            agent.current_soc_percent = max(0.0, pre_clamp_soc)
        arrival_soc_percent = float(agent.current_soc_percent)
        if arrival_soc_percent < trace["min_soc_percent_during_day"]:
            trace["min_soc_percent_during_day"] = arrival_soc_percent
        _crit_floor = float(scenario_config.get("charging_parameters", {})
                            .get("stranded_soc_floor_percent",
                                 scenario_config.get("charging_parameters_override", {})
                                 .get("stranded_soc_floor_percent", 5.0)))
        # gridfix22 (fix 4): below the floor is the critical state (trace), not a stranding; gridfix21 wrote a
        # battery_critical_in_trip / battery_depleted row here once per plan day (also for a car that left already empty)
        _gf22_note_critical(trace, departure_soc_percent, pre_clamp_soc, _crit_floor)
        if not causal:
            _gf22_record_depletion(scenario_config, agent, departure_soc_percent, arrival_time_h, destination_district,
                                   destination_node, destination_label, 'activity_trip')
        trace["distance_km"] += distance_km
        trace["driving_energy_kwh"] += energy_driving_kwh
        if travel_time_h > 0.0 or distance_km > 0.0:
            movement_events.append(
                {
                    "agent_id": int(agent.agent_id),
                    "day": int(day),
                    "origin_district": int(origin_district),
                    "destination_district": int(destination_district),
                    "origin_node": int(origin_node),
                    "destination_node": int(destination_node),
                    "origin_label": str(origin_label),
                    "destination_label": str(destination_label),
                    "distance_km": float(distance_km),
                    "travel_time_h": float(travel_time_h),
                    "soc_start_percent": float(departure_soc_percent),
                    "soc_end_percent": float(arrival_soc_percent),
                    "start_time_h": float(current_time_h),
                    "end_time_h": float(arrival_time_h),
                }
            )
            if causal:
                movement_events[-1].update(route_id=departure_route_id, origin_node=int(departure_origin['node']), origin_district=int(departure_origin['district']), energy_kwh=float(energy_driving_kwh))
            _append_state_segment(
                state_segments,
                start_time_h=float(current_time_h),
                end_time_h=float(arrival_time_h),
                state="driving",
                district_id=int(destination_district),
                node_id=int(destination_node),
                location_label=f"{origin_label}->{destination_label}",
                soc_start_percent=float(departure_soc_percent),
                soc_end_percent=float(arrival_soc_percent),
                origin_label=str(origin_label),
                destination_label=str(destination_label),
            )

        if causal and ((drive_result['fraction']<1.-1e-9 and not _towed) or scenario_config['_causal_runtime'].now>=float(scenario_config['_causal_horizon_h'])-1e-9):
            break
        # D5 commercial parking-duration boost.
        _d5_parking_mult = float(_trip_chain_cfg.get("d5_o_parking_multiplier", 1.0))
        _is_d5_dest = (
            destination_label == "O"
            and int(destination_district if (using_population_daily_plan or destination_stop.get("substituted_from_node") is not None)
                    else agent.shop_district) == 5  # gridfix8 (S38): a substituted O stop is in its own district
        )
        if using_population_daily_plan and destination_stop.get("departure_time_h") is not None:
            sampled_parking_h = max(
                0.0,
                float(destination_stop["departure_time_h"]) - float(arrival_time_h),
            )
        else:
            try:
                sampled_parking_h = float(sample_parking_duration(
                    destination_label, agent.occupation, day_type,
                    rng=_evcar_v18_draw_rng(scenario_config, rng, _evcar_v18_keyed, "parking_duration",
                                        int(agent.agent_id), int(day), int(leg_idx)),
                    d5_o_parking_multiplier=_d5_parking_mult,
                    is_d5_destination=_is_d5_dest,
                    work_mean_override_h=_trip_chain_cfg.get("full_time_work_stay_mean_h"),  # dev38-W2
                ))
            except ValueError:
                if using_population_daily_plan and destination_label == "W":
                    sampled_parking_h = float(sample_parking_duration(
                        "O", agent.occupation, day_type,
                        rng=_evcar_v18_draw_rng(scenario_config, rng, _evcar_v18_keyed, "parking_duration_work_as_other",
                                            int(agent.agent_id), int(day), int(leg_idx)),
                        d5_o_parking_multiplier=_d5_parking_mult,
                        is_d5_destination=_is_d5_dest,
                        work_mean_override_h=_trip_chain_cfg.get("full_time_work_stay_mean_h"),  # dev38-W2
                    ))
                else:
                    raise
        if leg_idx == len(stops) - 2:
            # 2026-05-01 FIX 2: terminal home stay extends through the night
            # past midnight to the next morning's first trip. Without this
            # extension, an agent arriving home at 19:00 saw parking_duration
            # capped at 5h (until midnight), failed the home_min_parking_h=6
            # gate, and never fired daytime L1_home — silently killing every
            # post-commute home-charging burst. The actual energy/charge
            # window is still capped at 24-arrival inside _execute_charge,
            # so no double-count vs next day's overnight branch.
            _terminal_overnight_extension_h = float(
                charging_cfg.get("terminal_overnight_extension_h", 6.0)
            )
            if destination_label == "H":
                _overnight_floor = max(0.0, 24.0 - arrival_time_h) + _terminal_overnight_extension_h
                sampled_parking_h = max(sampled_parking_h, _overnight_floor)
            else:
                sampled_parking_h = max(sampled_parking_h, max(0.0, 24.0 - arrival_time_h))
                # dev21-T1: in chronological plan runs the car stays at a non-home terminal stop until it leaves the next
                # morning (drive back to the plan's first stop, or the first departure). The daily 24:00 floor cut overnight
                # public charging at midnight. Home stops keep the 6 h extension; the next day's overnight branch covers them.
                if (causal and using_population_daily_plan and stops and stops[0].get('departure_time_h') is not None
                        and bool((scenario_config.get('trip_chain') or {}).get('terminal_stay_until_next_departure', True))):
                    _back_h = 0.0
                    if not _dev15_at_planned_origin(destination_stop, stops[0]):
                        _back_h = float(scenario_config['_route_registry'].between(
                            int(destination_stop['node']), int(stops[0]['node']),
                            None if destination_stop.get('x') is None else (destination_stop['x'], destination_stop['y']),
                            None if stops[0].get('x') is None else (stops[0]['x'], stops[0]['y']))[1]['travel_time_h'])
                    sampled_parking_h = max(sampled_parking_h, float(stops[0]['departure_time_h']) + 24.0 - _back_h - float(arrival_time_h))

        if leg_idx + 1 < len(stops) - 1:
            next_stop = stops[leg_idx + 2]
            next_label = str(next_stop["label"])
            next_node = int(next_stop["node"])
            planned_next_distance = destination_stop.get("leg_dist_km_to_next")
            if planned_next_distance is not None:
                next_trip_distance_km = max(0.0, float(planned_next_distance))
            else:
                next_trip_distance_km = 0.0 if destination_node == next_node else float(distance_lookup[(destination_node, next_node)])
            next_trip_in_h = sampled_parking_h
        else:
            next_trip_distance_km = 0.0
            next_trip_in_h = max(2.0, 24.0 - arrival_time_h)
            if bool(charging_cfg.get("terminal_lookahead", True)):
                # dev28-D1: at the day's last stop the next trip is tomorrow's first trip. It was set to 0, so the
                # "will I reach my next stop with > 10%?" check never fired overnight: long-distance commuters without a
                # home charger came home with ~25% and ran empty the next morning (masked in free access, where the
                # far charger chosen by waiting probability happened to trigger evening charging).
                # gridfix8 (check S44): no broad catch; dev44 to gridfix7 turned any exception into a 0 km
                # look-ahead (the overnight safety charge then never fired). A pair missing from the look-ahead table is
                # a data fault and fails the run; legacy switch decision_fallbacks_silent restores the old handler.
                _gf8_silent = _gf7.legacy(scenario_config, "decision_fallbacks_silent")

                def _gf8_terminal_km() -> float:
                    if using_population_daily_plan and stops and stops[0].get("leg_dist_km_to_next") is not None:
                        km = float(stops[0]["leg_dist_km_to_next"])
                        if not _dev15_at_planned_origin(destination_stop, stops[0]) and causal:
                            km += float(scenario_config['_route_registry'].between(
                                int(destination_stop['node']), int(stops[0]['node']),
                                None if destination_stop.get('x') is None else (destination_stop['x'], destination_stop['y']),
                                None if stops[0].get('x') is None else (stops[0]['x'], stops[0]['y']))[1]['distance_km'])
                        return km
                    if causal and using_population_daily_plan and len(stops) >= 2:
                        # gridfix22 (fix 5): a plan without the first leg's distance: the next day drives back to the plan's
                        # first stop (when the car stays elsewhere) and then that leg, both on the road route; gridfix21
                        # took the distance from here straight to the plan's second stop
                        _reg22 = scenario_config['_route_registry']
                        def _xy22(st):
                            return None if st.get('x') is None else (st['x'], st['y'])
                        km = float(_reg22.between(int(stops[0]['node']), int(stops[1]['node']), _xy22(stops[0]), _xy22(stops[1]))[1]['distance_km'])
                        if not _dev15_at_planned_origin(destination_stop, stops[0]):
                            km += float(_reg22.between(int(destination_node), int(stops[0]['node']), _xy22(destination_stop), _xy22(stops[0]))[1]['distance_km'])
                        return km
                    if causal and not using_population_daily_plan:
                        # gridfix22 (fix 5): the next plan day's actual first trip (its own plan, generated from its seed by
                        # the same draws, _gf22_next_day_first_trip_km), from this stop, where the car stays overnight.
                        # gridfix21 read this day's first leg (stops[0] -> stops[1]), which is not tomorrow's plan.
                        _gf22_km = _gf22_next_day_first_trip_km(agent, int(day), scenario_config, int(destination_node), distance_lookup)
                        if _gf22_km is not None:
                            return _gf22_km
                    if len(stops) >= 2 and int(destination_node) != int(stops[1]["node"]):
                        if _gf8_silent:
                            return float(distance_lookup.get((int(destination_node), int(stops[1]["node"])), 0.0))
                        _gf8_key = (int(destination_node), int(stops[1]["node"]))
                        _gf8_v = distance_lookup.get(_gf8_key)
                        if _gf8_v is None or not math.isfinite(float(_gf8_v)):
                            raise ValueError(f"terminal look-ahead: no distance for {_gf8_key} (agent {agent.agent_id}, day {day})")
                        return float(_gf8_v)
                    return next_trip_distance_km

                if _gf8_silent:
                    try:
                        next_trip_distance_km = _gf8_terminal_km()
                    except Exception:
                        next_trip_distance_km = 0.0
                else:
                    next_trip_distance_km = _gf8_terminal_km()
                trace["terminal_lookahead_km"] = float(next_trip_distance_km)  # gridfix22 (fix 5): checked against the next day

        # 2026-04-30 PHASE-A AWARENESS-LAG FIX (point 2):
        # The outage is communicated by the DSO with `awareness_delay_after_outage_start_h`
        # of lag (typically 1 h). For station-selection / candidate-filter
        # purposes the agent should use the PERCEIVED outage districts (empty
        # during the lag window) so they may still attempt to charge in the
        # outage district during the first hour. The PHYSICAL outage gates
        # are applied at the execute phase below.
        physical_outage_districts = outage_districts_at(
            day=day,
            hour_in_day=arrival_time_h,
            outage_config=scenario_config["outage"],
        )
        current_outage_districts = perceived_outage_districts_at(
            scenario_config=scenario_config,
            day=int(day),
            hour_in_day=float(arrival_time_h),
        )
        # 2026-04-30 SHED-AWARE FIX (point 1, revised after user feedback):
        # Load-shed events are 15-min rolling blackouts that are NOT announced
        # to the public (unlike the named scenario outage, which the DSO
        # communicates with a configurable 1-h awareness lag). Agents
        # therefore do NOT pre-emptively avoid the shed district during
        # station selection; they only discover the dead charger upon
        # arrival.
        # Compute the set of districts that are currently shed at this
        # decision time and pass it forward as `current_shed_districts`. It
        # is consulted at the *execute* phase below, NOT in the candidate
        # filter — that is the realistic behaviour for an unannounced
        # rolling outage.
        current_shed_districts: set[int] = set()
        _shed_state_lookup = scenario_config.get("_shed_state")
        _dark_now: dict[int, str] = {}
        if _legacy_dark is not None:
            # gridfix2 (task 3a): the shed of THIS day at the arrival instant (fixed point schedule); dev44 read the
            # live shed state left by the previous day's last power flow bin (only a 23:30 shed reached drivers).
            _dark_now = _legacy_dark.dark_at((int(day) - 1) * 24.0 + float(arrival_time_h))
            current_shed_districts = {d for d, r in _dark_now.items() if r == "load_shedding"}
        elif _shed_state_lookup is not None and getattr(_shed_state_lookup, "_active_shed_district", None) is not None:
            current_shed_districts.add(int(_shed_state_lookup._active_shed_district))
        _shed_oracle = None if causal else scenario_config.get("_shed_schedule_oracle")
        if _shed_oracle:
            _abs_h = (int(day) - 1) * 24.0 + float(arrival_time_h)
            for sd, s_h, e_h in _shed_oracle:
                if s_h <= _abs_h < e_h:
                    current_shed_districts.add(int(sd))
        # 2026-04-30 RELAY-TRIP CHARGER-ISOLATION FIX (point 4):
        # When a relay has tripped a feeder line, the chargers downstream of
        # that line are without electricity. Build the set of districts whose
        # bus has lost AT LEAST ONE incoming line to a relay trip — agents
        # who target a station in such a district should fail at execute
        # time (the agent doesn't know in advance, same semantic as shed).
        # NOTE: This is a coarse approximation — a real model would mark
        # specific stations downstream of the tripped line, not the whole
        # district. We use district-level isolation because (a) our network
        # has only 3 lines feeding D3 (L1, L4, L6) and the relay
        # implementation in this paper trips L3 only, so the approximation
        # rarely changes results; (b) finer-grained gating requires
        # station→line topology which is not currently exposed.
        # 2026-05-16 REALISTIC RELAY DEAD-CHARGER GATE (replaces the old
        # tripped-line→to-bus heuristic). A district's chargers are relay-dead
        # only if removing the relay-tripped lines genuinely disconnects its
        # bus from ALL generation (ext_grid slack OR local generators) — a
        # topology connectivity test computed in master._run_daily_power_flow.
        # The old heuristic spuriously blacked out buses (e.g. slack bus 1,
        # and district 2 which hosts ~150 MW of local generation) that
        # physically cannot lose power from a single line trip. The published
        # set is keyed PER TIME BIN so a relay trip that auto-resets within
        # 8 h does not contaminate a whole subsequent day. Agents read the
        # previous day's per-bin set at the bin matching their arrival
        # (relay state is latched/slowly varying, so same-bin-previous-day
        # is a faithful proxy; the agent never has foreknowledge — the gate
        # only bites at execute time on arrival).
        _relay_by_bin = {} if (causal or _legacy_dark is not None) else (scenario_config.get("_relay_isolated_by_bin") or {})
        if _legacy_dark is not None:
            # gridfix2 (task 3b): relay isolation, island without supply, voltage collapse and undervoltage of THIS
            # day at the arrival instant; dev44 read the previous day's per bin relay map.
            current_relay_isolated_districts = {d for d, r in _dark_now.items() if r != "load_shedding"}
        elif _relay_by_bin:
            _arr_bin = max(
                0,
                min(
                    int((float(arrival_time_h) * 60.0) // time_step_minutes),
                    _gf7.bins_per_day(time_step_minutes) - 1,  # gridfix7 (S27)
                ),
            )
            current_relay_isolated_districts: set[int] = set(
                _relay_by_bin.get(_arr_bin, set()) or set()
            )
        else:
            current_relay_isolated_districts = set(
                (scenario_config['_causal_runtime'].grid.grid_dead() if causal else scenario_config.get("_relay_voltage_isolated_districts", set())) or set()
            )

        def _protection_reasons_now() -> dict[int, str]:
            """Exact live protection cause for private/public execution gates."""
            reasons = {int(d): "load_shedding" for d in current_shed_districts}
            if causal:
                _grid = scenario_config['_causal_runtime'].grid
                for district in current_relay_isolated_districts:
                    reason = str(_grid.block_reason(int(district)))
                    reasons[int(district)] = (
                        "load_shedding" if reason == "load_shedding"
                        else "relay_isolation"
                    )
            else:
                for district in current_relay_isolated_districts:
                    reasons[int(district)] = "relay_isolation"
            return reasons
        # phase-conditional cross-district search rule.
        # Outside elevated window: stay within {home, work, shop, current
        # destination} (unless leaving soon — covered by the destination set
        # already). Inside elevated window OR L0 active: search is OPEN to
        # all non-outage districts (the agent will drive farther under panic).
        _ss_cfg2 = scenario_config.get("station_selection", {}) or {}
        _allowed_districts: set[int] | None = None
        _ra_excluded_nodes: set[int] = set()  # X.27 RA(B): congested nodes in RA target district
        _in_elev_for_search = is_in_elevated_window(
            scenario_config, int(scenario_config.get("_current_day", 1)),
            float(arrival_time_h),
        ) and _outage_behaviour_applies(scenario_config)  # dev40-B1 gate
        _energy_to_destination_kwh = (
            (float(agent.energy_consumption_kwh_100km) / 100.0)
            * float(next_trip_distance_km)
        )
        _predicted_soc_at_destination = float(agent.current_soc_percent) - 100.0 * (
            _energy_to_destination_kwh / max(float(agent.battery_capacity_kwh), 1e-9)
        )
        _destination_floor_pp = 100.0 * (1.0 - float(charging_cfg.get("safety_alpha", 0.90)))
        _required_soc_without_station = (
            float(agent.soc_floor_percent)
            + 100.0 * float(charging_cfg.get("safety_margin_fraction_of_battery", 0.10))
        )
        _l0_search_pressure = (
            _predicted_soc_at_destination <= _destination_floor_pp
            or float(agent.current_soc_percent) < _required_soc_without_station
        )
        _open_search = bool(_in_elev_for_search or _l0_search_pressure)
        if _open_search:
            # Open the search to all 6 districts; outage_districts are
            # already excluded downstream by `outage_districts` argument.
            _allowed_districts = None
        elif bool(_ss_cfg2.get("restrict_search_to_known_districts", True)):
            _allowed_districts = {int(agent.home_district)}
            if agent.work_district is not None:
                _allowed_districts.add(int(agent.work_district))
            _allowed_districts.add(int(agent.shop_district))
            _allowed_districts.add(int(destination_district))
        if causal and not _free_access_day and bool(_ss_cfg2.get("physical_nearest_search", True)):
            # dev27-P1: with physical access the car must drive to the charger, so limiting the search to the districts it
            # already knows forced detours of 20-113 km (Berlin: 129 access trips > 20 km per 2,000-agent smoke; RBTS dev9:
            # 36 km). The search covers every district except those in outage (excluded downstream).
            _allowed_districts = None
        recovery_decision = None
        _evcar_event_id = None
        _ra_commitment_started = False
        _recovery_intent_started = False
        # Controller execution order is a property of the experiment, not a
        # treatment effect.  Every matched arm, including No-EVCAR, pauses at
        # this same physical decision boundary and receives one response from
        # the master-owned same-time batch.
        if _evcar_chronological:
            _evcar_event_sequence += 1
            _evcar_event_id = (
                f"d{int(day):04d}:t{float(arrival_time_h):013.9f}:"
                f"a{int(agent.agent_id):09d}:e{_evcar_event_sequence:04d}"
            )
        # V17 (comment 73, logging only): the search districts the driver would use without EVCAR, kept for the
        # extra drive field of an EVCAR redirect (the station the driver would have chosen without EVCAR)
        _evcar_v17_pre_evcar_allowed = _allowed_districts
        _evcar_v17_ra_restricted = False
        _evcar_v17_extra_drive = None
        if is_evcar_enabled(scenario_config):
            # V17: EVCAR is an operator system that knows at once which district
            # is physically dark; its destination mask and its observation use the PHYSICAL outage set from onset. The
            # driver's own awareness delay (current_outage_districts, perceived) stays for the driver's own behaviour.
            _evcar_outage_districts = _evcar_v17_evcar_outage_districts(
                scenario_config, physical_outage_districts, current_outage_districts
            )
            _candidate_districts = None if _open_search else _allowed_districts
            _ra_vehicle_feasible: set[int] | None = None
            _ra_vehicle_feasibility_audit: dict[int, dict] = {}
            _recovery_activation_snapshot = (
                scenario_config.get("_recovery_activation_state") or {}
            )
            _ra_screen_currently_active = bool(
                _recovery_activation_snapshot.get("evcar_active", True)
            )
            if (
                _evcar_chronological
                and _ra_screen_currently_active
                and bool(
                    (scenario_config.get("evcar") or {}).get(
                        "ra_vehicle_feasibility_mask", True
                    )
                )
            ):
                _ra_vehicle_feasible, _ra_vehicle_feasibility_audit = (
                    _ra_vehicle_feasible_public_districts(
                        agent=agent,
                        day=int(day),
                        activity_node=int(destination_node),
                        parking_duration_h=float(sampled_parking_h),
                        station_inventory_by_node=station_inventory_by_node,
                        scenario_config=scenario_config,
                        unavailable_districts=(
                            set(_evcar_outage_districts)  # V17 (2c): physical set from onset
                            | set(current_shed_districts or set())
                            | set(current_relay_isolated_districts or set())
                        ),
                    )
                )
                if _candidate_districts is None:
                    _candidate_districts = set(_ra_vehicle_feasible)
                else:
                    _candidate_districts = (
                        set(_candidate_districts) & set(_ra_vehicle_feasible)
                    )
            _queue_pressure = _evcar_queue_pressure(node_queue_view, _candidate_districts)
            _grid_stress = 1.0 if (current_shed_districts or current_relay_isolated_districts) else 0.0
            _controller_observation_mode = str(
                (scenario_config.get("evcar") or {}).get(
                    "controller_observation_mode", "previous_day"
                )
            ).strip().lower()
            _use_causal_controller_qos = (
                _evcar_chronological
                and _controller_observation_mode == "causal_closed_bin"
            )
            _per_district_state = _build_per_district_state(
                node_queue_view,
                _evcar_outage_districts,  # V17 (2c): physical set from onset
                current_shed_districts,
                current_relay_isolated_districts,
                prev_qos=scenario_config.get("_prev_district_qos"),  # FIX M2
                causal_qos=(
                    scenario_config.get("_latest_closed_recovery_qos")
                    if _use_causal_controller_qos else None
                ),
                use_causal_service_state=_use_causal_controller_qos,
            )
            _time_since_outage_h = _controller_time_since_outage_h(
                scenario_config, day, arrival_time_h
            )
            _recovery_system_state={
                "per_district_state": _per_district_state,
                "time_since_outage_h": float(_time_since_outage_h),
                "evcar_active": bool(
                    (scenario_config.get("_recovery_activation_state") or {}).get(
                        "evcar_active", True
                    )
                ),
                "recovery_window_open": (
                    (scenario_config.get("_recovery_state") or {}).get(
                        "recovery_achieved_at_abs_h"
                    ) is None
                ),
                "ra_vehicle_feasible_public_districts": (
                    None
                    if _ra_vehicle_feasible is None
                    else sorted(int(d) for d in _ra_vehicle_feasible)
                ),
                "ra_vehicle_feasibility": _ra_vehicle_feasibility_audit,
            }
            if _v19_ra_part:
                # V19 (point 5, spec 7): no district draw at the stop; the new RA acts per public request below
                _recovery_system_state["evcar_v19_controller_ra_call"] = _v19.settings(scenario_config, "ra")["controller_ra_call"]
            if _evcar_chronological:
                from evcn.recovery.interface import recovery_active as _recovery_active
                from evcn.simulation.lyapunov_chronological import LyapunovDecisionIntent
                recovery_decision = yield LyapunovDecisionIntent(
                    event_id=_evcar_event_id,
                    agent_id=int(agent.agent_id),
                    day=int(day),
                    hour_in_day=float(arrival_time_h),
                    event_sequence=int(_evcar_event_sequence),
                    soc_percent=float(agent.current_soc_percent),
                    origin_district=int(destination_district),
                    candidate_districts=(None if _candidate_districts is None
                                         else tuple(sorted(_candidate_districts))),
                    outage_districts=tuple(sorted(_evcar_outage_districts)),  # V17 (2c)
                    queue_pressure=float(_queue_pressure),
                    grid_stress=float(_grid_stress),
                    system_state=_recovery_system_state,
                    active=bool(_recovery_active(
                        scenario_config,int(day),float(arrival_time_h),
                        system_state=_recovery_system_state,
                    )),
                )
            else:
                recovery_decision = build_recovery_decision(
                    config=scenario_config,
                    agent_id=int(agent.agent_id),
                    day=int(day),
                    hour_in_day=float(arrival_time_h),
                    soc_percent=float(agent.current_soc_percent),
                    origin_district=int(destination_district),
                    candidate_districts=_candidate_districts,
                    outage_districts=_evcar_outage_districts,  # V17 (2c)
                    queue_pressure=float(_queue_pressure),
                    grid_stress=float(_grid_stress),
                    system_state=_recovery_system_state,
                )
            if (
                not _v19_ra_part
                and recovery_decision is not None
                and recovery_decision.active
                and bool(
                    (recovery_decision.system_state or {}).get(
                        "ra_no_feasible_destination", False
                    )
                )
            ):
                # Empty means no physically feasible public action for this
                # EV.  It must not be widened back to all districts.  The
                # private-first hierarchy may still select home/work below;
                # otherwise the public action fails closed.
                _allowed_districts = set()
            elif (
                not _v19_ra_part
                and recovery_decision is not None
                and recovery_decision.active
                and recovery_decision.target_district is not None
                and redistribution_applies_before_station_search(scenario_config, recovery_decision)
            ):
                _allowed_districts = {int(recovery_decision.target_district)}
                _evcar_v17_ra_restricted = True  # V17 (comment 73): an EVCAR redirect, extra drive logged below
                # X.27 RA OPTION (B) (2026-05-19): RA stays
                # a DISTRICT-level controller, but its redistribution
                # output excludes the CONGESTED nodes inside the target
                # district so the herd cannot re-form on a single jammed
                # node (e.g. node 85). The EV still chooses FREELY among
                # the non-congested stations via the normal heuristic.
                # A node is congested when queue_len/chargers >= ratio.
                # Graceful fallback: never exclude ALL nodes of the
                # district (would strand the EV) -> if every node is
                # congested, exclude none (degrade to plain district
                # redistribution).
                _ra_thr = float(
                    scenario_config.get("station_selection", {})
                    .get("ra_congestion_exclude_ratio", 1.0)
                )
                _tgt_d = int(recovery_decision.target_district)
                _tgt_nodes: set[int] = set()
                _cong_nodes: set[int] = set()
                for _nid, _q in node_queue_view.items():
                    if int(getattr(_q, "district_id", -1)) != _tgt_d:
                        continue
                    _tgt_nodes.add(int(_nid))
                    _ch = max(1.0, float(getattr(_q, "num_chargers", 1.0)))
                    _ql = float(getattr(_q, "current_queue_length", 0.0))
                    if _ql / _ch >= _ra_thr:
                        _cong_nodes.add(int(_nid))
                if _cong_nodes and _cong_nodes < _tgt_nodes:
                    _ra_excluded_nodes |= _cong_nodes
        elif _evcar_chronological:
            from evcn.simulation.lyapunov_chronological import LyapunovDecisionIntent
            _disabled_response = yield LyapunovDecisionIntent(
                event_id=_evcar_event_id,
                agent_id=int(agent.agent_id),
                day=int(day),
                hour_in_day=float(arrival_time_h),
                event_sequence=int(_evcar_event_sequence),
                soc_percent=float(agent.current_soc_percent),
                origin_district=int(destination_district),
                candidate_districts=None,
                outage_districts=tuple(sorted(current_outage_districts)),
                queue_pressure=0.0,
                grid_stress=0.0,
                system_state={"evcar_active":False,"no_evcar":True},
                active=False,
            )
            if _disabled_response is not None:
                raise RuntimeError("disabled No-EVCAR scheduler response must be None")
        if causal:
            scenario_config['_causal_runtime'].refresh_policy_queues()
        else:
            _refresh_queue_state_for_time(
                station_queues, station_end_times, node_queue_view,
                station_inventory_by_node, float(arrival_time_h),
            )
        # V19 layer 1 (section 85): while EVCAR is active every driver's app hides chargers another car reaches first
        _v19_l1 = (_evcar_v19_layer1_for(scenario_config, agent, int(destination_node), travel_time_lookup,
                                     bool(recovery_decision is not None and recovery_decision.active))
                   if (_v19_any and _evcar_v16_rule) else None)
        selected_node = _select_station_node(
            agent=agent,
            current_node=destination_node,
            graph=graph,
            node_queue_view=node_queue_view,
            outage_districts=current_outage_districts,
            saturation_aware=(bool(scenario_config.get("station_selection", {}).get("saturation_aware", False))
                              and not (causal and not _free_access_day and bool((scenario_config.get("station_selection") or {}).get("physical_nearest_search", True)))
                              and not _drive_free_day),
            allowed_districts=_allowed_districts,
            excluded_nodes=(_ra_excluded_nodes or None),
            station_inventory_by_node=station_inventory_by_node,
            current_state_only=_p1_current_state,
            free_charger_rule=_evcar_v16_rule,  # V16 (point 1)
            station_queues=station_queues,
            evcar_v19_layer1=_v19_l1,  # V19 layer 1
        )
        if (selected_node is None and causal and get_access(charging_cfg) is None and (_drive_free_day or not _free_access_day)
                and float(agent.current_soc_percent) > 1e-9):
            # gridfix23 (C): no charger keeps the selector's reserve (reachability margin, 10 % of the battery); any charger
            # the car can physically reach on the route it drives (same-node access included) is acceptable, nearest by
            # drive time (_gf23_reachable_station_node); none: the car stays where it is (no drive toward a charger it
            # cannot reach). Replaces gridfix22 fix 7 ('free') and the dev27-P2 any-range fallback ('physical') for a
            # car with energy left; an empty car keeps those rules below (a recovery tow, no new stranding).
            selected_node = _gf23_reachable_station_node(agent, scenario_config, int(destination_node),
                                                         station_inventory_by_node, current_outage_districts,
                                                         _ra_excluded_nodes or None, _allowed_districts)
            trace["low_soc_reachable_search" if selected_node is not None else "low_soc_no_charger_in_range"] += 1
            if selected_node is not None:
                trace["gf23_reachable_fallback"] += 1
        if selected_node is None and causal and _drive_free_day and get_access(charging_cfg) is None:
            # gridfix22 (fix 7): the selector keeps a reachability margin (queuing.reachability_margin_fraction_of_battery,
            # 10 % of the battery), so at or below that SOC its radius is 0 and it finds no charger; in the 'free' rule
            # nothing followed (the depleted tow fallback below is for 'physical'), the L0 layer returned L0_stranded and a
            # car with little range never tried to charge. Now the nearest charger it can reach with the energy left in
            # the battery is chosen; none only when no charger is within its remaining range.
            # gridfix23 (C): only an empty car gets here (its access is a recovery tow)
            if float(agent.current_soc_percent) <= 1e-9:
                selected_node = _gf22_reachable_station_node(agent, destination_node, graph, node_queue_view,
                                                             current_outage_districts, _ra_excluded_nodes or None,
                                                             _allowed_districts, station_inventory_by_node)
        if (selected_node is None and causal and not _free_access_day and get_access(charging_cfg) is None
                and float(agent.current_soc_percent) <= 1e-9  # gridfix23 (C): an empty car only (recovery tow)
                and bool(charging_cfg.get("depleted_tow_to_nearest_charger", True))):
            # dev27-P2: RBTS analogue of the dev16/dev22 Berlin fallback in physical mode
            selected_node = _nearest_station_node_any_range(graph, node_queue_view, destination_node,
                                                            current_outage_districts, _ra_excluded_nodes,
                                                            agent, station_inventory_by_node)
        selected_station = _choose_station_on_node(
            selected_node=selected_node,
            station_inventory_by_node=station_inventory_by_node,
            station_queues=station_queues,
            station_end_times=station_end_times,
            current_time_h=arrival_time_h,
            agent=agent,
            current_state_only=_p1_current_state,
            free_charger_rule=_evcar_v16_rule,  # V16 (point 1)
            evcar_v19_layer1=_v19_l1,  # V19 layer 1
        )
        if get_access(charging_cfg) is not None:
            selected_station = select_site(charging_cfg, (scenario_config.get('_causal_position',destination_stop) if causal else destination_stop), agent,
                station_inventory_by_node, current_outage_districts, _allowed_districts, _ra_excluded_nodes)
            selected_node = None if selected_station is None else int(selected_station["node"])
        nearest_public_station_id = None if selected_station is None else int(selected_station["station_id"])
        # V17 (author comment 73, logging only): for an EVCAR redirect, the station the driver would have chosen
        # without EVCAR (same selector, same moment, the driver's own search districts) and the extra round trip drive.
        _evcar_v17_extra_drive = None
        if _evcar_v17_ra_restricted:
            _evcar_v17_extra_drive = _evcar_v17_extra_drive_record(
                agent=agent,
                destination_node=int(destination_node),
                graph=graph,
                node_queue_view=node_queue_view,
                outage_districts=current_outage_districts,
                saturation_aware=(bool(scenario_config.get("station_selection", {}).get("saturation_aware", False))
                                  and not (causal and not _free_access_day and bool((scenario_config.get("station_selection") or {}).get("physical_nearest_search", True)))
                                  and not _drive_free_day),
                allowed_districts=_evcar_v17_pre_evcar_allowed,
                station_inventory_by_node=station_inventory_by_node,
                station_queues=station_queues,
                station_end_times=station_end_times,
                arrival_time_h=float(arrival_time_h),
                current_state_only=bool(_p1_current_state),
                free_charger_rule=bool(_evcar_v16_rule),
                exact_access=get_access(charging_cfg) is not None,
                evcar_station=selected_station,
                distance_lookup=distance_lookup,
                travel_time_lookup=travel_time_lookup,
            )
        # dynamic pricing multiplier (time-of-day). Scenario-overridable via
        # `dynamic_pricing` block in scenario YAML. Default 1.0 when absent.
        _dp_cfg = scenario_config.get("dynamic_pricing") or charging_cfg.get("dynamic_pricing") or {}
        _dp_mult = _dynamic_pricing_multiplier(hour_in_day=float(arrival_time_h), pricing_cfg=_dp_cfg)
        # extra surge multiplier when the chosen station's district
        # is in the active outage set. Default 1.0 (off). When > 1.0, this
        # routes price-sensitive agents (via FIS-27 cost input) toward
        # non-outage stations during outage events.
        if (
            selected_station is not None
            and current_outage_districts
            and int(selected_station["district_id"]) in set(current_outage_districts)
        ):
            _dp_mult *= float(_dp_cfg.get("outage_surge_multiplier", 1.0))
        normalized_public_cost = 1.0 if selected_station is None else _normalize_public_cost(
            tariff_eur_per_kwh=float(selected_station["tariff_eur_per_kwh"]) * _dp_mult,
            charging_cfg=charging_cfg,
        )
        nearest_station_distance_km = 0.0
        if selected_station is not None and destination_node != int(selected_station["node"]):
            nearest_station_distance_km = float(distance_lookup[(destination_node, int(selected_station["node"]))])

        if selected_station is not None and "_access_distance_km" in selected_station:
            nearest_station_distance_km = float(selected_station["_access_distance_km"])

        will_charge = False
        decision = {"layer": "L3_skip", "will_charge": False}
        if hierarchy_enabled:
            _gf34_future_home = _future_home_plan(
                stops,
                leg_idx + 1,
                distance_lookup,
                agent=agent,
                day=int(day),
                scenario_config=scenario_config,
                using_population_daily_plan=bool(using_population_daily_plan),
            )
            _gf28_home_km = (
                None if _gf34_future_home is None
                else float(_gf34_future_home["distance_to_home_km"])
            )
            _gf34_future_capacity = _future_home_capacity_profile(
                scenario_config, agent, charging_cfg
            )
            decision = make_hierarchical_charging_decision(
                profile=ChargingProfile(
                    current_soc_percent=float(agent.current_soc_percent),
                    battery_capacity_kwh=float(agent.battery_capacity_kwh),
                    energy_consumption_kwh_100km=float(agent.energy_consumption_kwh_100km),
                    # gridfix8 (S33): the car's AC limit as a number (int() turned a 3.7 kW limit into 3 kW)
                    max_charge_power_ac_kw=(int(agent.max_charge_power_ac_kw) if _gf8_ac_legacy
                                            else float(agent.max_charge_power_ac_kw)),
                    soc_floor_percent=float(agent.soc_floor_percent),
                    has_home_charging=bool(agent.has_home_charging),
                    has_work_charging=bool(agent.has_work_charging),
                    home_charging_trigger_soc_percent=float(agent.home_charging_trigger_soc_percent),
                ),
                context=ChargingContext(
                    is_home_node=destination_label == "H",
                    is_work_node=destination_label == "W",
                    parking_duration_h=float(sampled_parking_h),
                    normalized_public_cost=float(normalized_public_cost),
                    nearest_public_station_id=nearest_public_station_id,
                    next_charging_opportunity_distance_km=float(
                        (next_trip_distance_km if next_trip_distance_km > 0.0 else nearest_station_distance_km)
                        if bool(charging_cfg.get("next_opportunity_is_next_trip", True)) else  # dev28-D2
                        min(
                            next_trip_distance_km if next_trip_distance_km > 0.0 else nearest_station_distance_km,
                            nearest_station_distance_km if nearest_station_distance_km > 0.0 else next_trip_distance_km,
                        )
                    ),
                    next_trip_distance_km=float(next_trip_distance_km),
                    next_trip_in_h=float(next_trip_in_h),
                    # dev40-B1: the decision context carries the outage only for drivers who respond
                    # (always under the published uniform model, where _outage_behaviour_applies is True)
                    outage_active=bool(current_outage_districts) and _outage_behaviour_applies(scenario_config),
                    decision_random_draw=float(_evcar_v18_draw_rng(scenario_config, rng, _evcar_v18_keyed, "charging_decision",
                                                               int(agent.agent_id), int(day), int(leg_idx)).random()),
                    phase=phase,
                    # behavioural context
                    home_in_outage=(int(agent.home_district) in set(current_outage_districts or set())),
                    work_in_outage=(agent.work_district is not None
                                    and int(agent.work_district) in set(current_outage_districts or set())),  # gridfix23 (A)
                    outage_imminent_h=(_compute_outage_lead_h(scenario_config, day, arrival_time_h)
                                       if _outage_behaviour_applies(scenario_config) else None),
                    post_outage_rebound_active=(_is_in_rebound_window(scenario_config, day, arrival_time_h)
                                                and _outage_behaviour_applies(scenario_config)),
                    behaviour_cfg=(scenario_config.get("outage_behaviour") or None)
                    if (scenario_config["outage"].get("enabled", False) and _outage_behaviour_applies(scenario_config)) else None,
                    private_intent_guard=not _gf7.legacy(scenario_config, "home_intent_unbounded_alpha"),  # gridfix7 (S22)
                    ac_vehicle_limit=not _gf8_ac_legacy,  # gridfix8 (S33)
                    future_home_charging_available=bool(agent.has_home_charging and _gf28_home_km is not None),
                    distance_to_future_home_km=(0.0 if _gf28_home_km is None else float(_gf28_home_km)),
                    future_home_parking_duration_h=(
                        0.0 if _gf34_future_home is None
                        else float(_gf34_future_home["parking_duration_h"])
                    ),
                    future_home_following_trip_distance_km=(
                        0.0 if _gf34_future_home is None
                        else float(_gf34_future_home["following_trip_distance_km"])
                    ),
                    future_home_capacity_guaranteed=bool(
                        agent.has_home_charging
                        and _gf34_future_home is not None
                        and _gf34_future_capacity["capacity_guaranteed"] is True
                    ),
                    future_home_managed_capacity_fraction=(
                        None if _gf34_future_home is None
                        else float(_gf34_future_capacity["capacity_fraction"])
                    ),
                    future_home_effective_power_kw=(
                        None if _gf34_future_home is None
                        else float(_gf34_future_capacity["effective_power_kw"])
                    ),
                    future_home_capacity_model=(
                        None if _gf34_future_home is None
                        else str(_gf34_future_capacity["capacity_model"])
                    ),
                    future_home_information_source=(
                        None if _gf34_future_home is None
                        else str(_gf34_future_home["information_source"])
                    ),
                ),
                charging_cfg=(_evcar_v21r_m18_cfg(scenario_config, charging_cfg, float((int(day) - 1) * 24.0 + float(arrival_time_h)))
                              if _evcar_v21r_m18_on(scenario_config) else charging_cfg),
            )
            if causal:
                _din=decision.get('decision_inputs')
                if _din is None:
                    _din={}
                _is_mandatory=bool(
                    str(decision.get('layer','')).startswith('L0_')
                    or decision.get('_gf22_l0_at_home')
                    or decision.get('_gf23_l0_at_work')
                )
                _candidate_layer=str(decision.get('layer'))
                _tariff=(
                    float(charging_cfg.get('home_charge_tariff_eur_per_kwh',0.0))
                    if _candidate_layer.startswith('L1_home') else
                    float(charging_cfg.get('work_charge_tariff_eur_per_kwh',0.0))
                    if _candidate_layer.startswith('L2_work') else
                    (None if selected_station is None else float(selected_station.get('tariff_eur_per_kwh',0.0)))
                )
                _record_charging_decision(scenario_config['_causal_runtime'], {
                    'time_h':(int(day)-1)*24.0+float(arrival_time_h),
                    'agent_id':int(agent.agent_id),'kind':'charging_opportunity',
                    'candidate_layer':_candidate_layer,
                    'selected_layer':(_candidate_layer if decision.get('will_charge') else None),
                    'mandatory':_is_mandatory,
                    'district_id':int(destination_district),
                    'station_id':decision.get('station_id'),
                    'soc_percent':float(agent.current_soc_percent),
                    'parking_duration_h':float(_din.get('parking_duration_h',sampled_parking_h)),
                    'tariff_eur_per_kwh':_tariff,
                    'normalized_cost':_din.get('normalized_cost'),
                    'charge_probability':decision.get('charge_probability'),
                    'decision_random_draw':decision.get('decision_random_draw'),
                    'decision_model':('hard_safety' if _is_mandatory else 'phase2_27rule_fis'),
                    'accepted':bool(decision.get('will_charge')),
                    'decision_reason':decision.get('skip_reason','accepted' if decision.get('will_charge') else 'not_eligible'),
                    'future_home_deferral':decision.get('skip_reason')=='future_home_private_first',
                    'future_home_parking_duration_h':decision.get('future_home_parking_duration_h'),
                    'future_home_following_trip_distance_km':decision.get('future_home_following_trip_distance_km'),
                    'future_home_required_departure_soc_percent':decision.get('future_home_required_departure_soc_percent'),
                    'future_home_needed_energy_kwh':decision.get('future_home_needed_energy_kwh'),
                    'future_home_deliverable_energy_kwh':decision.get('future_home_deliverable_energy_kwh'),
                    'future_home_capacity_guaranteed':decision.get('future_home_capacity_guaranteed'),
                    'future_home_managed_capacity_fraction':decision.get('future_home_managed_capacity_fraction'),
                    'future_home_effective_power_kw':decision.get('future_home_effective_power_kw'),
                    'future_home_capacity_model':decision.get('future_home_capacity_model'),
                    'future_home_information_source':decision.get('future_home_information_source'),
                })
            will_charge = bool(decision["will_charge"])
            if decision.get("_gf22_l0_at_home"):  # gridfix22 (fix 8): the safety charge is made at home
                trace["l0_safety_home_charges"] += 1
            if decision.get("_gf23_l0_at_work"):  # gridfix23 (A): the safety charge is made with the workplace charger
                trace["l0_safety_work_charges"] += 1
            if decision.get("_gf23_private_insufficient"):  # gridfix23 (A): the private charger could not deliver it in time
                trace["l0_private_insufficient_public"] += 1
            if decision.get("skip_reason") == "future_home_private_first":
                trace["future_home_private_first_skips"] += 1
            if (causal and decision.get("layer") == "L0_stranded" and float(agent.current_soc_percent) > 1e-9
                    and (get_access(charging_cfg) is not None and not destination_stop.get("outside_berlin")
                         or get_access(charging_cfg) is None and any(rows for rows in station_inventory_by_node.values()))):
                # gridfix23 (C): the mandatory safety charge found no charger the car can physically reach: a failed intent
                # (deferred row no_reachable_charger, counted like no_station_available); the car stays where it is and
                # the departure guard defers a trip it cannot finish. gridfix22 recorded nothing here.
                deferred_events.append(_gf23_no_reachable_row(agent, int(day), float(arrival_time_h),
                                                              {"district": int(destination_district), "node": int(destination_node),
                                                               "label": str(destination_label)}, "L0_safety", "selection"))
                trace["deferred_events"] += 1
                trace["gf23_no_reachable_charger"] += 1
        else:
            probability = charging_probability_6rule(
                residual_soc_fraction=float(agent.current_soc_percent) / 100.0,
                arrival_soc_fraction=float(agent.current_soc_percent) / 100.0,
            )
            will_charge = nearest_public_station_id is not None and float(_evcar_v18_draw_rng(
                scenario_config, rng, _evcar_v18_keyed, "charging_decision", int(agent.agent_id), int(day), int(leg_idx)
            ).random()) < probability
            decision = {
                "layer": "L3_public" if will_charge else "L3_skip",
                "will_charge": will_charge,
                "charge_probability": float(probability),
                "station_id": nearest_public_station_id,
                "alpha": 1.0,
            }

        # dev12-P1: private-outage public fallback, ported from the original Berlin engine (BSNAP
        # agent_day 'private_power_outage_public_fallback'). A home/work charge whose district has no
        # supply is a failed private attempt (recorded as a deferred event, not a stranding); the driver
        # then charges publicly with the normal station choice, queue, waiting and retry rules.
        if (will_charge and str(decision.get("layer", "")) in {"L1_home", "L2_work"}
                and bool(charging_cfg.get("private_outage_public_fallback", True))):
            _priv_out = set(current_outage_districts or set()) | set(physical_outage_districts or set())
            _priv_reason = None
            if decision.get("layer") == "L1_home" and int(agent.home_district) in _priv_out:
                _priv_reason = "home_power_outage"
            elif decision.get("layer") == "L2_work" and agent.work_district is not None and int(agent.work_district) in _priv_out:
                _priv_reason = "work_power_outage"
            if _priv_reason is not None:
                if get_access(charging_cfg) is not None:
                    _fb_station = select_site(charging_cfg, (scenario_config.get('_causal_position', destination_stop) if causal else destination_stop), agent,
                        station_inventory_by_node, _priv_out)
                    _fb_node = None if _fb_station is None else int(_fb_station["node"])
                else:
                    _fb_node = _select_station_node(agent=agent, current_node=destination_node, graph=graph,
                        node_queue_view=node_queue_view, outage_districts=_priv_out,
                        saturation_aware=not _drive_free_day,
                        allowed_districts=None, station_inventory_by_node=station_inventory_by_node,
                        current_state_only=_p1_current_state,
                        free_charger_rule=_evcar_v16_rule, station_queues=station_queues,
                        evcar_v19_layer1=_v19_l1)  # V16 (point 1); V19 layer 1
                    if _fb_node is None and causal and float(agent.current_soc_percent) > 1e-9:
                        # gridfix23 (C): any physically reachable charger when none keeps the reserve
                        _fb_node = _gf23_reachable_station_node(agent, scenario_config, int(destination_node),
                                                                station_inventory_by_node, _priv_out)
                        if _fb_node is not None:
                            trace["gf23_reachable_fallback"] += 1
                    _fb_station = None if _fb_node is None else _choose_station_on_node(selected_node=_fb_node,
                        station_inventory_by_node=station_inventory_by_node, station_queues=station_queues,
                        station_end_times=station_end_times, current_time_h=arrival_time_h, agent=agent,
                        current_state_only=_p1_current_state, free_charger_rule=_evcar_v16_rule,
                        evcar_v19_layer1=_v19_l1)  # V16 (point 1); V19 layer 1
                if _fb_station is not None:
                    deferred_events.append({
                        "agent_id": int(agent.agent_id), "day": int(day), "time_h": float(arrival_time_h),
                        "district_id": int(agent.home_district) if _priv_reason == "home_power_outage" else int(agent.work_district),
                        "node_id": int(destination_node), "location_label": str(destination_label), "reason": _priv_reason,
                        "soc_percent": float(agent.current_soc_percent), "private_outage_public_fallback": True,
                        "fallback_station_id": int(_fb_station["station_id"]),
                    })
                    trace["deferred_events"] += 1
                    selected_station = _fb_station; selected_node = _fb_node
                    nearest_public_station_id = int(_fb_station["station_id"])
                    decision = dict(decision)
                    # gridfix22 (fix 8): a safety charge that could not be made at home stays a safety charge
                    # gridfix23 (A, B): also one that could not be made at work; a public safety charge charges to its own
                    # target (the public cap, or the next trip's need with the reserve), not to the private target
                    _gf23_l0_fb = bool(decision.get("_gf22_l0_at_home") or decision.get("_gf23_l0_at_work"))
                    decision.update({"layer": ("L0_safety" if _gf23_l0_fb else "L3_public"),
                                     "station_id": nearest_public_station_id, "charge_power_kw": None,
                                     "private_power_outage_public_fallback": True, "private_power_outage_reason": _priv_reason})
                    if _gf23_l0_fb:
                        decision["alpha"] = 1.0
                    _open_search = True

        if will_charge and decision.get("layer") == "L3_public":
            max_public_charges = int(charging_cfg.get("max_voluntary_public_charges_per_day", 1))
            if (max_public_charges >= 0 and int(voluntary_public_charges) >= max_public_charges
                    and not bool(decision.get("private_power_outage_public_fallback", False))):  # dev12-P1: fallback exempt (as BSNAP)
                will_charge = False
                decision = dict(decision)
                decision.update(
                    {
                        "will_charge": False,
                        "layer": "L3_skip",
                        "skip_reason": "max_voluntary_public_charges_per_day",
                    }
                )

        # stash a per-session random draw so _execute_charge can
        # decide via Bernoulli whether this session ignores the 80 % cap.
        scenario_config["_session_random_draw"] = float(_evcar_v18_draw_rng(
            scenario_config, rng, _evcar_v18_keyed, "session_above_cap", int(agent.agent_id), int(day), int(leg_idx)).random())
        # V19: group of a public request (U1 to U8), logged in every run with a V19 part on; RA and DA below
        _v19_req = None; _v19_info = None; _v19_terminal_override = None; _v19_da_fields = None
        _v19_retry_da_deferral = False  # V19B (checker R53): a DA share of 0 at a retry is a DA deferral
        _v19_retry_infos = []; _v19_panic_row = None; _v19_dark = set()
        if _v19_any and will_charge and selected_station is not None and str(decision.get("layer", "")) in {"L0_safety", "L3_public"}:
            _v19_req = _evcar_v19_request_context(
                scenario_config=scenario_config, agent=agent, day=int(day), decision=decision,
                parking_h=float(sampled_parking_h), stops=stops, cur_index=int(leg_idx) + 1,
                distance_lookup=distance_lookup, travel_time_lookup=travel_time_lookup,
                using_population_daily_plan=bool(using_population_daily_plan),
                next_trip_distance_km=float(next_trip_distance_km))
        _evcar_will_charge_before = bool(will_charge)
        if (
            causal
            and _evcar_chronological
            and _evcar_event_id is not None
            and will_charge
            and selected_station is not None
            and str(decision.get("layer", "")) in {"L0_safety", "L3_public"}
        ):
            from evcn.recovery.v2.agents import soc_class_for_percent
            from evcn.simulation.lyapunov_chronological import RecoveryPublicIntentStart
            yield RecoveryPublicIntentStart(
                event_id=str(_evcar_event_id),
                agent_id=int(agent.agent_id),
                absolute_start_h=float(scenario_config['_causal_runtime'].now),
                intended_district=int(selected_station["district_id"]),
                origin_district=int(destination_district),
                soc_percent=float(agent.current_soc_percent),
                soc_class=str(soc_class_for_percent(float(agent.current_soc_percent))),
                layer=str(decision.get("layer", "")),
                evcar_v19_group=(None if _v19_req is None else str(_v19_req["group"])),
            )
            _recovery_intent_started = True
        if _v19_req is not None and recovery_decision is not None and recovery_decision.active:
            _v19_dark = _evcar_v19_dark_districts(
                _evcar_v17_evcar_outage_districts(scenario_config, physical_outage_districts, current_outage_districts),
                current_shed_districts, current_relay_isolated_districts)
        if _v19_req is not None and _v19_ra_on and recovery_decision is not None and recovery_decision.active:
            # V19 (point 5): the RA for this public request (layer 1, managed set, groups, reserve, list)
            _v19_info = _evcar_v19_ra_decide(
                scenario_config=scenario_config, agent=agent, day=int(day), req=_v19_req,
                origin_node=int(destination_node), origin_district=int(destination_district), own_station=selected_station,
                graph=graph, node_queue_view=node_queue_view, station_inventory_by_node=station_inventory_by_node,
                station_queues=station_queues, station_end_times=station_end_times, now_h=float(arrival_time_h),
                dark=_v19_dark, driver_allowed=_evcar_v17_pre_evcar_allowed, distance_lookup=distance_lookup,
                travel_time_lookup=travel_time_lookup, current_state_only=bool(_p1_current_state),
                home_rule_inputs=_evcar_v19_home_rule_inputs(
                    scenario_config=scenario_config, agent=agent, day=int(day), stops=stops, cur_index=int(leg_idx) + 1,
                    distance_lookup=distance_lookup, using_population_daily_plan=bool(using_population_daily_plan),
                    is_home_node=(destination_label == "H")),
                controller_context=(getattr(recovery_decision, "system_state", None) or {}).get("v7_role_context"))
            _v19_info["_own_station"] = selected_station
            _evcar_v19_count(scenario_config, "ra_decisions")
            _evcar_v19_count(scenario_config, "ra_managed", int(bool(_v19_info["evcar_v19_managed"])))
            _evcar_v19_count(scenario_config, "ra_empty_lists", int(bool(_v19_info["evcar_v19_empty_list"])))
            _evcar_v19_count(scenario_config, "ra_offline", int(bool(_v19_info["evcar_v19_offline"])))
            _evcar_v19_count(scenario_config, "ra_u1_fallback", int(bool(_v19_info["evcar_v19_u1_fallback"])))
            if _v19_info["evcar_v19_sent_to_home_or_work"]:
                # the driver's own home later (power at arrival) or work later rule holds: no public charge now
                _evcar_v19_count(scenario_config, "ra_sent_to_home_or_work")
                will_charge = False
                decision = dict(decision)
                decision.update({"will_charge": False, "evcar_v19_intended_layer": str(decision.get("layer", "")),
                                 "layer": "L3_skip", "skip_reason": "evcar_v19_sent_to_home_or_work"})
                _v19_terminal_override = "sent_to_home_or_work"
            elif (_v19_info["station"] is not None
                  and int(_v19_info["station"]["station_id"]) != int(selected_station["station_id"])):
                selected_station = _v19_info["station"]
                selected_node = int(selected_station["node"])
                nearest_public_station_id = int(selected_station["station_id"])
                decision = dict(decision)
                decision["station_id"] = int(selected_station["station_id"])
        if recovery_decision is not None and recovery_decision.active and not (
            _v19_da_on and not (will_charge and str(decision.get("layer", "")) in {"L0_safety", "L3_public"})
        ):  # V19 (point 6.1): the DA manages public charging only (home and work never capped)
            _service_district = (
                int(selected_station["district_id"])
                if selected_station is not None and "district_id" in selected_station
                else int(destination_district)
            )
            recovery_decision = update_service_for_district(
                recovery_decision,
                config=scenario_config,
                agent_id=int(agent.agent_id),
                day=int(day),
                hour_in_day=float(arrival_time_h),
                service_district=int(_service_district),
                queue_pressure=float(_evcar_queue_pressure(node_queue_view, {int(_service_district)})),
                grid_stress=float(_grid_stress),
            )
            if _v19_da_on and _v19_req is not None and will_charge:
                # V19 (point 6): the umbrella limits, the same for every controller
                recovery_decision, _v19_da_fields = _evcar_v19_apply_da_umbrella(
                    recovery_decision, scenario_config=scenario_config, agent=agent, req=_v19_req, info=_v19_info,
                    service_district=int(_service_district), station=selected_station, decision=decision,
                    origin_node=int(destination_node), distance_lookup=distance_lookup,
                    station_inventory_by_node=station_inventory_by_node, station_queues=station_queues, dark=_v19_dark,
                    travel_time_lookup=travel_time_lookup)
            if will_charge:
                _alpha = service_alpha(recovery_decision.service_tier)
                # §4.1 continuous-alpha overlay. When the controller carries a
                # continuous alpha (evcar.alpha_vector path), it wins over the
                # tier-derived alpha.
                if recovery_decision.service_alpha_continuous is not None:
                    _alpha = float(recovery_decision.service_alpha_continuous)
                if _alpha is not None:
                    decision = dict(decision)
                    decision["evcar_service_alpha"] = float(_alpha)
                    decision["evcar_service_tier"] = str(recovery_decision.service_tier)
                    if _v19_da_fields is not None and _v19_da_fields.get("_evcar_v19_energy_guard") is not None:
                        # V19B (checker R30, R32, R33): "never 0" = energy delivered; finished at the charger
                        decision["evcar_v19_energy_guard"] = dict(_v19_da_fields["_evcar_v19_energy_guard"])
        charge_end_time_h = arrival_time_h
        # The EVCAR study action ledger describes the *terminal* result of the
        # charging request.  Recording it here, before physical execution,
        # used to invent a successful/failed outcome and could not supply the
        # stable request and final-station identity required by the accepted
        # The EVCAR study controller interface.  The decision still modifies the
        # physical attempt above; its audit row is emitted after the complete
        # retry/redirect chain below.
        charge_payload = None
        # These clocks belong to the whole public-charging intent.  They must
        # exist even when EVCAR's district agent terminates the intent before
        # the first physical station attempt (service tier ``defer``).
        _public_decision_time_h = float(arrival_time_h)
        _public_chain_physical_wait_h = 0.0
        _gf7_chain = None  # gridfix7 (fix 1): set for a public attempt in the 'free' rule
        # 2026-04-30 EXECUTE-PHASE PHYSICAL-CHARGER GATE (points 1, 3, 4):
        # If the agent's selected station is in a district that is physically
        # without electricity at this moment, fail the charge with a
        # descriptive reason. Three sources of physical isolation:
        #   point 1: load-shed window (`current_shed_districts`)
        #   point 3: physical outage during awareness-lag — the agent
        #            attempted the outage district before they knew about
        #            the outage; the bus is dead (`physical_outage_districts`
        #            but NOT in `current_outage_districts`/perceived)
        #   point 4: relay-tripped feeder line isolating the station's
        #            downstream district (`current_relay_isolated_districts`)
        # The agent did not know in advance; they drove to the station and
        # found a dead charger. The existing secondary-search retry loop
        # gives them a chance at a station in a non-isolated district.
        _selected_district = int(selected_station["district_id"]) if (selected_station is not None and "district_id" in selected_station) else None
        _exec_dead_reason = None
        if will_charge and selected_station is not None and _selected_district is not None:
            if _selected_district in current_shed_districts:
                _exec_dead_reason = "shed_dead_charger"
            elif _selected_district in physical_outage_districts and _selected_district not in current_outage_districts:
                # Physical outage active, but agent had not yet perceived it
                # (Phase A pre-awareness). Bus is dead.
                _exec_dead_reason = "phase_a_dead_charger"
            elif _selected_district in current_relay_isolated_districts:
                _exec_dead_reason = "relay_tripped_dead_charger"
                if _dark_now.get(_selected_district) in ("voltage_collapse", "undervoltage"):
                    _exec_dead_reason = _dark_now[_selected_district]  # gridfix2 (task 1/2 reasons in legacy)
        # 2026-05-01 FIX 3 — dead-charger gate applies only to layers that
        # actually use the chosen public station (L0_safety, L3_public). L1_home
        # and L2_work charge at the agent's own home/work charger — the public
        # station's shed/relay status is irrelevant. Ignoring it for those
        # layers eliminates the silent suppression where a transient shed in
        # an unrelated district was wrongly stranding home/work charging.
        # When the gate does fire on L0/L3, the agent now flows into the
        # secondary-search retry loop instead of immediately deferring, so
        # they reroute to a live station in another district. Only mark
        # deferred if every retry also lands on a dead district.
        _decision_layer = str(decision.get("layer", ""))
        _gate_applies = _decision_layer in {"L0_safety", "L3_public"}
        if not _gate_applies:
            _exec_dead_reason = None
        if (
            will_charge
            and recovery_decision is not None
            and recovery_decision.active
            and recovery_decision.service_tier == "defer"
        ):
            _defer_district = (
                int(selected_station["district_id"])
                if selected_station is not None and "district_id" in selected_station
                else int(agent.district_for_label(destination_label))
            )
            _defer_node = (
                int(selected_station.get("node", -1))
                if selected_station is not None
                else int(agent.node_for_label(destination_label))
            )
            charge_payload = {
                "deferred": True,
                "stranded": False,
                "skipped": False,
                "deferred_event": {
                    "agent_id": int(agent.agent_id),
                    "day": int(day),
                    "district_id": int(_defer_district),
                    "node": int(_defer_node),
                    "station_id": None if selected_station is None else int(selected_station["station_id"]),
                    "arrival_time_h": float(arrival_time_h),
                    "time_h": float(arrival_time_h),
                    "hour_in_day": float(arrival_time_h),
                    "queue_wait_h": 0.0,
                    "reason": "evcar_defer",
                    "proximate_cause": "evcar_defer",
                    "layer": _decision_layer or "EVCAR_defer",
                    "soc_percent": float(agent.current_soc_percent),
                },
            }
        elif will_charge and _exec_dead_reason is not None and not causal:
            charge_payload = {
                "deferred": True,
                "stranded": False,
                "skipped": False,
                "deferred_event": {
                    "agent_id": int(agent.agent_id),
                    "day": int(day),
                    "district_id": int(_selected_district),
                    "node": int(selected_station.get("node", -1)),
                    "station_id": int(selected_station["station_id"]),
                    "arrival_time_h": float(arrival_time_h),
                    "time_h": float(arrival_time_h),
                    "requested_start_time_h": float(arrival_time_h),
                    "hour_in_day": float(arrival_time_h),
                    "queue_wait_h": 0.0,
                    "reason": _exec_dead_reason,
                    "proximate_cause": _exec_dead_reason,
                    "layer": _decision_layer or "L3_public",
                },
            }
        elif will_charge:
            # gridfix7 (fix 1): the attempts of this charging intent form one charger chain in the 'free' rule
            _gf7_chain = _gf7_new_chain(scenario_config) if causal else None
            # gridfix33: this clock belongs to the whole charging intent, not
            # to an individual station attempt.  It therefore survives every
            # physical queue timeout and secondary search.
            _public_decision_time_h = float(arrival_time_h)
            _public_chain_physical_wait_h = 0.0
            # The EVCAR study RA commitment correction: once a real public attempt is
            # about to travel outside its origin district, tell the central
            # controller what it has already dispatched.  The record ends at
            # physical request submission (runtime-owned) or at the explicit
            # terminal outcome below.  It never reserves a station or port.
            if (
                causal
                and _evcar_chronological
                and recovery_decision is not None
                and recovery_decision.active
                and _evcar_event_id is not None
                and selected_station is not None
                and _decision_layer in {"L0_safety", "L3_public"}
                and int(selected_station["district_id"]) != int(destination_district)
                and not _v19_ra_part  # V19: the old RA memory is replaced by layer 1
            ):
                from evcn.simulation.lyapunov_chronological import RedistributionCommitmentStart
                _commit_start_h = float(scenario_config['_causal_runtime'].now)
                _commit_outbound_h = 0.0
                if _drive_free_day:
                    _commit_legs = _gf6_access_legs(
                        scenario_config['_route_registry'],
                        int(agent.agent_id),
                        int(day),
                        selected_station,
                        int(destination_node),
                        charging_cfg,
                    )
                    _commit_outbound_h = max(0.0, float(_commit_legs['out_h']))
                elif selected_station.get('_access_travel_time_h') is not None:
                    _commit_outbound_h = max(
                        0.0, float(selected_station['_access_travel_time_h'])
                    )
                _commit_base_soc = float(agent.current_soc_percent)
                if _decision_layer == 'L3_public' and _gf24_public_dc_station(selected_station):
                    _commit_target_soc = float(
                        charging_cfg.get('fast_charger_target_soc_percent', 80.0)
                    )
                elif _decision_layer == 'L0_safety' and decision.get('_gf23_l0_target_soc_percent') is not None:
                    _commit_target_soc = float(decision['_gf23_l0_target_soc_percent'])
                else:
                    _commit_target_soc = 100.0
                if decision.get('evcar_service_alpha') is not None:
                    _commit_target_soc = _commit_base_soc + float(
                        decision['evcar_service_alpha']
                    ) * (_commit_target_soc - _commit_base_soc)
                _commit_energy_kwh = max(
                    0.0,
                    (_commit_target_soc - _commit_base_soc)
                    / 100.0
                    * float(agent.battery_capacity_kwh),
                )
                _commit_power_kw = max(
                    1e-9,
                    float(_public_power_kw(agent, selected_station, charging_cfg)),
                )
                _commit_duration_h = _commit_energy_kwh / (
                    _commit_power_kw
                    * max(1e-9, float(charging_cfg.get('charge_efficiency', 0.90)))
                )
                yield RedistributionCommitmentStart(
                    event_id=str(_evcar_event_id),
                    agent_id=int(agent.agent_id),
                    absolute_start_h=_commit_start_h,
                    origin_district=int(destination_district),
                    target_district=int(selected_station["district_id"]),
                    expected_arrival_h=_commit_start_h + _commit_outbound_h,
                    requested_energy_kwh=_commit_energy_kwh,
                    approximate_service_duration_h=_commit_duration_h,
                )
                _ra_commitment_started = True
            charge_payload = yield from _execute_charge_steps(
                agent=agent,
                destination_label=destination_label,
                arrival_time_h=arrival_time_h,
                parking_duration_h=sampled_parking_h,
                decision=decision,
                selected_station=selected_station,
                station_queues=station_queues,
                station_end_times=station_end_times,
                station_inventory_by_node=station_inventory_by_node,
                node_queue_view=node_queue_view,
                scenario_config=scenario_config,
                partial_charge_alpha=partial_charge_alpha,
                # 2026-05-01 FIX 4: L1_home/L2_work strand only if home/work is
                # in the *configured physical* outage. Transient sheds and
                # relay-isolation are not propagated to the home/work stranding
                # check anymore — those are 15-min and 8-h transient events
                # respectively, and the agent will retry on the next leg.
                outage_active=bool(current_outage_districts) or bool(physical_outage_districts),
                outage_districts=(set(current_outage_districts or set())
                                   | set(physical_outage_districts or set())),
                distance_lookup=distance_lookup,
                travel_time_lookup=travel_time_lookup,
                unavailable_districts=(set(current_shed_districts or set())
                                       | set(current_relay_isolated_districts or set())),
                unavailable_district_reasons=_protection_reasons_now(),
                allowed_public_districts=(
                    {int(recovery_decision.service_district)}
                    if recovery_decision is not None
                    and recovery_decision.active
                    and recovery_decision.service_district is not None
                    else None
                ),
                tariff_multiplier=(_dp_mult if causal else None),  # gridfix3 (C5): chronological only
                _gf7_chain=_gf7_chain,
                _public_decision_time_h=_public_decision_time_h,
                _public_prior_physical_wait_h=_public_chain_physical_wait_h,
            )
        if will_charge:
            if causal and charge_payload.get('halt'):
                deferred_events.append(charge_payload['deferred_event'])
                if _ra_commitment_started:
                    from evcn.simulation.lyapunov_chronological import RedistributionCommitmentEnd
                    yield RedistributionCommitmentEnd(
                        event_id=str(_evcar_event_id),agent_id=int(agent.agent_id),
                        absolute_end_h=float(scenario_config['_causal_runtime'].now),
                        outcome='halt_before_public_request')
                break
            if causal and charge_payload.get('deferred'):
                _first_deferred = charge_payload.get('deferred_event') or {}
                _first_attempt_wait = _first_deferred.get('public_physical_wait_h')
                _public_chain_physical_wait_h = max(
                    _public_chain_physical_wait_h,
                    max(0.0, float(
                        _first_deferred.get('public_chain_physical_wait_h')
                        if _first_deferred.get('public_chain_physical_wait_h') is not None
                        else _public_chain_physical_wait_h + float(0.0 if _first_attempt_wait is None else _first_attempt_wait)
                    )),
                )
                actual_h = scenario_config['_causal_runtime'].now-(int(day)-1)*24.
                sampled_parking_h = max(0., arrival_time_h+sampled_parking_h-actual_h)
                arrival_time_h = actual_h
                current_shed_districts = ({int(_shed_state_lookup._active_shed_district)} if _shed_state_lookup is not None and _shed_state_lookup._active_shed_district is not None else set())
                current_relay_isolated_districts = set(scenario_config['_causal_runtime'].grid.grid_dead())  # gridfix2: + voltage collapse, undervoltage
                physical_outage_districts = outage_districts_at(int(day),arrival_time_h,scenario_config['outage'])
                current_outage_districts = perceived_outage_districts_at(scenario_config,int(day),arrival_time_h)
            charge_payload = decorate_payload_with_recovery(charge_payload, recovery_decision)
            # secondary search. Fires when:
            #   (a) the first chosen station was busy/queue-overflow → deferred
            #       (original behaviour, L3_public only); OR
            #   (b) the first chosen station was shed/relay/Phase-A dead at
            #       execute time (FIX 3, applies to L0_safety + L3_public).
            # The retry already filters dead alternatives at lines below.
            _ss_cfg = scenario_config.get("station_selection", {}) or {}
            if (
                bool(_ss_cfg.get("secondary_search_on_busy", False))
                and decision.get("layer") in {"L3_public", "L0_safety"}
                and charge_payload.get("deferred")
                and str((charge_payload.get("deferred_event") or {}).get("reason", "")) != "evcar_defer"
            ):
                _excluded = set()
                # V16 (point 1): nodes the free charger search of a retry skips as a whole (no usable building there, or a
                # dead district); a failed building is skipped through _gf22_failed, so the other buildings of its node stay
                # open (reached through the existing same node circulation time). Read only when the rule is on.
                _evcar_v16_node_excluded = set()
                _retry_failures = []  # dev33-G4
                _first_failure = charge_payload.get("deferred_event")  # dev33-G4
                _exact_excluded_sites = {int(selected_station["station_id"])} if selected_station else set()
                if selected_node is not None:
                    _excluded.add(int(selected_node))
                # gridfix22 (fix 2): every charger that failed in this search chain (the first choice, the charger the attempt
                # actually went to after its relocation ranking, every failed retry) is excluded from the rest of the chain:
                # from the node search, from the choice of a charger on a node and from the relocation ranking inside each
                # retry. gridfix21 excluded only the nodes of the selector's choices, so a retry could go back to a charger
                # that had already failed (the one the car stood at after a relocation, or one ranked again inside a retry).
                _gf22_failed = set() if selected_station is None else {int(selected_station["station_id"])}
                if isinstance(_first_failure, dict) and _first_failure.get("station_id") is not None:
                    _gf22_failed.add(int(_first_failure["station_id"]))
                _exact_excluded_sites |= _gf22_failed
                _max_retries = effective_secondary_search_max_retries(
                    scenario_config,
                    int(scenario_config.get("_current_day", 1)),
                    float(arrival_time_h),
                    _ss_cfg,
                    l0_active=decision.get("layer") == "L0_safety",
                    stranding_imminent=bool(_l0_search_pressure),
                )
                for _retry in range(_max_retries):
                    if causal:
                        # gridfix3 (review C4): a retry happens at the runtime's current time, but dev44 reused the clock
                        # and outage / shed / relay sets refreshed once after the first failure (above) for every
                        # retry. The stale state is always counted (causal_execution_manifest.json); with
                        # station_selection.secondary_search_refresh_each_retry (default false = dev44) it is refreshed.
                        _rt = scenario_config['_causal_runtime']
                        _fresh = _retry_fresh_state(scenario_config, int(day), float(arrival_time_h), _shed_state_lookup)
                        _fresh_phys, _fresh_perc = _fresh[3], _fresh[4]
                        _stale = (_fresh[0] > float(arrival_time_h) + 1e-9 or _fresh[1] != set(current_shed_districts or set())
                                  or _fresh[2] != set(current_relay_isolated_districts or set())
                                  or set(_fresh_phys) != set(physical_outage_districts or set()) or set(_fresh_perc) != set(current_outage_districts or set()))
                        _rt.c4_retries = getattr(_rt, 'c4_retries', 0) + 1
                        if _stale:
                            _rt.c4_retries_stale = getattr(_rt, 'c4_retries_stale', 0) + 1
                        # gridfix7 (check S9): default true in the 'free' rule (a retry happens later than the first failure);
                        # false elsewhere and under the legacy switch retry_state_refreshed_once (gridfix3 to gridfix6)
                        # gridfix22 (fix 6): in every chronological access mode (Berlin 'physical' too), not only in 'free'
                        _gf7_refresh_default = bool(not _gf7.legacy(scenario_config, "retry_state_refreshed_once"))
                        if _stale and bool(_ss_cfg.get("secondary_search_refresh_each_retry", _gf7_refresh_default)):
                            _rt.c4_retries_refreshed = getattr(_rt, 'c4_retries_refreshed', 0) + 1
                            sampled_parking_h = max(0., arrival_time_h + sampled_parking_h - _fresh[0])
                            arrival_time_h = _fresh[0]
                            current_shed_districts, current_relay_isolated_districts = _fresh[1], _fresh[2]
                            physical_outage_districts, current_outage_districts = _fresh_phys, _fresh_perc
                    # V17: EVCAR is withdrawn immediately and permanently at
                    # confirmed recovery. A retry of a charging request that EVCAR answered before the withdrawal and
                    # that happens after it is decided as without EVCAR: no Redistribution Agent district restriction
                    # (the driver's own search districts) and no District Agent allowance (counted in the manifest).
                    _evcar_v17_retry_decision = recovery_decision
                    _evcar_v17_retry_allowed_base = _allowed_districts
                    if (recovery_decision is not None and recovery_decision.active
                            and _evcar_v17_evcar_live_now(scenario_config) is False):
                        _evcar_v17_retry_decision = None
                        _evcar_v17_retry_allowed_base = _evcar_v17_pre_evcar_allowed
                        _evcar_v17_ctr = scenario_config.get("_evcar_v17_counters")
                        if isinstance(_evcar_v17_ctr, dict):
                            _evcar_v17_ctr["retry_attempts_after_withdrawal_no_evcar"] = int(
                                _evcar_v17_ctr.get("retry_attempts_after_withdrawal_no_evcar", 0)) + 1
                            _evcar_v17_ctr.setdefault("retry_chains_after_withdrawal_no_evcar", set()).add(
                                str(_evcar_event_id or f"d{int(day):04d}:a{int(agent.agent_id):09d}:l{int(leg_idx):04d}"))
                    _retry_allowed_districts = None if _open_search else _evcar_v17_retry_allowed_base
                    if not _v19_ra_part and redistribution_applies_after_failure(scenario_config, _evcar_v17_retry_decision):
                        _retry_allowed_districts = {int(_evcar_v17_retry_decision.target_district)}
                    # V19 (point 5, section 86 comment 258): every new attempt is a fresh decision through the system
                    _v19_retry_info = None
                    _v19_retry_active = bool(_evcar_v17_retry_decision is not None and _evcar_v17_retry_decision.active)
                    _v19_rnode = _gf7_chain_node(_gf7_chain, scenario_config, destination_node)
                    _v19_rreq = None
                    if _v19_req is not None:
                        # V19B (checker R23): the group, the SoC class and the private later facts from the car's
                        # current state (battery after the drive to the failed charger; the clock now; the rest of the
                        # stay); "must charge" stays the engine's own L0 decision of this request
                        _v19_rreq = _evcar_v19_request_context(
                            scenario_config=scenario_config, agent=agent, day=int(day), decision=decision,
                            parking_h=max(0.0, float(_v19_req["decision_abs_h"]) + float(sampled_parking_h)
                                          - float(scenario_config["_causal_runtime"].now)),
                            stops=stops, cur_index=int(leg_idx) + 1, distance_lookup=distance_lookup,
                            travel_time_lookup=travel_time_lookup,
                            using_population_daily_plan=bool(using_population_daily_plan),
                            next_trip_distance_km=float(next_trip_distance_km))
                        if str(_v19_rreq["group"]) != str(_v19_req["group"]):
                            _evcar_v19_count(scenario_config, "retry_group_changes")
                    if _v19_ra_on and _v19_req is not None and _v19_retry_active:
                        _v19_rattrs = graph.nodes[int(_v19_rnode)] if int(_v19_rnode) in graph.nodes else {}
                        _v19_rdistrict = int(_v19_rattrs.get("district", _v19_rattrs.get("district_id", destination_district)))
                        _v19_rdark = _evcar_v19_dark_districts(
                            _evcar_v17_evcar_outage_districts(scenario_config, physical_outage_districts, current_outage_districts),
                            current_shed_districts, current_relay_isolated_districts)
                        _v19_retry_info = _evcar_v19_ra_decide(
                            scenario_config=scenario_config, agent=agent, day=int(day), req=_v19_rreq,
                            origin_node=int(_v19_rnode), origin_district=_v19_rdistrict, own_station=None, graph=graph,
                            node_queue_view=node_queue_view, station_inventory_by_node=station_inventory_by_node,
                            station_queues=station_queues, station_end_times=station_end_times, now_h=float(arrival_time_h),
                            dark=_v19_rdark, driver_allowed=_retry_allowed_districts, distance_lookup=distance_lookup,
                            travel_time_lookup=travel_time_lookup, current_state_only=bool(_p1_current_state),
                            failed_ids=_gf22_failed, excluded_nodes=_gf22_nodes_all_failed(station_inventory_by_node, _gf22_failed),
                            home_rule_inputs=_evcar_v19_home_rule_inputs(
                                scenario_config=scenario_config, agent=agent, day=int(day), stops=stops,
                                cur_index=int(leg_idx) + 1, distance_lookup=distance_lookup,
                                using_population_daily_plan=bool(using_population_daily_plan),
                                is_home_node=(destination_label == "H")),
                            retry_index=_retry + 1,
                            controller_context=(getattr(recovery_decision, "system_state", None) or {}).get("v7_role_context"))
                        _v19_retry_info.update({"evcar_v19_retry_group": str(_v19_rreq["group"]),
                                                "evcar_v19_retry_soc_class": str(_v19_rreq["soc_class"]),
                                                "evcar_v19_retry_private_later": bool(_v19_rreq["private_later"])})
                        _v19_retry_infos.append(_v19_retry_info)
                        _evcar_v19_count(scenario_config, "ra_retry_decisions")
                        if _v19_retry_info["evcar_v19_sent_to_home_or_work"]:
                            _evcar_v19_count(scenario_config, "ra_sent_to_home_or_work")
                            _v19_terminal_override = "sent_to_home_or_work"
                            if isinstance(charge_payload.get("deferred_event"), dict):
                                charge_payload["deferred_event"]["evcar_v19_sent_to_home_or_work"] = True
                            break
                    _v19_l1r = (_evcar_v19_layer1_for(scenario_config, agent, int(_v19_rnode), travel_time_lookup, _v19_retry_active)
                                if (_v19_any and _evcar_v16_rule) else None)
                    if _v19_retry_info is not None and _v19_retry_info["evcar_v19_managed"]:
                        _alt_station = _v19_retry_info["station"]
                        _exact_alt = None
                        if _alt_station is None:
                            break
                        _alt_node = int(_alt_station["node"])
                    else:
                        _alt_node = _select_station_node(
                            agent=agent,
                            current_node=_gf7_chain_node(_gf7_chain, scenario_config, destination_node),  # gridfix7 (fix 1)
                            graph=graph,
                            node_queue_view=node_queue_view,
                            outage_districts=current_outage_districts,
                            saturation_aware=not _drive_free_day,
                            excluded_nodes=_excluded | _gf22_nodes_all_failed(station_inventory_by_node, _gf22_failed),  # gridfix22
                            allowed_districts=_retry_allowed_districts,
                            station_inventory_by_node=station_inventory_by_node,
                            current_state_only=_p1_current_state,
                            free_charger_rule=_evcar_v16_rule,  # V16 (point 1): the rule at every retry, per building
                            station_queues=station_queues,
                            free_rule_excluded_nodes=(_evcar_v16_node_excluded
                                                      | _gf22_nodes_all_failed(station_inventory_by_node, _gf22_failed)),
                            free_rule_excluded_station_ids=_gf22_failed,
                            evcar_v19_layer1=_v19_l1r,  # V19 layer 1
                        )
                        if (_alt_node is None and causal and get_access(charging_cfg) is None
                                and float(agent.current_soc_percent) > 1e-9):
                            # gridfix23 (C): no charger keeps the reserve from where the car stands; any physically reachable
                            # one is acceptable (the chain's failed chargers excluded)
                            _alt_node = _gf23_reachable_station_node(
                                agent, scenario_config, _gf7_chain_node(_gf7_chain, scenario_config, destination_node),
                                station_inventory_by_node, current_outage_districts,
                                _excluded | _gf22_nodes_all_failed(station_inventory_by_node, _gf22_failed),
                                _retry_allowed_districts, _gf22_failed)
                            if _alt_node is not None:
                                trace["gf23_reachable_fallback"] += 1
                        _exact_alt = None
                        if get_access(charging_cfg) is not None:
                            _exact_alt = select_site(charging_cfg, (scenario_config.get('_causal_position',destination_stop) if causal else destination_stop), agent,
                                station_inventory_by_node, current_outage_districts, _retry_allowed_districts, (), _exact_excluded_sites)
                            _alt_node = None if _exact_alt is None else int(_exact_alt["node"])
                        if _alt_node is None:
                            break
                        _alt_station = _choose_station_on_node(
                            selected_node=_alt_node,
                            station_inventory_by_node=station_inventory_by_node,
                            station_queues=station_queues,
                            station_end_times=station_end_times,
                            current_time_h=arrival_time_h,
                            excluded_station_ids=_gf22_failed,  # gridfix22 (fix 2)
                            agent=agent,
                            current_state_only=_p1_current_state,
                            free_charger_rule=_evcar_v16_rule,  # V16 (point 1)
                            evcar_v19_layer1=_v19_l1r,  # V19 layer 1
                        )
                        if get_access(charging_cfg) is not None:
                            _alt_station = _exact_alt
                        if _alt_station is None:
                            _excluded.add(int(_alt_node))
                            _evcar_v16_node_excluded.add(int(_alt_node))  # V16: no usable building on this node
                            continue
                    _exact_excluded_sites.add(int(_alt_station["station_id"]))
                    _alt_decision = dict(decision)
                    _alt_decision["station_id"] = int(_alt_station["station_id"])
                    # PHYSICAL-CHARGER GATE on retries: skip retries that land
                    # on any dead-charger condition (shed / Phase A / relay).
                    _alt_district = int(_alt_station["district_id"]) if "district_id" in _alt_station else None
                    if _alt_district is not None and (
                        _alt_district in current_shed_districts
                        or (_alt_district in physical_outage_districts and _alt_district not in current_outage_districts)
                        or _alt_district in current_relay_isolated_districts
                    ):
                        _excluded.add(int(_alt_node))
                        _evcar_v16_node_excluded.add(int(_alt_node))  # V16: dead district, the whole node
                        continue
                    _alt_recovery_decision = _evcar_v17_retry_decision  # V17 (2d): None after withdrawal
                    if _evcar_v17_retry_decision is not None and _evcar_v17_retry_decision.active and _alt_district is not None:
                        _alt_recovery_decision = update_service_for_district(
                            _evcar_v17_retry_decision,
                            config=scenario_config,
                            agent_id=int(agent.agent_id),
                            day=int(day),
                            hour_in_day=float(arrival_time_h),
                            service_district=int(_alt_district),
                            queue_pressure=float(_evcar_queue_pressure(node_queue_view, {int(_alt_district)})),
                            grid_stress=float(_grid_stress),
                        )
                        if _v19_da_on and _v19_req is not None:
                            # V19 (point 6): the umbrella at every attempt
                            _alt_recovery_decision, _v19_alt_da = _evcar_v19_apply_da_umbrella(
                                _alt_recovery_decision, scenario_config=scenario_config, agent=agent, req=_v19_rreq,
                                info=(_v19_retry_info if (_v19_retry_info is not None and _v19_retry_info["evcar_v19_managed"]) else None),
                                service_district=int(_alt_district), station=_alt_station, decision=_alt_decision,
                                origin_node=int(_v19_rnode), distance_lookup=distance_lookup,
                                station_inventory_by_node=station_inventory_by_node, station_queues=station_queues,
                                dark=_evcar_v19_dark_districts(
                                    _evcar_v17_evcar_outage_districts(scenario_config, physical_outage_districts, current_outage_districts),
                                    current_shed_districts, current_relay_isolated_districts),
                                travel_time_lookup=travel_time_lookup)
                            if _v19_retry_info is not None:
                                _v19_retry_info.update({k: v for k, v in _v19_alt_da.items() if not k.startswith("_")})
                        _alt_decision.pop("evcar_service_alpha", None)
                        _alt_decision["evcar_service_tier"] = str(_alt_recovery_decision.service_tier)
                        _alt_alpha = service_alpha(_alt_recovery_decision.service_tier)
                        # §4.1 continuous-alpha overlay carries through the
                        # post-failure-retry redirect path.
                        if _alt_recovery_decision.service_alpha_continuous is not None:
                            _alt_alpha = float(_alt_recovery_decision.service_alpha_continuous)
                        _alt_decision.pop("evcar_v19_energy_guard", None)  # V19B: each attempt carries its own guard
                        if (_alt_alpha is not None and _v19_da_on and _v19_req is not None
                                and float(_alt_alpha) <= 1e-12):
                            # V19B (checker R53): a DA share of 0 at a retry is a DA deferral, never a 0 energy charge
                            _alt_alpha = None
                            _v19_retry_da_deferral = True
                            _evcar_v19_count(scenario_config, "da_retry_deferrals")
                        if _alt_alpha is None:
                            charge_payload = decorate_payload_with_recovery(
                                {
                                    "deferred": True,
                                    "stranded": False,
                                    "skipped": False,
                                    "deferred_event": {
                                        "agent_id": int(agent.agent_id),
                                        "day": int(day),
                                        "district_id": int(_alt_district),
                                        "node": int(_alt_station.get("node", -1)),
                                        "station_id": int(_alt_station["station_id"]),
                                        "arrival_time_h": float(arrival_time_h),
                                        "time_h": float(arrival_time_h),
                                        "hour_in_day": float(arrival_time_h),
                                        "queue_wait_h": 0.0,
                                        "reason": "evcar_defer",
                                        "proximate_cause": "evcar_defer",
                                        "layer": _decision_layer or "EVCAR_defer",
                                        "soc_percent": float(agent.current_soc_percent),
                                    },
                                },
                                _alt_recovery_decision,
                            )
                            break
                        _alt_decision["evcar_service_alpha"] = float(_alt_alpha)
                        if _v19_da_on and _v19_req is not None and (_v19_alt_da or {}).get("_evcar_v19_energy_guard") is not None:
                            _alt_decision["evcar_v19_energy_guard"] = dict(_v19_alt_da["_evcar_v19_energy_guard"])
                    _alt_payload = yield from _execute_charge_steps(
                        agent=agent,
                        destination_label=destination_label,
                        arrival_time_h=arrival_time_h,
                        parking_duration_h=sampled_parking_h,
                        decision=_alt_decision,
                        selected_station=_alt_station,
                        station_queues=station_queues,
                        station_end_times=station_end_times,
                        station_inventory_by_node=station_inventory_by_node,
                        node_queue_view=node_queue_view,
                        scenario_config=scenario_config,
                        partial_charge_alpha=partial_charge_alpha,
                        outage_active=bool(current_outage_districts),
                        outage_districts=set(current_outage_districts or set()),
                        distance_lookup=distance_lookup,
                        travel_time_lookup=travel_time_lookup,
                        unavailable_districts=(set(current_shed_districts or set())
                                               | set(physical_outage_districts or set())
                                               | set(current_relay_isolated_districts or set())),
                        unavailable_district_reasons=_protection_reasons_now(),
                        allowed_public_districts=(
                            {int(_alt_recovery_decision.service_district)}
                            if _alt_recovery_decision is not None
                            and _alt_recovery_decision.active
                            and _alt_recovery_decision.service_district is not None
                            else None
                        ),
                        tariff_multiplier=(_dp_mult if causal else None),  # gridfix3 (C5): chronological only
                        _gf7_chain=_gf7_chain,
                        _gf22_failed_station_ids=frozenset(_gf22_failed),  # gridfix22 (fix 2)
                        _public_decision_time_h=_public_decision_time_h,
                        _public_prior_physical_wait_h=_public_chain_physical_wait_h,
                    )
                    _alt_payload = decorate_payload_with_recovery(_alt_payload, _alt_recovery_decision)
                    if not _alt_payload.get("deferred") and not _alt_payload.get("stranded", False):
                        charge_payload = _alt_payload
                        if "event" in _alt_payload:
                            _alt_payload["event"]["secondary_search_retry"] = _retry + 1
                        break
                    _excluded.add(int(_alt_node))
                    # gridfix22 (fix 2): the charger of this failed retry (and the one it actually went to) failed in the chain
                    _gf22_failed.add(int(_alt_station["station_id"]))
                    if isinstance(_alt_payload.get("deferred_event"), dict) and _alt_payload["deferred_event"].get("station_id") is not None:
                        _gf22_failed.add(int(_alt_payload["deferred_event"]["station_id"]))
                    _exact_excluded_sites |= _gf22_failed
                    if _alt_payload.get("deferred") and isinstance(_alt_payload.get("deferred_event"), dict):  # dev33-G4
                        _retry_attempt_wait = _alt_payload["deferred_event"].get("public_physical_wait_h")
                        _public_chain_physical_wait_h = max(
                            _public_chain_physical_wait_h,
                            max(0.0, float(
                                _alt_payload["deferred_event"].get("public_chain_physical_wait_h")
                                if _alt_payload["deferred_event"].get("public_chain_physical_wait_h") is not None
                                else _public_chain_physical_wait_h + float(0.0 if _retry_attempt_wait is None else _retry_attempt_wait)
                            )),
                        )
                        _retry_failures.append((_alt_payload["deferred_event"], _retry + 1))  # gridfix7: copied below
                    if not _alt_payload.get("deferred"):
                        break
                # dev33-G4 (trust audit F4): only the first failure of a secondary-search chain was logged, and none when a
                # retry succeeded, so failed attempts were under-counted. Every failed attempt is now written as a
                # deferral with reason 'secondary_search_failed_attempt' (original reason in retry_failure_reason, attempt
                # index in secondary_search_retry, chain result in retry_chain_outcome). The existing rows and their reasons
                # are unchanged, so KPIs computed from the published reasons do not change; per-attempt reliability can be
                # computed from the added rows.
                # gridfix7 (fix 1): the car drives back after the final exit of the chain, before the rows are copied
                yield from _gf7_finish_chain(_gf7_chain)
                _chain_served = not bool(charge_payload.get("deferred")) and not bool(charge_payload.get("stranded", False))
                _log_rows = ([dict(_first_failure, secondary_search_retry=0)] if (_chain_served and isinstance(_first_failure, dict)) else []) + [dict(_r, secondary_search_retry=_i) for _r, _i in _retry_failures]
                for _row in _log_rows:
                    _row = dict(_row)
                    _row["retry_failure_reason"] = str(_row.get("reason", ""))
                    # ENGINE V22 (accounting only): an M21d redirect is a redirect, not a failed attempt
                    _row["reason"] = ("evcar_v21w_m21b_redirect" if _row["retry_failure_reason"] == "evcar_v21w_m21b_free_elsewhere"
                                      else "secondary_search_failed_attempt")
                    _row["retry_chain_outcome"] = "served_after_retry" if _chain_served else "failed"
                    deferred_events.append(_row)
                # gridfix21 (M5): the chain's intermediate copies are not read again; the agent's program does not hold
                # them for the rest of its plan day (the rows written are in deferred_events)
                _log_rows = _retry_failures = _first_failure = None
            if charge_payload.get("deferred"):
                # deferred != stranded; agent still has SOC headroom.
                deferred_events.append(charge_payload["deferred_event"])
                trace["deferred_events"] += 1
            elif charge_payload.get("skipped"):
                trace["skipped_charge_events"] += 1
            elif charge_payload["stranded"]:
                stranded_events.append(charge_payload["stranded_event"])
                trace["stranded_events"] += 1
                # 2026-05-14: panic_redirect — when home/work charging fails
                # because the home/work feeder is dead, the agent immediately
                # attempts a public-station redirect rather than waiting for
                # SoC to drop to the public-charging trigger. Configurable via
                # charging_parameters_override.panic_redirect_on_intent_failure
                # (default False).
                _strand_reason = str(charge_payload["stranded_event"].get("reason", ""))
                _panic_redirect_enabled = bool(
                    charging_cfg.get("panic_redirect_on_intent_failure", False)
                )
                if _panic_redirect_enabled and _strand_reason in (
                    "home_power_outage",
                    "work_power_outage",
                ):
                    _pr_outage_set = set(current_outage_districts or set()) | set(
                        physical_outage_districts or set()
                    )
                    _pr_node = _select_station_node(
                        agent=agent,
                        current_node=_gf7_chain_node(_gf7_chain, scenario_config, destination_node),  # gridfix7 (fix 1)
                        graph=graph,
                        node_queue_view=node_queue_view,
                        outage_districts=_pr_outage_set,
                        saturation_aware=not _drive_free_day,
                        allowed_districts=None,
                        station_inventory_by_node=station_inventory_by_node,
                        current_state_only=_p1_current_state,
                        free_charger_rule=_evcar_v16_rule,  # V16 (point 1)
                        station_queues=station_queues,
                    )
                    _pr_station = None
                    if _pr_node is not None:
                        _pr_station = _choose_station_on_node(
                            selected_node=_pr_node,
                            station_inventory_by_node=station_inventory_by_node,
                            station_queues=station_queues,
                            station_end_times=station_end_times,
                            current_time_h=arrival_time_h,
                            agent=agent,
                            current_state_only=_p1_current_state,
                            free_charger_rule=_evcar_v16_rule,  # V16 (point 1)
                        )
                    if get_access(charging_cfg) is not None:
                        _pr_station = select_site(charging_cfg, (scenario_config.get('_causal_position',destination_stop) if causal else destination_stop), agent,
                            station_inventory_by_node, _pr_outage_set)
                        _pr_node = None if _pr_station is None else int(_pr_station["node"])
                    # V19 (spec 3.1 and 11.6): the public search after a dark home or work charger is a public request:
                    # the RA (the car stands in a dark district, so it is managed) and the DA (no fixed 80 % bypass)
                    _v19_pr_alpha = None
                    if _v19_any and _pr_station is not None and recovery_decision is not None and recovery_decision.active:
                        _v19_pr_node0 = _gf7_chain_node(_gf7_chain, scenario_config, destination_node)
                        _v19_pr_req = _evcar_v19_request_context(
                            scenario_config=scenario_config, agent=agent, day=int(day),
                            decision={"layer": ("L0_safety" if (decision.get("_gf22_l0_at_home") or decision.get("_gf23_l0_at_work"))
                                                else "L3_public")},
                            parking_h=float(sampled_parking_h), stops=stops, cur_index=int(leg_idx) + 1,
                            distance_lookup=distance_lookup, travel_time_lookup=travel_time_lookup,
                            using_population_daily_plan=bool(using_population_daily_plan),
                            next_trip_distance_km=float(next_trip_distance_km))
                        _v19_pr_dark = _evcar_v19_dark_districts(
                            _evcar_v17_evcar_outage_districts(scenario_config, physical_outage_districts, current_outage_districts),
                            current_shed_districts, current_relay_isolated_districts)
                        _v19_pr_info = None
                        if _v19_ra_on:
                            _v19_pr_info = _evcar_v19_ra_decide(
                                scenario_config=scenario_config, agent=agent, day=int(day), req=_v19_pr_req,
                                origin_node=int(_v19_pr_node0), origin_district=int(destination_district),
                                own_station=_pr_station, graph=graph, node_queue_view=node_queue_view,
                                station_inventory_by_node=station_inventory_by_node, station_queues=station_queues,
                                station_end_times=station_end_times, now_h=float(arrival_time_h), dark=_v19_pr_dark,
                                driver_allowed=None, distance_lookup=distance_lookup, travel_time_lookup=travel_time_lookup,
                                current_state_only=bool(_p1_current_state),
                                home_rule_inputs=_evcar_v19_home_rule_inputs(
                                    scenario_config=scenario_config, agent=agent, day=int(day), stops=stops,
                                    cur_index=int(leg_idx) + 1, distance_lookup=distance_lookup,
                                    using_population_daily_plan=bool(using_population_daily_plan),
                                    is_home_node=(destination_label == "H")),
                                controller_context=(getattr(recovery_decision, "system_state", None) or {}).get("v7_role_context"))
                            _v19_pr_info["_own_station"] = _pr_station
                            _evcar_v19_count(scenario_config, "ra_decisions")
                            if _v19_pr_info["evcar_v19_sent_to_home_or_work"]:
                                _evcar_v19_count(scenario_config, "ra_sent_to_home_or_work")
                                _pr_station = None
                            elif _v19_pr_info["station"] is not None:
                                _pr_station = _v19_pr_info["station"]
                                _pr_node = int(_pr_station["node"])
                        _v19_pr_da = None
                        if _pr_station is not None and _v19_da_on:
                            _v19_pr_rd = update_service_for_district(
                                recovery_decision, config=scenario_config, agent_id=int(agent.agent_id), day=int(day),
                                hour_in_day=float(arrival_time_h), service_district=int(_pr_station["district_id"]),
                                queue_pressure=float(_evcar_queue_pressure(node_queue_view, {int(_pr_station["district_id"])})),
                                grid_stress=float(_grid_stress))
                            _v19_pr_rd, _v19_pr_da = _evcar_v19_apply_da_umbrella(
                                _v19_pr_rd, scenario_config=scenario_config, agent=agent, req=_v19_pr_req, info=_v19_pr_info,
                                service_district=int(_pr_station["district_id"]), station=_pr_station,
                                decision={"_gf23_l0_target_soc_percent": decision.get("_gf23_l0_target_soc_percent")},
                                origin_node=int(_v19_pr_node0), distance_lookup=distance_lookup,
                                station_inventory_by_node=station_inventory_by_node, station_queues=station_queues,
                                dark=_v19_pr_dark, travel_time_lookup=travel_time_lookup)
                            _v19_pr_alpha = float(_v19_pr_rd.service_alpha_continuous)
                            _evcar_v19_count(scenario_config, "panic_redirect_da")
                        _v19_panic_row = {"request": _v19_pr_req, "info": _v19_pr_info, "da": _v19_pr_da,
                                          "origin_node": int(_v19_pr_node0), "outcome": None,
                                          "rd": (_v19_pr_rd if _v19_pr_da is not None else recovery_decision)}
                    if _pr_station is not None:
                        _pr_alpha = float(
                            charging_cfg.get("fast_charger_target_soc_percent", 80.0)
                        ) / 100.0
                        _pr_decision = {
                            "will_charge": True,
                            "layer": "L3_public",
                            "alpha": _pr_alpha,
                            "charge_power_kw": None,
                            "station_id": int(_pr_station["station_id"]),
                            "panic_redirect": True,
                        }
                        if _v19_pr_alpha is not None:
                            _pr_decision["evcar_service_alpha"] = float(_v19_pr_alpha)
                            if (_v19_pr_da or {}).get("_evcar_v19_energy_guard") is not None:
                                _pr_decision["evcar_v19_energy_guard"] = dict(_v19_pr_da["_evcar_v19_energy_guard"])
                        if _v19_pr_alpha is not None and _v19_pr_alpha <= 1e-12:
                            # V19: the DA deferred this public charge (U6 or U8 in a district below its reserve)
                            _pr_payload = {"deferred": True, "stranded": False, "skipped": False, "deferred_event": {
                                "agent_id": int(agent.agent_id), "day": int(day), "district_id": int(_pr_station["district_id"]),
                                "node": int(_pr_station.get("node", -1)), "station_id": int(_pr_station["station_id"]),
                                "arrival_time_h": float(arrival_time_h), "time_h": float(arrival_time_h),
                                "hour_in_day": float(arrival_time_h), "queue_wait_h": 0.0, "reason": "evcar_defer",
                                "proximate_cause": "evcar_defer", "layer": "L3_public",
                                "soc_percent": float(agent.current_soc_percent)}}
                        else:
                          _pr_payload = yield from _execute_charge_steps(
                            agent=agent,
                            destination_label=destination_label,
                            arrival_time_h=arrival_time_h,
                            parking_duration_h=sampled_parking_h,
                            decision=_pr_decision,
                            selected_station=_pr_station,
                            station_queues=station_queues,
                            station_end_times=station_end_times,
                            station_inventory_by_node=station_inventory_by_node,
                            node_queue_view=node_queue_view,
                            scenario_config=scenario_config,
                            partial_charge_alpha=partial_charge_alpha,
                            outage_active=bool(current_outage_districts)
                            or bool(physical_outage_districts),
                            outage_districts=_pr_outage_set,
                            distance_lookup=distance_lookup,
                            travel_time_lookup=travel_time_lookup,
                            unavailable_districts=(set(current_shed_districts or set())
                                                   | set(current_relay_isolated_districts or set())),
                            unavailable_district_reasons=_protection_reasons_now(),
                            tariff_multiplier=(_dynamic_pricing_multiplier(  # gridfix3 (C5): price paid at that time
                                hour_in_day=float(arrival_time_h),
                                pricing_cfg=(scenario_config.get("dynamic_pricing") or charging_cfg.get("dynamic_pricing") or {})) if causal else None),
                            _gf7_chain=_gf7_chain,
                        )
                        if _v19_panic_row is not None:
                            _v19_panic_row["outcome"] = ("deferred:" + str((_pr_payload.get("deferred_event") or {}).get("reason", ""))
                                                         if _pr_payload.get("deferred") else
                                                         "stranded:" + str((_pr_payload.get("stranded_event") or {}).get("reason", "unspecified"))
                                                         if _pr_payload.get("stranded") else
                                                         "served" if "event" in _pr_payload else "skipped")
                            _v19_panic_row["event"] = _pr_payload.get("event")
                        if _pr_payload.get("deferred"):
                            _pr_evt = dict(_pr_payload["deferred_event"])
                            _pr_evt["panic_redirect"] = True
                            _pr_evt["intended_layer"] = _strand_reason
                            deferred_events.append(_pr_evt)
                            trace["deferred_events"] += 1
                        elif _pr_payload.get("stranded"):
                            _pr_evt = dict(_pr_payload["stranded_event"])
                            _pr_evt["panic_redirect"] = True
                            _pr_evt["intended_layer"] = _strand_reason
                            stranded_events.append(_pr_evt)
                            trace["stranded_events"] += 1
                        elif "event" in _pr_payload:
                            # ===== FIX H4 (2026-05-18) ==============
                            # Panic-redirect RESCUED this leg with a real
                            # public charge -> the agent did NOT strand.
                            # Retract the stranded event + counter appended
                            # at the `elif charge_payload["stranded"]` arm
                            # above, so one leg is not counted as BOTH a
                            # failure (stranded) AND a success (public
                            # charge). Identity-checked; no-op if anything
                            # else was appended in between.
                            if _gf7.legacy(scenario_config, "decision_fallbacks_silent"):
                                try:
                                    if (stranded_events and stranded_events[-1]
                                            is charge_payload["stranded_event"]):
                                        stranded_events.pop()
                                        trace["stranded_events"] = max(
                                            0, int(trace["stranded_events"]) - 1)
                                except Exception:
                                    pass
                            else:
                                # gridfix8 (check S44): the retraction is one atomic step: the rescued leg's
                                # stranding row is found by identity wherever it is in the list (the panic attempt may
                                # have appended rows after it) and removed together with its count; if it is not there
                                # the state is inconsistent and the run fails. dev44 to gridfix7 retracted only when it
                                # was the last row and swallowed every exception, so a rescued leg could stay counted as
                                # both stranded and charged.
                                _gf8_retract_stranding(stranded_events, charge_payload["stranded_event"], trace)
                            # ===== end FIX H4 ======================
                            _pr_evt = dict(_pr_payload["event"])
                            _pr_evt["panic_redirect"] = True
                            _pr_evt["intended_layer"] = _strand_reason
                            _record_physical_reroute_trace(trace, _pr_evt)
                            charging_events.append(_pr_evt)
                            trace["charged_energy_kwh"] += float(
                                _pr_payload["event"]["energy_kwh"]
                            )
                            charge_end_time_h = float(
                                _pr_payload["event"]["end_time_h"]
                            )
                            trace["public_charges"] = trace.get("public_charges", 0) + 1
                            _pr_qw = float(
                                _pr_payload["event"].get("queue_wait_h", 0.0)
                            )
                            _pr_ssh = float(
                                _pr_payload["event"].get(
                                    "service_start_time_h", arrival_time_h
                                )
                            )
                            _pr_station_arrival_h = float(
                                _pr_payload["event"].get(
                                    "station_arrival_time_h", arrival_time_h
                                )
                            )
                            if _pr_qw > 0.0:
                                _append_state_segment(
                                    state_segments,
                                    start_time_h=float(_pr_station_arrival_h),
                                    end_time_h=float(_pr_ssh),
                                    state="waiting_for_charger",
                                    district_id=int(
                                        _pr_payload["event"]["district_id"]
                                    ),
                                    node_id=None
                                    if _pr_payload["event"]["node"] is None
                                    else int(_pr_payload["event"]["node"]),
                                    location_label=f"{destination_label}_panic_queue",
                                    soc_start_percent=float(
                                        _pr_payload["event"]["soc_before_charge_percent"]
                                    ),
                                    soc_end_percent=float(
                                        _pr_payload["event"]["soc_before_charge_percent"]
                                    ),
                                    station_id=None
                                    if _pr_payload["event"]["station_id"] is None
                                    else int(_pr_payload["event"]["station_id"]),
                                    layer=str(_pr_payload["event"]["layer"]),
                                    location_kind=str(
                                        _pr_payload["event"]["location_kind"]
                                    ),
                                )
                            _append_state_segment(
                                state_segments,
                                start_time_h=float(_pr_ssh),
                                end_time_h=float(_pr_payload["event"]["end_time_h"]),
                                state="charging",
                                district_id=int(_pr_payload["event"]["district_id"]),
                                node_id=None
                                if _pr_payload["event"]["node"] is None
                                else int(_pr_payload["event"]["node"]),
                                location_label=str(destination_label)
                                + "_panic_redirect",
                                soc_start_percent=float(
                                    _pr_payload["event"]["soc_before_charge_percent"]
                                ),
                                soc_end_percent=float(
                                    _pr_payload["event"]["soc_after_charge_percent"]
                                ),
                                station_id=None
                                if _pr_payload["event"]["station_id"] is None
                                else int(_pr_payload["event"]["station_id"]),
                                layer=str(_pr_payload["event"]["layer"]),
                                location_kind=str(
                                    _pr_payload["event"]["location_kind"]
                                ),
                            )
            else:
                if decision.get("_gf22_l0_at_home"):
                    charge_payload["event"]["l0_safety_at_home"] = True  # gridfix22 (fix 8)
                if decision.get("_gf23_l0_at_work"):
                    charge_payload["event"]["l0_safety_at_work"] = True  # gridfix23 (A)
                _record_physical_reroute_trace(trace, charge_payload["event"])
                charging_events.append(charge_payload["event"])
                trace["charged_energy_kwh"] += float(charge_payload["event"]["energy_kwh"])
                charge_end_time_h = float(charge_payload["event"]["end_time_h"])
                queue_wait_h = float(charge_payload["event"].get("queue_wait_h", 0.0))
                service_start_time_h = float(charge_payload["event"].get("service_start_time_h", arrival_time_h))
                station_arrival_for_queue_h = float(
                    charge_payload["event"].get("station_arrival_time_h", arrival_time_h)
                )
                if queue_wait_h > 0.0:
                    parking_events.append(
                        {
                            "agent_id": int(agent.agent_id),
                            "day": int(day),
                            "district_id": int(charge_payload["event"]["district_id"]),
                            "node_id": None if charge_payload["event"]["node"] is None else int(charge_payload["event"]["node"]),
                            "location_label": f"{destination_label}_queue",
                            "start_time_h": float(station_arrival_for_queue_h),
                            "end_time_h": float(service_start_time_h),
                        }
                    )
                    _append_state_segment(
                        state_segments,
                        start_time_h=float(station_arrival_for_queue_h),
                        end_time_h=float(service_start_time_h),
                        state="waiting_for_charger",
                        district_id=int(charge_payload["event"]["district_id"]),
                        node_id=None if charge_payload["event"]["node"] is None else int(charge_payload["event"]["node"]),
                        location_label=f"{destination_label}_queue",
                        soc_start_percent=float(charge_payload["event"]["soc_before_charge_percent"]),
                        soc_end_percent=float(charge_payload["event"]["soc_before_charge_percent"]),
                        station_id=None if charge_payload["event"]["station_id"] is None else int(charge_payload["event"]["station_id"]),
                        layer=str(charge_payload["event"]["layer"]),
                        location_kind=str(charge_payload["event"]["location_kind"]),
                    )
                _append_state_segment(
                    state_segments,
                    start_time_h=float(service_start_time_h),
                    end_time_h=float(charge_payload["event"]["end_time_h"]),
                    state="charging",
                    district_id=int(charge_payload["event"]["district_id"]),
                    node_id=None if charge_payload["event"]["node"] is None else int(charge_payload["event"]["node"]),
                    location_label=str(destination_label),
                    soc_start_percent=float(charge_payload["event"]["soc_before_charge_percent"]),
                    soc_end_percent=float(charge_payload["event"]["soc_after_charge_percent"]),
                    station_id=None if charge_payload["event"]["station_id"] is None else int(charge_payload["event"]["station_id"]),
                    layer=str(charge_payload["event"]["layer"]),
                    location_kind=str(charge_payload["event"]["location_kind"]),
                )
                if charge_payload["event"]["location_kind"] == "public":
                    trace["public_charges"] += 1
                    if (str(charge_payload["event"].get("layer", "")) == "L3_public"
                            and not bool(decision.get("private_power_outage_public_fallback", False))):
                        voluntary_public_charges += 1
                elif charge_payload["event"]["location_kind"] == "home":
                    trace["home_charges"] += 1
                elif charge_payload["event"]["location_kind"] == "work":
                    trace["work_charges"] += 1
            # gridfix7 (fix 1): the final exit of this charging intent: drive back to the activity (no-op if done above)
            yield from _gf7_finish_chain(_gf7_chain)

        if (recovery_decision is not None and recovery_decision.active) or _recovery_intent_started:
            _terminal_outcome = "not_requested"
            _terminal_event = None
            if _evcar_will_charge_before:
                # A successful retry or panic redirect appends its actual
                # charging event even when the first payload was a failure.
                if len(charging_events) > events_before_stop:
                    _terminal_event = charging_events[-1]
                    _terminal_outcome = "served"
                elif isinstance(charge_payload, dict):
                    if charge_payload.get("deferred"):
                        _terminal_event = charge_payload.get("deferred_event")
                        _reason = str((_terminal_event or {}).get("reason", "unspecified"))
                        _terminal_outcome = (
                            "deferred_by_district_agent"
                            if _reason == "evcar_defer"
                            else f"deferred:{_reason}"
                        )
                    elif charge_payload.get("stranded"):
                        _terminal_event = charge_payload.get("stranded_event")
                        _reason = str((_terminal_event or {}).get("reason", "unspecified"))
                        _terminal_outcome = f"stranded:{_reason}"
                    elif charge_payload.get("skipped"):
                        _terminal_outcome = "skipped"
                    elif isinstance(charge_payload.get("event"), dict):
                        _terminal_event = charge_payload["event"]
                        _terminal_outcome = "served"
                    else:
                        _terminal_outcome = "other_failed:no_terminal_payload"
                else:
                    _terminal_outcome = "other_failed:no_terminal_payload"
            if _v19_terminal_override is not None:
                # V19 (point 8, section 99): an empty list followed by the driver's private rule: sent to home or work
                _terminal_outcome = _v19_terminal_override
            _request_id = str(
                _evcar_event_id
                or (
                    f"d{int(day):04d}:a{int(agent.agent_id):09d}:"
                    f"l{int(leg_idx):04d}:t{float(arrival_time_h):013.9f}"
                )
            )
            if isinstance(_terminal_event, dict):
                _terminal_event["evcar_request_id"] = _request_id
                _terminal_event["evcar_terminal_outcome"] = _terminal_outcome
            _action_selected_station_id, _action_selected_district = (
                _terminal_audit_destination(
                    decision_layer=str(decision.get("layer", "")),
                    terminal_event=_terminal_event,
                    selected_station=selected_station,
                    service_district=(
                        None
                        if recovery_decision is None
                        else recovery_decision.service_district
                    ),
                    destination_district=int(destination_district),
                )
            )
            if recovery_decision is not None and recovery_decision.active and not (_v19_meas and _v19_req is None):
                # V19 (point 8.7): with the measures on, one row per public request: the RA and DA decisions
                recovery_actions.append(
                    recovery_decision.action_record(
                        request_id=_request_id,
                        terminal_outcome=_terminal_outcome,
                        agent_id=int(agent.agent_id),
                        day=int(day),
                        hour_in_day=float(arrival_time_h),
                        origin_district=int(destination_district),
                        selected_district=_action_selected_district,
                        selected_station_id=_action_selected_station_id,
                        will_charge_before=bool(_evcar_will_charge_before),
                        will_charge_after=bool(_terminal_outcome == "served"),
                    )
                )
                # V17 (author comment 73, logging only): extra drive of an EVCAR redirect against the station the
                # driver would have chosen without EVCAR (empty when the RA did not restrict the search)
                recovery_actions[-1].update(
                    _evcar_v17_extra_drive
                    if _evcar_v17_extra_drive is not None
                    else {"ra_reference_station_id": None, "ra_extra_drive_km": None, "ra_extra_drive_h": None}
                )
                if _v19_req is not None:
                    recovery_actions[-1].update(_evcar_v19_row_fields(
                        scenario_config=scenario_config, req=_v19_req, info=_v19_info, da_fields=_v19_da_fields,
                        retry_infos=_v19_retry_infos, terminal_outcome=_terminal_outcome, terminal_event=_terminal_event,
                        origin_node=int(destination_node), distance_lookup=distance_lookup,
                        travel_time_lookup=travel_time_lookup))
                    recovery_actions[-1]["evcar_v19_retry_da_deferral"] = bool(_v19_retry_da_deferral)
                    if _v19_retry_da_deferral and _terminal_outcome == "deferred_by_district_agent":
                        # V19B (checker R53): the deferring attempt's share is the final allowance
                        recovery_actions[-1]["final_service_allowance"] = 0.0
            if _v19_panic_row is not None and _v19_meas and recovery_decision is not None and recovery_decision.active:
                # V19 (point 8.7): the panic redirect public charge has its own RA and DA row; its charging event
                # carries this row's request id (with the measures on, the private stop itself has no row)
                for _v19_pe in charging_events[events_before_stop:]:
                    if isinstance(_v19_pe, dict) and _v19_pe.get("panic_redirect"):
                        _v19_pe["evcar_request_id"] = _request_id + ":panic_redirect"
                recovery_actions.append(_v19_panic_row["rd"].action_record(
                    request_id=_request_id + ":panic_redirect", terminal_outcome=str(_v19_panic_row["outcome"]),
                    agent_id=int(agent.agent_id), day=int(day), hour_in_day=float(arrival_time_h),
                    origin_district=int(destination_district),
                    selected_district=(None if (_v19_panic_row.get("event") or {}).get("district_id") is None
                                       else int(_v19_panic_row["event"]["district_id"])),
                    selected_station_id=(None if (_v19_panic_row.get("event") or {}).get("station_id") is None
                                         else int(_v19_panic_row["event"]["station_id"])),
                    will_charge_before=True, will_charge_after=bool(_v19_panic_row["outcome"] == "served")))
                recovery_actions[-1].update({"ra_reference_station_id": None, "ra_extra_drive_km": None,
                                             "ra_extra_drive_h": None, "evcar_v19_panic_redirect": True})
                recovery_actions[-1].update(_evcar_v19_row_fields(
                    scenario_config=scenario_config, req=_v19_panic_row["request"], info=_v19_panic_row["info"],
                    da_fields=_v19_panic_row["da"], retry_infos=[], terminal_outcome=str(_v19_panic_row["outcome"]),
                    terminal_event=_v19_panic_row.get("event"), origin_node=int(_v19_panic_row["origin_node"]),
                    distance_lookup=distance_lookup, travel_time_lookup=travel_time_lookup))
            if recovery_decision is not None and recovery_decision.active and _ra_commitment_started:
                from evcn.simulation.lyapunov_chronological import RedistributionCommitmentEnd
                yield RedistributionCommitmentEnd(
                    event_id=str(_evcar_event_id),agent_id=int(agent.agent_id),
                    absolute_end_h=float(scenario_config['_causal_runtime'].now),
                    outcome=f'terminal:{_terminal_outcome}')
            if _recovery_intent_started:
                from evcn.simulation.lyapunov_chronological import RecoveryPublicIntentEnd
                yield RecoveryPublicIntentEnd(
                    event_id=str(_evcar_event_id),agent_id=int(agent.agent_id),
                    absolute_end_h=float(scenario_config['_causal_runtime'].now),
                    outcome=str(_terminal_outcome),
                    final_district=_action_selected_district,
                    final_station_id=_action_selected_station_id,
                )

        if ((causal and not _free_access_day) or get_access(charging_cfg) is not None) and len(charging_events) > events_before_stop:  # dev10-A
            latest_charge = charging_events[-1]
            if latest_charge.get("location_kind") == "public":
                access_start = float(latest_charge["requested_start_time_h"])
                access_end = float(latest_charge["station_arrival_time_h"])
                if access_end > access_start:
                    movement_events.append({
                        "agent_id": int(agent.agent_id), "day": int(day),
                        "origin_district": int(destination_district),
                        "destination_district": int(latest_charge["district_id"]),
                        "origin_node": int(destination_node), "destination_node": int(latest_charge["node"]),
                        "origin_label": str(destination_label), "destination_label": "public_station",
                        "start_time_h": access_start, "end_time_h": access_end,
                        "distance_km": float(latest_charge["reroute_distance_km"]),
                        "travel_time_h": access_end-access_start,
                        "soc_start_percent": float(latest_charge["soc_before_charge_percent"])+float(latest_charge["reroute_soc_drain_percent"]),
                        "soc_end_percent": float(latest_charge["soc_before_charge_percent"]),
                    })
                    _append_state_segment(state_segments,
                        start_time_h=access_start,end_time_h=access_end,state="driving",
                        district_id=int(latest_charge["district_id"]),node_id=int(latest_charge["node"]),
                        location_label="public_station_access",
                        soc_start_percent=float(latest_charge["soc_before_charge_percent"])+float(latest_charge["reroute_soc_drain_percent"]),
                        soc_end_percent=float(latest_charge["soc_before_charge_percent"]))
                next_departure_station = int(latest_charge["station_id"])
                latest_charge["next_activity_x"] = destination_stop.get("x") if leg_idx == len(stops)-2 else stops[leg_idx+2].get("x")
                latest_charge["next_activity_y"] = destination_stop.get("y") if leg_idx == len(stops)-2 else stops[leg_idx+2].get("y")
                latest_charge["exact_road_access"] = True
                if leg_idx == len(stops)-2:
                    return_route_id = None
                    if causal:
                        from types import SimpleNamespace
                        position = scenario_config['_causal_position']
                        return_route_id, return_route = scenario_config['_route_registry'].between(position['node'],destination_node,
                            None if position.get('x') is None else (position['x'],position['y']),
                            None if destination_stop.get('x') is None else (destination_stop['x'],destination_stop['y']))
                        back = SimpleNamespace(distance_km=return_route['distance_km'],travel_time_h=return_route['travel_time_h'])
                    else:
                        back = get_access(charging_cfg).route_from_station(next_departure_station, destination_stop["x"], destination_stop["y"])
                    if not math.isfinite(back.distance_km):
                        raise ValueError("No directed return route from terminal charging site")
                    return_energy = back.distance_km * float(agent.energy_consumption_kwh_100km)/100.
                    if causal:
                        if _gf8_idle:  # gridfix8 (S40)
                            _gf8_idle_accrue(scenario_config, agent, int(day), trace, stranded_events, float(idle_depletion_pct_per_h))
                        offset=(int(day)-1)*24.
                        return_start_h=float(latest_charge['end_time_h'])
                        _gf22_soc_ret=float(agent.current_soc_percent)
                        return_result=yield DriveRequest(agent,int(day),offset+return_start_h,offset+return_start_h+back.travel_time_h,
                            return_energy,{'agent_id':int(agent.agent_id),'day':int(day),'origin_node':int(latest_charge['node']),
                                'origin_district':int(latest_charge['district_id']),'destination_node':destination_node,
                                'destination_district':destination_district,'distance_km':back.distance_km,
                                'route_id':return_route_id,'reason':'terminal_station_return','soc_start_percent':float(agent.current_soc_percent)})
                        # gridfix22 (fix 4): the drive's transition to 0 % is a stranding (gridfix21 recorded none on this leg)
                        _gf22_record_depletion(scenario_config,agent,_gf22_soc_ret,float(return_result['end_h'])-offset,destination_district,
                                               destination_node,destination_label,'terminal_station_return',
                                               route_fraction_at_depletion=float(return_result['fraction']))
                        back=SimpleNamespace(distance_km=back.distance_km*return_result['fraction'],travel_time_h=float(return_result['end_h'])-offset-return_start_h)
                        return_energy=float(return_result['energy_kwh'])
                    else:
                        agent.current_soc_percent = max(0.,float(agent.current_soc_percent)-100.*return_energy/float(agent.battery_capacity_kwh))
                    trace["distance_km"] += back.distance_km
                    trace["driving_energy_kwh"] = float(trace.get("driving_energy_kwh",0.)) + return_energy
                    latest_charge["terminal_return_distance_km"] = back.distance_km
                    latest_charge["terminal_return_travel_time_h"] = back.travel_time_h
                    latest_charge["terminal_return_energy_kwh"] = return_energy
                    return_start_h = float(latest_charge["end_time_h"])
                    return_end_h = return_start_h + back.travel_time_h
                    movement_events.append({
                        "agent_id": int(agent.agent_id), "day": int(day),
                        "origin_district": int(latest_charge["district_id"]),
                        "destination_district": int(destination_district),
                        "origin_node": int(latest_charge["node"]), "destination_node": int(destination_node),
                        "departure_time_h": return_start_h, "arrival_time_h": return_end_h,
                        "start_time_h": return_start_h, "end_time_h": return_end_h,
                        "distance_km": back.distance_km, "energy_kwh": return_energy,
                        "reason": "terminal_station_return",
                    })
                    if causal:
                        movement_events[-1]['route_id']=return_route_id
                        scenario_config['_causal_position']=dict(destination_stop)
                    _append_state_segment(state_segments,
                        start_time_h=return_start_h, end_time_h=return_end_h, state="driving",
                        district_id=int(destination_district), node_id=int(destination_node),
                        location_label="terminal_station_return",
                        soc_start_percent=float(agent.current_soc_percent)+100.*return_energy/float(agent.battery_capacity_kwh),
                        soc_end_percent=float(agent.current_soc_percent))
                    charge_end_time_h += back.travel_time_h
                    next_departure_station = None
        if causal:
            charge_end_time_h=max(charge_end_time_h,scenario_config['_causal_runtime'].now-(int(day)-1)*24.)
        parking_start_h = min(24.0, charge_end_time_h)
        parking_end_h = min(24.0, arrival_time_h + sampled_parking_h)
        if causal:
            # dev13-H3: in chronological mode the stay ends at its sampled time, also after midnight. The dev11
            # fix drove the remaining legs from the capped 24:00, which sent ~8% of all trips at exactly 24:00
            # (a synchronised departure wave and a 01:00-02:00 load bump). The daily engine's cap is kept.
            parking_end_h=max(arrival_time_h + sampled_parking_h,scenario_config['_causal_runtime'].now-(int(day)-1)*24.)
        if parking_end_h > parking_start_h:
            parking_events.append(
                {
                    "agent_id": int(agent.agent_id),
                    "day": int(day),
                    "district_id": int(destination_district),
                    "node_id": int(destination_node),
                    "location_label": str(destination_label),
                    "start_time_h": float(parking_start_h),
                    "end_time_h": float(parking_end_h),
                }
            )
            _append_state_segment(
                state_segments,
                start_time_h=float(parking_start_h),
                end_time_h=float(parking_end_h),
                state="parking",
                district_id=int(destination_district),
                node_id=int(destination_node),
                location_label=str(destination_label),
                soc_start_percent=float(agent.current_soc_percent),
                soc_end_percent=float(agent.current_soc_percent),
            )
        current_time_h = parking_end_h
        # dev11-H1: the daily engine ends the chain at midnight and restarts every day at home, so
        # a trip left after midnight is simply dropped. The chronological engine carries the car's
        # real position, so dropping the rest of the chain left cars at work/shop overnight and
        # removed ~23% of planned RBTS trips (dev3-dev10). In causal mode the remaining legs
        # are driven (departing at the capped midnight time or later if the car is still busy).
        if current_time_h >= 24.0 and not causal:
            break

    yield from pause_at(scenario_config, 24.)
    if causal and _gf8_idle:
        # gridfix8 (check S40): the rest of the day's idle time, up to the end of this plan day (the next day's
        # plan continues from here); every earlier idle interval was debited before the decision or departure that
        # followed it (_gf8_idle_accrue)
        _gf8_idle_accrue(scenario_config, agent, int(day), trace, stranded_events, float(idle_depletion_pct_per_h), final=True)
        scenario_config['_causal_runtime'].__dict__.get('_gf8_idle_ctx', {}).pop(int(agent.agent_id), None)
        _gf10_sync_state_segments(state_segments, scenario_config['_causal_runtime'].__dict__.get('_gf10_idle_pieces', {})
                                  .pop((int(agent.agent_id), int(day)), []), (int(day) - 1) * 24.0)
    # apply idle depletion at end of day based on total parking hours.
    # Conservative: ignore time spent charging (SOC gaining) or driving (modelled).
    if idle_depletion_pct_per_h > 0.0 and not (causal and _gf8_idle):
        total_parking_h = sum(
            max(0.0, float(seg.get("end_time_h", 0.0)) - float(seg.get("start_time_h", 0.0)))
            for seg in state_segments
            if str(seg.get("state", "")) == "parking"
        )
        if causal:
            runtime=scenario_config['_causal_runtime'];key=(int(agent.agent_id),int(day))
            span=runtime.now-((int(day)-1)*24.+float(scenario_config.get('_causal_day_start_h',0.)))
            moving=sum(float(m['absolute_end_h'])-float(m['absolute_start_h'])for m in runtime.movements_by_agent_day[key])
            charging=sum(float(s['absolute_end_h'])-float(s['absolute_start_h'])for s in runtime.service_segments_by_agent_day[key])
            total_parking_h=max(0.,span-moving-charging)
            trace['actual_idle_duration_h']=total_parking_h
        idle_loss_pp = idle_depletion_pct_per_h * total_parking_h
        pre_clamp_soc_idle = float(agent.current_soc_percent) - idle_loss_pp
        new_soc = max(0.0, pre_clamp_soc_idle)
        trace["idle_depletion_pp"] = (min(float(idle_loss_pp),max(0.,float(pre_clamp_soc_idle)+float(idle_loss_pp))) if causal else float(idle_loss_pp))
        agent.current_soc_percent = new_soc
        if causal:
            scenario_config['_causal_runtime'].battery_adjustments.append({
                'agent_id':int(agent.agent_id),'day':int(day),'absolute_time_h':float(scenario_config['_causal_runtime'].now),
                'reason':'configured_idle_depletion_at_generation_day_end',
                'soc_before_percent':float(pre_clamp_soc_idle)+float(idle_loss_pp),
                'soc_after_percent':float(new_soc),
                'energy_removed_kwh':max(0.,float(pre_clamp_soc_idle)+float(idle_loss_pp)-float(new_soc))*float(agent.battery_capacity_kwh)/100.,'idle_depletion_pp':float(trace['idle_depletion_pp'])})
        if new_soc < trace["min_soc_percent_during_day"]:
            trace["min_soc_percent_during_day"] = float(new_soc)
        _crit_floor_idle = float(scenario_config.get("charging_parameters", {})
                                  .get("stranded_soc_floor_percent",
                                       scenario_config.get("charging_parameters_override", {})
                                       .get("stranded_soc_floor_percent", 5.0)))
        # gridfix22 (fix 4): the lumped end-of-day idle loss (daily engine, legacy switch idle_loss_lumped_at_day_end):
        # below the floor is the critical state; the stranding is only the transition from a positive SOC to 0 %
        _soc_before_idle = float(pre_clamp_soc_idle) + float(idle_loss_pp)
        _gf22_note_critical(trace, _soc_before_idle, pre_clamp_soc_idle, _crit_floor_idle)
        if _soc_before_idle > 1e-9 and pre_clamp_soc_idle <= 1e-9:
            stranded_events.append(
                {
                    "agent_id": int(agent.agent_id),
                    "day": int(day),
                    "time_h": 24.0,
                    "district_id": int(initial_district),
                    "node_id": int(initial_node),
                    "location_label": "idle_end_of_day",
                    "reason": "battery_depleted_idle",
                    "soc_percent": float(new_soc),
                    "depletion_leg": "idle", "soc_before_percent": _soc_before_idle,
                }
            )
            trace["stranded_events"] += 1
            trace["battery_depleted_events"] += 1

    trace["end_soc_percent"] = float(agent.current_soc_percent)
    agent_timestep_states = (
        _materialize_agent_timestep_states(
            agent_id=int(agent.agent_id),
            day=int(day),
            day_type=str(day_type),
            time_step_minutes=int(time_step_minutes),
            state_segments=state_segments,
            outage_config=scenario_config["outage"],
            fallback_district=int(initial_district),
            fallback_node=int(initial_node),
            fallback_label=str(initial_label),
            fallback_soc_percent=float(agent.current_soc_percent),
        )
        if emit_timestep_states and not causal
        else []
    )
    return {
        "trace": trace,
        "movement_events": movement_events,
        "parking_events": parking_events,
        "charging_events": charging_events,
        "stranded_events": stranded_events,
        "deferred_events": deferred_events,
        "recovery_actions": recovery_actions,
        "agent_timestep_states": agent_timestep_states,
        "state_segments": state_segments,
    }

def _chain_to_stops(chain_type: str) -> list[str]:
    tokens = [token.strip() for token in str(chain_type).split("-") if token.strip()]
    if not tokens:
        raise ValueError("Trip chain must contain at least one token.")
    stops = [tokens[0][0]]
    for token in tokens:
        if len(token) != 2:
            raise ValueError(f"Invalid chain token: {token}")
        stops.append(token[1])
    return stops


def _public_selection_information_mode(charging_cfg: dict) -> str:
    """Resolve the explicitly configured public-information model.

    Full configurations receive ``current_state_only`` from ``charging.yaml``
    or the scenario.  The legacy fallback is retained for direct low-level API
    calls and historical unit fixtures that do not materialize the base
    configuration; this keeps the old experimental mechanism reproducible
    without making it the publication default.
    """
    mode = str(
        charging_cfg.get("public_selection_information_mode", "exact_schedule_forecast")
    ).strip().lower()
    if mode not in {"exact_schedule_forecast", "current_state_only"}:
        raise ValueError(
            "charging_parameters.public_selection_information_mode must be "
            "'exact_schedule_forecast' or 'current_state_only'"
        )
    return mode


def _visible_public_station_state(
    runtime,
    station_id: int,
    capacity: int,
    *,
    physical_arrival: bool = False,
) -> dict[str, int | bool]:
    """Return the station state visible at decision time or physical arrival.

    A remote/pre-departure query exposes only present point occupancy.  Once
    the vehicle physically arrives it can see the waiting line as well.  This
    helper never forecasts release times and never creates a reservation.
    """
    sid = int(station_id)
    cap = max(1, int(capacity))
    occupied = min(cap, max(0, len(runtime._active_by_station.get(sid, {}))))
    waiting = (
        max(0, int(runtime._waiting_by_station.get(sid, 0)))
        if physical_arrival
        else 0
    )
    return {
        "occupied_compatible_points": occupied,
        "visible_waiting_line": waiting,
        "immediate_point_available": bool(occupied + waiting < cap),
    }

EVCAR_V16_CHOICE_RULES = ("nearest_reachable", "nearest_with_free_charger")


def _evcar_v17_evcar_outage_districts(scenario_config: dict, physical_outage_districts, perceived_outage_districts) -> set[int]:
    """V17 (point 2c): the outage set EVCAR uses (RA destination mask, controller observation, DA context): the
    physical outage set from onset (operator knowledge) when the V17 switch is on; the driver's perceived set (V16)
    otherwise. The driver's own behaviour keeps the perceived set and its awareness delay."""
    from evcn.recovery.interface import evcar_v17_live_switch
    if evcar_v17_live_switch(scenario_config):
        return {int(d) for d in (physical_outage_districts or set())}
    return {int(d) for d in (perceived_outage_districts or set())}


def _evcar_v17_evcar_live_now(scenario_config: dict) -> bool | None:
    """V17 (point 2d): the live EVCAR switch position now (the holder updated in place at every closed half hour),
    or None when the V17 switch is off or the run has no activation state machine."""
    from evcn.recovery.interface import live_evcar_state
    state = live_evcar_state(scenario_config)
    return None if state is None else bool(state["evcar_active"])


def _evcar_v17_round_trip(distance_lookup, travel_time_lookup, origin_node: int, station_node: int):
    """Round trip (activity -> station -> activity) on the network lookups the engine uses for station distances;
    zero on the same node."""
    if int(origin_node) == int(station_node):
        return 0.0, 0.0
    out_km = _lookup_symmetric(distance_lookup, origin_node, station_node)
    back_km = _lookup_symmetric(distance_lookup, station_node, origin_node)
    out_h = _lookup_symmetric(travel_time_lookup, origin_node, station_node)
    back_h = _lookup_symmetric(travel_time_lookup, station_node, origin_node)
    if None in (out_km, back_km, out_h, back_h):
        return None, None
    return float(out_km) + float(back_km), float(out_h) + float(back_h)


def _evcar_v17_extra_drive_record(*, agent, destination_node: int, graph, node_queue_view, outage_districts,
                              saturation_aware: bool, allowed_districts, station_inventory_by_node, station_queues,
                              station_end_times, arrival_time_h: float, current_state_only: bool,
                              free_charger_rule: bool, exact_access: bool, evcar_station, distance_lookup,
                              travel_time_lookup) -> dict:
    """V17 (author comment 73, logging only): the extra drive of one EVCAR redirect.

    The reference is the station the driver would have chosen at the same moment without EVCAR: the same selector
    (_select_station_node and _choose_station_on_node, with the V16 free charger rule when on), the driver's own search
    districts and outage knowledge, no EVCAR target district and no EVCAR node exclusion. The extra drive is the round
    trip from the activity to the EVCAR station minus the round trip to that reference station (km and hours on the
    engine's network distance and travel time lookups; same node = 0, the same node circulation draw is not included).
    Read only: no random draw, no queue or reservation change, and the selector's diagnostic counters are restored."""
    record = {"ra_reference_station_id": None, "ra_extra_drive_km": None, "ra_extra_drive_h": None}
    if evcar_station is None or exact_access or not current_state_only:
        return record
    from evcn.charging import station_selection as _ss17
    _saved = dict(_ss17.GF23_ROUTE_EVENTS)
    try:
        ref_node = _select_station_node(
            agent=agent,
            current_node=int(destination_node),
            graph=graph,
            node_queue_view=node_queue_view,
            outage_districts=outage_districts,
            saturation_aware=saturation_aware,
            allowed_districts=allowed_districts,
            excluded_nodes=None,
            station_inventory_by_node=station_inventory_by_node,
            current_state_only=current_state_only,
            free_charger_rule=free_charger_rule,
            station_queues=station_queues,
        )
        ref_station = _choose_station_on_node(
            selected_node=ref_node,
            station_inventory_by_node=station_inventory_by_node,
            station_queues=station_queues,
            station_end_times=station_end_times,
            current_time_h=float(arrival_time_h),
            agent=agent,
            current_state_only=current_state_only,
            free_charger_rule=free_charger_rule,
        )
    finally:
        _ss17.GF23_ROUTE_EVENTS.clear()
        _ss17.GF23_ROUTE_EVENTS.update(_saved)
    if ref_station is None:
        return record
    record["ra_reference_station_id"] = int(ref_station["station_id"])
    ev_km, ev_h = _evcar_v17_round_trip(distance_lookup, travel_time_lookup, destination_node, int(evcar_station["node"]))
    ref_km, ref_h = _evcar_v17_round_trip(distance_lookup, travel_time_lookup, destination_node, int(ref_station["node"]))
    if None not in (ev_km, ev_h, ref_km, ref_h):
        record["ra_extra_drive_km"] = float(ev_km) - float(ref_km)
        record["ra_extra_drive_h"] = float(ev_h) - float(ref_h)
    return record


# ---------------------------------------------------------------------------------------------------------- V19
# V19 (21 Oct 2026): the RA (point 5), layer 1 (section 85) and the DA umbrella (point 6). Rules in
# evcn.recovery.evcar_v19; this block gives them the engine's live state. Every function here is read only: no random
# draw, no queue, reservation or controller change. With the evcar_v19 block absent none of it is called.

class _EVCAR_V19Layer1:
    """Layer 1 (spec 2, section 85 Variant 2): the app view of one car at one decision while EVCAR is active.

    A building's free chargers are those free now (sessions in service below its chargers, as V16) minus the cars
    that will reach that building before this car: the system knows every car's chosen building and exact arrival
    (registered at the drive to the building, runtime.evcar_v19_en_route). No booking: nothing is held."""

    def __init__(self, scenario_config: dict, agent, origin_node: int, travel_time_lookup=None):
        rt = scenario_config['_causal_runtime']
        self.scenario_config = scenario_config
        self.agent = agent
        self.origin_node = int(origin_node)
        self.now_abs = float(rt.now)
        self.day = int(scenario_config.get('_current_day', 1))
        self.travel_time_lookup = travel_time_lookup
        self.drive_free = _causal_access_mode(scenario_config.get('charging_parameters')) == 'free'
        aid = int(agent.agent_id)
        self.by_station: dict[int, list[float]] = {}
        # V19C item 2: entries of cars the RA sent with the hold on carry a third element True (held)
        self.held_by_station: dict[int, list[tuple[float, bool]]] = {}
        self.hold_hidden: list[int] = []
        from evcn.recovery import evcar_v19 as _v19
        _holds_on = _v19.v19c_on(scenario_config, 'hold_ra_sent')
        for other, entry in (getattr(rt, 'evcar_v19_en_route', None) or {}).items():
            if int(other) == aid:
                continue
            self.by_station.setdefault(int(entry[0]), []).append(float(entry[1]))
            if _holds_on and len(entry) > 2 and bool(entry[2]):
                self.held_by_station[int(entry[0])] = []
        if self.held_by_station:
            for other, entry in (getattr(rt, 'evcar_v19_en_route', None) or {}).items():
                if int(other) != aid and int(entry[0]) in self.held_by_station:
                    self.held_by_station[int(entry[0])].append((float(entry[1]), bool(len(entry) > 2 and entry[2])))
        self._arr: dict[int, float] = {}

    def out_h(self, station: dict) -> float:
        sid = int(station['station_id'])
        if sid not in self._arr:
            hours = None
            if self.drive_free and self.scenario_config.get('_route_registry') is not None:
                hours = float(_gf6_access_legs(self.scenario_config['_route_registry'], int(self.agent.agent_id), self.day,
                                               station, self.origin_node,
                                               self.scenario_config['charging_parameters'])['out_h'])
            if hours is None:
                hours = (0.0 if int(station['node']) == self.origin_node
                         else (_lookup_symmetric(self.travel_time_lookup, self.origin_node, int(station['node'])) or 0.0))
            self._arr[sid] = float(hours)
        return self._arr[sid]

    def arrival_abs(self, station: dict) -> float:
        return self.now_abs + self.out_h(station)

    def visible_free(self, station: dict, station_queues) -> int:
        from evcn.recovery.evcar_v19 import visible_free
        queue = station_queues.get(int(station['station_id'])) if station_queues is not None else None
        if queue is None:
            return 0
        sid = int(station['station_id'])
        plain = visible_free(max(1, int(station['num_chargers'])), int(getattr(queue, 'current_active_count', 0)),
                             self.by_station.get(sid, ()), self.arrival_abs(station))
        held = self.held_by_station.get(sid)
        if not held:
            return plain
        # V19C item 2: a held charger is hidden from this car whatever the arrival order
        from evcn.recovery.evcar_v19 import visible_free_with_holds
        value = visible_free_with_holds(max(1, int(station['num_chargers'])), int(getattr(queue, 'current_active_count', 0)),
                                        held, self.arrival_abs(station))
        if plain > 0 and value == 0 and sid not in self.hold_hidden:
            self.hold_hidden.append(sid)
        return value

    def free_now_minus_all_en_route(self, station: dict, station_queues) -> tuple[int, int]:
        """V19C item 1: (chargers free now, every other car heading to the building whatever its arrival)."""
        queue = station_queues.get(int(station['station_id'])) if station_queues is not None else None
        if queue is None:
            return 0, len(self.by_station.get(int(station['station_id']), ()))
        free_now = max(0, max(1, int(station['num_chargers'])) - int(getattr(queue, 'current_active_count', 0)))
        return free_now, len(self.by_station.get(int(station['station_id']), ()))


def _evcar_v19c_hold_effect(layer1, kind: str, held_station_ids, chosen_station_id) -> None:
    """V19C item 2: log a car whose choice a hold changed (a nearer charger it would have seen free was held for a
    car the RA sent): the car was sent farther, or found no free charger."""
    rt = layer1.scenario_config['_causal_runtime']
    effects = getattr(rt, 'evcar_v19c_hold_effects', None)
    if effects is None:
        return
    effects.append({'time_h': float(rt.now), 'agent_id': int(layer1.agent.agent_id), 'kind': str(kind),
                    'held_station_ids': ';'.join(str(int(x)) for x in held_station_ids),
                    'chosen_station_id': (None if chosen_station_id is None else int(chosen_station_id))})
    _evcar_v19_count(layer1.scenario_config, 'v19c_hold_changed_driver_choice' if kind == 'driver_choice'
                 else 'v19c_hold_changed_ra_choice')


def _evcar_v19c_release_factor(scenario_config: dict) -> tuple[int, float]:
    """V19C item 3: (step, f) of the gradual switch off read from the live EVCAR state; (0, 1.0) when no release runs
    (or the switch is off)."""
    from evcn.recovery import evcar_v19 as _v19
    if not _v19.v19c_on(scenario_config, 'gradual_release'):
        return 0, 1.0
    state = scenario_config.get('_recovery_activation_state') or {}
    step = int(state.get('evcar_v19c_release_step', 0) or 0)
    if step <= 0:
        return 0, 1.0
    return step, float(state.get('evcar_v19c_release_factor', 1.0))


def _evcar_v19_layer1_for(scenario_config: dict, agent, origin_node: int, travel_time_lookup, evcar_active: bool):
    """The layer 1 view when it applies (switch on, EVCAR active now, chronological runtime), else None."""
    from evcn.recovery import evcar_v19 as _v19
    if not evcar_active and _v19.v19e_on(scenario_config, 'layer1_tail'):
        # V19E (late slip test): layer 1 stays on for ``hours`` after the EVCAR switch off (first deactivation)
        _off = (scenario_config.get('_recovery_activation_state') or {}).get('first_deactivation_h')
        _rt = scenario_config.get('_causal_runtime')
        if _off is not None and _rt is not None:
            _hours = float(_v19.v19e_settings(scenario_config, 'layer1_tail')['hours'])
            if float(_off) - 1e-9 <= float(_rt.now) < float(_off) + _hours - 1e-9:
                evcar_active = True
                _evcar_v19_count(scenario_config, 'v19e_layer1_tail_views')
    if not (evcar_active and _v19.on(scenario_config, 'layer1') and bool(scenario_config.get('_causal_enabled'))):
        return None
    if getattr(scenario_config['_causal_runtime'], 'evcar_v19_en_route', None) is None:
        return None
    return _EVCAR_V19Layer1(scenario_config, agent, int(origin_node), travel_time_lookup)


def _evcar_v19_dark_districts(physical_outage_districts, shed_districts, relay_isolated_districts) -> set[int]:
    """Districts without power now, as the operator knows them (point 2c: the physical outage set from onset)."""
    return ({int(d) for d in (physical_outage_districts or ())} | {int(d) for d in (shed_districts or ())}
            | {int(d) for d in (relay_isolated_districts or ())})


def _evcar_v19_powered_at(scenario_config: dict, district: int, absolute_h: float) -> bool:
    """Whether a district has power at a future time, from the outage end time the system knows (section 71, 223).
    Load shedding and relay events are short and have no announced end: they count as powered later."""
    outage = scenario_config.get('outage') or {}
    if not bool(outage.get('enabled', False)) or int(district) not in {int(d) for d in outage.get('outage_districts', [])}:
        return True
    onset = (int(outage.get('injection_day', 1)) - 1) * 24.0 + float(outage.get('outage_start_hour', 0.0))
    end = onset + float(outage.get('outage_duration_h', 0.0))
    return not (onset - 1e-9 <= float(absolute_h) < end - 1e-9)


def _evcar_v19_leg_hours(origin: dict, destination: dict, distance_lookup, travel_time_lookup) -> float:
    planned = origin.get('leg_travel_time_h_to_next')
    if planned is not None:
        return max(0.0, float(planned))
    if int(origin['node']) == int(destination['node']):
        return 0.0
    found = _lookup_symmetric(travel_time_lookup, int(origin['node']), int(destination['node']))
    if found is not None:
        return max(0.0, float(found))
    km = _planned_leg_distance_km(origin, destination, distance_lookup) or 0.0
    return float(km) / 30.0


def _evcar_v19_plan_km(stops: list, a: int, b: int, distance_lookup) -> float | None:
    """Planned distance along the plan legs from stop a to stop b (b > a); None when a leg has no distance."""
    km = 0.0
    for i in range(int(a), int(b)):
        leg = _planned_leg_distance_km(stops[i], stops[i + 1], distance_lookup)
        if leg is None:
            return None
        km += float(leg)
    return km


def _evcar_v19_tomorrow_plan(scenario_config: dict, agent, day: int, using_population_daily_plan: bool):
    """V19B (author comment 173): tomorrow's day plan as the system knows it, with no random draw from any stream the
    simulation uses: a population plan repeats every day; a synthetic plan is generated with the same draws and the
    same seed as the previous evening's look-ahead (_gf22_sample_synthetic_day on the next day's own seed). Returns
    (stops, first departure h in the day) or None when the run does not store the calendar or the run ends today."""
    if using_population_daily_plan:
        stops = _population_daily_plan_stops(agent, scenario_config)
        if not stops:
            return None
        return stops, float(stops[0].get("departure_time_h", 0.0) or 0.0)
    day_types = scenario_config.get("_gf22_day_types")
    seed = scenario_config.get("_gf22_seed")
    if day_types is None or seed is None or int(day) >= len(day_types):
        return None
    nxt = int(day) + 1
    chain_type, start_h, _n = _gf22_sample_synthetic_day(agent, nxt, str(day_types[nxt - 1]), scenario_config,
                                                         _gf22_agent_day_rng(int(seed), nxt, int(agent.agent_id)))
    return _labels_to_stop_dicts(_chain_to_stops(chain_type), agent), float(start_h)


def _evcar_v19_private_later(*, scenario_config: dict, agent, day: int, now_abs: float, parking_h: float, stops: list,
                         cur_index: int, distance_lookup, travel_time_lookup, using_population_daily_plan: bool) -> dict:
    """"Private later" (spec 3.2; information list spec 4 items 2 to 5): a registered home charger at a later home
    stop of today's plan, or a registered work charger at the car's next work stop, that the car reaches with the safety
    reserve (class floor + safety margin, the existing home arrival floor) and that has power at the car's arrival (the
    outage end time is known to the system). The arrival is the earliest possible one: now + the rest of this stay +
    the drives of the plan legs (stays at intermediate stops are unknown and not added).
    V19B (author comment 173, switch ra.private_later_tomorrow_work, default true): the next work stop is the first
    work stop later today, or, when none is left today, the first work stop of TOMORROW's plan; the reach counts the
    rest of today's plan legs and tomorrow's legs up to work (no overnight charge assumed), and the arrival is
    tomorrow's first departure plus those legs (a population plan: its work arrival time). Switch off: the V19 rule
    (a work charger only at the next stop)."""
    from evcn.recovery import evcar_v19 as _v19
    cfg = scenario_config['charging_parameters']
    floor = float(agent.soc_floor_percent) + 100.0 * float(cfg.get('safety_margin_fraction_of_battery', 0.10))
    per_km_pp = 100.0 * (float(agent.energy_consumption_kwh_100km) / 100.0) / max(float(agent.battery_capacity_kwh), 1e-9)
    out = {'home_later': False, 'work_later': False, 'home_arrival_abs_h': None, 'work_arrival_abs_h': None,
           'home_powered_from_abs_h': None, 'work_powered_from_abs_h': None, 'work_later_day': None}
    soc = float(agent.current_soc_percent)
    cur = int(cur_index)
    if not (0 <= cur < len(stops)):
        return out
    base = float(now_abs) + max(0.0, float(parking_h))
    if bool(agent.has_home_charging):
        home_index = next((i for i in range(cur + 1, len(stops)) if str(stops[i].get('label')) == 'H'), None)
        km = None if home_index is None else _distance_to_next_home_km(stops, cur, distance_lookup)
        if km is not None and soc - per_km_pp * float(km) >= floor - 1e-9:
            arrival = base + sum(_evcar_v19_leg_hours(stops[i], stops[i + 1], distance_lookup, travel_time_lookup)
                                 for i in range(cur, home_index))
            if using_population_daily_plan and stops[home_index].get('arrival_time_h') is not None:
                arrival = max(arrival, (int(day) - 1) * 24.0 + float(stops[home_index]['arrival_time_h']))
            out['home_arrival_abs_h'] = float(arrival)
            out['home_later'] = _evcar_v19_powered_at(scenario_config, int(agent.home_district), arrival)
            out['home_powered_from_abs_h'] = _evcar_v19_power_from(scenario_config, int(agent.home_district), arrival)
    if not (bool(agent.has_work_charging) and agent.work_district is not None):
        return out
    tomorrow_rule = bool(_v19.settings(scenario_config, 'ra').get('private_later_tomorrow_work', True))
    if tomorrow_rule:
        w_idx = next((i for i in range(cur + 1, len(stops)) if str(stops[i].get('label')) == 'W'), None)
    else:
        w_idx = cur + 1 if (cur + 1 < len(stops) and str(stops[cur + 1].get('label')) == 'W') else None
    km = arrival = None
    dwell_ok = True
    if w_idx is not None:
        km = _evcar_v19_plan_km(stops, cur, w_idx, distance_lookup)
        arrival = base + sum(_evcar_v19_leg_hours(stops[i], stops[i + 1], distance_lookup, travel_time_lookup)
                             for i in range(cur, w_idx))
        work = stops[w_idx]
        if using_population_daily_plan and work.get('arrival_time_h') is not None and work.get('departure_time_h') is not None:
            arrival = max(arrival, (int(day) - 1) * 24.0 + float(work['arrival_time_h']))
            dwell_ok = (float(work['departure_time_h']) - float(work['arrival_time_h'])
                        >= float(cfg.get('work_min_parking_h', 0.0)) - 1e-9)
        day_tag = 'today'
    elif tomorrow_rule:
        plan = _evcar_v19_tomorrow_plan(scenario_config, agent, int(day), bool(using_population_daily_plan))
        if plan is None:
            return out
        t_stops, t_start_h = plan
        w2 = next((i for i in range(1, len(t_stops)) if str(t_stops[i].get('label')) == 'W'), None)
        if w2 is None:
            return out
        km_today = _evcar_v19_plan_km(stops, cur, len(stops) - 1, distance_lookup)
        km_tomorrow = _evcar_v19_plan_km(t_stops, 0, w2, distance_lookup)
        if km_today is None or km_tomorrow is None:
            return out
        link = 0.0
        if int(stops[-1]['node']) != int(t_stops[0]['node']):
            found = _lookup_symmetric(distance_lookup, int(stops[-1]['node']), int(t_stops[0]['node']))
            link = 0.0 if found is None else float(found)
        km = float(km_today) + float(link) + float(km_tomorrow)
        nxt_offset = int(day) * 24.0
        arrival = nxt_offset + float(t_start_h) + sum(
            _evcar_v19_leg_hours(t_stops[i], t_stops[i + 1], distance_lookup, travel_time_lookup) for i in range(0, w2))
        work = t_stops[w2]
        if using_population_daily_plan and work.get('arrival_time_h') is not None and work.get('departure_time_h') is not None:
            arrival = max(arrival, nxt_offset + float(work['arrival_time_h']))
            dwell_ok = (float(work['departure_time_h']) - float(work['arrival_time_h'])
                        >= float(cfg.get('work_min_parking_h', 0.0)) - 1e-9)
        arrival = max(float(arrival), base)
        day_tag = 'tomorrow'
    else:
        return out
    if km is not None and soc - per_km_pp * float(km) >= floor - 1e-9:
        out['work_arrival_abs_h'] = float(arrival)
        out['work_later'] = bool(dwell_ok and _evcar_v19_powered_at(scenario_config, int(agent.work_district), arrival))
        out['work_powered_from_abs_h'] = _evcar_v19_power_from(scenario_config, int(agent.work_district), arrival)
        out['work_later_day'] = day_tag
    return out


def _evcar_v19_power_from(scenario_config: dict, district: int, arrival_abs_h: float) -> float:
    """The time from which the car can use its charger in that district (for the app's reason text)."""
    outage = scenario_config.get('outage') or {}
    if _evcar_v19_powered_at(scenario_config, district, arrival_abs_h):
        return float(arrival_abs_h)
    onset = (int(outage.get('injection_day', 1)) - 1) * 24.0 + float(outage.get('outage_start_hour', 0.0))
    return float(onset + float(outage.get('outage_duration_h', 0.0)))


def _evcar_v19_request_context(*, scenario_config: dict, agent, day: int, decision: dict, parking_h: float, stops: list,
                           cur_index: int, distance_lookup, travel_time_lookup, using_population_daily_plan: bool,
                           next_trip_distance_km: float) -> dict:
    """Group (U1 to U8) and the private later facts of one public charging request (spec 3.2 and 4)."""
    from evcn.recovery import evcar_v19 as _v19
    from evcn.recovery.interface import soc_class_for_percent
    rt = scenario_config['_causal_runtime']
    evcar_cfg = scenario_config.get('evcar') or {}
    soc_class = soc_class_for_percent(float(agent.current_soc_percent), evcar_cfg.get('soc_boundaries') or (20.0, 40.0, 70.0))
    must = str(decision.get('layer', '')) == 'L0_safety'
    private = _evcar_v19_private_later(scenario_config=scenario_config, agent=agent, day=int(day), now_abs=float(rt.now),
                                   parking_h=float(parking_h), stops=stops, cur_index=int(cur_index),
                                   distance_lookup=distance_lookup, travel_time_lookup=travel_time_lookup,
                                   using_population_daily_plan=bool(using_population_daily_plan))
    private_later = bool(private['home_later'] or private['work_later'])
    cfg = scenario_config['charging_parameters']
    trip_pp = 100.0 * (float(agent.energy_consumption_kwh_100km) / 100.0) * max(0.0, float(next_trip_distance_km)) \
        / max(float(agent.battery_capacity_kwh), 1e-9)
    need = _v19.need_soc_next_stop(soc_floor_percent=float(agent.soc_floor_percent), trip_energy_pp=trip_pp,
                                   safety_margin_fraction=float(cfg.get('safety_margin_fraction_of_battery', 0.10)),
                                   safety_alpha=float(cfg.get('safety_alpha', 0.90)))
    out = {'group': _v19.ra_group(must_charge=must, soc_class=soc_class, private_later=private_later),
           'soc_class': soc_class, 'must_charge': must, 'private_later': private_later, 'private': private,
           'need_soc_next_stop': float(need), 'decision_abs_h': float(rt.now)}
    if _v19.v21d_any_on(scenario_config):
        # V21E (M6r): the remaining dwell of this request, for the attainable energy forecast (no behaviour)
        out['evcar_v21d_parking_h'] = float(parking_h)
    if _v19.v21n_on(scenario_config, 'm13a'):
        # V21N M13a: SoC (pp) of the planned trips to the next planned daytime charging opportunity (no behaviour)
        _ns = _evcar_v21h_m7_need_soc(scenario_config=scenario_config, agent=agent, day=int(day), now_abs=float(rt.now),
                                  parking_h=float(parking_h), stops=stops, cur_index=int(cur_index),
                                  distance_lookup=distance_lookup, travel_time_lookup=travel_time_lookup,
                                  using_population_daily_plan=bool(using_population_daily_plan))
        _fl = float(agent.soc_floor_percent) + 100.0 * float(scenario_config['charging_parameters'].get('safety_margin_fraction_of_battery', 0.10))
        out['evcar_v21n_trip_soc'] = None if _ns is None else max(0.0, float(_ns) - _fl) / max(1e-9, _evcar_v21i_m7_mult(scenario_config))
    if _v19.v21m_on(scenario_config):
        # V21M M12: planned km of the rest of today's plan legs (planned information; no behaviour)
        _c12 = int(cur_index)
        out['evcar_v21m_rest_km'] = (_evcar_v19_plan_km(stops, _c12, len(stops) - 1, distance_lookup)
                                 if 0 <= _c12 < len(stops) - 1 else 0.0)
    if (_v19.v21h_on(scenario_config, 'm7_need_floor') or _v19.v21i_on(scenario_config, 'm7') or _v19.v21j_on(scenario_config, 'a1')) and not bool(agent.has_home_charging):
        out['evcar_v21h_m7_need_soc'] = _evcar_v21h_m7_need_soc(
            scenario_config=scenario_config, agent=agent, day=int(day), now_abs=float(rt.now), parking_h=float(parking_h),
            stops=stops, cur_index=int(cur_index), distance_lookup=distance_lookup, travel_time_lookup=travel_time_lookup,
            using_population_daily_plan=bool(using_population_daily_plan))
    return out


def _evcar_v21i_m7_mult(scenario_config: dict) -> float:
    """V21I: the M7 trip energy multiplier (1.0 under v21h M7)."""
    from evcn.recovery import evcar_v19 as _v19
    if _v19.v21j_on(scenario_config, 'a1') and _v19.v21_phase(scenario_config, float(scenario_config['_causal_runtime'].now)) == 'post':
        return float(_v19.v21j_settings(scenario_config, 'a1')['mult'])
    if _v19.v21i_on(scenario_config, 'm7'):
        return float(_v19.v21i_settings(scenario_config, 'm7')['mult'])
    return 1.0


def _evcar_v21h_m7_need_soc(*, scenario_config: dict, agent, day: int, now_abs: float, parking_h: float, stops: list,
                        cur_index: int, distance_lookup, travel_time_lookup, using_population_daily_plan: bool):
    """V21H M7: SoC (%) needed for the planned trips from this stop to the next planned daytime public charging
    opportunity (a later non home stop whose planned arrival hour is in [8, 18), today or in tomorrow's plan), plus the
    existing reserve (SoC floor + safety margin). Planned information only (today's plan legs, tomorrow's plan as in
    _evcar_v19_private_later); None when the plan gives no distance."""
    cfg = scenario_config['charging_parameters']
    floor = float(agent.soc_floor_percent) + 100.0 * float(cfg.get('safety_margin_fraction_of_battery', 0.10))
    per_km_pp = 100.0 * (float(agent.energy_consumption_kwh_100km) / 100.0) / max(float(agent.battery_capacity_kwh), 1e-9)
    cur = int(cur_index)
    if not (0 <= cur < len(stops)):
        return None
    t = float(now_abs) + max(0.0, float(parking_h))
    for i in range(cur + 1, len(stops)):
        t += _evcar_v19_leg_hours(stops[i - 1], stops[i], distance_lookup, travel_time_lookup)
        if str(stops[i].get('label')) != 'H' and 8.0 <= (t % 24.0) < 18.0:
            km = _evcar_v19_plan_km(stops, cur, i, distance_lookup)
            return None if km is None else floor + _evcar_v21i_m7_mult(scenario_config) * per_km_pp * float(km)
    km_today = _evcar_v19_plan_km(stops, cur, len(stops) - 1, distance_lookup)
    plan = _evcar_v19_tomorrow_plan(scenario_config, agent, int(day), bool(using_population_daily_plan))
    if km_today is None:
        return None
    if plan is None:
        return floor + _evcar_v21i_m7_mult(scenario_config) * per_km_pp * float(km_today)
    t_stops, t_start_h = plan
    link = 0.0
    if t_stops and int(stops[-1]['node']) != int(t_stops[0]['node']):
        found = _lookup_symmetric(distance_lookup, int(stops[-1]['node']), int(t_stops[0]['node']))
        link = 0.0 if found is None else float(found)
    tt = float(t_start_h)
    j = None
    for k in range(1, len(t_stops)):
        tt += _evcar_v19_leg_hours(t_stops[k - 1], t_stops[k], distance_lookup, travel_time_lookup)
        if str(t_stops[k].get('label')) != 'H' and 8.0 <= (tt % 24.0) < 18.0:
            j = k
            break
    if j is None:
        j = next((k for k in range(1, len(t_stops)) if str(t_stops[k].get('label')) != 'H'), len(t_stops) - 1)
    km_t = _evcar_v19_plan_km(t_stops, 0, j, distance_lookup) if j > 0 else 0.0
    if km_t is None:
        return None
    return floor + _evcar_v21i_m7_mult(scenario_config) * per_km_pp * (float(km_today) + link + float(km_t))


def _evcar_v19_layer1_view(scenario_config: dict, agent, origin_node: int, travel_time_lookup):
    """The layer 1 view of the asking car when the layer 1 registry exists (layer 1 on, EVCAR enabled), else None."""
    from evcn.recovery import evcar_v19 as _v19
    rt = scenario_config['_causal_runtime']
    if getattr(rt, 'evcar_v19_en_route', None) is None or not _v19.on(scenario_config, 'layer1'):
        return None
    return _EVCAR_V19Layer1(scenario_config, agent, int(origin_node), travel_time_lookup)


def _evcar_v19_district_free(scenario_config: dict, station_inventory_by_node, station_queues, dark: set[int],
                         layer1=None) -> dict:
    """Free chargers per lit district at the decision (the reserve's 'free chargers').
    V19B (checker R16 b): sessions in service below the chargers, minus ONLY the cars that reach the building BEFORE
    this car (the layer 1 view of the asking car, consistent with layer 1); without a layer 1 view: free now. The RA
    list and the DA of one request read the same number."""
    free = {d: 0 for d in range(1, 7)}
    for rows in station_inventory_by_node.values():
        for station in rows:
            district = int(station.get('district_id', -1))
            if district not in free or district in dark:
                continue
            queue = station_queues.get(int(station['station_id']))
            if queue is None:
                continue
            if layer1 is not None:
                free[district] += int(layer1.visible_free(station, station_queues))
            else:
                free[district] += max(0, max(1, int(station['num_chargers'])) - int(getattr(queue, 'current_active_count', 0)))
    return free


def _evcar_v19_reserve(scenario_config: dict, group: str, district: int, now_abs: float) -> tuple[float, dict]:
    """The group's reserve in one district (spec 3.3), V19B (checker R16 a): the expected requests of ALL groups above
    it in the next 30 min as ONE combined count, the higher of (i) the normal history statistic (p50 or p95) of that
    combined count (district, day type, half hour) and (ii) the live combined count of the last 30 min; scaled by the
    method's strictness hook (point 9; default 1.0). U1 and U2: 0. Not a sum of per group values."""
    from evcn.recovery import evcar_v19 as _v19
    settings = _v19.settings(scenario_config, 'ra')
    calendar = _v19.calendar_from_config(scenario_config)
    day_type = _v19.day_type_of(now_abs, calendar)
    half_hour = int(math.floor((float(now_abs) % 24.0) / 0.5 + 1e-9))
    history_above = _v19.history_above_counts(scenario_config.get('_evcar_v19_normal_lines'),
                                              settings['reserve_history_statistic'], int(district), day_type, half_hour)
    live: dict[str, float] = {}
    log = getattr(scenario_config['_causal_runtime'], 'evcar_v19_request_log', None) or []
    lo = float(now_abs) - 0.5
    for t, d, g in reversed(log):
        if t < lo - 1e-9:
            break
        if int(d) == int(district) and t < float(now_abs) - 1e-12:
            live[g] = live.get(g, 0.0) + 1.0
    hist_above = float(history_above.get(str(group), 0.0))
    live_above = _v19.live_above_count(live, str(group))
    strict = _v19.reserve_strictness((scenario_config.get('evcar') or {}).get('controller_id'), group, int(district),
                                     {'now_abs_h': float(now_abs), 'history_above': hist_above,
                                      'live_above': live_above, 'live_by_group': dict(live)})
    _rel_step, _rel_f = _evcar_v19c_release_factor(scenario_config)
    if _rel_step > 0:
        # V19C item 3: the RA reserve strictness = f x its normal value during the gradual switch off
        strict = float(strict) * float(_rel_f)
        _evcar_v19_count(scenario_config, 'v19c_release_reserve_scaled')
    reserve = _v19.combined_reserve(str(group), history_above=hist_above, live_above=live_above, strictness=strict)
    detail = {'history_above': hist_above, 'live_above': live_above, 'strictness': strict,
              'day_type': day_type, 'half_hour': half_hour}
    if _rel_step > 0:
        detail.update(release_step=_rel_step, release_factor=_rel_f)
    return reserve, detail


def _evcar_v19d_log_managed(scenario_config: dict, now_abs: float, soc_class: str, district=False) -> None:
    """V19D: the managed RA decisions of the last hour (time, SoC class), the Rolling Horizon's expected extra
    redistributed arrivals. V19E (Rolling Horizon fix): with ``district`` given (an int, or None when the car had no
    reachable lit charger) the entry also carries the district of the car's nearest free charger in the V19C list
    before the opening (time, SoC class, district)."""
    state = scenario_config.get('_evcar_v19d_state')
    if state is None:
        return
    log = state['managed_log']
    if district is False:
        log.append((float(now_abs), str(soc_class)))
    else:
        log.append((float(now_abs), str(soc_class), (None if district is None else int(district))))
    while log and log[0][0] < float(now_abs) - 1.0 - 1e-9:
        log.pop(0)


def _evcar_v19d_openings(scenario_config: dict, controller_context: dict | None, dark: set[int], now_abs: float):
    """V19D (variant B): the openings of the six districts for the half hour bin of ``now_abs``, computed by the
    method once per bin (at the bin's first managed decision, from that decision's controller view) and cached. A dark
    district is always closed. Without a controller view (no EVCAR decision context) the fixed rule (opening 1) applies
    to that decision and nothing is cached. Returns (openings, source)."""
    import json as _json
    from evcn.recovery import evcar_v19 as _v19
    from evcn.recovery.v2.full.common import SOC_URGENCY
    state = scenario_config.get('_evcar_v19d_state')
    if state is None:
        state = scenario_config['_evcar_v19d_state'] = {'cache': {}, 'managed_log': [], 'records': []}
    k = int(math.floor(float(now_abs) / 0.5 + 1e-9))
    hit = state['cache'].get(k)
    if hit is not None:
        return {d: (0.0 if d in dark else float(o)) for d, o in hit.items()}, 'cache'
    if not controller_context or not isinstance(controller_context.get('per_district_state'), dict):
        _evcar_v19_count(scenario_config, 'v19d_opening_no_context')
        return {d: (0.0 if d in dark else 1.0) for d in range(1, 7)}, 'no_context_fixed_1'
    settings = _v19.v19d_settings(scenario_config, 'method_openings')
    evcar = scenario_config.get('evcar') or {}
    _recent_entries = [e for e in state['managed_log'] if float(now_abs) - 0.5 - 1e-9 <= e[0] < float(now_abs) - 1e-12]
    recent = [e[1] for e in _recent_entries]
    urgency = (sum(SOC_URGENCY.get(c, SOC_URGENCY['medium']) for c in recent) / len(recent)) if recent \
        else SOC_URGENCY['medium']
    _v19e_payload = None
    if _v19.v19e_on(scenario_config, 'openings_fixed'):
        # V19E (section 155): the normal relative stress of every lit district (last closed half hour against the
        # district's normal lines of the same day type) and the Rolling Horizon's expected extra arrivals per district
        _fx = _v19.v19e_settings(scenario_config, 'openings_fixed')
        _qos = ((scenario_config.get('_latest_closed_recovery_qos') or {}).get('districts') or {})
        _lines = (scenario_config.get('_evcar_v19_normal_lines') or {}).get('recovery_lines') or {}
        _dt = _v19.day_type_of(now_abs, _v19.calendar_from_config(scenario_config))
        _rel = {}
        for _d in range(1, 7):
            if _d in dark:
                continue
            _live = _qos.get(_d) if _d in _qos else _qos.get(str(_d))
            _line = ((_lines.get(str(_d)) or {}).get(_dt))
            _rel[_d] = _v19.district_relative_stress(_live, _line)
            if not _rel[_d]['has_live']:
                _evcar_v19_count(scenario_config, 'v19e_opening_no_live_value')
        _extra, _urg_sum = {}, {}
        for e in _recent_entries:
            if len(e) > 2 and e[2] is not None:
                _extra[int(e[2])] = _extra.get(int(e[2]), 0.0) + 1.0
                _urg_sum[int(e[2])] = _urg_sum.get(int(e[2]), 0.0) + SOC_URGENCY.get(e[1], SOC_URGENCY['medium'])
        _v19e_payload = {'settings': _fx, 'relative': _rel, 'extra_by_district': _extra,
                         'urgency_by_district': {d: _urg_sum[d] / _extra[d] for d in _extra},
                         'day_type': _dt}
    from evcn.recovery.evcar_v19d_openings import compute_openings
    openings, info = compute_openings(
        controller_id=str(evcar.get('controller_id')), evcar_cfg=evcar, context=controller_context, dark=set(dark),
        extra_arrivals_total=float(len(recent)), urgency=float(urgency), rh_soc_class=settings['rh_soc_class'],
        case_id=str(scenario_config.get('scenario_id') or scenario_config.get('location_key') or ''),
        day=int(math.floor(float(now_abs) / 24.0)) + 1, bin_idx=int(k % 48),
        decision_interval_minutes=int((scenario_config.get('simulation') or {}).get('time_step_minutes', 30)),
        **({'v19e': _v19e_payload} if _v19e_payload is not None else {}))
    state['cache'][k] = dict(openings)
    for d in range(1, 7):
        state['records'].append({'bin_start_h': k * 0.5, 'computed_at_h': float(now_abs), 'district_id': d,
                                 'opening': float(openings[d]), 'dark': d in dark,
                                 'controller_id': str(evcar.get('controller_id')),
                                 'context_soc_class': info.get('soc_class'), 'recent_managed_requests': len(recent),
                                 'urgency': float(urgency),
                                 'detail': _json.dumps(info['detail'].get(d), sort_keys=True, default=str)})
    _evcar_v19_count(scenario_config, 'v19d_opening_bins')
    return {d: float(o) for d, o in openings.items()}, 'computed'


def _evcar_v19_offline_station(*, agent, origin_node: int, graph, node_queue_view, station_inventory_by_node, station_queues,
                           station_end_times, now_h: float, dark: set[int], driver_allowed, failed_ids=(),
                           excluded_nodes=None, current_state_only: bool, scenario_config: dict):
    """Offline (spec 3.4, section 74): the existing candidate list of station_selection.py (every reachable station
    with power, by drive time; the driver's own search districts), first element; its building by the V15 rule; no
    layer 1 and no live availability. A car whose reserve reaches none takes any physically reachable charger
    (gridfix23 C), as today."""
    from evcn.charging.station_selection import reachable_station_nodes_by_travel_time
    view = {"current_soc_percent": float(agent.current_soc_percent), "battery_capacity_kwh": float(agent.battery_capacity_kwh),
            "energy_consumption_kwh_100km": float(agent.energy_consumption_kwh_100km)}
    failed = {int(s) for s in (failed_ids or ())}
    for node, _h, _km in reachable_station_nodes_by_travel_time(
            agent=view, current_node=int(origin_node), graph=graph, station_queues=node_queue_view,
            outage_districts=set(dark), excluded_nodes=(set(excluded_nodes) if excluded_nodes else None),
            allowed_districts=driver_allowed):
        station = _choose_station_on_node(selected_node=int(node), station_inventory_by_node=station_inventory_by_node,
                                          station_queues=station_queues, station_end_times=station_end_times,
                                          current_time_h=float(now_h), excluded_station_ids=failed, agent=agent,
                                          current_state_only=current_state_only, free_charger_rule=False)
        if station is not None:
            return station
    if float(agent.current_soc_percent) > 1e-9:
        node = _gf23_reachable_station_node(agent, scenario_config, int(origin_node), station_inventory_by_node, set(dark),
                                            (set(excluded_nodes) if excluded_nodes else None), driver_allowed,
                                            failed or None)
        if node is not None:
            return _choose_station_on_node(selected_node=int(node), station_inventory_by_node=station_inventory_by_node,
                                           station_queues=station_queues, station_end_times=station_end_times,
                                           current_time_h=float(now_h), excluded_station_ids=failed, agent=agent,
                                           current_state_only=current_state_only, free_charger_rule=False)
    return None


def _evcar_v19_ra_decide(*, scenario_config: dict, agent, day: int, req: dict, origin_node: int, origin_district: int,
                     own_station, graph, node_queue_view, station_inventory_by_node, station_queues, station_end_times,
                     now_h: float, dark: set[int], driver_allowed, distance_lookup, travel_time_lookup,
                     current_state_only: bool, failed_ids=(), excluded_nodes=None, home_rule_inputs: dict | None = None,
                     retry_index: int = 0, controller_context: dict | None = None) -> dict:
    """The Redistribution Agent for one public request (spec 3, section 88), a fresh decision at every attempt.

    Order (spec 13): layer 1 hides chargers another car reaches first; the RA decides whether the car is managed
    (5.1 B: it stands in a district without power, or no free charger at any lit station within the crowded drive) and
    which chargers it sees (reachable with the safety margin, lit, not hidden, inside its group's district reserve);
    the driver picks the nearest one shown. An empty list (never for U1) carries a reason; the driver's own home later
    rule (power at the arrival time) or its work analogue then decides; otherwise the driver goes offline."""
    from evcn.recovery import evcar_v19 as _v19
    from evcn.charging.station_selection import reachable_station_nodes_by_travel_time
    settings = _v19.settings(scenario_config, 'ra')
    rt = scenario_config['_causal_runtime']
    now_abs = float(rt.now)
    group = str(req['group'])
    layer1 = _EVCAR_V19Layer1(scenario_config, agent, int(origin_node), travel_time_lookup) \
        if getattr(rt, 'evcar_v19_en_route', None) is not None and _v19.on(scenario_config, 'layer1') else None
    failed = {int(s) for s in (failed_ids or ())}
    scenario_config.pop('_evcar_v19c_pending_hold', None)  # V19C item 2: a fresh decision replaces any earlier one

    def _free(station) -> int:
        if layer1 is not None:
            return layer1.visible_free(station, station_queues)
        queue = station_queues.get(int(station['station_id']))
        return 0 if queue is None else max(0, max(1, int(station['num_chargers'])) - int(getattr(queue, 'current_active_count', 0)))

    def _out_h(station) -> float:
        if layer1 is not None:
            return layer1.out_h(station)
        if int(station['node']) == int(origin_node):
            return 0.0
        return float(_lookup_symmetric(travel_time_lookup, int(origin_node), int(station['node'])) or 0.0)

    view = {"current_soc_percent": float(agent.current_soc_percent), "battery_capacity_kwh": float(agent.battery_capacity_kwh),
            "energy_consumption_kwh_100km": float(agent.energy_consumption_kwh_100km)}
    candidates = []  # reachable (safety margin), lit, compatible buildings with their free chargers seen by this car
    for node, _h, _km in reachable_station_nodes_by_travel_time(
            agent=view, current_node=int(origin_node), graph=graph, station_queues=node_queue_view,
            outage_districts=set(dark), excluded_nodes=(set(excluded_nodes) if excluded_nodes else None),
            allowed_districts=None):
        for station in station_inventory_by_node.get(int(node), []):
            if int(station['station_id']) in failed or int(station.get('district_id', -1)) in dark:
                continue
            if not station_is_eligible(agent, station):
                continue
            candidates.append((_out_h(station), int(station['station_id']), station, _free(station)))
    candidates.sort(key=lambda row: (row[0], row[1]))
    _m11 = _v19.v21l_blocked_district(scenario_config, now_abs)
    if _m11 is not None:
        # V21L M11: no redirect INTO the blocked district (the car's own district excepted)
        _own11 = int(own_station.get('district_id', origin_district)) if own_station is not None else int(origin_district)
        if _own11 != _m11:
            _n11 = len(candidates)
            candidates = [row for row in candidates if int(row[2].get('district_id', -1)) != _m11]
            if len(candidates) != _n11:
                _evcar_v19_count(scenario_config, 'evcar_v21l_m11_lists_cut')
    crowded_h = float(settings['crowded_drive_min']) / 60.0
    is_dark = int(origin_district) in dark
    # V19B (checker R9): crowded = folder 104 definition (ii), the basis of the 5 min rule (section 83): the
    # drive to a station on the car's own node counts as 0 min (other nodes: the network drive the engine executes);
    # crowded only when at least one lit station lies within the limit and none of the lit stations within the limit
    # has a free charger at the decision (ra.crowded_free_view: 'free_now' as folder 104, or 'layer1').
    near_lit = []
    for _rows in station_inventory_by_node.values():
        for station in _rows:
            if int(station.get('district_id', -1)) in dark:
                continue
            if int(station['node']) == int(origin_node):
                drive_h = 0.0
            elif layer1 is not None:
                drive_h = float(layer1.out_h(station))
            else:
                found = _lookup_symmetric(travel_time_lookup, int(origin_node), int(station['node']))
                drive_h = float('inf') if found is None else float(found)
            if drive_h <= crowded_h + 1e-9:
                near_lit.append(station)

    def _free_now(station) -> int:
        queue = station_queues.get(int(station['station_id']))
        return 0 if queue is None else max(0, max(1, int(station['num_chargers'])) - int(getattr(queue, 'current_active_count', 0)))

    _crowded_free = _free_now if settings['crowded_free_view'] == 'free_now' else _free
    is_crowded = bool(near_lit) and not any(_crowded_free(st) > 0 for st in near_lit)
    scope = settings['scope']
    if _v19.v20_on(scenario_config, 'ra_full_scope_after_restoration') and _v19.v20_post_restoration(scenario_config, now_abs):
        # V20 S2 (folder 169, experimental): from restoration until switch off the RA manages every public request
        # (scope C semantics); every lit district, the restored one included, is a candidate under the existing filters
        scope = 'C'
        _evcar_v19_count(scenario_config, 'evcar_v20_s2_scope_c_decisions')
    managed = bool(scope == 'C' or is_dark or (scope == 'B' and is_crowded))
    info = {'evcar_v19_group': group, 'evcar_v19_managed': managed,
            'evcar_v19_reason_managed': ('dark' if is_dark else 'crowded' if is_crowded else 'scope_C' if scope == 'C' else 'not_managed'),
            'evcar_v19_scope': scope, 'evcar_v19_chargers_shown': None, 'evcar_v19_free_chargers_shown': None,
            'evcar_v19_empty_list': False, 'evcar_v19_empty_reason': None, 'evcar_v19_offline': False, 'evcar_v19_u1_fallback': False,
            'evcar_v19_sent_to_home_or_work': False, 'evcar_v19_ra_sent': False, 'evcar_v19_retry_index': int(retry_index),
            'evcar_v19_own_station_id': None if own_station is None else int(own_station['station_id']),
            'evcar_v19_crowded_lit_within': len(near_lit),
            'station': None}
    if _v19.v21n_on(scenario_config, 'm13b'):
        _m13b = _evcar_v21n_m13b_offer(scenario_config=scenario_config, agent=agent, req=req, info=info,
                                   origin_district=int(origin_district), own_station=own_station, candidates=candidates,
                                   dark=dark, layer1=layer1, station_inventory_by_node=station_inventory_by_node,
                                   station_queues=station_queues, now_abs=now_abs, group=group, out_h=_out_h)
        if _m13b is not None:
            return _m13b
    if _v19.v21q_on(scenario_config, 'm17'):
        # V21Q M17 (folder 182 test batch): first morning spread; None = the rules below follow unchanged
        _m17 = _evcar_v21q_m17_offer(scenario_config=scenario_config, agent=agent, req=req, info=info,
                                 origin_district=int(origin_district), own_station=own_station, candidates=candidates,
                                 dark=dark, layer1=layer1, station_inventory_by_node=station_inventory_by_node,
                                 station_queues=station_queues, now_abs=now_abs, group=group, out_h=_out_h)
        if _m17 is not None:
            return _m17
    _m10_closed = None
    if _v19.v21k_on(scenario_config) and _v19.v21_phase(scenario_config, now_abs) == 'post':
        _m10_closed = _evcar_v21k_closed(scenario_config, dark, now_abs)
        _m10 = _evcar_v21k_m10_offer(scenario_config=scenario_config, agent=agent, req=req, info=info,
                                 origin_district=int(origin_district), own_station=own_station, candidates=candidates,
                                 dark=dark, layer1=layer1, station_inventory_by_node=station_inventory_by_node,
                                 station_queues=station_queues, now_abs=now_abs, group=group, out_h=_out_h,
                                 closed=_m10_closed)
        if _m10 is not None:
            return _m10
    if _v19.v21d_any_on(scenario_config) or _v19.v21i_on(scenario_config, 'm9') or _v19.v21j_on(scenario_config, 'a3'):
        # V21E M6r ( v19 section 4): conditional restored shortlist for the outage cut decision cohort; None =
        # no shortlist, the next rule (M6 if on) or the base RA decision follows unchanged
        _a3 = _evcar_v21j_a3_offer(scenario_config=scenario_config, agent=agent, req=req, info=info,
                               origin_node=int(origin_node), own_station=own_station, candidates=candidates, dark=dark,
                               layer1=layer1, station_inventory_by_node=station_inventory_by_node,
                               station_queues=station_queues, now_abs=now_abs, group=group,
                               distance_lookup=distance_lookup, travel_time_lookup=travel_time_lookup, free_fn=_free)
        if _a3 is not None:
            return _a3
        _m9 = _evcar_v21i_m9_offer(scenario_config=scenario_config, agent=agent, req=req, info=info,
                               origin_district=int(origin_district), own_station=own_station, candidates=candidates,
                               dark=dark, layer1=layer1, station_inventory_by_node=station_inventory_by_node,
                               station_queues=station_queues, now_abs=now_abs, group=group, out_h=_out_h)
        if _m9 is not None:
            return _m9
        _m6r = _evcar_v21e_m6r_offer(scenario_config=scenario_config, agent=agent, req=req, info=info,
                                 origin_node=int(origin_node), own_station=own_station, candidates=candidates,
                                 dark=dark, layer1=layer1, station_inventory_by_node=station_inventory_by_node,
                                 station_queues=station_queues, now_abs=now_abs, group=group,
                                 distance_lookup=distance_lookup, travel_time_lookup=travel_time_lookup,
                                 controller_context=controller_context)
        if _m6r is not None:
            return _m6r
        # V21D M6 (folder 175 solutions_v2): managed repayment routing after restoration; None = no offer, the base
        # RA decision below follows unchanged
        _m6 = _evcar_v21d_m6_offer(scenario_config=scenario_config, agent=agent, req=req, info=info,
                               origin_district=int(origin_district), own_station=own_station, candidates=candidates,
                               dark=dark, layer1=layer1, station_inventory_by_node=station_inventory_by_node,
                               station_queues=station_queues, now_abs=now_abs, group=group, out_h=_out_h)
        if _m6 is not None:
            return _m6
    if not managed:
        return info
    free_by_district = _evcar_v19_district_free(scenario_config, station_inventory_by_node, station_queues, dark,
                                            layer1=layer1)
    reserve_cache: dict[int, tuple[float, bool]] = {}
    openings = None
    if _v19.v19d_on(scenario_config, 'method_openings'):
        # V19D (variant B, sections 132 to 137): the method's opening of every lit district for this half hour bin
        openings, _op_source = _evcar_v19d_openings(scenario_config, controller_context, dark, now_abs)
        if _v19.v20_on(scenario_config, 'post_restoration_opening') and _v19.v20_post_restoration(scenario_config, now_abs):
            # V20 S3 (folder 169, experimental): after restoration the RA uses one fixed opening for every lit
            # district instead of the method's openings (the method's openings are still computed and logged)
            _v20_op = float(_v19.v20_settings(scenario_config, 'post_restoration_opening')['opening'])
            openings = {d: (0.0 if d in dark else _v20_op) for d in range(1, 7)}
            _op_source = f"evcar_v20_post_restoration_{_v20_op:g}"
            _evcar_v19_count(scenario_config, 'evcar_v20_s3_opening_decisions')
        _op_settings = _v19.v19d_settings(scenario_config, 'method_openings')
        _v19e_rh_log = (_v19.v19e_on(scenario_config, 'openings_fixed')
                        and _v19.v19e_settings(scenario_config, 'openings_fixed')['rolling_horizon'])
        if not _v19e_rh_log:
            _evcar_v19d_log_managed(scenario_config, now_abs, str(req.get('soc_class', 'medium')))
        base_open: dict[int, bool] = {}

    def _open(district: int) -> bool:
        if district not in reserve_cache:
            reserve, _detail = _evcar_v19_reserve(scenario_config, group, district, now_abs)
            # V19B: U1 and U2 may always take the last free charger
            reserve_cache[district] = (reserve, _v19.district_open_for(group, free_by_district.get(district, 0), reserve))
            if openings is not None:
                # V19D: room = floor((free - reserve) x opening) >= 1; opening 1 = the V19C predicate; U1 exempt
                base_open[district] = reserve_cache[district][1]
                reserve_cache[district] = (reserve, _v19.district_open_with_opening(
                    group, free_by_district.get(district, 0), reserve, float(openings.get(district, 0.0)),
                    u1_exempt=bool(_op_settings['u1_exempt'])))
        return reserve_cache[district][1]

    shown = [row for row in candidates if row[3] > 0 and _open(int(row[2].get('district_id', -1)))]
    if openings is not None:
        _base_rows = [row for row in candidates if row[3] > 0 and base_open.get(int(row[2].get('district_id', -1)), False)]
        if _v19e_rh_log:
            # V19E (Rolling Horizon fix): the car's expected landing district = its nearest free charger in the
            # V19C list before the opening (else its nearest reachable lit charger; None when it has none)
            _land = (int(_base_rows[0][2].get('district_id', -1)) if _base_rows
                     else int(candidates[0][2].get('district_id', -1)) if candidates else None)
            _evcar_v19d_log_managed(scenario_config, now_abs, str(req.get('soc_class', 'medium')), district=_land)
        _cut = len(_base_rows) - len(shown)
        info['evcar_v19_opening'] = ';'.join(f"{d}:{float(openings[d]):.1f}" for d in sorted(openings) if d not in dark)
        info['evcar_v19_room'] = ';'.join(
            f"{d}:{_v19.opening_room(free_by_district.get(d, 0), reserve_cache[d][0], float(openings.get(d, 0.0)))}"
            for d in sorted(reserve_cache))
        info['evcar_v19d_opening_source'] = _op_source
        info['evcar_v19d_opening_cut'] = int(_cut)
        info['evcar_v19d_opening_changed_choice'] = bool(_base_rows) and (not shown or int(shown[0][1]) != int(_base_rows[0][1]))
        _evcar_v19_count(scenario_config, 'v19d_opening_decisions')
        if _cut > 0:
            _evcar_v19_count(scenario_config, 'v19d_opening_cut_lists')
            _evcar_v19_count(scenario_config, 'v19d_opening_cut_stations', _cut)
        if info['evcar_v19d_opening_changed_choice']:
            _evcar_v19_count(scenario_config, 'v19d_opening_changed_choice')
        if _base_rows and not shown:
            _evcar_v19_count(scenario_config, 'v19d_opening_emptied_list')
    _rel_step, _rel_f = _evcar_v19c_release_factor(scenario_config)
    if _v19.v19c_on(scenario_config, 'gradual_release'):
        info['evcar_v19c_release_step'] = int(_rel_step)
        info['evcar_v19c_release_factor'] = float(_rel_f)
    if _v19.v19c_on(scenario_config, 'district_uf_limit'):
        # V19C item 5 (decision 318): no charger in a district whose live half hour UF is at or above factor x the
        # district's normal line (the recovery test's UF reference, same day type). U1 exempt.
        lim = _v19.v19c_settings(scenario_config, 'district_uf_limit')
        qos = ((scenario_config.get('_latest_closed_recovery_qos') or {}).get('districts') or {})
        lines = scenario_config.get('_evcar_v19_normal_lines') or {}
        day_type_now = _v19.day_type_of(now_abs, _v19.calendar_from_config(scenario_config))
        over: dict[int, bool] = {}
        no_live = False

        def _over(district: int) -> bool:
            nonlocal no_live
            if district not in over:
                row = qos.get(int(district)) or qos.get(str(int(district))) or {}
                uf_live = row.get('uf') if isinstance(row, dict) else None
                if uf_live is None:
                    no_live = True  # no live value (no closed half hour yet): not limited
                    over[district] = False
                else:
                    ref = float(lines['recovery_lines'][str(int(district))][day_type_now]['uf_p95_max'])
                    over[district] = _v19.district_uf_over_limit(uf_live, ref, float(lim['factor']))
            return over[district]

        if group == 'U1':
            info['evcar_v19c_limit_removed'] = 0
            info['evcar_v19c_limit_u1_exempt'] = True
            _evcar_v19_count(scenario_config, 'v19c_limit_u1_exempt_decisions')
        else:
            kept = [row for row in shown if not _over(int(row[2].get('district_id', -1)))]
            info['evcar_v19c_limit_removed'] = len(shown) - len(kept)
            info['evcar_v19c_limit_districts_over'] = ';'.join(str(d) for d in sorted(d for d, v in over.items() if v))
            if len(kept) != len(shown):
                _evcar_v19_count(scenario_config, 'v19c_limit_removed_stations', len(shown) - len(kept))
                _evcar_v19_count(scenario_config, 'v19c_limit_changed_list')
                if not kept or int(kept[0][1]) != int(shown[0][1]):
                    _evcar_v19_count(scenario_config, 'v19c_limit_changed_choice')
                    info['evcar_v19c_limit_changed_choice'] = True
            if no_live:
                _evcar_v19_count(scenario_config, 'v19c_limit_no_live_value')
            shown = kept
    if _v19.v19c_on(scenario_config, 'long_redirect_buffer'):
        # V19C item 1: a station more than min_drive_min away is shown only when its free
        # chargers now minus EVERY car already heading there leave at least spare_chargers extra free chargers
        buf = _v19.v19c_settings(scenario_config, 'long_redirect_buffer')
        long_h = float(buf['min_drive_min']) / 60.0
        kept = []
        long_seen = False
        for row in shown:
            if float(row[0]) <= long_h + 1e-9:
                kept.append(row)
                continue
            long_seen = True
            if layer1 is not None:
                free_now, heading = layer1.free_now_minus_all_en_route(row[2], station_queues)
            else:
                free_now, heading = _free_now(row[2]), 0
            if _v19.spare_buffer_ok(free_now=free_now, en_route_all=heading, spare_chargers=int(buf['spare_chargers'])):
                kept.append(row)
        info['evcar_v19c_buffer_removed'] = len(shown) - len(kept)
        if long_seen:
            _evcar_v19_count(scenario_config, 'v19c_buffer_decisions_long_redirect')
        if len(kept) != len(shown):
            _evcar_v19_count(scenario_config, 'v19c_buffer_removed_stations', len(shown) - len(kept))
            _evcar_v19_count(scenario_config, 'v19c_buffer_changed_list')
            if not kept or int(kept[0][1]) != int(shown[0][1]):
                _evcar_v19_count(scenario_config, 'v19c_buffer_changed_choice')
                info['evcar_v19c_buffer_changed_choice'] = True
        shown = kept
    if _v19.v21h_on(scenario_config, 'm8_ra_limit') and _v19.v21_phase(scenario_config, now_abs) == 'post':
        # V21H M8: after restoration no RA charger in ANOTHER lit, non restored district above its own normal line
        _qos8 = ((scenario_config.get('_latest_closed_recovery_qos') or {}).get('districts') or {})
        _lines8 = (scenario_config.get('_evcar_v19_normal_lines') or {}).get('recovery_lines') or {}
        _dt8 = _v19.day_type_of(now_abs, _v19.calendar_from_config(scenario_config))
        _rest8 = _v19.v21d_outage_districts(scenario_config)
        _own8 = int(own_station.get('district_id', origin_district)) if own_station is not None else int(origin_district)
        _above8 = set()
        for _d8 in range(1, 7):
            if _d8 == _own8 or _d8 in _rest8 or _d8 in dark:
                continue
            _l8 = _qos8.get(_d8) if _d8 in _qos8 else _qos8.get(str(_d8))
            _r8 = _v19.district_relative_stress(_l8, (_lines8.get(str(_d8)) or {}).get(_dt8))
            if _r8['has_live'] and float(_r8['excess']) > 1e-12:
                _above8.add(_d8)
        _kept8 = [row for row in shown if int(row[2].get('district_id', -1)) not in _above8]
        if len(_kept8) != len(shown):
            _evcar_v19_count(scenario_config, 'evcar_v21h_m8_lists_cut')
            _evcar_v19_count(scenario_config, 'evcar_v21h_m8_stations_removed', len(shown) - len(_kept8))
            if not _kept8 or int(_kept8[0][1]) != int(shown[0][1]):
                _evcar_v19_count(scenario_config, 'evcar_v21h_m8_changed_choice')
        shown = _kept8
    if _v19.v21i_on(scenario_config, 'm8') and _v19.v21_phase(scenario_config, now_abs) == 'post':
        _s8 = _v19.v21i_settings(scenario_config, 'm8')
        _rh8 = _v19.v20_restoration_h(scenario_config)
        if float(_s8['window_h']) <= 0.0 or float(now_abs) < float(_rh8) + float(_s8['window_h']) - 1e-9:
            shown = _evcar_v21i_m8_filter(scenario_config=scenario_config, shown=shown, own_station=own_station,
                                      origin_district=int(origin_district), dark=dark, now_abs=now_abs, group=group,
                                      openings=openings, free_by_district=free_by_district, reserve_cache=reserve_cache,
                                      settings=_s8)
    if _v19.v21j_on(scenario_config, 'b1') and _v19.v21_phase(scenario_config, now_abs) == 'post' \
            and not bool(agent.has_home_charging) \
            and str(int(agent.agent_id)) in ((getattr(scenario_config['_causal_runtime'], 'evcar_v21_state', None) or {}).get('capped') or {}):
        shown = _evcar_v21i_m8_filter(scenario_config=scenario_config, shown=shown, own_station=own_station,
                                  origin_district=int(origin_district), dark=dark, now_abs=now_abs, group=group,
                                  openings=openings, free_by_district=free_by_district, reserve_cache=reserve_cache,
                                  settings={'factor': float(_v19.v21j_settings(scenario_config, 'b1')['factor'])})
    if _m10_closed:
        _own10 = int(own_station.get('district_id', origin_district)) if own_station is not None else int(origin_district)
        _k10 = [row for row in shown if int(row[2].get('district_id', -1)) not in (_m10_closed - {_own10})]
        if len(_k10) != len(shown):
            _evcar_v19_count(scenario_config, 'evcar_v21k_m10_lists_cut')
        shown = _k10
    info['evcar_v19_chargers_shown'] = len(shown)
    info['evcar_v19_free_chargers_shown'] = int(sum(row[3] for row in shown))
    info['evcar_v19_reserve_by_district'] = ';'.join(f"{d}:{reserve_cache[d][0]:.3f}" for d in sorted(reserve_cache))
    if layer1 is not None and layer1.hold_hidden:
        # V19C item 2: a nearer candidate the car would have seen free was held for a car the RA sent
        chosen_h = float(shown[0][0]) if shown else float('inf')
        nearer = [int(row[1]) for row in candidates if int(row[1]) in layer1.hold_hidden and float(row[0]) < chosen_h - 1e-12]
        if nearer:
            _evcar_v19c_hold_effect(layer1, 'ra_choice', nearer, (int(shown[0][1]) if shown else None))
    if shown:
        info['station'] = shown[0][2]
        info['evcar_v19_ra_sent'] = True
        if _v19.v19c_on(scenario_config, 'hold_ra_sent'):
            # V19C item 2: the charger this sent car takes is held from the moment it drives (registered there)
            scenario_config['_evcar_v19c_pending_hold'] = (int(agent.agent_id), int(shown[0][1]), float(now_abs))
        return info
    offline = _evcar_v19_offline_station(agent=agent, origin_node=int(origin_node), graph=graph, node_queue_view=node_queue_view,
                                     station_inventory_by_node=station_inventory_by_node, station_queues=station_queues,
                                     station_end_times=station_end_times, now_h=float(now_h), dark=set(dark),
                                     driver_allowed=driver_allowed, failed_ids=failed, excluded_nodes=excluded_nodes,
                                     current_state_only=current_state_only, scenario_config=scenario_config)
    if group == 'U1' and bool(settings['u1_never_empty']):
        # never empty for a car that must charge (spec 3.4): the nearest reachable lit station, in its queue
        info['evcar_v19_u1_fallback'] = True
        info['evcar_v19_ra_sent'] = offline is not None
        info['station'] = offline
        info['evcar_v19_chargers_shown'] = 0 if offline is None else 1
        return info
    info['evcar_v19_empty_list'] = True
    private = req.get('private') or {}
    if private.get('home_later'):
        info['evcar_v19_empty_reason'] = f"home_charger_power_from_h={float(private['home_powered_from_abs_h']):.2f}"
    elif private.get('work_later'):
        info['evcar_v19_empty_reason'] = f"work_charger_power_from_h={float(private['work_powered_from_abs_h']):.2f}"
    else:
        info['evcar_v19_empty_reason'] = 'no_charger_for_this_group_now'
    # The driver's own rule decides, with the power at the arrival time (spec 3.4).
    from evcn.charging.hierarchical import evcar_v19_future_home_rule_holds
    holds = False
    if private.get('home_later') and home_rule_inputs is not None:
        rule = evcar_v19_future_home_rule_holds(home_rule_inputs['profile'], is_home_node=bool(home_rule_inputs['is_home_node']),
                                            home_powered_at_arrival=True, charging_cfg=scenario_config['charging_parameters'],
                                            **home_rule_inputs['future_home'])
        holds = bool(rule['holds'])
        info['evcar_v19_driver_rule'] = 'home_later' if holds else 'home_later_not_adequate'
    if not holds and private.get('work_later') and bool(settings['empty_list_work_later_rule']):
        holds = True
        info['evcar_v19_driver_rule'] = 'work_later'
    if holds:
        info['evcar_v19_sent_to_home_or_work'] = True
        return info
    info['evcar_v19_offline'] = True
    info['station'] = offline
    return info


def _evcar_v21e_policy_b1(scenario_config: dict) -> float:
    """The policy's near normal boundary b1 (NSGA hook stress_boundaries[0], read once from the controller's policy
    file and cached on the causal runtime); 0.08 (the controller's own fallback, V19D fixed) without a evcar_nsga block."""
    rt = scenario_config['_causal_runtime']
    b1 = getattr(rt, 'evcar_v21e_b1', None)
    if b1 is None:
        b1 = 0.08
        path = (scenario_config.get('evcar') or {}).get('nsga2_policy_path')
        if path:
            try:
                import json as _json
                from pathlib import Path as _Path
                pol = _json.loads(_Path(path).read_text())
                blk = ((pol.get('knee') or {}).get('evcar_nsga') or {})
                if blk.get('stress_boundaries'):
                    b1 = float(blk['stress_boundaries'][0])
            except (OSError, ValueError, TypeError, KeyError):
                b1 = 0.08
        setattr(rt, 'evcar_v21e_b1', float(b1))
    return float(b1)


def _evcar_v21e_log(scenario_config: dict, row: dict) -> None:
    """Append one M6r decision row to <results_dir>/evcar_v21d_m6r_decisions.jsonl (diagnostic only)."""
    import json as _json
    rd = scenario_config.get('results_dir')
    if not rd:
        return
    try:
        import os as _os
        with open(_os.path.join(str(rd), 'evcar_v21d_m6r_decisions.jsonl'), 'a') as fh:
            fh.write(_json.dumps(row, sort_keys=True, default=str) + '\n')
    except OSError:
        _evcar_v19_count(scenario_config, 'evcar_v21e_m6r_log_failed')


def _evcar_v21o_enc_cfg(scenario_config: dict, enc_cfg: dict, day: int, agent) -> dict:
    """V21O M14 (driver information variant, evcar_v19 block comment): the emergency night charging settings for this
    agent day; unchanged unless M14 is on, EVCAR is enabled and the day start qualifies for a compliant driver."""
    from evcn.recovery import evcar_v19 as _v19
    if not _v19.v21o_on(scenario_config) or not bool((scenario_config.get('evcar') or {}).get('enabled', False)):
        return enc_cfg
    s = _v19.v21o_settings(scenario_config)
    rest = _v19.v20_restoration_h(scenario_config)
    t = (int(day) - 1) * 24.0
    if rest is None or t < float(rest) - 1e-9:
        return enc_cfg
    if s['mode'] == 'active':
        if _evcar_v17_evcar_live_now(scenario_config) is not True:
            return enc_cfg
    else:
        onset = _v19.v21_onset_h(scenario_config)
        dur = float((scenario_config.get('outage') or {}).get('outage_duration_h', 0.0))
        if t > float(onset) + dur + _elevated_window_multiplier(dur, scenario_config.get('outage_behaviour') or {}) * dur + 1e-9:
            return enc_cfg
    if float(s['compliance']) < 1.0:
        seed = int(scenario_config.get('seed', 0) or 0)
        u = np.random.default_rng([abs(seed) & 0xFFFFFFFF, int(agent.agent_id) & 0xFFFFFFFF, 0x4D3134]).random()
        if u >= float(s['compliance']):
            return enc_cfg
    _evcar_v19_count(scenario_config, 'evcar_v21o_m14_lowered_daystarts')
    out = dict(enc_cfg)
    out['trigger_soc_percent'] = float(s['trigger_soc'])
    return out


def _evcar_v21s_m20_mode(scenario_config: dict, day: int, hour_in_day: float, charging_cfg: dict) -> str | None:
    """V21S M20: the patience mode of an informed driver now (None = unchanged): EVCAR runs only, from restoration to
    the end of the elevated window plus the patience decay (when queue_wait_smooth_decay)."""
    from evcn.recovery import evcar_v19 as _v19
    if not _v19.v21s_on(scenario_config, 'm20') or not bool((scenario_config.get('evcar') or {}).get('enabled', False)):
        return None
    rest = _v19.v20_restoration_h(scenario_config)
    now_abs = (int(day) - 1) * 24.0 + float(hour_in_day)
    if rest is None or now_abs < float(rest) - 1e-9:
        return None
    onset = _v19.v21_onset_h(scenario_config)
    dur = float((scenario_config.get('outage') or {}).get('outage_duration_h', 0.0))
    end = float(onset) + dur + _elevated_window_multiplier(dur, scenario_config.get('outage_behaviour') or {}) * dur
    if bool(charging_cfg.get('queue_wait_smooth_decay', False)):
        end += max(0.0, float(charging_cfg.get('queue_wait_decay_h', 24.0)))
    if now_abs > end + 1e-9:
        return None
    return str(_v19.v21s_settings(scenario_config, 'm20')['mode'])


def _evcar_v21u_m21_active(scenario_config: dict, now_abs: float, charging_cfg: dict) -> bool:
    """V21U M21: EVCAR run, from restoration to the end of the elevated window plus the patience decay."""
    from evcn.recovery import evcar_v19 as _v19
    if not _v19.v21u_on(scenario_config) or not bool((scenario_config.get('evcar') or {}).get('enabled', False)):
        return False
    rest = _v19.v20_restoration_h(scenario_config)
    if rest is None or float(now_abs) < float(rest) - 1e-9:
        return False
    onset = _v19.v21_onset_h(scenario_config)
    dur = float((scenario_config.get('outage') or {}).get('outage_duration_h', 0.0))
    end = float(onset) + dur + _elevated_window_multiplier(dur, scenario_config.get('outage_behaviour') or {}) * dur
    if bool(charging_cfg.get('queue_wait_smooth_decay', False)):
        end += max(0.0, float(charging_cfg.get('queue_wait_decay_h', 24.0)))
    return float(now_abs) <= end + 1e-9


def _evcar_v21r_m18_on(scenario_config: dict) -> bool:
    from evcn.recovery import evcar_v19 as _v19
    if not (_v19.v21r_on(scenario_config) and bool((scenario_config.get('evcar') or {}).get('enabled', False))):
        return False
    # V21V: M18 only for outages of at least min_duration_h
    dur = float((scenario_config.get('outage') or {}).get('outage_duration_h', 0.0))
    return dur >= float(_v19.v21r_settings(scenario_config)['min_duration_h']) - 1e-9


def _evcar_v21r_m18_cfg(scenario_config: dict, charging_cfg: dict, now_abs: float) -> dict:
    """V21R M18 (evcar_v19 V21R block comment): the charging settings of one L3 decision; unchanged outside
    [restoration, end of the elevated window]."""
    from evcn.recovery import evcar_v19 as _v19
    rest = _v19.v20_restoration_h(scenario_config)
    if rest is None or float(now_abs) < float(rest) - 1e-9:
        return charging_cfg
    onset = _v19.v21_onset_h(scenario_config)
    dur = float((scenario_config.get('outage') or {}).get('outage_duration_h', 0.0))
    elev_end = float(onset) + dur + _elevated_window_multiplier(dur, scenario_config.get('outage_behaviour') or {}) * dur
    if _v19.v21s_on(scenario_config, 'm18x') and bool(charging_cfg.get('queue_wait_smooth_decay', False)):
        # V21S M18x: the information continues through the patience decay day
        elev_end += max(0.0, float(charging_cfg.get('queue_wait_decay_h', 24.0)))
    if float(now_abs) > elev_end + 1e-9:
        return charging_cfg
    out = dict(charging_cfg)
    out['outage_public_charging_trigger_soc_percent'] = float(
        charging_cfg.get('voluntary_public_charging_trigger_soc_percent',
                         charging_cfg.get('fast_charger_target_soc_percent', 80.0)))
    _evcar_v19_count(scenario_config, 'evcar_v21r_m18_l3_decisions')
    return out


def _evcar_v21n_window(scenario_config: dict, now: float) -> bool:
    """V21N: after restoration, inside the engine's elevated window, clock 22:00-08:00."""
    from evcn.recovery import evcar_v19 as _v19
    rest = _v19.v20_restoration_h(scenario_config)
    if rest is None or now < float(rest) - 1e-9 or not _v19.v21n_night(now):
        return False
    onset = _v19.v21_onset_h(scenario_config)
    dur = float((scenario_config.get('outage') or {}).get('outage_duration_h', 0.0))
    elev_end = float(onset) + dur + _elevated_window_multiplier(dur, scenario_config.get('outage_behaviour') or {}) * dur
    return now <= elev_end + 1e-9


def _evcar_v21n_m13a_apply(updated, fields, *, scenario_config: dict, agent, req: dict | None, **_unused):
    """V21N M13a "not now": the existing zero share DA deferral for a night request whose SoC covers its planned
    trips to the next daytime charging opportunity plus the SoC floor plus margin (critical and U1 exempt)."""
    from dataclasses import replace as _replace
    from evcn.recovery import evcar_v19 as _v19
    from evcn.recovery.v2.bridge import _service_tier_for_alpha
    now = float(scenario_config['_causal_runtime'].now)
    if req is None or not _evcar_v21n_window(scenario_config, now):
        return updated, fields
    _evcar_v19_count(scenario_config, 'evcar_v21n_m13a_night_decisions')
    if str(req.get('soc_class')) == 'critical' or str(req.get('group')) == 'U1' or req.get('evcar_v21n_trip_soc') is None:
        _evcar_v19_count(scenario_config, 'evcar_v21n_m13a_exempt')
        return updated, fields
    if float(fields['evcar_v19_da_alpha']) <= 1e-12:
        return updated, fields
    need = float(agent.soc_floor_percent) + float(_v19.v21n_settings(scenario_config, 'm13a')['margin_soc']) + float(req['evcar_v21n_trip_soc'])
    if float(agent.current_soc_percent) < need - 1e-9:
        _evcar_v19_count(scenario_config, 'evcar_v21n_m13a_below_margin')
        return updated, fields
    _evcar_v19_count(scenario_config, 'evcar_v21n_m13a_deferred')
    rule = f"{fields['evcar_v19_da_rule']}|evcar_v21n_m13a_defer"
    sys_state = dict(updated.system_state or {})
    da_state = dict(sys_state.get('evcar_v19_da') or {})
    da_state.update(alpha=0.0, rule=rule)
    sys_state['evcar_v19_da'] = da_state
    updated = _replace(updated, service_alpha_continuous=0.0, service_tier=_service_tier_for_alpha(0.0), system_state=sys_state)
    fields = dict(fields)
    fields['evcar_v19_da_alpha'] = 0.0
    fields['evcar_v19_da_rule'] = rule
    fields['_evcar_v19_energy_guard'] = None
    return updated, fields


def _evcar_v21n_m13b_offer(*, scenario_config: dict, agent, req: dict, info: dict, origin_district: int, own_station,
                       candidates: list, dark, layer1, station_inventory_by_node, station_queues, now_abs: float,
                       group: str, out_h) -> dict | None:
    """V21N M13b "spread" (evcar_v19 block comment). None = local service."""
    from evcn.recovery import evcar_v19 as _v19
    if not _evcar_v21n_window(scenario_config, now_abs):
        return None
    if str(req.get('soc_class')) == 'critical' or str(group) == 'U1':
        return None
    own = int(own_station.get('district_id', origin_district)) if own_station is not None else int(origin_district)
    ex_own = _evcar_v21k_closed(scenario_config, dark, now_abs)
    if own not in ex_own:
        return None
    _evcar_v19_count(scenario_config, 'evcar_v21n_m13b_own_above_line')
    qos = ((scenario_config.get('_latest_closed_recovery_qos') or {}).get('districts') or {})
    lines = (scenario_config.get('_evcar_v19_normal_lines') or {}).get('recovery_lines') or {}
    dt = _v19.day_type_of(now_abs, _v19.calendar_from_config(scenario_config))
    ok = {}
    for d in range(1, 7):
        live = qos.get(d) if d in qos else qos.get(str(d))
        rs = _v19.district_relative_stress(live, (lines.get(str(d)) or {}).get(dt))
        ok[d] = bool(d not in dark and rs['has_live'] and float(rs['uf']) <= 1.0 + 1e-12)
    s = _v19.v21n_settings(scenario_config, 'm13b')
    own_h = float(out_h(own_station)) if own_station is not None else (float(candidates[0][0]) if candidates else 0.0)
    free_by_district = _evcar_v19_district_free(scenario_config, station_inventory_by_node, station_queues, dark, layer1=layer1)
    rows = {}
    for row in candidates:
        d = int(row[2].get('district_id', -1))
        if not ok.get(d) or row[3] < 1 or float(row[0]) - own_h > float(s['max_extra_min']) / 60.0 + 1e-9:
            continue
        rows.setdefault(d, []).append(row)
    if not rows:
        _evcar_v19_count(scenario_config, 'evcar_v21n_m13b_no_alternative_local')
        return None
    rt = scenario_config['_causal_runtime']
    st = getattr(rt, 'evcar_v21n_sends', None)
    if st is None:
        st = {}
        setattr(rt, 'evcar_v21n_sends', st)
    k = int(math.floor(float(now_abs) / 0.5 + 1e-9))
    best, key = None, None
    for d, rs_ in rows.items():
        reserve, _ = _evcar_v19_reserve(scenario_config, group, d, now_abs)
        if not _v19.district_open_for(group, free_by_district.get(d, 0), reserve):
            continue
        score = float(free_by_district.get(d, 0)) / (1.0 + float(st.get((k, d), 0)))
        cand = (-score, float(rs_[0][0]), d)
        if key is None or cand < key:
            key, best = cand, rs_[0]
    if best is None:
        _evcar_v19_count(scenario_config, 'evcar_v21n_m13b_closed_local')
        return None
    d = int(best[2].get('district_id', -1))
    st[(k, d)] = st.get((k, d), 0) + 1
    out = dict(info)
    out.update({'evcar_v19_managed': True, 'evcar_v19_reason_managed': 'evcar_v21n_m13b_spread', 'evcar_v19_chargers_shown': 1,
                'evcar_v19_free_chargers_shown': int(best[3]), 'evcar_v19_ra_sent': True, 'station': best[2]})
    if _v19.v19c_on(scenario_config, 'hold_ra_sent'):
        scenario_config['_evcar_v19c_pending_hold'] = (int(agent.agent_id), int(best[1]), float(now_abs))
    _evcar_v19_count(scenario_config, 'evcar_v21n_m13b_spread')
    _evcar_v19_count(scenario_config, f'evcar_v21n_m13b_spread_to_d{d}')
    return out


def _evcar_v21m_m12_apply(updated, fields, *, scenario_config: dict, agent, req: dict | None, decision: dict | None = None,
                      **_unused):
    """V21M M12 next day floor (evcar_v19 block comment). Share only raised."""
    from dataclasses import replace as _replace
    from evcn.recovery import evcar_v19 as _v19
    from evcn.recovery.v2.bridge import _service_tier_for_alpha
    rt = scenario_config['_causal_runtime']
    now = float(rt.now)
    out_cfg = scenario_config.get('outage') or {}
    rest = _v19.v20_restoration_h(scenario_config)
    if rest is None or req is None:
        return updated, fields
    onset = _v19.v21_onset_h(scenario_config)
    dur = float(out_cfg.get('outage_duration_h', 0.0))
    elev_end = float(onset) + dur + _elevated_window_multiplier(dur, scenario_config.get('outage_behaviour') or {}) * dur
    if not (float(onset) - 1e-9 <= now <= elev_end + 1e-9):
        return updated, fields
    s = _v19.v21m_settings(scenario_config)
    if s['scope'] == 'no_home' and bool(agent.has_home_charging):
        return updated, fields
    a = float(fields['evcar_v19_da_alpha'])
    if not (1e-12 < a < 1.0 - 1e-12):
        return updated, fields
    cfg = scenario_config['charging_parameters']
    target = float((decision or {}).get('_gf23_l0_target_soc_percent') or cfg.get('fast_charger_target_soc_percent', 80.0))
    per_km_pp = 100.0 * (float(agent.energy_consumption_kwh_100km) / 100.0) / max(float(agent.battery_capacity_kwh), 1e-9)
    need = float(s['floor_soc']) + per_km_pp * float(req.get('evcar_v21m_rest_km') or 0.0)
    m = _v19.v21h_m7_min_share(soc=float(agent.current_soc_percent), need_soc=need, target_soc=target)
    _evcar_v19_count(scenario_config, 'evcar_v21m_m12_decisions')
    if m <= a + 1e-12:
        return updated, fields
    _evcar_v19_count(scenario_config, 'evcar_v21m_m12_raised')
    rule = f"{fields['evcar_v19_da_rule']}|evcar_v21m_m12_floor"
    sys_state = dict(updated.system_state or {})
    da_state = dict(sys_state.get('evcar_v19_da') or {})
    da_state.update(alpha=float(m), rule=rule)
    sys_state['evcar_v19_da'] = da_state
    updated = _replace(updated, service_alpha_continuous=float(m), service_tier=_service_tier_for_alpha(float(m)),
                       system_state=sys_state)
    fields = dict(fields)
    fields['evcar_v19_da_alpha'] = float(m)
    fields['evcar_v19_da_rule'] = rule
    return updated, fields


def _evcar_v21k_closed(scenario_config: dict, dark, now_abs: float) -> set:
    """V21K M10: lit, non restored districts whose live UF ratio to their own line is above 1."""
    from evcn.recovery import evcar_v19 as _v19
    qos = ((scenario_config.get('_latest_closed_recovery_qos') or {}).get('districts') or {})
    lines = (scenario_config.get('_evcar_v19_normal_lines') or {}).get('recovery_lines') or {}
    dt = _v19.day_type_of(now_abs, _v19.calendar_from_config(scenario_config))
    rest = _v19.v21d_outage_districts(scenario_config)
    out = set()
    for d in range(1, 7):
        if d in dark or d in rest:
            continue
        live = qos.get(d) if d in qos else qos.get(str(d))
        rs = _v19.district_relative_stress(live, (lines.get(str(d)) or {}).get(dt))
        if rs['has_live'] and float(rs['uf']) > 1.0 + 1e-12:
            out.add(d)
    return out


def _evcar_v21k_m10_offer(*, scenario_config: dict, agent, req: dict, info: dict, origin_district: int, own_station,
                      candidates: list, dark, layer1, station_inventory_by_node, station_queues, now_abs: float,
                      group: str, out_h, closed: set) -> dict | None:
    """V21K M10 (a): diversion of a request whose own station lies in a closed district. None = local service."""
    from evcn.recovery import evcar_v19 as _v19
    own = int(own_station.get('district_id', origin_district)) if own_station is not None else int(origin_district)
    if own not in closed:
        return None
    _evcar_v19_count(scenario_config, 'evcar_v21k_m10_requests_in_closed')
    if str(req.get('soc_class')) == 'critical' or str(group) == 'U1':
        _evcar_v19_count(scenario_config, 'evcar_v21k_m10_safety_local')
        return None
    s = _v19.v21k_settings(scenario_config)
    qos = ((scenario_config.get('_latest_closed_recovery_qos') or {}).get('districts') or {})
    lines = (scenario_config.get('_evcar_v19_normal_lines') or {}).get('recovery_lines') or {}
    dt = _v19.day_type_of(now_abs, _v19.calendar_from_config(scenario_config))
    ok_line = {}
    for d in range(1, 7):
        if d in dark or d in closed:
            ok_line[d] = False
            continue
        live = qos.get(d) if d in qos else qos.get(str(d))
        rs = _v19.district_relative_stress(live, (lines.get(str(d)) or {}).get(dt))
        ok_line[d] = bool(rs['has_live'] and float(rs['uf']) <= 1.0 + 1e-12)
    own_h = float(out_h(own_station)) if own_station is not None else (float(candidates[0][0]) if candidates else 0.0)
    free_by_district = _evcar_v19_district_free(scenario_config, station_inventory_by_node, station_queues, dark, layer1=layer1)
    open_d: dict[int, bool] = {}

    def _open(d):
        if d not in open_d:
            reserve, _ = _evcar_v19_reserve(scenario_config, group, d, now_abs)
            open_d[d] = _v19.district_open_for(group, free_by_district.get(d, 0), reserve)
        return open_d[d]

    shown = [row for row in candidates if row[3] > 0 and ok_line.get(int(row[2].get('district_id', -1)), False)
             and float(row[0]) - own_h <= float(s['max_extra_min']) / 60.0 + 1e-9 and _open(int(row[2].get('district_id', -1)))]
    if not shown:
        _evcar_v19_count(scenario_config, 'evcar_v21k_m10_no_alternative_local')
        return None
    pick = shown[0]
    if s['prefer_home']:
        home = int(getattr(agent, 'home_district', -1) or -1)
        hs = [row for row in shown if int(row[2].get('district_id', -1)) == home]
        if hs:
            pick = hs[0]
            _evcar_v19_count(scenario_config, 'evcar_v21k_m10_home_pick')
    out = dict(info)
    out.update({'evcar_v19_managed': True, 'evcar_v19_reason_managed': 'evcar_v21k_m10_diverted', 'evcar_v19_chargers_shown': len(shown),
                'evcar_v19_free_chargers_shown': int(sum(r[3] for r in shown)), 'evcar_v19_ra_sent': True, 'station': pick[2]})
    if _v19.v19c_on(scenario_config, 'hold_ra_sent'):
        scenario_config['_evcar_v19c_pending_hold'] = (int(agent.agent_id), int(pick[1]), float(now_abs))
    if _v19.v19d_on(scenario_config, 'method_openings'):
        if _v19.v19e_on(scenario_config, 'openings_fixed') and _v19.v19e_settings(scenario_config, 'openings_fixed')['rolling_horizon']:
            _evcar_v19d_log_managed(scenario_config, now_abs, str(req.get('soc_class', 'medium')), district=int(pick[2].get('district_id', -1)))
        else:
            _evcar_v19d_log_managed(scenario_config, now_abs, str(req.get('soc_class', 'medium')))
    _evcar_v19_count(scenario_config, 'evcar_v21k_m10_diverted')
    _evcar_v19_count(scenario_config, f"evcar_v21k_m10_diverted_to_d{int(pick[2].get('district_id', -1))}")
    return out


def _evcar_v21j_b5_apply(updated, fields, *, scenario_config: dict, **_unused):
    """V21J B5: post phase allowance ramp (share only raised; zero shares untouched)."""
    from dataclasses import replace as _replace
    from evcn.recovery import evcar_v19 as _v19
    from evcn.recovery.v2.bridge import _service_tier_for_alpha
    now = float(scenario_config['_causal_runtime'].now)
    if _v19.v21_phase(scenario_config, now) != 'post':
        return updated, fields
    a = float(fields['evcar_v19_da_alpha'])
    if not (1e-12 < a < 1.0 - 1e-12):
        return updated, fields
    ramp = float(_v19.v21j_settings(scenario_config, 'b5')['ramp_h'])
    f = max(0.0, 1.0 - (now - float(_v19.v20_restoration_h(scenario_config))) / ramp)
    m = _v19.release_share(a, f)
    if m <= a + 1e-12:
        return updated, fields
    _evcar_v19_count(scenario_config, 'evcar_v21j_b5_raised')
    rule = f"{fields['evcar_v19_da_rule']}|evcar_v21j_b5_ramp"
    sys_state = dict(updated.system_state or {})
    da_state = dict(sys_state.get('evcar_v19_da') or {})
    da_state.update(alpha=float(m), rule=rule)
    sys_state['evcar_v19_da'] = da_state
    updated = _replace(updated, service_alpha_continuous=float(m), service_tier=_service_tier_for_alpha(float(m)),
                       system_state=sys_state)
    fields = dict(fields)
    fields['evcar_v19_da_alpha'] = float(m)
    fields['evcar_v19_da_rule'] = rule
    return updated, fields


def _evcar_v21j_a3_offer(*, scenario_config: dict, agent, req: dict, info: dict, origin_node: int, own_station,
                     candidates: list, dark, layer1, station_inventory_by_node, station_queues, now_abs: float,
                     group: str, distance_lookup, travel_time_lookup, free_fn) -> dict | None:
    """V21J A3 capacity aware nearby routing (evcar_v19 block comment). None = route kept (base decision)."""
    from evcn.recovery import evcar_v19 as _v19
    if not _v19.v21j_on(scenario_config, 'a3') or own_station is None or bool(agent.has_home_charging):
        return None
    if _v19.v21_phase(scenario_config, now_abs) != 'post':
        return None
    st = getattr(scenario_config['_causal_runtime'], 'evcar_v21_state', None) or {}
    if str(int(agent.agent_id)) not in (st.get('capped') or {}):
        return None
    if int(own_station.get('district_id', -1)) in dark or int(free_fn(own_station)) > 0:
        return None
    _evcar_v19_count(scenario_config, 'evcar_v21j_a3_own_full')
    km0, h0 = _evcar_v17_round_trip(distance_lookup, travel_time_lookup, int(origin_node), int(own_station['node']))
    if h0 is None:
        return None
    lim = float(_v19.v21j_settings(scenario_config, 'a3')['max_extra_rt_min']) / 60.0
    free_by_district = _evcar_v19_district_free(scenario_config, station_inventory_by_node, station_queues, dark, layer1=layer1)
    ok_d: dict[int, bool] = {}
    for row in candidates:
        if row[3] < 1 or int(row[1]) == int(own_station['station_id']):
            continue
        km, h = _evcar_v17_round_trip(distance_lookup, travel_time_lookup, int(origin_node), int(row[2]['node']))
        if h is None or float(h) - float(h0) > lim + 1e-9:
            continue
        d = int(row[2].get('district_id', -1))
        if d not in ok_d:
            reserve, _ = _evcar_v19_reserve(scenario_config, group, d, now_abs)
            ok_d[d] = _v19.district_open_for(group, free_by_district.get(d, 0), reserve)
        if not ok_d[d]:
            continue
        out = dict(info)
        out.update({'evcar_v19_managed': True, 'evcar_v19_reason_managed': 'evcar_v21j_a3_capacity',
                    'evcar_v19_chargers_shown': 1, 'evcar_v19_free_chargers_shown': int(row[3]), 'evcar_v19_ra_sent': True,
                    'station': row[2]})
        if _v19.v19c_on(scenario_config, 'hold_ra_sent'):
            scenario_config['_evcar_v19c_pending_hold'] = (int(agent.agent_id), int(row[1]), float(now_abs))
        _evcar_v19_count(scenario_config, 'evcar_v21j_a3_sent')
        return out
    _evcar_v19_count(scenario_config, 'evcar_v21j_a3_no_gain')
    return None


def _evcar_v21j_a2_ok(scenario_config: dict, district: int, now_abs: float) -> bool:
    """V21J A2: M1 headroom gate (True when A2 is off)."""
    from evcn.recovery import evcar_v19 as _v19
    if not _v19.v21j_on(scenario_config, 'a2'):
        return True
    ex = _evcar_v21i_excess(scenario_config, int(district), float(now_abs))
    ok = ex is not None and ex <= float(_v19.v21j_settings(scenario_config, 'a2')['max_excess']) + 1e-12
    _evcar_v19_count(scenario_config, 'evcar_v21j_a2_pass' if ok else 'evcar_v21j_a2_block')
    return ok


def _evcar_v21j_a1_apply(updated, fields, *, scenario_config: dict, agent, req: dict | None, **_unused):
    """V21J A1: post restoration need allowance for no home cohort cars (share only raised)."""
    from dataclasses import replace as _replace
    from evcn.recovery import evcar_v19 as _v19
    from evcn.recovery.v2.bridge import _service_tier_for_alpha
    rt = scenario_config['_causal_runtime']
    if _v19.v21_phase(scenario_config, float(rt.now)) != 'post' or req is None or bool(agent.has_home_charging):
        return updated, fields
    st = getattr(rt, 'evcar_v21_state', None) or {}
    if str(int(agent.agent_id)) not in (st.get('capped') or {}):
        return updated, fields
    a = float(fields['evcar_v19_da_alpha'])
    if not (1e-12 < a < 1.0 - 1e-12) or str(req.get('soc_class')) == 'critical' or req.get('evcar_v21h_m7_need_soc') is None:
        return updated, fields
    target = float(scenario_config['charging_parameters'].get('fast_charger_target_soc_percent', 80.0))
    m = _v19.v21h_m7_min_share(soc=float(agent.current_soc_percent), need_soc=float(req['evcar_v21h_m7_need_soc']),
                               target_soc=target)
    _evcar_v19_count(scenario_config, 'evcar_v21j_a1_decisions')
    if m <= a + 1e-12:
        return updated, fields
    _evcar_v19_count(scenario_config, 'evcar_v21j_a1_raised')
    rule = f"{fields['evcar_v19_da_rule']}|evcar_v21j_a1_need"
    sys_state = dict(updated.system_state or {})
    da_state = dict(sys_state.get('evcar_v19_da') or {})
    da_state.update(alpha=float(m), rule=rule)
    sys_state['evcar_v19_da'] = da_state
    updated = _replace(updated, service_alpha_continuous=float(m), service_tier=_service_tier_for_alpha(float(m)),
                       system_state=sys_state)
    fields = dict(fields)
    fields['evcar_v19_da_alpha'] = float(m)
    fields['evcar_v19_da_rule'] = rule
    return updated, fields


def _evcar_v21i_excess(scenario_config: dict, district: int, now_abs: float):
    from evcn.recovery import evcar_v19 as _v19
    qos = ((scenario_config.get('_latest_closed_recovery_qos') or {}).get('districts') or {})
    lines = (scenario_config.get('_evcar_v19_normal_lines') or {}).get('recovery_lines') or {}
    dt = _v19.day_type_of(now_abs, _v19.calendar_from_config(scenario_config))
    live = qos.get(district) if district in qos else qos.get(str(district))
    rs = _v19.district_relative_stress(live, (lines.get(str(district)) or {}).get(dt))
    return float(rs['excess']) if rs['has_live'] else None


def _evcar_v21i_m8_filter(*, scenario_config: dict, shown: list, own_station, origin_district: int, dark, now_abs: float,
                      group: str, openings, free_by_district: dict, reserve_cache: dict, settings: dict) -> list:
    """V21I M8 levels (evcar_v19 block comment): chargers in another lit, non restored district above its own line stay
    only when floor((free - reserve) x factor x base opening) >= 1."""
    from evcn.recovery import evcar_v19 as _v19
    rest = _v19.v21d_outage_districts(scenario_config)
    own = int(own_station.get('district_id', origin_district)) if own_station is not None else int(origin_district)
    if openings is None:
        base_op = {d: 1.0 for d in range(1, 7)}
    else:
        base_op = {d: float(openings.get(d, 0.0)) for d in range(1, 7)}
    keep_d: dict[int, bool] = {}
    out = []
    for row in shown:
        d = int(row[2].get('district_id', -1))
        if d == own or d in rest or d in dark:
            out.append(row)
            continue
        if d not in keep_d:
            ex = _evcar_v21i_excess(scenario_config, d, now_abs)
            if ex is None or ex <= 1e-12:
                keep_d[d] = True
            else:
                reserve = reserve_cache[d][0] if d in reserve_cache else _evcar_v19_reserve(scenario_config, group, d, now_abs)[0]
                keep_d[d] = _v19.opening_room(free_by_district.get(d, 0), reserve,
                                              float(settings['factor']) * base_op.get(d, 1.0)) >= 1
        if keep_d[d]:
            out.append(row)
    if len(out) != len(shown):
        _evcar_v19_count(scenario_config, 'evcar_v21i_m8_lists_cut')
        _evcar_v19_count(scenario_config, 'evcar_v21i_m8_stations_removed', len(shown) - len(out))
    return out


def _evcar_v21i_m9_offer(*, scenario_config: dict, agent, req: dict, info: dict, origin_district: int, own_station,
                     candidates: list, dark, layer1, station_inventory_by_node, station_queues, now_abs: float,
                     group: str, out_h) -> dict | None:
    """V21I M9 home proximal redirect (evcar_v19 block comment). None = no offer (base decision follows)."""
    from evcn.recovery import evcar_v19 as _v19
    if not _v19.v21i_on(scenario_config, 'm9') or bool(agent.has_home_charging):
        return None
    s = _v19.v21i_settings(scenario_config, 'm9')
    phase = _v19.v21_phase(scenario_config, now_abs)
    if not (phase == 'post' or (phase == 'outage' and s['also_outage'])):
        return None
    st = getattr(scenario_config['_causal_runtime'], 'evcar_v21_state', None) or {}
    if str(int(agent.agent_id)) not in (st.get('capped') or {}):
        return None
    rest = _v19.v21d_outage_districts(scenario_config)
    own = int(own_station.get('district_id', origin_district)) if own_station is not None else int(origin_district)
    home = int(getattr(agent, 'home_district', -1) or -1)
    if own in dark or own in rest or home == own or home in dark or home < 1:
        return None
    ex_own = _evcar_v21i_excess(scenario_config, own, now_abs)
    if ex_own is None or ex_own <= 1e-12:
        return None
    ex_home = _evcar_v21i_excess(scenario_config, home, now_abs)
    _evcar_v19_count(scenario_config, 'evcar_v21i_m9_eligible')
    if ex_home is None or ex_home > 1e-12:
        _evcar_v19_count(scenario_config, 'evcar_v21i_m9_home_above_line')
        return None
    own_h = float(out_h(own_station)) if own_station is not None else (float(candidates[0][0]) if candidates else 0.0)
    free_by_district = _evcar_v19_district_free(scenario_config, station_inventory_by_node, station_queues, dark, layer1=layer1)
    reserve, _ = _evcar_v19_reserve(scenario_config, group, home, now_abs)
    if not _v19.district_open_for(group, free_by_district.get(home, 0), reserve):
        _evcar_v19_count(scenario_config, 'evcar_v21i_m9_home_closed')
        return None
    shown = [row for row in candidates if int(row[2].get('district_id', -1)) == home and row[3] > 0
             and float(row[0]) - own_h <= float(s['max_extra_min']) / 60.0 + 1e-9]
    if not shown:
        _evcar_v19_count(scenario_config, 'evcar_v21i_m9_no_offer')
        return None
    out = dict(info)
    out.update({'evcar_v19_managed': True, 'evcar_v19_reason_managed': 'evcar_v21i_m9_home',
                'evcar_v19_chargers_shown': len(shown), 'evcar_v19_free_chargers_shown': int(sum(r[3] for r in shown)),
                'evcar_v19_ra_sent': True, 'station': shown[0][2]})
    if _v19.v19c_on(scenario_config, 'hold_ra_sent'):
        scenario_config['_evcar_v19c_pending_hold'] = (int(agent.agent_id), int(shown[0][1]), float(now_abs))
    if _v19.v19d_on(scenario_config, 'method_openings'):
        if _v19.v19e_on(scenario_config, 'openings_fixed') and _v19.v19e_settings(scenario_config, 'openings_fixed')['rolling_horizon']:
            _evcar_v19d_log_managed(scenario_config, now_abs, str(req.get('soc_class', 'medium')), district=home)
        else:
            _evcar_v19d_log_managed(scenario_config, now_abs, str(req.get('soc_class', 'medium')))
    _evcar_v19_count(scenario_config, f'evcar_v21i_m9_sent_{phase}')
    return out


def _evcar_v21e_m6r_offer(*, scenario_config: dict, agent, req: dict, info: dict, origin_node: int, own_station,
                      candidates: list, dark: set[int], layer1, station_inventory_by_node, station_queues,
                      now_abs: float, group: str, distance_lookup, travel_time_lookup,
                      controller_context: dict | None) -> dict | None:
    """V21E M6r (evcar_v19.V21D_ITEMS 'ra_restored_shortlist'): see the evcar_v19 block comment. Returns the RA info of a
    shortlist send or None (not triggered or empty shortlist). Never calls the DA (no M1 quota is consumed), sets no
    hold beyond the policy's own V19C hold switch, and changes nothing when it returns None (except counters/log)."""
    from evcn.recovery import evcar_v19 as _v19
    s = _v19.v21d_settings(scenario_config, 'ra_restored_shortlist')
    if not s['enabled'] or own_station is None:
        return None
    if _v19.v21_phase(scenario_config, now_abs) != 'post':
        return None
    rt = scenario_config['_causal_runtime']
    state = getattr(rt, 'evcar_v21_state', None) or {}
    if str(int(agent.agent_id)) not in (state.get('capped') or {}):
        return None
    restored = _v19.v21d_outage_districts(scenario_config) - {int(d) for d in dark}
    own_d = int(own_station.get('district_id', -1))
    if own_d in dark or own_d in _v19.v21d_outage_districts(scenario_config) or not restored:
        return None
    _evcar_v19_count(scenario_config, 'evcar_v21e_m6r_cohort_decisions_post')
    b1 = _evcar_v21e_policy_b1(scenario_config)
    qos = ((scenario_config.get('_latest_closed_recovery_qos') or {}).get('districts') or {})
    lines = (scenario_config.get('_evcar_v19_normal_lines') or {}).get('recovery_lines') or {}
    day_type = _v19.day_type_of(now_abs, _v19.calendar_from_config(scenario_config))

    def _stress(d):
        live = qos.get(d) if d in qos else qos.get(str(d))
        return _v19.district_relative_stress(live, (lines.get(str(d)) or {}).get(day_type))

    so = _stress(own_d)
    row = {'t': float(now_abs), 'agent': int(agent.agent_id), 'own_station': int(own_station['station_id']),
           'own_district': own_d, 'own_excess': (so['excess'] if so['has_live'] else None), 'b1': b1,
           'group': str(group), 'retry': int(info.get('evcar_v19_retry_index', 0))}
    if not so['has_live'] or _v19.v21e_level(so['excess'], b1) != 'stressed':
        _evcar_v19_count(scenario_config, 'evcar_v21e_m6r_own_not_stressed')
        return None
    near = set()
    for r in sorted(restored):
        sr = _stress(r)
        row[f'restored_{r}_excess'] = (sr['excess'] if sr['has_live'] else None)
        if sr['has_live'] and _v19.v21e_level(sr['excess'], b1) == 'near_normal':
            near.add(r)
    if not near:
        _evcar_v19_count(scenario_config, 'evcar_v21e_m6r_restored_not_near_normal')
        row['outcome'] = 'fallback:restored_not_near_normal'
        _evcar_v21e_log(scenario_config, row)
        return None
    _evcar_v19_count(scenario_config, 'evcar_v21e_m6r_triggered')
    # existing reserves and openings (the base RA's predicates for this decision)
    free_by_district = _evcar_v19_district_free(scenario_config, station_inventory_by_node, station_queues, dark,
                                            layer1=layer1)
    openings = None
    if _v19.v19d_on(scenario_config, 'method_openings'):
        openings, _src = _evcar_v19d_openings(scenario_config, controller_context, dark, now_abs)
        if _v19.v20_on(scenario_config, 'post_restoration_opening') and _v19.v20_post_restoration(scenario_config, now_abs):
            _op = float(_v19.v20_settings(scenario_config, 'post_restoration_opening')['opening'])
            openings = {d: (0.0 if d in dark else _op) for d in range(1, 7)}
        _u1x = bool(_v19.v19d_settings(scenario_config, 'method_openings')['u1_exempt'])
    open_cache: dict[int, bool] = {}

    def _open(d):
        if d not in open_cache:
            reserve, _ = _evcar_v19_reserve(scenario_config, group, d, now_abs)
            if openings is None:
                open_cache[d] = _v19.district_open_for(group, free_by_district.get(d, 0), reserve)
            else:
                open_cache[d] = _v19.district_open_with_opening(group, free_by_district.get(d, 0), reserve,
                                                                float(openings.get(d, 0.0)), u1_exempt=_u1x)
        return open_cache[d]

    cfg = scenario_config['charging_parameters']
    target = float(cfg.get('fast_charger_target_soc_percent', 80.0))
    need_kwh = max(0.0, (target - float(agent.current_soc_percent)) / 100.0 * float(agent.battery_capacity_kwh))
    cons = max(1e-9, float(agent.energy_consumption_kwh_100km) / 100.0)
    eff = float(cfg.get('charge_efficiency', 0.90))
    dwell = float(req.get('evcar_v21d_parking_h', 0.0))
    car_kw = max(float(getattr(agent, 'max_charge_power_dc_kw', 0.0) or 0.0),
                 float(getattr(agent, 'max_charge_power_ac_kw', 0.0) or 0.0))

    def _energy(st):
        km, h = _evcar_v17_round_trip(distance_lookup, travel_time_lookup, int(origin_node), int(st['node']))
        if km is None or h is None:
            return None, None, None
        kw = min(float(st.get('power_kw', 50.0) or 50.0), car_kw) if car_kw > 0 else float(st.get('power_kw', 50.0) or 50.0)
        # attainable CHARGE energy (to the public target, within the dwell left after the round trip); the drive
        # energy of the extra round trip is bounded by the travel gate and logged, not netted (netting would reject
        # every farther station whenever the charge is target limited)
        return _v19.v21e_attainable_kwh(need_kwh=need_kwh, power_kw=kw, dwell_h=dwell, round_trip_h=float(h),
                                        round_trip_km=0.0, consumption_kwh_per_km=cons, efficiency=eff), \
            float(h), float(km)

    e_own, h_own, km_own = _energy(own_station)
    row.update(e_own_kwh=e_own, rt_own_h=h_own, rt_own_km=km_own, dwell_h=dwell)
    rej = {'no_free': 0, 'closed': 0, 'travel': 0, 'energy': 0}
    shortlist = []
    for r_ in candidates:
        d = int(r_[2].get('district_id', -1))
        if d not in near:
            continue
        if r_[3] < 1:
            rej['no_free'] += 1
            continue
        if not _open(d):
            rej['closed'] += 1
            continue
        e, h, km = _energy(r_[2])
        if e is None or h_own is None or (h - h_own) > float(s['max_extra_rt_min']) / 60.0 + 1e-9:
            rej['travel'] += 1
            continue
        if e_own is None or e < e_own - 1e-9 or e <= 0.0:
            rej['energy'] += 1
            continue
        shortlist.append((r_, e, h - h_own, km - (km_own or 0.0)))
    row.update({f'rejected_{k}': v for k, v in rej.items()})
    row['restored_candidates'] = sum(rej.values()) + len(shortlist)
    for k, v in rej.items():
        if v:
            _evcar_v19_count(scenario_config, f'evcar_v21e_m6r_rejected_{k}', v)
    if not shortlist:
        _evcar_v19_count(scenario_config, 'evcar_v21e_m6r_fallback_empty')
        row['outcome'] = 'fallback:empty_shortlist'
        _evcar_v21e_log(scenario_config, row)
        return None
    chosen, e_ch, extra_h, extra_km = shortlist[0]      # the driver's nearest choice rule within the shortlist
    chosen_d = int(chosen[2].get('district_id', -1))
    out = dict(info)
    out.update({'evcar_v19_managed': True, 'evcar_v19_reason_managed': 'evcar_v21e_m6r_cohort',
                'evcar_v19_chargers_shown': len(shortlist), 'evcar_v19_free_chargers_shown': int(sum(x[0][3] for x in shortlist)),
                'evcar_v19_ra_sent': True, 'station': chosen[2]})
    if _v19.v19c_on(scenario_config, 'hold_ra_sent'):
        scenario_config['_evcar_v19c_pending_hold'] = (int(agent.agent_id), int(chosen[1]), float(now_abs))
    if _v19.v19d_on(scenario_config, 'method_openings'):
        if _v19.v19e_on(scenario_config, 'openings_fixed') and _v19.v19e_settings(scenario_config, 'openings_fixed')['rolling_horizon']:
            _evcar_v19d_log_managed(scenario_config, now_abs, str(req.get('soc_class', 'medium')), district=chosen_d)
        else:
            _evcar_v19d_log_managed(scenario_config, now_abs, str(req.get('soc_class', 'medium')))
    _evcar_v19_count(scenario_config, 'evcar_v21e_m6r_sent')
    row.update(outcome='shortlist_send', chosen_station=int(chosen[1]), chosen_district=chosen_d,
               e_chosen_kwh=e_ch, extra_rt_h=extra_h, extra_rt_km=extra_km,
               extra_drive_kwh=extra_km * cons, shortlist_size=len(shortlist))
    _evcar_v21e_log(scenario_config, row)
    return out


def _evcar_v21d_m6_offer(*, scenario_config: dict, agent, req: dict, info: dict, origin_district: int, own_station,
                     candidates: list, dark: set[int], layer1, station_inventory_by_node, station_queues, now_abs: float,
                     group: str, out_h) -> dict | None:
    """V21D M6 (evcar_v19.V21D_ITEMS): managed repayment routing after restoration, one RA decision. Returns the RA info
    of an M6 offer (the driver takes the nearest charger shown, as every RA list), or None (not eligible, or no
    destination charger within the travel limit and the group reserves): the base RA decision then follows unchanged.
    ``candidates`` = the base RA candidate rows (drive h, station id, station, free chargers seen by this car), sorted;
    ``info`` = the base RA info of this decision (copied, never changed)."""
    from evcn.recovery import evcar_v19 as _v19
    s = _v19.v21d_settings(scenario_config, 'ra_repayment_routing')
    if not s['enabled']:
        return None
    phase = _v19.v21_phase(scenario_config, now_abs)
    if phase != 'post':
        return None
    _evcar_v19_count(scenario_config, 'evcar_v21d_m6_decisions_post')
    rt = scenario_config['_causal_runtime']
    state = getattr(rt, 'evcar_v21_state', None) or {}
    in_cohort = str(int(agent.agent_id)) in (state.get('capped') or {})
    restored = _v19.v21d_outage_districts(scenario_config)
    qos = ((scenario_config.get('_latest_closed_recovery_qos') or {}).get('districts') or {})
    lines = (scenario_config.get('_evcar_v19_normal_lines') or {}).get('recovery_lines') or {}
    day_type = _v19.day_type_of(now_abs, _v19.calendar_from_config(scenario_config))
    rel: dict[int, float | None] = {}
    for d in range(1, 7):
        live = qos.get(d) if d in qos else qos.get(str(d))
        rs = _v19.district_relative_stress(live, (lines.get(str(d)) or {}).get(day_type))
        rel[d] = float(rs['uf']) if rs['has_live'] else None
    own_d = int(own_station.get('district_id', origin_district)) if own_station is not None else int(origin_district)
    own_is_dest = _v19.v21d_is_destination(own_d, own_district=-1, dark=dark, restored=restored,
                                           rel_uf=rel.get(own_d), settings=s)
    reason = _v19.v21d_eligibility(phase=phase, in_cohort=in_cohort, own_district=own_d, dark=dark, restored=restored,
                                   own_rel_uf=rel.get(own_d), own_is_destination=own_is_dest, settings=s)
    if reason is None:
        return None
    _evcar_v19_count(scenario_config, f'evcar_v21d_m6_eligible_{reason}')
    dest = {d for d in range(1, 7) if _v19.v21d_is_destination(d, own_district=own_d, dark=dark, restored=restored,
                                                               rel_uf=rel.get(d), settings=s)}
    # the car's own one way drive: its own choice; at a retry (no own choice yet) the nearest reachable lit charger
    own_h = float(out_h(own_station)) if own_station is not None else (float(candidates[0][0]) if candidates else 0.0)
    free_by_district = _evcar_v19_district_free(scenario_config, station_inventory_by_node, station_queues, dark,
                                            layer1=layer1)
    open_cache: dict[int, tuple[float, bool]] = {}

    def _open(district: int) -> bool:
        if district not in open_cache:
            reserve, _detail = _evcar_v19_reserve(scenario_config, group, district, now_abs)
            open_cache[district] = (reserve, _v19.district_open_for(group, free_by_district.get(district, 0), reserve))
        return open_cache[district][1]

    shown = [row for row in candidates
             if row[3] > 0 and int(row[2].get('district_id', -1)) in dest
             and _v19.v21d_within_travel(drive_h=float(row[0]), own_drive_h=own_h, settings=s)
             and _open(int(row[2].get('district_id', -1)))]
    if shown and _v19.v19c_on(scenario_config, 'long_redirect_buffer'):
        # the policy's existing long redirect buffer (V19C item 1) applies to M6 offers as to every RA list
        buf = _v19.v19c_settings(scenario_config, 'long_redirect_buffer')
        long_h = float(buf['min_drive_min']) / 60.0
        kept = []
        for row in shown:
            if float(row[0]) <= long_h + 1e-9:
                kept.append(row)
                continue
            if layer1 is not None:
                free_now, heading = layer1.free_now_minus_all_en_route(row[2], station_queues)
            else:
                queue = station_queues.get(int(row[2]['station_id']))
                free_now = 0 if queue is None else max(0, max(1, int(row[2]['num_chargers']))
                                                       - int(getattr(queue, 'current_active_count', 0)))
                heading = 0
            if _v19.spare_buffer_ok(free_now=free_now, en_route_all=heading, spare_chargers=int(buf['spare_chargers'])):
                kept.append(row)
        shown = kept
    if not shown:
        _evcar_v19_count(scenario_config, f'evcar_v21d_m6_no_offer_{reason}')
        return None
    chosen = shown[0][2]
    chosen_d = int(chosen.get('district_id', -1))
    out = dict(info)
    out.update({'evcar_v19_managed': True, 'evcar_v19_reason_managed': f'evcar_v21d_m6_{reason}',
                'evcar_v19_chargers_shown': len(shown), 'evcar_v19_free_chargers_shown': int(sum(row[3] for row in shown)),
                'evcar_v19_reserve_by_district': ';'.join(f"{d}:{open_cache[d][0]:.3f}" for d in sorted(open_cache)),
                'evcar_v19_ra_sent': True, 'station': chosen,
                'evcar_v21d_m6': reason, 'evcar_v21d_m6_own_district': own_d,
                'evcar_v21d_m6_destinations': ';'.join(str(d) for d in sorted(dest)),
                'evcar_v21d_m6_extra_one_way_h': float(shown[0][0]) - own_h})
    if _v19.v19c_on(scenario_config, 'hold_ra_sent'):
        scenario_config['_evcar_v19c_pending_hold'] = (int(agent.agent_id), int(shown[0][1]), float(now_abs))
    if _v19.v19d_on(scenario_config, 'method_openings'):
        # an M6 send is a managed RA decision: it enters the Rolling Horizon's log of redirected arrivals as every
        # managed decision does (with its landing district under the V19E log)
        if _v19.v19e_on(scenario_config, 'openings_fixed') and _v19.v19e_settings(scenario_config, 'openings_fixed')['rolling_horizon']:
            _evcar_v19d_log_managed(scenario_config, now_abs, str(req.get('soc_class', 'medium')), district=chosen_d)
        else:
            _evcar_v19d_log_managed(scenario_config, now_abs, str(req.get('soc_class', 'medium')))
    _evcar_v19_count(scenario_config, f'evcar_v21d_m6_sent_{reason}')
    _evcar_v19_count(scenario_config, f'evcar_v21d_m6_sent_to_d{chosen_d}')
    if chosen_d in restored:
        _evcar_v19_count(scenario_config, 'evcar_v21d_m6_sent_to_restored')
    return out


def _evcar_v19_home_rule_inputs(*, scenario_config: dict, agent, day: int, stops: list, cur_index: int, distance_lookup,
                            using_population_daily_plan: bool, is_home_node: bool) -> dict | None:
    """The terms of the driver's existing home later rule (the same helpers as the decision call at the stop)."""
    from evcn.charging.hierarchical import ChargingProfile
    charging_cfg = scenario_config['charging_parameters']
    plan = _future_home_plan(stops, int(cur_index), distance_lookup, agent=agent, day=int(day),
                             scenario_config=scenario_config, using_population_daily_plan=bool(using_population_daily_plan))
    if plan is None:
        return None
    capacity = _future_home_capacity_profile(scenario_config, agent, charging_cfg)
    profile = ChargingProfile(
        current_soc_percent=float(agent.current_soc_percent), battery_capacity_kwh=float(agent.battery_capacity_kwh),
        energy_consumption_kwh_100km=float(agent.energy_consumption_kwh_100km),
        max_charge_power_ac_kw=float(agent.max_charge_power_ac_kw), soc_floor_percent=float(agent.soc_floor_percent),
        has_home_charging=bool(agent.has_home_charging), has_work_charging=bool(agent.has_work_charging),
        home_charging_trigger_soc_percent=float(agent.home_charging_trigger_soc_percent))
    return {'profile': profile, 'is_home_node': bool(is_home_node),
            'future_home': {'future_home_charging_available': bool(agent.has_home_charging),
                            'distance_to_future_home_km': float(plan['distance_to_home_km']),
                            'future_home_parking_duration_h': float(plan['parking_duration_h']),
                            'future_home_following_trip_distance_km': float(plan['following_trip_distance_km']),
                            'future_home_capacity_guaranteed': bool(capacity['capacity_guaranteed'] is True),
                            'future_home_effective_power_kw': float(capacity['effective_power_kw'])}}


def _evcar_v19_apply_da_umbrella(recovery_decision, **kwargs):
    """V21: the DA umbrella of V19F/V20B
    (_evcar_v19_apply_da_umbrella_core, unchanged), then, only when a evcar_v21 item is ON, the V21 share rules
    (_evcar_v21_apply_da). Without the evcar_v21 block (or with every item off) the result is the core result exactly."""
    from evcn.recovery import evcar_v19 as _v19
    updated, fields = _evcar_v19_apply_da_umbrella_core(recovery_decision, **kwargs)
    _m4b = _v19.v21f_on(kwargs['scenario_config'])
    if _m4b:
        _st = getattr(kwargs['scenario_config']['_causal_runtime'], 'evcar_v21_state', None) or {}
        _aid = str(int(kwargs['agent'].agent_id))
        _was_capped = _aid in (_st.get('capped') or {})
    if _v19.v21_any_on(kwargs['scenario_config']):
        updated, fields = _evcar_v21_apply_da(updated, fields, **kwargs)
    if _m4b:
        # V21F M4b: budget neutral need based allocation during the outage (evcar_v19 block comment)
        updated, fields = _evcar_v21f_apply_m4b(updated, fields, **kwargs)
        _cfg = kwargs['scenario_config']
        _st = getattr(_cfg['_causal_runtime'], 'evcar_v21_state', None) or {}
        if (not _was_capped and float(fields['evcar_v19_da_alpha']) >= 1.0 - 1e-9
                and _aid in (_st.get('capped') or {})):
            # the M1 cohort is defined on the FINAL share: a decision M4b raised to 1 does not register the car
            del _st['capped'][_aid]
        if (_v19.v21_on(_cfg, 'da_repayment_topup')
                and _v19.v21_phase(_cfg, float(_cfg['_causal_runtime'].now)) == 'outage'
                and float(fields['evcar_v19_da_alpha']) < 1.0 - 1e-9):
            # V21G: a car whose share M4b LOWERED below 1 (a donor) enters M1's outage cut decision cohort, as any
            # car with a final outage share below 1 (v21f registered only before M4b, so donors with a base share of
            # 1 were missed)
            _st = getattr(_cfg['_causal_runtime'], 'evcar_v21_state', None)
            if _st is None:
                _st = {'capped': {}, 'topups': {}}
                setattr(_cfg['_causal_runtime'], 'evcar_v21_state', _st)
            if _aid not in _st['capped']:
                _evcar_v19_count(_cfg, 'evcar_v21g_m4b_donor_registered')
            _st['capped'][_aid] = True
    if _v19.v21j_any_on(kwargs['scenario_config']) and not (_v19.v21h_any_on(kwargs['scenario_config']) or _v19.v21i_any_on(kwargs['scenario_config'])):
        _evcar_v21d_register_cohort(kwargs['scenario_config'], kwargs['agent'], fields)
    if _v19.v21m_on(kwargs['scenario_config']):
        updated, fields = _evcar_v21m_m12_apply(updated, fields, **kwargs)
    if _v19.v21d_any_on(kwargs['scenario_config']):
        # V21D (folder 175 solutions_v2): M6 needs the outage cut decision cohort; registration only, the share and
        # the decision are returned unchanged
        _evcar_v21d_register_cohort(kwargs['scenario_config'], kwargs['agent'], fields)
    if _v19.v21h_any_on(kwargs['scenario_config']) or _v19.v21i_any_on(kwargs['scenario_config']):
        updated, fields = _evcar_v21h_apply(updated, fields, **kwargs)
    if _v19.v21n_on(kwargs['scenario_config'], 'm13a'):
        updated, fields = _evcar_v21n_m13a_apply(updated, fields, **kwargs)
    if _v19.v21j_on(kwargs['scenario_config'], 'a1'):
        updated, fields = _evcar_v21j_a1_apply(updated, fields, **kwargs)
    if _v19.v21j_on(kwargs['scenario_config'], 'b5'):
        updated, fields = _evcar_v21j_b5_apply(updated, fields, **kwargs)
    if _v19.v21w_on(kwargs['scenario_config'], 's4'):
        # V21W S4 (folder 184): cap only when busy (evcar_v19 V21W block comment)
        updated, fields = _evcar_v21w_s4_apply(updated, fields, **kwargs)
    if _v19.v21x_on(kwargs['scenario_config']):
        # V21X S5 (folder 184): make up charge off the peak (evcar_v19 V21X block comment)
        updated, fields = _evcar_v21x_s5_apply(updated, fields, **kwargs)
    if _v19.v21q_on(kwargs['scenario_config'], 'm16'):
        # V21Q M16 (folder 182 test batch): first morning grid aware DA limit (evcar_v19 V21Q block comment)
        updated, fields = _evcar_v21q_m16_apply(updated, fields, **kwargs)
    return updated, fields


def _evcar_v21x_s5_apply(updated, fields, *, scenario_config: dict, agent, req: dict | None, service_district: int,
                     **_unused):
    """V21X S5: make up charge off the peak during the outage (credit of withheld energy, repaid at low stress)."""
    from dataclasses import replace as _replace
    from evcn.recovery import evcar_v19 as _v19
    from evcn.recovery.v2.bridge import _service_tier_for_alpha
    rt = scenario_config['_causal_runtime']
    now = float(rt.now)
    if req is None or _v19.v21_phase(scenario_config, now) != 'outage':
        return updated, fields
    a = float(fields['evcar_v19_da_alpha'])
    if a <= 1e-12 or a >= 1.0 - 1e-12:
        return updated, fields
    state = getattr(rt, 'evcar_v21_state', None)
    if state is None:
        state = {'capped': {}, 'topups': {}}
        setattr(rt, 'evcar_v21_state', state)
    credit = state.setdefault('evcar_v21x_s5_credit', {})
    aid = str(int(agent.agent_id))
    cfg = scenario_config.get('charging_parameters') or {}
    topup = max(0.0, float(cfg.get('fast_charger_target_soc_percent', 80.0)) - float(agent.current_soc_percent)) / 100.0 \
        * float(agent.battery_capacity_kwh)
    qos = ((scenario_config.get('_latest_closed_recovery_qos') or {}).get('districts') or {})
    lines = (scenario_config.get('_evcar_v19_normal_lines') or {}).get('recovery_lines') or {}
    d = int(service_district)
    live = qos.get(d) if d in qos else qos.get(str(d))
    sr = _v19.district_relative_stress(live, (lines.get(str(d)) or {}).get(_v19.day_type_of(now, _v19.calendar_from_config(scenario_config))))
    low = bool(sr['has_live'] and _v19.v21e_level(sr['excess'], _evcar_v21e_policy_b1(scenario_config)) == 'near_normal')
    c = float(credit.get(aid, 0.0))
    if low and c > 1e-9:
        add = (1.0 - a) * topup
        credit[aid] = max(0.0, c - add)
        _evcar_v19_count(scenario_config, 'evcar_v21x_s5_makeup')
        _evcar_v19_count(scenario_config, 'evcar_v21x_s5_makeup_kwh_x10', int(round(10.0 * add)))
        rule = f"{fields['evcar_v19_da_rule']}|evcar_v21x_s5_makeup"
        sys_state = dict(updated.system_state or {})
        da_state = dict(sys_state.get('evcar_v19_da') or {})
        da_state.update(alpha=1.0, rule=rule)
        sys_state['evcar_v19_da'] = da_state
        updated = _replace(updated, service_alpha_continuous=1.0, service_tier=_service_tier_for_alpha(1.0), system_state=sys_state)
        fields = dict(fields)
        fields['evcar_v19_da_alpha'] = 1.0
        fields['evcar_v19_da_rule'] = rule
        return updated, fields
    credit[aid] = c + (1.0 - a) * topup
    _evcar_v19_count(scenario_config, 'evcar_v21x_s5_credit_added')
    return updated, fields


def _evcar_v21w_s4_apply(updated, fields, *, scenario_config: dict, service_district: int, station_inventory_by_node,
                     station_queues, dark, **_unused):
    """V21W S4: during the outage, a positive DA share becomes 1 when the service district's free port fraction now is
    at or above free_fraction."""
    from dataclasses import replace as _replace
    from evcn.recovery import evcar_v19 as _v19
    from evcn.recovery.v2.bridge import _service_tier_for_alpha
    rt = scenario_config['_causal_runtime']
    if _v19.v21_phase(scenario_config, float(rt.now)) != 'outage':
        return updated, fields
    a = float(fields['evcar_v19_da_alpha'])
    if a <= 1e-12 or a >= 1.0 - 1e-12:
        return updated, fields
    d = int(service_district)
    free = _evcar_v19_district_free(scenario_config, station_inventory_by_node, station_queues, set(dark or ())).get(d, 0)
    ports = 0
    for rows in station_inventory_by_node.values():
        for st in rows:
            if int(st.get('district_id', -1)) == d and int(st['station_id']) in station_queues:
                ports += max(1, int(st['num_chargers']))
    frac = float(free) / ports if ports > 0 else 0.0
    _evcar_v19_count(scenario_config, 'evcar_v21w_s4_decisions')
    if frac < float(_v19.v21w_settings(scenario_config, 's4')['free_fraction']) - 1e-12:
        return updated, fields
    _evcar_v19_count(scenario_config, 'evcar_v21w_s4_uncapped')
    rule = f"{fields['evcar_v19_da_rule']}|evcar_v21w_s4_not_busy"
    sys_state = dict(updated.system_state or {})
    da_state = dict(sys_state.get('evcar_v19_da') or {})
    da_state.update(alpha=1.0, rule=rule)
    sys_state['evcar_v19_da'] = da_state
    updated = _replace(updated, service_alpha_continuous=1.0, service_tier=_service_tier_for_alpha(1.0), system_state=sys_state)
    fields = dict(fields)
    fields['evcar_v19_da_alpha'] = 1.0
    fields['evcar_v19_da_rule'] = rule
    return updated, fields


def _evcar_v21q_m16_apply(updated, fields, *, scenario_config: dict, agent, req: dict | None, service_district: int,
                      **_unused):
    """V21Q M16: first morning grid aware District Charging Agent limit. Share only lowered."""
    from dataclasses import replace as _replace
    from evcn.recovery import evcar_v19 as _v19
    from evcn.recovery.v2.bridge import _service_tier_for_alpha
    if req is None or str(req.get('soc_class')) == 'critical':
        return updated, fields
    s = _v19.v21q_settings(scenario_config, 'm16')
    rt = scenario_config['_causal_runtime']
    now = float(rt.now)
    if not _v19.v21q_first_morning(now, _v19.v20_restoration_h(scenario_config), s['until_hour']):
        return updated, fields
    _evcar_v19_count(scenario_config, 'evcar_v21q_m16_decisions_morning')
    snap = getattr(getattr(rt, 'grid', None), 'last_snapshot', None) or {}
    util = snap.get('evcar_v21q_slack_util')
    if util is None:
        _evcar_v19_count(scenario_config, 'evcar_v21q_m16_no_grid_state')
        return updated, fields
    if float(util) < 1.0 - float(s['headroom_pct']) / 100.0 - 1e-12:
        return updated, fields
    scope = set(snap.get('evcar_v21q_slack_districts') or []) if s['scope'] == 'slack' else set(snap.get('evcar_v21q_shed_order') or [])
    if int(service_district) not in scope:
        return updated, fields
    a = float(fields['evcar_v19_da_alpha'])
    m = _v19.v21q_m16_share(a, s['factor'])
    _evcar_v19_count(scenario_config, 'evcar_v21q_m16_near_limit')
    if m >= a - 1e-12:
        return updated, fields
    _evcar_v19_count(scenario_config, 'evcar_v21q_m16_lowered')
    _evcar_v19_count(scenario_config, f'evcar_v21q_m16_lowered_d{int(service_district)}')
    rule = f"{fields['evcar_v19_da_rule']}|evcar_v21q_m16"
    sys_state = dict(updated.system_state or {})
    da_state = dict(sys_state.get('evcar_v19_da') or {})
    da_state.update(alpha=float(m), rule=rule)
    sys_state['evcar_v19_da'] = da_state
    updated = _replace(updated, service_alpha_continuous=float(m), service_tier=_service_tier_for_alpha(float(m)),
                       system_state=sys_state)
    fields = dict(fields)
    fields['evcar_v19_da_alpha'] = float(m)
    fields['evcar_v19_da_rule'] = rule
    return updated, fields


def _evcar_v21q_m17_offer(*, scenario_config: dict, agent, req: dict, info: dict, origin_district: int, own_station,
                      candidates: list, dark: set[int], layer1, station_inventory_by_node, station_queues, now_abs: float,
                      group: str, out_h) -> dict | None:
    """V21Q M17: first morning spread by the Redistribution Agent (evcar_v19 V21Q block comment). Returns the RA info of
    an offer, or None (the base RA decision follows unchanged)."""
    from evcn.recovery import evcar_v19 as _v19
    s = _v19.v21q_settings(scenario_config, 'm17')
    if req is None or str(req.get('soc_class')) == 'critical':
        return None
    if not _v19.v21q_first_morning(now_abs, _v19.v20_restoration_h(scenario_config), s['until_hour']):
        return None
    _evcar_v19_count(scenario_config, 'evcar_v21q_m17_decisions_morning')
    qos = ((scenario_config.get('_latest_closed_recovery_qos') or {}).get('districts') or {})
    lines = (scenario_config.get('_evcar_v19_normal_lines') or {}).get('recovery_lines') or {}
    day_type = _v19.day_type_of(now_abs, _v19.calendar_from_config(scenario_config))
    rel = {}
    for d in range(1, 7):
        live = qos.get(d) if d in qos else qos.get(str(d))
        rs = _v19.district_relative_stress(live, (lines.get(str(d)) or {}).get(day_type))
        rel[d] = float(rs['uf']) if rs['has_live'] else None
    own_d = int(own_station.get('district_id', origin_district)) if own_station is not None else int(origin_district)
    if own_d in dark or rel.get(own_d) is None or float(rel[own_d]) <= float(s['own_rel_uf']) + 1e-12:
        return None
    _evcar_v19_count(scenario_config, 'evcar_v21q_m17_eligible')
    dest = {d for d in range(1, 7) if d != own_d and d not in dark and rel.get(d) is not None
            and float(rel[d]) <= float(s['dest_rel_uf']) + 1e-12}
    own_h = float(out_h(own_station)) if own_station is not None else (float(candidates[0][0]) if candidates else 0.0)
    free_by_district = _evcar_v19_district_free(scenario_config, station_inventory_by_node, station_queues, dark,
                                            layer1=layer1)
    open_cache: dict[int, tuple[float, bool]] = {}

    def _open(district: int) -> bool:
        if district not in open_cache:
            reserve, _detail = _evcar_v19_reserve(scenario_config, group, district, now_abs)
            open_cache[district] = (reserve, _v19.district_open_for(group, free_by_district.get(district, 0), reserve))
        return open_cache[district][1]

    shown = [row for row in candidates
             if row[3] > 0 and int(row[2].get('district_id', -1)) in dest
             and float(row[0]) - own_h <= float(s['max_extra_min']) / 60.0 + 1e-9
             and _open(int(row[2].get('district_id', -1)))]
    if not shown:
        _evcar_v19_count(scenario_config, 'evcar_v21q_m17_no_offer')
        return None
    chosen = shown[0][2]
    chosen_d = int(chosen.get('district_id', -1))
    out = dict(info)
    out.update({'evcar_v19_managed': True, 'evcar_v19_reason_managed': 'evcar_v21q_m17_first_morning',
                'evcar_v19_chargers_shown': len(shown), 'evcar_v19_free_chargers_shown': int(sum(row[3] for row in shown)),
                'evcar_v19_reserve_by_district': ';'.join(f"{d}:{open_cache[d][0]:.3f}" for d in sorted(open_cache)),
                'evcar_v19_ra_sent': True, 'station': chosen})
    _evcar_v19_count(scenario_config, 'evcar_v21q_m17_sent')
    _evcar_v19_count(scenario_config, f'evcar_v21q_m17_sent_d{own_d}_to_d{chosen_d}')
    return out


def _evcar_v21h_apply(updated, fields, *, scenario_config: dict, agent, req: dict | None, **_unused):
    """V21H: M7 need aware outage floor (share only raised), then the cohort registered on the FINAL outage share
    (a car with a final share below 1 joins; a car this decision registered while its final share is 1 is removed
    only if it was not in the cohort before; M1's own registration ran before on the pre M7 share)."""
    from dataclasses import replace as _replace
    from evcn.recovery import evcar_v19 as _v19
    from evcn.recovery.v2.bridge import _service_tier_for_alpha
    rt = scenario_config['_causal_runtime']
    if _v19.v21_phase(scenario_config, float(rt.now)) != 'outage' or req is None:
        return updated, fields
    a = float(fields['evcar_v19_da_alpha'])
    if ((_v19.v21h_on(scenario_config, 'm7_need_floor') or _v19.v21i_on(scenario_config, 'm7')) and not bool(agent.has_home_charging)
            and str(req.get('soc_class')) != 'critical' and 1e-12 < a < 1.0 - 1e-12
            and req.get('evcar_v21h_m7_need_soc') is not None):
        target = float(scenario_config['charging_parameters'].get('fast_charger_target_soc_percent', 80.0))
        m = _v19.v21h_m7_min_share(soc=float(agent.current_soc_percent), need_soc=float(req['evcar_v21h_m7_need_soc']),
                                   target_soc=target)
        _evcar_v19_count(scenario_config, 'evcar_v21h_m7_decisions')
        if m > a + 1e-12:
            _evcar_v19_count(scenario_config, 'evcar_v21h_m7_raised')
            rule = f"{fields['evcar_v19_da_rule']}|evcar_v21h_m7_floor"
            sys_state = dict(updated.system_state or {})
            da_state = dict(sys_state.get('evcar_v19_da') or {})
            da_state.update(alpha=float(m), rule=rule)
            sys_state['evcar_v19_da'] = da_state
            updated = _replace(updated, service_alpha_continuous=float(m),
                               service_tier=_service_tier_for_alpha(float(m)), system_state=sys_state)
            fields = dict(fields)
            fields['evcar_v19_da_alpha'] = float(m)
            fields['evcar_v19_da_rule'] = rule
    st = getattr(rt, 'evcar_v21_state', None)
    if st is None:
        st = {'capped': {}, 'topups': {}}
        setattr(rt, 'evcar_v21_state', st)
    aid = str(int(agent.agent_id))
    if float(fields['evcar_v19_da_alpha']) < 1.0 - 1e-9:
        if aid not in st['capped']:
            _evcar_v19_count(scenario_config, 'evcar_v21h_cohort_registered_final')
        st['capped'][aid] = True
    elif aid in st['capped'] and not st.setdefault('_h_seen', {}).get(aid):
        # registered by this decision's earlier step on a pre M7 share that M7 raised to 1, and never capped before
        del st['capped'][aid]
    if float(fields['evcar_v19_da_alpha']) < 1.0 - 1e-9:
        st.setdefault('_h_seen', {})[aid] = True
    return updated, fields


def _evcar_v21f_floor_share(scenario_config: dict) -> float:
    """The base policy's lowest class share: min over the NSGA knee's alpha vectors (normal, stressed, outage), read
    once from the controller's policy file and cached on the causal runtime; 0.1 without a readable policy."""
    rt = scenario_config['_causal_runtime']
    fl = getattr(rt, 'evcar_v21f_floor', None)
    if fl is None:
        fl = 0.1
        path = (scenario_config.get('evcar') or {}).get('nsga2_policy_path')
        if path:
            try:
                import json as _json
                from pathlib import Path as _Path
                knee = (_json.loads(_Path(path).read_text()).get('knee') or {})
                vals = [float(x) for k in ('alpha_normal', 'alpha_stressed', 'alpha_outage') for x in (knee.get(k) or [])]
                if vals:
                    fl = min(vals)
            except (OSError, ValueError, TypeError):
                fl = 0.1
        setattr(rt, 'evcar_v21f_floor', float(fl))
    return float(fl)


def _evcar_v21f_apply_m4b(updated, fields, *, scenario_config: dict, agent, req: dict | None, service_district: int,
                      decision: dict | None = None, **_unused):
    """V21F M4b on the share after the umbrella, V19C, V20 and V21 (outage phase only; evcar_v19.v21f_m4b_share)."""
    from dataclasses import replace as _replace
    from evcn.recovery import evcar_v19 as _v19
    from evcn.recovery.v2.bridge import _service_tier_for_alpha
    rt = scenario_config['_causal_runtime']
    if _v19.v21_phase(scenario_config, float(rt.now)) != 'outage' or req is None:
        return updated, fields
    cfg = scenario_config['charging_parameters']
    target = float((decision or {}).get('_gf23_l0_target_soc_percent')
                   or cfg.get('fast_charger_target_soc_percent', 80.0))
    e = max(0.0, (target - float(agent.current_soc_percent)) / 100.0 * float(agent.battery_capacity_kwh))
    led_all = getattr(rt, 'evcar_v21f_ledger', None)
    if led_all is None:
        led_all = {}
        setattr(rt, 'evcar_v21f_ledger', led_all)
    led = led_all.setdefault(int(service_district), {'R': 0.0, 'A': 0.0, 'D': 0.0, 'S': 0.0})
    a = float(fields['evcar_v19_da_alpha'])
    share, tag = _v19.v21f_m4b_share(alpha=a, energy_kwh=e, soc_class=str(req.get('soc_class')),
                                     group=str(req.get('group')),
                                     private_later=(None if 'private_later' not in req else bool(req['private_later'])),
                                     floor_share=_evcar_v21f_floor_share(scenario_config), ledger=led)
    counters = scenario_config.get('_evcar_v19_counters')
    if isinstance(counters, dict):
        counters[f'evcar_v21f_ledger_R_kwh_d{int(service_district)}'] = round(led['R'], 6)
        counters[f'evcar_v21f_ledger_A_kwh_d{int(service_district)}'] = round(led['A'], 6)
    _evcar_v19_count(scenario_config, 'evcar_v21f_m4b_decisions')
    if tag is None:
        return updated, fields
    _evcar_v19_count(scenario_config, f'evcar_v21f_{tag}')
    rule = f"{fields['evcar_v19_da_rule']}|evcar_v21f_{tag}"
    sys_state = dict(updated.system_state or {})
    da_state = dict(sys_state.get('evcar_v19_da') or {})
    da_state.update(alpha=float(share), rule=rule)
    sys_state['evcar_v19_da'] = da_state
    updated = _replace(updated, service_alpha_continuous=float(share),
                       service_tier=_service_tier_for_alpha(float(share)), system_state=sys_state)
    fields = dict(fields)
    fields['evcar_v19_da_alpha'] = float(share)
    fields['evcar_v19_da_rule'] = rule
    return updated, fields


def _evcar_v21d_register_cohort(scenario_config: dict, agent, fields: dict) -> None:
    """V21D: a car joins the outage cut decision cohort when a DA decision for one of its public charges in the
    outage phase (onset <= now < restoration) has a final share below 1 (after the V21 items), the M1 definition of
    engine_v21c (_evcar_v21_apply_da). The cohort lives on the causal runtime (shared with M1; one object per run)."""
    from evcn.recovery import evcar_v19 as _v19
    rt = scenario_config['_causal_runtime']
    if _v19.v21_phase(scenario_config, float(rt.now)) != 'outage':
        return
    if float(fields.get('evcar_v19_da_alpha', 1.0)) >= 1.0 - 1e-9:
        return
    state = getattr(rt, 'evcar_v21_state', None)
    if state is None:
        state = {'capped': {}, 'topups': {}}
        setattr(rt, 'evcar_v21_state', state)
    aid = str(int(agent.agent_id))
    if aid not in state['capped']:
        _evcar_v19_count(scenario_config, 'evcar_v21d_cohort_registered')
    state['capped'][aid] = True


def _evcar_v21_apply_da(updated, fields, *, scenario_config: dict, agent, req: dict | None, service_district: int,
                    station_inventory_by_node, dark: set[int], **_unused):
    """V21 M1 to M3 on the share after the umbrella, the V19C release and V20 (see evcar_v19.V21_ITEMS). Only raises
    the share; the runtime state (cars capped during the outage, top ups used) lives on the causal runtime (V21C)
    (JSON safe dicts) and is read and written only here."""
    from dataclasses import replace as _replace
    from evcn.recovery import evcar_v19 as _v19
    from evcn.recovery.v2.bridge import _service_tier_for_alpha
    now = float(scenario_config['_causal_runtime'].now)
    phase = _v19.v21_phase(scenario_config, now)
    if phase in ('none', 'before'):
        return updated, fields
    rest = _v19.v20_restoration_h(scenario_config)
    alpha = float(fields['evcar_v19_da_alpha'])
    # V21C: the M1 state lives on the causal runtime object, which every (shallow) copy of the scenario
    # configuration shares for the whole run (V21/V21B kept it in scenario_config, which agent day processing copies, so
    # the cohort of cars capped during the outage was lost between copies)
    _rt = scenario_config['_causal_runtime']
    state = getattr(_rt, 'evcar_v21_state', None)
    if state is None:
        state = {'capped': {}, 'topups': {}}
        setattr(_rt, 'evcar_v21_state', state)
    aid = str(int(agent.agent_id))
    top = _v19.v21_settings(scenario_config, 'da_repayment_topup')
    top = top if top['enabled'] else None
    ins = _v19.v21_settings(scenario_config, 'da_release_inside_normal')
    ins = ins if ins['enabled'] else None
    spa = _v19.v21_settings(scenario_config, 'da_outage_spare_release')
    spa = spa if spa['enabled'] else None
    pdb = _v19.v21_settings(scenario_config, 'da_outage_public_debt')
    pdb = pdb if pdb['enabled'] else None
    district = int(service_district)
    req_key = f"{float((req or {}).get('decision_abs_h', now)):.9f}"
    used = state['topups'].get(aid, [])
    rel_excess = None
    if ins is not None and phase == 'post' and district not in dark:
        qos = ((scenario_config.get('_latest_closed_recovery_qos') or {}).get('districts') or {})
        live = qos.get(district) if district in qos else qos.get(str(district))
        lines = (scenario_config.get('_evcar_v19_normal_lines') or {}).get('recovery_lines') or {}
        day_type = _v19.day_type_of(now, _v19.calendar_from_config(scenario_config))
        rs = _v19.district_relative_stress(live, (lines.get(str(district)) or {}).get(day_type))
        rel_excess = float(rs['excess']) if rs['has_live'] else None
    free = chargers = None
    if spa is not None and phase == 'outage' and district not in dark:
        free = float(fields.get('evcar_v19_da_district_free', 0))
        chargers = float(sum(max(1, int(s['num_chargers'])) for rows in station_inventory_by_node.values() for s in rows
                             if int(s.get('district_id', -1)) == district))
    share, tags = _v19.v21_da_share(
        alpha=alpha, phase=phase, now_abs=now, restoration_h=rest, topup=top, inside_normal=ins, spare=spa,
        agent_capped_in_outage=(aid in state['capped'] and _evcar_v21j_a2_ok(scenario_config, district, now)
                                and not (_v19.v21j_on(scenario_config, 'b3') and bool((req or {}).get('private_later')))
                                and not (_v19.v21h_on(scenario_config, 'm1_targeted')
                                                              and bool(agent.has_home_charging))),
        topups_used=len(used),
        request_already_topped=(req_key in used), relative_excess=rel_excess, free_chargers=free,
        district_chargers=chargers, public_debt=pdb,
        private_later=(None if req is None or 'private_later' not in req else bool(req['private_later'])),
        soc_class=(None if req is None else req.get('soc_class')))
    if top is not None and phase == 'outage' and share < 1.0 - 1e-9:
        state['capped'][aid] = True
    _evcar_v19_count(scenario_config, f'evcar_v21_da_decisions_{phase}')
    if not tags:
        return updated, fields
    if 'm1_topup' in tags and req_key not in used:
        state['topups'][aid] = list(used) + [req_key]
    _evcar_v19_count(scenario_config, 'evcar_v21_da_raised')
    for tag in tags:
        _evcar_v19_count(scenario_config, f'evcar_v21_{tag}')
    rule = f"{fields['evcar_v19_da_rule']}|evcar_v21_{'+'.join(tags)}"
    sys_state = dict(updated.system_state or {})
    da_state = dict(sys_state.get('evcar_v19_da') or {})
    da_state.update(alpha=float(share), rule=rule)
    sys_state['evcar_v19_da'] = da_state
    updated = _replace(updated, service_alpha_continuous=float(share),
                       service_tier=_service_tier_for_alpha(float(share)), system_state=sys_state)
    fields = dict(fields)
    fields['evcar_v19_da_alpha'] = float(share)
    fields['evcar_v19_da_rule'] = rule
    return updated, fields


def _evcar_v19_apply_da_umbrella_core(recovery_decision, *, scenario_config: dict, agent, req: dict | None, info: dict | None,
                             service_district: int, station, decision: dict, origin_node: int, distance_lookup,
                             station_inventory_by_node, station_queues, dark: set[int], travel_time_lookup=None):
    """The DA umbrella (spec 11) on the controller's share for one public charge, the same for every controller.
    Returns (updated decision, record fields)."""
    from dataclasses import replace as _replace
    from evcn.recovery import evcar_v19 as _v19
    from evcn.recovery.v2.bridge import _service_tier_for_alpha
    da = _v19.settings(scenario_config, 'da')
    controller_alpha = (float(recovery_decision.service_alpha_continuous)
                        if recovery_decision.service_alpha_continuous is not None
                        else float(service_alpha(recovery_decision.service_tier) or 0.0))
    group = str(req['group'])
    soc_class = str(req['soc_class'])
    ra_sent = bool(info is not None and info.get('evcar_v19_ra_sent'))
    free_by_district = _evcar_v19_district_free(scenario_config, station_inventory_by_node, station_queues, dark,
                                            layer1=_evcar_v19_layer1_view(scenario_config, agent, int(origin_node),
                                                                      travel_time_lookup))
    reserve, _detail = _evcar_v19_reserve(scenario_config, group, int(service_district),
                                      float(scenario_config['_causal_runtime'].now))
    is_open = _v19.district_open_for(group, free_by_district.get(int(service_district), 0), reserve)
    u1_min = _v19.ALPHA_STEP
    if group == 'U1':
        base = float(agent.current_soc_percent)
        if station is not None and distance_lookup is not None and int(station['node']) != int(origin_node):
            km = _lookup_symmetric(distance_lookup, int(origin_node), int(station['node'])) or 0.0
            base -= 100.0 * (float(agent.energy_consumption_kwh_100km) / 100.0) * float(km) / max(float(agent.battery_capacity_kwh), 1e-9)
        own_target = float(decision.get('_gf23_l0_target_soc_percent') or
                           scenario_config['charging_parameters'].get('fast_charger_target_soc_percent', 80.0))
        u1_min = _v19.u1_min_alpha(base_soc=base, own_target_soc=own_target, need_soc=float(req['need_soc_next_stop']))
    alpha, rule = _v19.da_umbrella(controller_alpha, group=group, soc_class=soc_class, ra_sent=ra_sent,
                                   district_open_for_group=is_open, u1_alpha_min=u1_min,
                                   floor_critical=float(da['floor_critical']), floor_low=float(da['floor_low']))
    v19c_fields = {}
    _v20_alpha_umbrella = float(alpha)  # V20: the share after the umbrella, before any release
    _rel_step, _rel_f = _evcar_v19c_release_factor(scenario_config)
    if _v19.v19c_on(scenario_config, 'gradual_release'):
        v19c_fields.update(evcar_v19c_release_step=int(_rel_step), evcar_v19c_release_factor=float(_rel_f),
                           evcar_v19c_da_alpha_umbrella=float(alpha))
        if _rel_step > 0:
            # V19C item 3: the DA cut shrinks to f x the cut after the umbrella (floors kept: 1 - f(1 - a) >= a)
            _evcar_v19_count(scenario_config, 'v19c_release_da_decisions')
            released = _v19.release_share(float(alpha), float(_rel_f))
            if released > float(alpha) + 1e-12:
                _evcar_v19_count(scenario_config, 'v19c_release_da_raised')
                rule = f"{rule}|release_step_{_rel_step}"
            alpha = released
    _v20 = _v19.v20_da_factor(scenario_config, now_abs=float(scenario_config['_causal_runtime'].now),
                              soc_class=soc_class, release_step=int(_rel_step), release_factor=float(_rel_f)) \
        if _v19.v20_any_on(scenario_config) else None
    if _v20 is not None:
        # V20 S1/S4 (folder 169, experimental): the cut factor after restoration (S1) or by SoC class (S4), applied
        # with the V19C release algebra to the share after the umbrella; only raises the share (floors kept)
        _v20_f, _v20_tag = _v20
        _evcar_v19_count(scenario_config, 'evcar_v20_da_decisions')
        _v20_alpha = _v19.release_share(float(_v20_alpha_umbrella), float(_v20_f))
        if _v20_alpha > float(alpha) + 1e-12:
            _evcar_v19_count(scenario_config, 'evcar_v20_da_raised')
            rule = f"{rule}|evcar_v20_{_v20_tag}_f{_v20_f:.3g}"
            alpha = _v20_alpha
    state = dict(recovery_decision.system_state or {})
    state['evcar_v19_da'] = {'controller_alpha': controller_alpha, 'alpha': alpha, 'rule': rule}
    updated = _replace(recovery_decision, service_alpha_continuous=float(alpha),
                       service_tier=_service_tier_for_alpha(float(alpha)), system_state=state)
    counters = scenario_config.get('_evcar_v19_counters')
    if isinstance(counters, dict):
        if rule.startswith('raised'):
            counters['da_umbrella_raised'] = int(counters.get('da_umbrella_raised', 0)) + 1
        if rule == 'u6_u8_district_below_reserve':
            counters['da_u6_u8_deferrals'] = int(counters.get('da_u6_u8_deferrals', 0)) + 1
    # V19B (checker R30, R32, R33): for U1, a car the RA sent, U5 and U7 "never 0" means energy delivered: the share is
    # finished at the charger (_execute_charge_steps_core) with the car's exact SoC and own target, to the smallest grid
    # share that gives at least the public skip threshold (and for U1 the next stop with the reserve), capped at 1.0
    if _v19.v19c_on(scenario_config, 'energy_guard_floors'):
        # V19C item 6: critical and low cars also get at
        # least the public skip threshold (2 kWh)
        energy_floor = _v19.energy_floor_applies(group, ra_sent, soc_class=soc_class, floors=True)
        if energy_floor and not _v19.energy_floor_applies(group, ra_sent):
            _evcar_v19_count(scenario_config, 'v19c_guard_floor_cases')
            v19c_fields['evcar_v19c_guard_floor_case'] = True
    else:
        energy_floor = _v19.energy_floor_applies(group, ra_sent)
    guard = None
    if float(alpha) > 1e-12 and (energy_floor or group == 'U1'):
        guard = {'energy_floor': bool(energy_floor),
                 'u1_need_soc': (float(req['need_soc_next_stop']) if group == 'U1' else None)}
    return updated, {'evcar_v19_da_controller_alpha': controller_alpha, 'evcar_v19_da_alpha': float(alpha), 'evcar_v19_da_rule': rule,
                     'evcar_v19_da_district': int(service_district), 'evcar_v19_da_district_open': bool(is_open),
                     'evcar_v19_da_group_reserve': float(reserve),
                     'evcar_v19_da_district_free': int(free_by_district.get(int(service_district), 0)),
                     'evcar_v19_da_energy_floor': bool(energy_floor), '_evcar_v19_energy_guard': guard, **v19c_fields}


def _evcar_v19_count(scenario_config: dict, key: str, n: int = 1) -> None:
    counters = scenario_config.get('_evcar_v19_counters')
    if isinstance(counters, dict):
        counters[key] = int(counters.get(key, 0)) + int(n)


def _evcar_v19_drive_fields(info: dict | None, origin_node: int, distance_lookup, travel_time_lookup) -> dict:
    """Drive to the charger the RA path chose and the extra drive against the car's own nearest choice (round trip
    activity to charger and back, the engine's lookups; spec 5)."""
    out = {'evcar_v19_chosen_station_id': None, 'evcar_v19_chosen_district': None, 'evcar_v19_drive_km': None, 'evcar_v19_drive_h': None,
           'evcar_v19_extra_drive_km': None, 'evcar_v19_extra_drive_h': None}
    if info is None or info.get('station') is None:
        return out
    st = info['station']
    out['evcar_v19_chosen_station_id'] = int(st['station_id'])
    out['evcar_v19_chosen_district'] = int(st.get('district_id', -1))
    km, h = _evcar_v17_round_trip(distance_lookup, travel_time_lookup, int(origin_node), int(st['node']))
    out['evcar_v19_drive_km'], out['evcar_v19_drive_h'] = km, h
    own = info.get('_own_station')
    if own is not None and km is not None:
        okm, oh = _evcar_v17_round_trip(distance_lookup, travel_time_lookup, int(origin_node), int(own['node']))
        if okm is not None:
            out['evcar_v19_extra_drive_km'] = float(km) - float(okm)
            out['evcar_v19_extra_drive_h'] = float(h) - float(oh)
    return out


def _evcar_v19_row_fields(*, scenario_config: dict, req: dict, info: dict | None, da_fields: dict | None, retry_infos: list,
                      terminal_outcome: str, terminal_event, origin_node: int, distance_lookup, travel_time_lookup) -> dict:
    """The V19 fields of one recovery_actions row (spec 5; point 8.6 and 8.7): the RA and the DA decision of one public
    request in one row, with the decision time and the end time."""
    rt = scenario_config['_causal_runtime']
    private = req.get('private') or {}
    row = {'evcar_v19_decision_time_h': float(req['decision_abs_h']), 'evcar_v19_end_time_h': float(rt.now),
           'evcar_v19_group': str(req['group']), 'evcar_v19_soc_class': str(req['soc_class']),
           'evcar_v19_must_charge': bool(req['must_charge']), 'evcar_v19_private_later': bool(req['private_later']),
           'evcar_v19_home_later': bool(private.get('home_later')), 'evcar_v19_work_later': bool(private.get('work_later')),
           'evcar_v19_work_later_day': private.get('work_later_day')}
    keys = ('evcar_v19_managed', 'evcar_v19_reason_managed', 'evcar_v19_scope', 'evcar_v19_chargers_shown', 'evcar_v19_free_chargers_shown',
            'evcar_v19_empty_list', 'evcar_v19_empty_reason', 'evcar_v19_offline', 'evcar_v19_u1_fallback', 'evcar_v19_sent_to_home_or_work',
            'evcar_v19_ra_sent', 'evcar_v19_own_station_id', 'evcar_v19_reserve_by_district', 'evcar_v19_driver_rule')
    for key in keys:
        row[key] = None if info is None else info.get(key)
    row['evcar_v19_ra_executed'] = info is not None
    row.update(_evcar_v19_drive_fields(info, int(origin_node), distance_lookup, travel_time_lookup))
    for key in ('evcar_v19_da_controller_alpha', 'evcar_v19_da_alpha', 'evcar_v19_da_rule', 'evcar_v19_da_district',
                'evcar_v19_da_district_open', 'evcar_v19_da_group_reserve', 'evcar_v19_da_district_free', 'evcar_v19_da_energy_floor'):
        row[key] = None if da_fields is None else da_fields.get(key)
    row['evcar_v19_retry_decisions'] = len(retry_infos or [])
    row['evcar_v19_retry_managed'] = sum(1 for r in (retry_infos or []) if r.get('evcar_v19_managed'))
    row['evcar_v19_retry_offline'] = sum(1 for r in (retry_infos or []) if r.get('evcar_v19_offline'))
    last = (retry_infos or [None])[-1]
    row['evcar_v19_last_retry_da_alpha'] = None if last is None else last.get('evcar_v19_da_alpha')
    row['evcar_v19_last_retry_group'] = None if last is None else last.get('evcar_v19_retry_group')
    row['evcar_v19_crowded_lit_within'] = None if info is None else info.get('evcar_v19_crowded_lit_within')
    outcome = str(terminal_outcome)
    if outcome == 'sent_to_home_or_work':
        ra_outcome = 'sent_to_home_or_work'
    elif outcome == 'served':
        wait = None
        if isinstance(terminal_event, dict):
            wait = terminal_event.get('public_chain_physical_wait_h', terminal_event.get('queue_wait_h'))
        ra_outcome = 'waited' if (wait is not None and float(wait) > 1e-9) else 'served'
    elif outcome == 'deferred_by_district_agent' or outcome.startswith('deferred:evcar_defer'):
        ra_outcome = 'deferred_by_district_agent'
    else:
        ra_outcome = 'gave_up'
    if info is not None and info.get('evcar_v19_offline'):
        ra_outcome = 'offline_' + ra_outcome
    row['evcar_v19_ra_outcome'] = ra_outcome
    from evcn.recovery import evcar_v19 as _v19
    if _v19.v19c_any_on(scenario_config):
        # V19C: what the buffer (item 1), the district limit (item 5), the hold (item 2), the gradual switch off
        # (item 3) and the extended energy guard (item 6) did for this request (first attempt; retries summed)
        for key in ('evcar_v19c_buffer_removed', 'evcar_v19c_buffer_changed_choice', 'evcar_v19c_limit_removed',
                    'evcar_v19c_limit_changed_choice', 'evcar_v19c_limit_districts_over', 'evcar_v19c_limit_u1_exempt'):
            row[key] = None if info is None else info.get(key)
        for key in ('evcar_v19c_release_step', 'evcar_v19c_release_factor', 'evcar_v19c_da_alpha_umbrella',
                    'evcar_v19c_guard_floor_case'):
            value = None if da_fields is None else da_fields.get(key)
            if value is None and info is not None:
                value = info.get(key)
            row[key] = value
        row['evcar_v19c_hold'] = bool(info is not None and info.get('evcar_v19_ra_sent') and not info.get('evcar_v19_u1_fallback')
                                  and _v19.v19c_on(scenario_config, 'hold_ra_sent'))
        row['evcar_v19c_retry_buffer_changed_choice'] = sum(1 for r in (retry_infos or []) if r.get('evcar_v19c_buffer_changed_choice'))
        row['evcar_v19c_retry_limit_changed_choice'] = sum(1 for r in (retry_infos or []) if r.get('evcar_v19c_limit_changed_choice'))
    if _v19.v19d_on(scenario_config, 'method_openings'):
        # V19D: the method openings of the lit districts and the room of this request's group (first attempt),
        # whether the room cut the list, and the retries' cuts
        for key in ('evcar_v19_opening', 'evcar_v19_room', 'evcar_v19d_opening_source', 'evcar_v19d_opening_cut',
                    'evcar_v19d_opening_changed_choice'):
            row[key] = None if info is None else info.get(key)
        row['evcar_v19d_retry_opening_cut'] = sum(int(r.get('evcar_v19d_opening_cut') or 0) for r in (retry_infos or []))
        row['evcar_v19d_retry_opening_changed_choice'] = sum(1 for r in (retry_infos or [])
                                                         if r.get('evcar_v19d_opening_changed_choice'))
    return row

def _evcar_v16_free_charger_rule(scenario_config: dict) -> bool:
    """V16: station_selection.choice_rule.

    'nearest_reachable' (default, absent key): the V15 choice, unchanged. 'nearest_with_free_charger': at the charging
    decision and at every retry the driver takes the nearest reachable station building (station row, not the pooled
    node) in the districts it may search that has at least one compatible charger free now (sessions in service below
    the building's chargers; no queue, no cars on their way, no identities); none: the V15 choice. Chronological runs
    only (the free count is the chronological runtime's live occupancy)."""
    rule = str((scenario_config.get("station_selection") or {}).get("choice_rule", "nearest_reachable")).strip().lower()
    if rule not in EVCAR_V16_CHOICE_RULES:
        raise ValueError(f"station_selection.choice_rule must be one of {EVCAR_V16_CHOICE_RULES}, got {rule!r}")
    if rule == "nearest_with_free_charger" and not bool(scenario_config.get("_causal_enabled")):
        raise ValueError("station_selection.choice_rule='nearest_with_free_charger' needs the chronological runtime")
    return rule == "nearest_with_free_charger"


def _evcar_v16_building_has_free_charger(agent, station: dict, station_queues, evcar_v19_layer1=None) -> bool:
    """V16: the building fits the car (station_is_eligible, as today) and has a free charger now: the sessions in
    service (current_active_count, published by the chronological runtime) are fewer than its chargers.
    V19 (layer 1, section 85): with a layer 1 view, also minus the cars that reach the building first."""
    if not station_is_eligible(agent, station):
        return False
    if evcar_v19_layer1 is not None:
        return evcar_v19_layer1.visible_free(station, station_queues) > 0
    queue = station_queues.get(int(station["station_id"])) if station_queues is not None else None
    if queue is None:
        return False
    return int(getattr(queue, "current_active_count", 0)) < max(1, int(station["num_chargers"]))


def _evcar_v16_nearest_node_with_free_building(
    agent: EVAgentState,
    current_node: int,
    graph: nx.DiGraph,
    node_queue_view: dict[int, StationQueue],
    outage_districts: set[int],
    excluded_nodes: set[int] | None,
    allowed_districts: set[int] | None,
    station_inventory_by_node: dict[int, list[dict]] | None,
    station_queues: dict[int, StationQueue] | None,
    excluded_station_ids: set[int] | None = None,
    evcar_v19_layer1=None,
) -> int | None:
    """V16: the node of the nearest reachable building with a free compatible charger, or None.

    Candidates and travel times are today's (reachable_station_nodes_by_travel_time: same districts, outage exclusion,
    reachability radius and fastest path). Buildings on one node share the node's travel time; the building is then taken
    by _choose_station_on_node among that node's free buildings. Buildings in excluded_station_ids (failed earlier in the
    same search chain) are skipped one by one, not their whole node."""
    if station_inventory_by_node is None or station_queues is None:
        return None
    from evcn.charging.station_selection import reachable_station_nodes_by_travel_time
    agent_view = {
        "current_soc_percent": float(agent.current_soc_percent),
        "battery_capacity_kwh": float(agent.battery_capacity_kwh),
        "energy_consumption_kwh_100km": float(agent.energy_consumption_kwh_100km),
    }
    failed = {int(s) for s in (excluded_station_ids or ())}
    _hold_seen = len(evcar_v19_layer1.hold_hidden) if evcar_v19_layer1 is not None else 0
    for node, _travel_h, _distance_km in reachable_station_nodes_by_travel_time(
        agent=agent_view,
        current_node=current_node,
        graph=graph,
        station_queues=node_queue_view,
        outage_districts=set(outage_districts or set()),
        excluded_nodes=(set(excluded_nodes) if excluded_nodes else None),
        allowed_districts=allowed_districts,
    ):
        for station in station_inventory_by_node.get(int(node), []):
            if int(station["station_id"]) in failed:
                continue
            if _evcar_v16_building_has_free_charger(agent, station, station_queues, evcar_v19_layer1):
                if evcar_v19_layer1 is not None and len(evcar_v19_layer1.hold_hidden) > _hold_seen:
                    _evcar_v19c_hold_effect(evcar_v19_layer1, 'driver_choice', evcar_v19_layer1.hold_hidden[_hold_seen:],
                                        int(station["station_id"]))
                return int(node)
    if evcar_v19_layer1 is not None and len(evcar_v19_layer1.hold_hidden) > _hold_seen:
        _evcar_v19c_hold_effect(evcar_v19_layer1, 'driver_choice', evcar_v19_layer1.hold_hidden[_hold_seen:], None)
    return None


def _select_station_node(
    agent: EVAgentState,
    current_node: int,
    graph: nx.DiGraph,
    node_queue_view: dict[int, StationQueue],
    outage_districts: set[int],
    saturation_aware: bool = False,
    excluded_nodes: set[int] | None = None,
    allowed_districts: set[int] | None = None,
    station_inventory_by_node: dict[int, list[dict]] | None = None,
    current_state_only: bool = False,
    free_charger_rule: bool = False,
    station_queues: dict[int, StationQueue] | None = None,
    free_rule_excluded_nodes: set[int] | None = None,
    free_rule_excluded_station_ids: set[int] | None = None,
    evcar_v19_layer1=None,
) -> int | None:
    if free_charger_rule:
        # V16 (point 1): the nearest reachable station building with a free compatible charger now; none: today's
        # choice below (nearest reachable). free_rule_excluded_nodes replaces excluded_nodes for this search when a
        # retry excludes buildings (free_rule_excluded_station_ids) rather than whole nodes.
        _evcar_v16_node = _evcar_v16_nearest_node_with_free_building(
            agent=agent,
            current_node=current_node,
            graph=graph,
            node_queue_view=node_queue_view,
            outage_districts=outage_districts,
            excluded_nodes=(excluded_nodes if free_rule_excluded_nodes is None else free_rule_excluded_nodes),
            allowed_districts=allowed_districts,
            station_inventory_by_node=station_inventory_by_node,
            station_queues=station_queues,
            excluded_station_ids=free_rule_excluded_station_ids,
            evcar_v19_layer1=evcar_v19_layer1,
        )
        if _evcar_v16_node is not None:
            return _evcar_v16_node
    if station_inventory_by_node is not None:
        incompatible_nodes = {
            int(node) for node, rows in station_inventory_by_node.items()
            if rows and all(not station_is_eligible(agent, row) for row in rows)
        }
        excluded_nodes = set(excluded_nodes or set()) | incompatible_nodes
    agent_view = {
        "current_soc_percent": float(agent.current_soc_percent),
        "battery_capacity_kwh": float(agent.battery_capacity_kwh),
        "energy_consumption_kwh_100km": float(agent.energy_consumption_kwh_100km),
    }
    if outage_districts:
        return select_station_outage(
            agent=agent_view,
            current_node=current_node,
            graph=graph,
            station_queues=node_queue_view,
            outage_districts=outage_districts,
            saturation_aware=saturation_aware,
            excluded_nodes=excluded_nodes,
            allowed_districts=allowed_districts,
            current_state_only=current_state_only,
        )
    return select_station_normal(
        agent=agent_view,
        current_node=current_node,
        graph=graph,
        station_queues=node_queue_view,
        saturation_aware=saturation_aware,
        excluded_nodes=excluded_nodes,
        allowed_districts=allowed_districts,
        current_state_only=current_state_only,
    )


def _nearest_station_node_any_range(graph, node_queue_view, current_node, outage_districts, excluded_nodes,
                                    agent=None, station_inventory_by_node=None):
    """Nearest eligible charger regardless of range (used only for an empty-car tow).

    gridfix28 keeps the established dev27-P2 recovery rule but makes the new
    data-gated connector/access restrictions apply to recovery destinations as
    well as ordinary station choice.
    """
    if agent is not None and station_inventory_by_node is not None:
        incompatible = {
            int(node) for node, rows in station_inventory_by_node.items()
            if rows and all(not station_is_eligible(agent, row) for row in rows)
        }
        excluded_nodes = set(excluded_nodes or set()) | incompatible
    far = {"current_soc_percent": 100.0, "battery_capacity_kwh": 1.0e9, "energy_consumption_kwh_100km": 1.0}
    if outage_districts:
        return select_station_outage(agent=far, current_node=current_node, graph=graph, station_queues=node_queue_view,
                                     outage_districts=outage_districts, saturation_aware=False,
                                     excluded_nodes=(excluded_nodes or None), allowed_districts=None)
    return select_station_normal(agent=far, current_node=current_node, graph=graph, station_queues=node_queue_view,
                                 saturation_aware=False, excluded_nodes=(excluded_nodes or None), allowed_districts=None)


def _gf22_reachable_station_node(agent, current_node, graph, node_queue_view, outage_districts, excluded_nodes,
                                 allowed_districts, station_inventory_by_node=None):
    """gridfix22 (fix 7): the selector's choice (select_station_normal / select_station_outage, nearest by drive time,
    same filters) among the chargers the car can reach with the energy left in its battery: the selector's agent view is
    given the reachability margin back, so its usable energy is the battery's whole remaining energy."""
    from evcn.charging.station_selection import _selection_config
    margin_pp = 100.0 * float(_selection_config()["reachability_margin_fraction_of_battery"])
    view = {"current_soc_percent": max(0.0, float(agent.current_soc_percent)) + margin_pp,
            "battery_capacity_kwh": float(agent.battery_capacity_kwh),
            "energy_consumption_kwh_100km": float(agent.energy_consumption_kwh_100km)}
    if station_inventory_by_node is not None:
        incompatible = {
            int(node) for node, rows in station_inventory_by_node.items()
            if rows and all(not station_is_eligible(agent, row) for row in rows)
        }
        excluded_nodes = set(excluded_nodes or set()) | incompatible
    if outage_districts:
        return select_station_outage(agent=view, current_node=current_node, graph=graph, station_queues=node_queue_view,
                                     outage_districts=outage_districts, saturation_aware=False,
                                     excluded_nodes=excluded_nodes, allowed_districts=allowed_districts)
    return select_station_normal(agent=view, current_node=current_node, graph=graph, station_queues=node_queue_view,
                                 saturation_aware=False, excluded_nodes=excluded_nodes, allowed_districts=allowed_districts)


def _gf22_nodes_all_failed(station_inventory_by_node, failed_station_ids) -> set[int]:
    """gridfix22 (fix 2): nodes every charger of which already failed in the search chain (the node search skips them)."""
    if not failed_station_ids:
        return set()
    return {int(n) for n, rows in station_inventory_by_node.items()
            if rows and all(int(s["station_id"]) in failed_station_ids for s in rows)}


def _evcar_queue_pressure(
    node_queue_view: dict[int, StationQueue],
    candidate_districts: set[int] | None,
) -> float:
    district_filter = None if candidate_districts is None else {int(d) for d in candidate_districts}
    pressures = []
    for queue in node_queue_view.values():
        district_id = getattr(queue, "district_id", None)
        if district_filter is not None and district_id is not None and int(district_id) not in district_filter:
            continue
        current = float(getattr(queue, "current_queue_length", 0.0))
        chargers = max(1.0, float(getattr(queue, "num_chargers", 1.0)))
        pressures.append(min(1.0, current / chargers))
    if not pressures:
        return 0.0
    return float(max(pressures))


def _controller_time_since_outage_h(
    scenario_config: dict,
    day: int,
    hour_in_day: float,
) -> float:
    """Elapsed hours since the configured outage onset at this decision.

    The inherited bridge always emitted zero, preventing controllers from
    observing progression through the recovery horizon. Before onset and in
    normal cases the causal value is zero.
    """
    outage = scenario_config.get("outage") or {}
    if not bool(outage.get("enabled", False)):
        return 0.0
    absolute_h = (float(day) - 1.0) * 24.0 + float(hour_in_day)
    onset_h = (
        (float(outage.get("injection_day", 1)) - 1.0) * 24.0
        + float(outage.get("outage_start_hour", 0.0))
    )
    return float(max(0.0, absolute_h - onset_h))


def _build_per_district_state(
    node_queue_view: dict[int, StationQueue],
    current_outage_districts,
    current_shed_districts,
    current_relay_isolated_districts,
    prev_qos: dict | None = None,
    causal_qos: dict | None = None,
    use_causal_service_state: bool = False,
) -> dict[int, dict]:
    """Construct the per-district observation dict consumed by the v2 bridge.

    The simulator computes queue/charger occupancy at agent decision time
    locally in `node_queue_view`; we collapse it into a per-district scalar
    (max queue / chargers). The grid-stress fields (UF / TLR / NVD / r_conn)
    are not available locally at the agent-day level — we approximate them
    by tagging outage / shed / relay-isolated districts with a stress flag,
    which is sufficient for the v2 controllers' if-then / fuzzy / market
    logic to differentiate among districts.
    """
    per: dict[int, dict] = {}
    for d in range(1, 7):
        per[d] = {
            "queue_pressure": 0.0,
            "r_conn": 1.0,
            "mean_wait_h": 0.0,
            "utilization_factor": 0.7,
            "line_loading": 0.7,
            "voltage_deviation": 0.005,
        }
    # X.26 OBSERVATION FIX (2026-05-19): the controller
    # grid-stress (adaptive_fuzzy s_value) reads utilization_factor from
    # the prev-day DISTRICT-MEAN uf, which dilutes a single saturated
    # node (own uf~5) across many idle nodes -> s_value~0 -> the DA's
    # high-SoC defer never engages and RA's inverse-grid-stress never
    # steers away (CONCERNS_AUDIT X.26). Track the LIVE WORST-STATION
    # uncapped utilization (same node_queue_view source as
    # queue_pressure) so the controller sees the real node-level overload.
    _live_worst_util: dict[int, float] = {}
    for queue in node_queue_view.values():
        d = getattr(queue, "district_id", None)
        if d is None:
            continue
        d_i = int(d)
        if d_i not in per:
            continue
        current = float(getattr(queue, "current_queue_length", 0.0))
        chargers = max(1.0, float(getattr(queue, "num_chargers", 1.0)))
        per[d_i]["queue_pressure"] = max(
            per[d_i]["queue_pressure"], min(1.0, current / chargers)
        )
        # uncapped (>1 possible) worst-station saturation for stress
        _live_worst_util[d_i] = max(
            _live_worst_util.get(d_i, 0.0), current / chargers
        )
    # ===== FIX M2 (2026-05-18) =================================
    # Feed the controllers the PREVIOUS day's MEASURED per-district
    # grid state (utilisation / line loading / voltage deviation /
    # reliability) instead of hardcoded constants. This is standard
    # feedback control: day-N power flow can only be solved after
    # day-N agent decisions, so the controller acts on the most recent
    # available measurement (day N-1). Day 1 / no history -> nominal
    # defaults above. Outage/shed/relay membership is still applied
    # below as an ADDITIONAL stress signal (max of measured vs stamped),
    # so a known-dead district reads stressed even if its last
    # measurement predates the event.
    if prev_qos:
        for d in range(1, 7):
            q = prev_qos.get(d) or prev_qos.get(str(d))
            if not q:
                continue
            per[d]["utilization_factor"] = float(q.get("uf", per[d]["utilization_factor"]))
            per[d]["line_loading"] = float(q.get("tlr", per[d]["line_loading"]))
            per[d]["voltage_deviation"] = float(q.get("nvd", per[d]["voltage_deviation"]))
            per[d]["r_conn"] = float(q.get("r_conn", per[d]["r_conn"]))
            per[d]["mean_wait_h"] = float(q.get("wt_h", per[d]["mean_wait_h"]))
    # ===== end FIX M2 ==========================================
    # The EVCAR study controller-integration v2: when explicitly selected, replace
    # the stale previous-day service quantities with the latest causal
    # closed-bin values used by the activation gate.  Electrical quantities
    # remain the most recently solved grid measurements; this snapshot only
    # owns UF, connection reliability and physically experienced wait.
    if use_causal_service_state and causal_qos:
        districts = causal_qos.get("districts", causal_qos)
        for d in range(1, 7):
            q = districts.get(d) or districts.get(str(d))
            if not q:
                continue
            per[d]["utilization_factor"] = float(
                q.get("uf", per[d]["utilization_factor"])
            )
            per[d]["r_conn"] = float(q.get("reliability", per[d]["r_conn"]))
            per[d]["mean_wait_h"] = float(
                q.get("wait_p95_min", 60.0 * per[d]["mean_wait_h"])
            ) / 60.0
    outage_set = set()
    for src in (current_outage_districts, current_shed_districts,
                current_relay_isolated_districts):
        if not src:
            continue
        outage_set |= {int(x) for x in src}
    for d in outage_set:
        if d in per:
            # max(measured, stamped) so membership never lowers a
            # genuinely-high measured stress, and a freshly-dead
            # district still reads stressed.
            per[d]["utilization_factor"] = max(per[d]["utilization_factor"], 1.25)
            per[d]["line_loading"] = max(per[d]["line_loading"], 1.18)
            per[d]["voltage_deviation"] = max(per[d]["voltage_deviation"], 0.045)
            per[d]["r_conn"] = min(per[d]["r_conn"], 0.55)
            per[d]["mean_wait_h"] = max(per[d]["mean_wait_h"], 0.8)
    # X.26: lift utilization_factor to the LIVE worst-station saturation
    # (uncapped) so a single jammed node raises the controller s_value
    # even when the prev-day district-mean uf is diluted to ~0. Applied
    # last so neither prev-day mean nor outage-stamp can lower it.
    for d in range(1, 7):
        if d in per and not use_causal_service_state:
            per[d]["utilization_factor"] = max(
                float(per[d]["utilization_factor"]),
                float(_live_worst_util.get(d, 0.0)),
            )
    return per


def _choose_station_on_node(
    selected_node: int | None,
    station_inventory_by_node: dict[int, list[dict]],
    station_queues: dict[int, StationQueue],
    station_end_times: dict[int, list[float]],
    current_time_h: float,
    excluded_station_ids=None,
    agent=None,
    current_state_only: bool = False,
    free_charger_rule: bool = False,
    evcar_v19_layer1=None,
) -> dict | None:
    if selected_node is None:
        return None
    candidates = station_inventory_by_node.get(int(selected_node), [])
    if excluded_station_ids:  # gridfix22 (fix 2): chargers that already failed in the search chain
        candidates = [s for s in candidates if int(s["station_id"]) not in excluded_station_ids]
    if agent is not None:
        candidates = [s for s in candidates if station_is_eligible(agent, s)]
    if free_charger_rule and agent is not None:
        # V16 (point 1): only the node's buildings with a free compatible charger now, when there is one (the ranking
        # below then breaks the tie between them); none free: the node's buildings as today (the V15 fallback)
        _evcar_v16_free = [s for s in candidates if _evcar_v16_building_has_free_charger(agent, s, station_queues, evcar_v19_layer1)]
        if _evcar_v16_free:
            candidates = _evcar_v16_free
    if not candidates:
        return None
    ranked = []
    for station in candidates:
        station_id = int(station["station_id"])
        if current_state_only:
            # Choose from current compatible-point occupancy only.  The remote
            # physical waiting line is not pre-departure information; it becomes
            # observable only after physical arrival.
            cap = max(1, int(station["num_chargers"]))
            observed = max(0, int(station_queues[station_id].current_active_count))
            ranked.append(
                (
                    0 if observed < cap else 1,
                    float(observed) / float(cap),
                    -cap,
                    -float(station["power_kw"]),
                    station_id,
                )
            )
            continue
        reservations = _gf21_unexpired_at(station_end_times, station_id, float(current_time_h))  # gridfix21 (S2)
        active = _active_station_reservations(reservations, float(current_time_h))
        station_end_times[station_id] = reservations
        if not getattr(station_queues[station_id], '_causal_managed', False):
            station_queues[station_id].current_queue_length = len(active)
        # gridfix21 (S5): the earliest active end only when every port is busy (it was sorted for every station; min of
        # the same floats is the first element of the sorted list)
        predicted_start_time_h = (
            float(current_time_h)
            if len(active) < int(station["num_chargers"])
            else float(min(float(end_time) for _start_time, end_time in active))
        )
        predicted_wait_h = max(0.0, predicted_start_time_h - float(current_time_h))
        live_occupancy = float(len(active)) / max(1.0, float(station["num_chargers"]))
        cumulative_load = (
            float(len(station_queues[station_id].arrival_times_h))
            / max(1.0, float(station["num_chargers"]))
        )
        ranked.append(
            (
                predicted_wait_h,
                live_occupancy,
                cumulative_load,
                -int(station["num_chargers"]),
                -float(station["power_kw"]),
                int(station_id),
            )
        )
    best_station_id = min(ranked)[-1]
    return next(station for station in candidates if int(station["station_id"]) == best_station_id)

def _compute_outage_lead_h(scenario_config: dict, day: int, hour_in_day: float) -> float | None:
    """helper: hours until announced outage starts (None = no announce / already active / already past)."""
    outage_cfg = scenario_config.get("outage") or {}
    if not outage_cfg.get("enabled", False):
        return None
    lead_cfg = (scenario_config.get("outage_behaviour") or {}).get("awareness_lead_h", 0.0)
    if float(lead_cfg) <= 0.0:
        return None
    start_abs_h = (int(outage_cfg["injection_day"]) - 1) * 24.0 + float(outage_cfg["outage_start_hour"])
    now_abs_h = (int(day) - 1) * 24.0 + float(hour_in_day)
    remaining = start_abs_h - now_abs_h
    if remaining <= 0.0 or remaining > float(lead_cfg):
        return None
    return float(remaining)

def _is_in_rebound_window(scenario_config: dict, day: int, hour_in_day: float) -> bool:
    """Legacy alias: equivalent to is_in_elevated_window.

    Kept for backward-compat with code paths that read it; new code
    should use is_in_elevated_window."""
    return is_in_elevated_window(scenario_config, day, hour_in_day)

def is_in_partial_charging_window(scenario_config: dict, day: int, hour_in_day: float) -> bool:
    """v5 PARTIAL CHARGING: returns True iff partial-charging is currently
    enforced for the requested time, given the scenario's `partial_charging`
    block. Active starts at outage_start + awareness_lag_h (default 1 h to
    match the DSO communication lag). Active ends at either outage end
    (`active_window: 'outage'`) or elevated-window end (`active_window:
    'elevated'`). Partial-charging is OFF outside this window.
    """
    pc = scenario_config.get("partial_charging") or {}
    if not bool(pc.get("enabled", False)):
        return False
    outage_cfg = scenario_config.get("outage") or {}
    if not outage_cfg.get("enabled", False):
        return False
    duration_h = float(outage_cfg.get("outage_duration_h", 0.0))
    if duration_h <= 0.0:
        return False
    awareness_lag_h = float(pc.get("awareness_lag_h", 1.0))
    start_abs_h = (int(outage_cfg["injection_day"]) - 1) * 24.0 + float(outage_cfg["outage_start_hour"])
    active_start = start_abs_h + awareness_lag_h
    window_type = str(pc.get("active_window", "outage")).lower()
    if window_type == "outage":
        active_end = start_abs_h + duration_h
    elif window_type == "elevated":
        bc = scenario_config.get("outage_behaviour") or {}
        if duration_h < 24.0:
            mult = float(bc.get("elevated_window_multiplier_below_24h", 1.5))
        elif duration_h <= 48.0:
            mult = float(bc.get("elevated_window_multiplier_24_48h", 1.7))
        else:
            mult = float(bc.get("elevated_window_multiplier_above_48h", 2.0))
        active_end = start_abs_h + duration_h + mult * duration_h
    else:
        return False
    now_abs_h = (int(day) - 1) * 24.0 + float(hour_in_day)
    return active_start <= now_abs_h < active_end

def apply_fractional_target_cap(
    target_soc_percent: float,
    current_soc_percent: float,
    fraction: float,
) -> float:
    """Apply a partial-charging fraction to the already chosen target.

    The operational response study partial charging and EVCAR district service control both use this
    same target-delta operation. The target passed in here is the inherited
    simulator target after layer choice and fast-charger target caps.
    """
    cap_fraction = max(0.0, min(1.0, float(fraction)))
    requested_delta = max(0.0, float(target_soc_percent) - float(current_soc_percent))
    return float(current_soc_percent) + cap_fraction * requested_delta


def apply_partial_charging_cap(
    target_soc_percent: float,
    current_soc_percent: float,
    scenario_config: dict,
    day: int,
    hour_in_day: float,
) -> float:
    """v5 PARTIAL CHARGING: deliver only `cap_percent` percent of the
    requested top-up energy. The "request" is defined as the agent's
    natural target minus current SoC: e.g. an agent at 30 % wanting to
    reach 90 % has a 60-pp request; with cap_percent=50 the partial
    target is 30 + 0.50 * 60 = 60 %. With cap_percent=30 it is 48 %.

    Applied at every target_soc_percent assignment site (overnight
    branch, L1_home, L2_work, L0_safety, L3_public) inside _execute_charge.
    Outside the partial-charging window, returns the original target
    untouched.
    """
    pc = scenario_config.get("partial_charging") or {}
    if not bool(pc.get("enabled", False)):
        return target_soc_percent
    if not is_in_partial_charging_window(scenario_config, int(day), float(hour_in_day)):
        return target_soc_percent
    fraction = float(pc.get("cap_percent", 100.0)) / 100.0
    return apply_fractional_target_cap(target_soc_percent, current_soc_percent, fraction)

def _elevated_window_multiplier(duration_h: float, behaviour_cfg: dict) -> float:
    """. Multiplier for the post-outage extension."""
    if duration_h < 24.0:
        return float(behaviour_cfg.get("elevated_window_multiplier_below_24h", 1.5))
    if duration_h <= 48.0:
        return float(behaviour_cfg.get("elevated_window_multiplier_24_48h", 1.7))
    return float(behaviour_cfg.get("elevated_window_multiplier_above_48h", 2.0))

def is_in_elevated_window(scenario_config: dict, day: int, hour_in_day: float) -> bool:
    """unified elevated-outage-window gate.

    Window:
      [outage_start + delay,
       outage_start + outage_duration + multiplier * outage_duration]

    where delay defaults to 3 h and multiplier is duration-dependent
    (1.5 / 1.7 / 2.0 for short / mid / long outages).

    Returns True iff the requested time falls inside this window.
    """
    outage_cfg = scenario_config.get("outage") or {}
    if not outage_cfg.get("enabled", False):
        return False
    behaviour_cfg = scenario_config.get("outage_behaviour") or {}
    delay_h = float(behaviour_cfg.get("elevated_window_delay_h", 3.0))
    duration_h = float(outage_cfg.get("outage_duration_h", 0.0))
    if duration_h <= 0.0:
        return False
    multiplier = _elevated_window_multiplier(duration_h, behaviour_cfg)
    start_abs_h = (int(outage_cfg["injection_day"]) - 1) * 24.0 + float(outage_cfg["outage_start_hour"])
    elev_start = start_abs_h + delay_h
    elev_end = start_abs_h + duration_h + multiplier * duration_h
    now_abs_h = (int(day) - 1) * 24.0 + float(hour_in_day)
    return elev_start <= now_abs_h <= elev_end

def is_outage_active_with_awareness_delay(scenario_config: dict, day: int, hour_in_day: float) -> bool:
    """Outage as PERCEIVED by the agent.

    The agent learns about the outage `awareness_delay_after_outage_start_h`
    hours AFTER it actually begins (DSO communication lag for unannounced
    outages, ). Before the delay elapses, the outage is
    physically active but the agent does not adjust behaviour.
    """
    outage_cfg = scenario_config.get("outage") or {}
    if not outage_cfg.get("enabled", False):
        return False
    behaviour_cfg = scenario_config.get("outage_behaviour") or {}
    delay_h = float(behaviour_cfg.get("awareness_delay_after_outage_start_h", 0.0))
    start_abs_h = (int(outage_cfg["injection_day"]) - 1) * 24.0 + float(outage_cfg["outage_start_hour"])
    duration_h = float(outage_cfg.get("outage_duration_h", 0.0))
    end_abs_h = start_abs_h + duration_h
    now_abs_h = (int(day) - 1) * 24.0 + float(hour_in_day)
    return (start_abs_h + delay_h) <= now_abs_h <= end_abs_h

def perceived_outage_districts_at(scenario_config: dict, day: int, hour_in_day: float) -> set[int]:
    """Districts the agent BELIEVES are outaged at this moment.

    Honours the awareness-delay window: returns the empty set during the
    DSO-communication lag period even though the physical outage is active.
    After the lag elapses (and through outage end), returns the full
    configured outage_districts set. Use this in BEHAVIOURAL paths
    (trip-chain adaptation, panic, station search candidate filtering).
    Use the physical ``outage_districts_at`` for power-availability gating
    (chargers physically dead).
    """
    if not is_outage_active_with_awareness_delay(scenario_config, day, hour_in_day):
        return set()
    outage_cfg = scenario_config.get("outage") or {}
    return {int(d) for d in outage_cfg.get("outage_districts", [])}

def _trip_adaptation_outage_districts(scenario_config: dict, day: int, hour_in_day: float) -> set[int]:
    """Outage districts known to the driver when the day plan is sampled.

    For unannounced outages this must not look ahead to outages that happen
    later in the same day. If a scenario explicitly configures an announcement
    lead time, allow adaptation only inside that lead window.  Under the
    heterogeneous response model a passive/non-aware driver does not change
    their trip plan merely because the simulator knows about the outage; the
    same per-driver response gate already used by charging patience and retry
    behaviour applies here too.  Physical charger availability is unaffected
    by this behavioural gate.
    """
    if not _outage_behaviour_applies(scenario_config):
        return set()
    perceived = perceived_outage_districts_at(scenario_config, day, hour_in_day)
    if perceived:
        return perceived
    if _compute_outage_lead_h(scenario_config, day, hour_in_day) is None:
        return set()
    outage_cfg = scenario_config.get("outage") or {}
    return {int(d) for d in outage_cfg.get("outage_districts", [])}

def effective_queue_wait_max_h(
    scenario_config: dict,
    day: int,
    hour_in_day: float,
    charging_cfg: dict,
    soc_percent: float | None = None,
    *,
    agent_id: int | None = None,
    master_seed: int | None = None,
) -> float:
    """Phase-conditional queue-wait limit .

    Inside elevated window: `queue_wait_max_h_outage` (default 1.5 h).
    Outside: `queue_wait_max_h` (default 0.25 h).

    Also supports ``policy="soc_specific_stochastic"``: each agent at each
    charging decision draws their personal wait tolerance uniformly from the
    band corresponding to
    their current SOC. Defaults: critical (SOC<=20) U(2.0,3.0); low
    (SOC<=40) U(1.5,2.0); medium (SOC<=70) U(0.5,1.0); high (SOC>70)
    U(0.0,0.5). During the elevated outage window the draw is multiplied
    by 1.5 (people accept longer waits when alternatives are scarce).
    """
    if not _outage_behaviour_applies(scenario_config):  # dev40-B1: a non-responding driver keeps normal-operation patience
        scenario_config = _no_outage_view(scenario_config)
    _m20 = _evcar_v21s_m20_mode(scenario_config, day, hour_in_day, charging_cfg)
    if _m20 == "normal":
        # V21S M20 (information on queues): normal operation patience, as outside the elevated window
        scenario_config = _no_outage_view(scenario_config)
    policy = str(charging_cfg.get("queue_wait_policy", "phase")).strip().lower()
    if policy in {"free", "uncapped"}:
        return float(charging_cfg.get("queue_wait_free_h", 24.0))
    if policy in {"constant", "constant_15", "constant_normal"}:
        return float(charging_cfg.get("queue_wait_constant_h", charging_cfg.get("queue_wait_max_h", 0.25)))
    if policy in {"constant_90", "constant_outage"}:
        return float(charging_cfg.get("queue_wait_constant_h", charging_cfg.get("queue_wait_max_h_outage", 1.5)))
    if policy == "soc_specific_stochastic" and soc_percent is not None:
        # OUTAGE-CONDITIONAL by design: stochastic SoC bands fire ONLY
        # inside the elevated window. When queue_wait_smooth_decay is
        # True, the cap then ramps linearly back to queue_wait_max_h over
        # queue_wait_decay_h after elev_end, removing the step-down cliff.
        normal_h = float(charging_cfg.get("queue_wait_max_h", 0.25))
        in_elev = is_in_elevated_window(scenario_config, day, hour_in_day)
        smooth_decay = bool(charging_cfg.get("queue_wait_smooth_decay", False))
        decay_frac = 0.0
        in_decay = False
        if smooth_decay and not in_elev:
            outage_cfg = scenario_config.get("outage") or {}
            if outage_cfg.get("enabled", False):
                duration_h = float(outage_cfg.get("outage_duration_h", 0.0))
                if duration_h > 0.0:
                    behaviour_cfg = scenario_config.get("outage_behaviour") or {}
                    start_abs_h = (int(outage_cfg["injection_day"]) - 1) * 24.0 + float(outage_cfg["outage_start_hour"])
                    elev_end = start_abs_h + duration_h + _elevated_window_multiplier(duration_h, behaviour_cfg) * duration_h
                    now_abs_h = (int(day) - 1) * 24.0 + float(hour_in_day)
                    decay_h = max(1e-9, float(charging_cfg.get("queue_wait_decay_h", 24.0)))
                    if elev_end < now_abs_h <= elev_end + decay_h:
                        in_decay = True
                        decay_frac = (now_abs_h - elev_end) / decay_h
        # The behavioural response is finite.  Earlier candidates allowed a
        # low-SOC car to keep outage-specific patience forever after the
        # elevated and decay windows.  Physical backlog may persist, but the
        # special outage preference must finish at the declared recovery end.
        bands = (charging_cfg.get("queue_wait_soc_bands_stochastic")
                 or charging_cfg.get("queue_wait_soc_bands") or {})
        crit_max = float(bands.get("critical_max_soc_percent", 20.0))
        low_max = float(bands.get("low_max_soc_percent", 40.0))
        med_max = float(bands.get("medium_max_soc_percent", 70.0))
        soc = float(soc_percent)
        # dev39-F1 (switch, default off): battery-dependent patience in normal operation. With
        # charging.queue_wait_normal_soc_bands set, the fixed normal cap becomes a deterministic SoC band
        # (no random draw, so runs without the switch are unchanged).
        _nb = charging_cfg.get("queue_wait_normal_soc_bands") or {}
        def _normal_cap():
            if not _nb:
                return normal_h
            if soc <= float(_nb.get("critical_max_soc_percent", 20.0)):
                return max(normal_h, float(_nb.get("critical_wait_h", 1.0)))
            if soc <= float(_nb.get("low_max_soc_percent", 40.0)):
                return max(normal_h, float(_nb.get("low_wait_h", 0.5)))
            return normal_h
        # ===== FIX A (2026-05-18, user spec) =====================
        # Normal scenarios (no outage at all): hard 0.25 h cap for the
        # WHOLE simulation. Outage scenarios: hard 0.25 h cap for all
        # time BEFORE the elevated window (incl. all pre-outage). The
        # SoC stochastic bands fire ONLY inside the elevated window;
        # post_elev_persist may only apply genuinely AFTER elev_end.
        _ocfg = scenario_config.get("outage") or {}
        if not _ocfg.get("enabled", False):
            return _normal_cap()
        _bcfg = scenario_config.get("outage_behaviour") or {}
        _dur = float(_ocfg.get("outage_duration_h", 0.0))
        if _dur <= 0.0:
            return _normal_cap()
        _start_abs = (int(_ocfg["injection_day"]) - 1) * 24.0 + float(_ocfg["outage_start_hour"])
        _delay = float(_bcfg.get("elevated_window_delay_h", 3.0))
        _elev_start = _start_abs + _delay
        _elev_end = _start_abs + _dur + _elevated_window_multiplier(_dur, _bcfg) * _dur
        _now_abs = (int(day) - 1) * 24.0 + float(hour_in_day)
        if _now_abs < _elev_start:        # pre-outage / before elevated -> hard cap
            return _normal_cap()
        if not in_elev and not in_decay:
            return _normal_cap()
        # ===== end FIX A ========================================
        crit_lo, crit_hi = bands.get("critical_wait_h_range", [2.0, 3.0])
        low_lo,  low_hi  = bands.get("low_wait_h_range",      [1.5, 2.0])
        med_lo,  med_hi  = bands.get("medium_wait_h_range",   [0.5, 1.0])
        high_lo, high_hi = bands.get("high_wait_h_range",     [0.0, 0.5])
        if soc <= crit_max:
            lo, hi = float(crit_lo), float(crit_hi)
        elif soc <= low_max:
            lo, hi = float(low_lo), float(low_hi)
        elif soc <= med_max:
            lo, hi = float(med_lo), float(med_hi)
        else:
            lo, hi = float(high_lo), float(high_hi)
        # Deterministic per-(agent, day, hour) RNG so the policy is
        # reproducible across seeds and re-runs.
        master = int(master_seed) if master_seed is not None else int(scenario_config.get("seed", 0))
        aid = int(agent_id) if agent_id is not None else 0
        bin_idx = int(round(float(hour_in_day) * 4.0))
        key = (master * 100003 + aid * 911 + int(day) * 7919 + bin_idx) & 0x7FFFFFFF
        rng = np.random.default_rng(key)
        band_draw = float(rng.uniform(lo, hi)) * 1.5
        if _m20 == "bands_no_boost":
            # V21S M20 mode bands_no_boost: the SoC band draw without the outage factor and without the decay ramp
            return band_draw / 1.5
        if in_elev:
            return band_draw
        return band_draw * (1.0 - decay_frac) + normal_h * decay_frac
    if policy in {"phase_decay", "smooth_phase"}:
        normal_h = float(charging_cfg.get("queue_wait_max_h", 0.25))
        outage_h = float(charging_cfg.get("queue_wait_max_h_outage", 1.5))
        outage_cfg = scenario_config.get("outage") or {}
        behaviour_cfg = scenario_config.get("outage_behaviour") or {}
        if not outage_cfg.get("enabled", False):
            return normal_h
        duration_h = float(outage_cfg.get("outage_duration_h", 0.0))
        if duration_h <= 0.0:
            return normal_h
        delay_h = float(behaviour_cfg.get("elevated_window_delay_h", 3.0))
        start_abs_h = (int(outage_cfg["injection_day"]) - 1) * 24.0 + float(outage_cfg["outage_start_hour"])
        elev_start = start_abs_h + delay_h
        elev_end = start_abs_h + duration_h + _elevated_window_multiplier(duration_h, behaviour_cfg) * duration_h
        now_abs_h = (int(day) - 1) * 24.0 + float(hour_in_day)
        if elev_start <= now_abs_h <= elev_end:
            return outage_h
        decay_h = max(1e-9, float(charging_cfg.get("queue_wait_decay_h", 24.0)))
        if elev_end < now_abs_h <= elev_end + decay_h:
            frac = (now_abs_h - elev_end) / decay_h
            return outage_h + frac * (normal_h - outage_h)
        return normal_h
    if policy in {"soc", "soc_specific", "soc_adaptive"}:
        soc = 100.0 if soc_percent is None else float(soc_percent)
        bands = charging_cfg.get("queue_wait_soc_bands") or {}
        critical_max = float(bands.get("critical_max_soc_percent", 20.0))
        low_max = float(bands.get("low_max_soc_percent", 40.0))
        medium_max = float(bands.get("medium_max_soc_percent", 70.0))
        if soc <= critical_max:
            return float(bands.get("critical_wait_h", charging_cfg.get("queue_wait_max_h_outage", 1.5)))
        if soc <= low_max:
            return float(bands.get("low_wait_h", 1.0))
        if soc <= medium_max:
            return float(bands.get("medium_wait_h", 0.5))
        return float(bands.get("high_wait_h", charging_cfg.get("queue_wait_max_h", 0.25)))
    if is_in_elevated_window(scenario_config, day, hour_in_day):
        return float(charging_cfg.get("queue_wait_max_h_outage", 1.5))
    return float(charging_cfg.get("queue_wait_max_h", 0.25))

def effective_secondary_search_max_retries(scenario_config: dict, day: int,
                                              hour_in_day: float, station_cfg: dict,
                                              l0_active: bool = False,
                                              stranding_imminent: bool = False) -> int:
    """Phase-conditional secondary-search retry cap .

    Inside elevated window OR L0 active OR stranding imminent (= URGENT):
    cap of `elevated_window_max_retries` (X.32: default raised 4 -> 10 so
    an urgent agent doing the network-wide open-search has enough tries
    to actually land a free port). Non-urgent stays 2 (realistic: a
    non-urgent driver does NOT exhaustively search — they wait, per the
    user's familiar-first/then-wait logic).
    """
    if ((is_in_elevated_window(scenario_config, day, hour_in_day) and _outage_behaviour_applies(scenario_config))  # dev40-B1 gate
            or l0_active or stranding_imminent):
        return int(station_cfg.get("elevated_window_max_retries", 10))
    return int(station_cfg.get("secondary_search_max_retries", 2))

def _outage_behaviour_applies(scenario_config: dict) -> bool:
    """dev40-B1: whether this driver shows the published outage behaviours (always True under the uniform model)."""
    return _outage_response.behaviour_applies(scenario_config)

def _no_outage_view(scenario_config: dict) -> dict:
    """dev40-B1: the scenario as a driver who does not respond perceives it: behaviour as in normal operation."""
    return {**scenario_config, "outage": {**(scenario_config.get("outage") or {}), "enabled": False}}

def _normalize_public_cost(tariff_eur_per_kwh: float, charging_cfg: dict) -> float:
    minimum = float(charging_cfg["public_cost_normalization"]["min_eur_per_kwh"])
    maximum = float(charging_cfg["public_cost_normalization"]["max_eur_per_kwh"])
    if maximum <= minimum:
        raise ValueError("public_cost_normalization max must exceed min.")
    return min(1.0, max(0.0, (float(tariff_eur_per_kwh) - minimum) / (maximum - minimum)))

def _dynamic_pricing_multiplier(hour_in_day: float, pricing_cfg: dict | None) -> float:
    """time-of-day tariff multiplier.

    Returns 1.0 when pricing is disabled. Otherwise piecewise-constant:
      peak_hours  -> peak_multiplier   (e.g. 17:00-20:00 -> 1.35)
      offpeak     -> offpeak_multiplier (e.g. 00:00-06:00 -> 0.75)
      other       -> 1.0

    Default example values should be replaced with local tariff calibration
    before policy analysis.
    """
    if not pricing_cfg or not bool(pricing_cfg.get("enabled", False)):
        return 1.0
    h = float(hour_in_day) % 24.0
    peak = pricing_cfg.get("peak_hours") or [17.0, 20.0]
    if float(peak[0]) <= h < float(peak[1]):
        return float(pricing_cfg.get("peak_multiplier", 1.35))
    offpeak = pricing_cfg.get("offpeak_hours") or [0.0, 6.0]
    if float(offpeak[0]) <= h < float(offpeak[1]):
        return float(pricing_cfg.get("offpeak_multiplier", 0.75))
    return 1.0


def _normalise_station_reservation(reservation) -> tuple[float, float] | None:
    # Fast path: already a (float, float) tuple (the common case — writers store
    # tuples). Avoids isinstance/float() overhead in the hot path.
    if reservation.__class__ is tuple and len(reservation) == 2:
        start_h, end_h = reservation
        if start_h.__class__ is float and end_h.__class__ is float:
            return (start_h, end_h) if end_h > start_h else None
    if isinstance(reservation, (tuple, list)) and len(reservation) >= 2:
        start_h = float(reservation[0])
        end_h = float(reservation[1])
    else:
        start_h = 0.0
        end_h = float(reservation)
    if end_h <= start_h:
        return None
    return (start_h, end_h)


def _unexpired_station_reservations(reservations, current_time_h: float) -> list[tuple[float, float]]:
    # Filter only — sort invariant is maintained by writers (every callsite writes
    # back with sorted(...) before the next read). The previous implementation
    # re-sorted on every read which dominated the hot path.
    if not reservations:
        return []
    current = float(current_time_h)
    out: list[tuple[float, float]] = []
    for reservation in reservations:
        parsed = _normalise_station_reservation(reservation)
        if parsed is None:
            continue
        if parsed[1] > current:
            out.append(parsed)
    return out


def _gf21_unexpired_at(station_end_times, station_id, current_time_h: float) -> list[tuple[float, float]]:
    """gridfix21 (S2): _unexpired_station_reservations(station_end_times[station_id], current_time_h); a chronological
    run's per-day view (causal_driver.DayReservations) does the shift and the filter in one pass."""
    fused = getattr(station_end_times, "gf21_unexpired", None)
    if fused is not None:
        return fused(station_id, current_time_h)
    return _unexpired_station_reservations(station_end_times[station_id], current_time_h)


def _active_station_reservations(reservations, current_time_h: float) -> list[tuple[float, float]]:
    # Caller invariant: `reservations` is already the unexpired+sorted list.
    # Previously this re-called _unexpired_station_reservations, paying the
    # filter + sort cost twice per access.
    current = float(current_time_h)
    return [r for r in reservations if r[0] <= current < r[1]]


def _execute_charge(*args, **kwargs):
    return drain_legacy(_execute_charge_steps(*args, **kwargs))



def _gf24_is_ac_station(station: dict) -> bool:
    """A charger counts as AC when its registry type ('art') or class says so, otherwise when its rated power is at most
    22 kW (the gridfix8 rule of _public_power_kw, moved here unchanged so the DC gates below use the same test)."""
    kind = str(station.get("art", station.get("charger_type", ""))).upper()
    cls = str(station.get("charger_class", "")).upper()
    return kind.startswith("AC") or "AC" in cls.split("_") or (not kind and not cls and float(station["power_kw"]) <= 22.0)


def _gf24_public_dc_station(station: dict | None) -> bool:
    """gridfix24 (vehicles): the session is at a public DC charger, by the CHARGER's type (the AC test above: 'art' /
    'charger_type' / 'charger_class'; only a row with neither falls back to the rating, DC above 22 kW), whatever its rating
    (DC chargers below 50 kW included), never by the power the car receives. gridfix22 tested `session power >= 50 kW` after the vehicle limit, so a car with a DC peak
    below 50 kW (Dacia Spring 34 kW, VW e-Up 37 kW) and every car at a 50 kW charger (45 kW usable) would have skipped the
    80 % public stop and the DC curve."""
    return station is not None and not _gf24_is_ac_station(station)


def _public_power_kw(agent, station: dict, charging_cfg: dict, ac_cap_default: bool = True) -> float:
    """Session power at a public charger.

    gridfix8 default: at an AC charger min(charger power, the car's onboard AC limit); at a DC charger min(charger power,
    the car's DC limit). A charger counts as AC when its registry type ('art') or class says so, otherwise when its
    rated power is at most 22 kW. dev44-A1 introduced the AC cap as switch charging_parameters.public_ac_onboard_cap
    (default False until gridfix7: the DC limit capped AC chargers too); ac_cap_default=False (legacy switch
    ac_power_ignores_vehicle_limit) restores that default.
    gridfix24 (vehicles): at a DC charger the power cap of the session, min(usable charger power, the car's DC peak)
    (usable = 45 kW at a nominal 50 kW charger, the nameplate otherwise; dc_curves.usable_charger_power_kw); the DC curve
    itself is applied where the session is planned. AC is unchanged (min(point, onboard limit); no phase rule: the
    station data do not say whether a point is one- or three-phase). The station row keeps its nameplate (tariffs use it).
    """
    station_kw = float(station["power_kw"])
    # gridfix8 (check S33): every AC path uses min(EVSE, the car's onboard AC limit); the dev44-A1 cap is the
    # default now (public_ac_onboard_cap defaults to true; 9 production configs set it true, none false). The gridfix5
    # default (false: the DC limit caps AC chargers too) is the legacy switch ac_power_ignores_vehicle_limit; an explicit
    # false outside that switch is refused in master._validate_runtime_config.
    if bool(charging_cfg.get("public_ac_onboard_cap", ac_cap_default)):
        if _gf24_is_ac_station(station):
            if not ac_cap_default:
                return min(float(agent.max_charge_power_ac_kw), station_kw)
            from evcn.charging.hierarchical import ac_session_power_kw as _ac_kw
            return _ac_kw(station_kw, float(agent.max_charge_power_ac_kw))
    # gridfix24: usable output at a DC charger; an AC charger reaching this line (legacy switch above) keeps its rating
    return min(float(agent.max_charge_power_dc_kw),
               _dcc.usable_charger_power_kw(station_kw) if _gf24_public_dc_station(station) else station_kw)

def _relocation_return_window(parking_duration_h: float, return_h: float) -> float:
    """gridfix4 (review C3, check S8): stay left at the other station after the drive back is reserved. The car must be
    back at its activity by its planned departure, so the charging/queueing window ends at (deadline - return time).
    Zero means no window: the existing 'window too short' path (no_time_after_queue / missed_parking_window) applies."""
    return max(0.0, float(parking_duration_h) - max(0.0, float(return_h)))


def _relocation_return_drive(scenario_config: dict, agent, leg: dict, result: dict | None):
    """gridfix4 (review C3, check S8): drive a free access car that relocated to another station back to its activity,
    once it has left that station (any exit: served, cut at the deadline, queue timeout, refusal, outage cut, window too
    short). Recorded and executed exactly like the access drive (DriveRequest, same event fields, reason
    'public_station_return'); a car whose battery cannot power it is towed the rest of the way with _causal_tow, as on
    the access leg; at the simulation horizon nothing more happens (the runtime ends the drive). The outcome is written
    to the attempt's row (return_leg_outcome, return_leg_start_h, return_leg_end_h)."""
    runtime = scenario_config['_causal_runtime']
    horizon = float(scenario_config['_causal_horizon_h'])
    day = int(scenario_config['_current_day']); offset = (day - 1) * 24.
    _gf8_idle_hook(scenario_config, agent)  # gridfix8 (S40): idle loss (e.g. queue waiting) up to this departure
    start = float(runtime.now)
    row = None if not isinstance(result, dict) else (result.get('event') or result.get('deferred_event'))
    # gridfix26 check A5: after a failed/short charging attempt the engine
    # already knows the return distance and the vehicle's remaining energy.
    # Do not knowingly start a drive that must end at 0 %. The vehicle remains
    # physically at the charger and the next decision/recovery starts there.
    # An already empty vehicle keeps the explicit towing path below.
    if _gf22_departure_blocked(agent, float(leg['energy_kwh'])):
        if isinstance(row, dict):
            row['return_leg_outcome'] = 'deferred_insufficient_energy'
            row['return_leg_start_h'] = start - offset
            row['return_leg_end_h'] = start - offset
            row['return_required_energy_kwh'] = float(leg['energy_kwh'])
            row['return_available_energy_kwh'] = (float(agent.current_soc_percent)
                                                   * float(agent.battery_capacity_kwh) / 100.0)
        return 'deferred_insufficient_energy'
    event = {'agent_id': int(agent.agent_id), 'day': day,
             'origin_node': int(leg['station_node']), 'origin_district': int(leg['station_district']),
             'destination_node': int(leg['activity_node']), 'destination_district': int(leg['activity_district']),
             'distance_km': float(leg['distance_km']),
             'soc_start_percent': float(agent.current_soc_percent),
             'route_id': leg['route_id'], 'reason': 'public_station_return'}
    drive_result = yield DriveRequest(agent, day, start, start + float(leg['travel_time_h']), float(leg['energy_kwh']), event)
    # gridfix22 (fix 4): the return drive's transition to 0 % is a stranding (gridfix21 recorded none on this leg)
    _gf22_record_depletion(scenario_config, agent, float(event['soc_start_percent']), float(drive_result['end_h']) - offset,
                           leg['activity_district'], leg['activity_node'], str(leg['activity_label']), 'public_station_return',
                           station_id=leg.get('station_id'), route_fraction_at_depletion=float(drive_result['fraction']))
    outcome = str(drive_result.get('outcome'))
    if (drive_result['fraction'] < 1. - 1e-9 and drive_result.get('outcome') != 'simulation_horizon'
            and runtime.now < horizon - 1e-9):
        _rest = 1. - float(drive_result['fraction'])
        yield from _causal_tow(scenario_config, agent, day, float(leg['distance_km']) * _rest,
            float(leg['travel_time_h']) * _rest,
            {'node': int(leg['station_node']), 'district': int(leg['station_district']), 'label': 'public_station'},
            int(leg['activity_node']), int(leg['activity_district']), str(leg['activity_label']), leg['route_id'],
            'battery_depleted_towed_to_activity', route_fraction_start=float(drive_result['fraction']))
        outcome = 'battery_depleted_towed'
    if leg.get('restore_position') is not None and outcome in ('arrival', 'battery_depleted_towed'):
        # gridfix6: the car stood at the charger (position set on arrival there); it is back at its activity
        scenario_config['_causal_position'] = dict(leg['restore_position'])
    if isinstance(row, dict):
        row['return_leg_outcome'] = outcome
        row['return_leg_start_h'] = start - offset
        row['return_leg_end_h'] = float(runtime.now) - offset
    return outcome


def _execute_charge_steps(*args, _gf7_chain: dict | None = None, **kwargs):
    """Charging attempt continuation (body in _execute_charge_steps_core). gridfix4: when the core leaves a pending
    return leg (switch charging_parameters.relocation_return_leg), the car drives back after leaving the station.
    Without a pending leg this only delegates, so the switch off gives exactly the gridfix3 command sequence.

    gridfix7 (fix 1): with a charger chain (_gf7_chain, 'free' rule, see _gf7_new_chain) the car does not drive back
    after leaving a charger: the pending return is kept in the chain, the next attempt of the same charging intent
    (secondary search retry, panic redirect) starts from that charger, and _gf7_finish_chain drives back to the activity
    after the final exit."""
    ctx: dict = {}
    if _gf7_chain is not None:
        ctx['chain'] = _gf7_chain
    result = yield from _execute_charge_steps_core(*args, _gf4_return_ctx=ctx, **kwargs)
    _v19_rt = (kwargs.get('scenario_config') or {}).get('_causal_runtime')
    if _v19_rt is not None and getattr(_v19_rt, 'evcar_v19_en_route', None) is not None and kwargs.get('agent') is not None:
        _v19_rt.evcar_v19_en_route.pop(int(kwargs['agent'].agent_id), None)  # V19 layer 1: the attempt is over
        if getattr(_v19_rt, 'evcar_v19c_hold_open', None) is not None:
            # V19C item 2: the attempt ended without reaching the charger (no physical request): the hold is cancelled
            (kwargs.get('scenario_config') or {}).pop('_evcar_v19c_pending_hold', None)
            _hold = _v19_rt.evcar_v19c_hold_open.pop(int(kwargs['agent'].agent_id), None)
            if _hold is not None:
                _hold.update(end_h=float(_v19_rt.now), end_reason='cancelled',
                             duration_h=float(_v19_rt.now) - float(_hold['start_h']))
                _v19_rt.evcar_v19c_holds.append(_hold)
                _evcar_v19_count(kwargs['scenario_config'], 'v19c_holds_cancelled')
    leg = ctx.get('pending')
    if leg is not None:
        if _gf7_chain is not None:
            row = None if not isinstance(result, dict) else (result.get('event') or result.get('deferred_event'))
            _gf7_chain['pending'] = leg
            _gf7_chain['pending_row'] = row
            _gf7_chain['at_station_id'] = leg.get('station_id')
            if isinstance(row, dict):
                row['return_leg_outcome'] = 'pending_final_exit'
        else:
            yield from _relocation_return_drive(leg['scenario_config'], leg['agent'], leg, result)
    return result


def _gf7_new_chain(scenario_config: dict) -> dict | None:
    """gridfix7 (fix 1; gridfix6 judgment call 6): one charging intent's attempts form a chain in the 'free' rule: the car
    drives charger to charger and back to its activity after the final exit. None in every other mode and under the
    legacy switch retries_round_trip_from_activity (gridfix6: each retry was a new round trip from the activity)."""
    if not (bool(scenario_config.get('_causal_enabled'))
            and _causal_access_mode(scenario_config.get('charging_parameters')) == 'free'
            and get_access(scenario_config.get('charging_parameters') or {}) is None
            and not _gf7.legacy(scenario_config, 'retries_round_trip_from_activity')):
        return None
    return {'activity': dict(scenario_config['_causal_position']), 'pending': None, 'pending_row': None,
            'at_station_id': None, 'stations_visited': 0}


def _gf7_chain_node(chain: dict | None, scenario_config: dict, default_node: int) -> int:
    """gridfix7 (fix 1): node the next search of the chain starts from: the charger the car stands at, else the
    activity."""
    if chain is not None and chain.get('pending') is not None:
        return int(scenario_config['_causal_position']['node'])
    return int(default_node)


def _gf7_finish_chain(chain: dict | None):
    """gridfix7 (fix 1): after the final exit of a charging intent, drive back from the charger where the car stands to
    the activity (gridfix4/6 return drive: DriveRequest 'public_station_return', towing, horizon; position restored)."""
    if chain is None or chain.get('pending') is None:
        return None
    leg = chain['pending']; row = chain.get('pending_row')
    chain['pending'] = None; chain['pending_row'] = None; chain['at_station_id'] = None
    outcome = yield from _relocation_return_drive(leg['scenario_config'], leg['agent'], leg,
                                                   {'deferred_event': row} if isinstance(row, dict) else None)
    return outcome


def _gf22_predeparture_safety_charge(*, agent, day: int, scenario_config: dict, arrival_h: float, window_h: float, graph,
                                     node_queue_view, station_inventory_by_node, station_queues, station_end_times,
                                     distance_lookup, travel_time_lookup, partial_charge_alpha: float,
                                     trip_energy_kwh: float = 0.0, evcar_v19_stops=None, evcar_v19_population_plan: bool = False):
    """gridfix22 (fix 1, fix 5): the mandatory safety charge before a plan day's first trip that the car cannot finish.

    Called by process_agent_day_steps when that trip (from the car's actual position; Berlin: the drive back to the plan's
    first stop plus its first leg) needs at least the energy left in the battery, in the time between the start of the
    plan day (or the end of the overnight home session) and the departure. It is the existing L0_safety layer (same target
    alpha, station choice, first come first served queue, access drive, return drive, supply gates) at the car's position,
    with the mandatory L0 patience of fix 1 (it waits in the queue until served or until the departure). A car whose battery
    reaches no charger takes the nearest charger regardless of range (the existing depleted_tow_to_nearest_charger rule;
    the access drive runs empty and is towed). One attempt (no secondary search). Returns the attempt's payload, or None when
    there is no charger at all. This happens after a terminal look-ahead charge that failed, after a trip deferral of the
    previous day (the car stayed where it was) or when outage information re-planned the day."""
    charging_cfg = scenario_config["charging_parameters"]
    rt = scenario_config['_causal_runtime']
    pos = dict(scenario_config['_causal_position'])
    label = str(pos.get('label')) if str(pos.get('label')) in ('H', 'W', 'O') else 'H'
    perceived = set(perceived_outage_districts_at(scenario_config, int(day), float(arrival_h)))
    physical = set(outage_districts_at(int(day), float(arrival_h), scenario_config['outage']))
    shed_lookup = scenario_config.get("_shed_state")
    shed = ({int(shed_lookup._active_shed_district)}
            if shed_lookup is not None and getattr(shed_lookup, "_active_shed_district", None) is not None else set())
    dead = set(rt.grid.grid_dead())
    protection_reasons = {int(d): "load_shedding" for d in shed}
    protection_reasons.update({int(d): "relay_isolation" for d in dead})
    mode = _causal_access_mode(charging_cfg)
    _p1_current_state = _public_selection_information_mode(charging_cfg) == "current_state_only"
    _evcar_v16_rule = _evcar_v16_free_charger_rule(scenario_config)  # V16 (point 1); False = V15
    ss = scenario_config.get("station_selection") or {}
    saturation = (bool(ss.get("saturation_aware", False)) and mode != 'free'
                  and not (mode == 'physical' and bool(ss.get("physical_nearest_search", True))))
    _gf23_fb = False
    if get_access(charging_cfg) is not None:
        station = select_site(charging_cfg, pos, agent, station_inventory_by_node, perceived)  # gridfix23 (C): see select_site
    else:
        # V19 layer 1 (section 85): while EVCAR is active the app hides chargers another car reaches first, also for
        # this safety charge before the first trip of the day (no RA or DA here, as in V18)
        from evcn.recovery import evcar_v19 as _v19p
        _v19_l1p = (_evcar_v19_layer1_for(scenario_config, agent, int(pos['node']), travel_time_lookup,
                                      bool(_evcar_v17_evcar_live_now(scenario_config)))
                    if (_evcar_v16_rule and _v19p.any_on(scenario_config)) else None)
        node = _select_station_node(agent=agent, current_node=int(pos['node']), graph=graph, node_queue_view=node_queue_view,
                                    outage_districts=perceived, saturation_aware=saturation, allowed_districts=None,
                                    station_inventory_by_node=station_inventory_by_node,
                                    current_state_only=_p1_current_state,
                                    free_charger_rule=_evcar_v16_rule, station_queues=station_queues,
                                    evcar_v19_layer1=_v19_l1p)  # V16 (point 1); V19 layer 1
        if node is None and float(agent.current_soc_percent) > 1e-9:
            # gridfix23 (C): gridfix22 took the nearest charger regardless of range here, so a car that could not
            # reach any charger drove anyway and ran empty (116 of the 303 outage day 4 access strandings). Now only a
            # charger the car can physically reach is taken (no reserve when none keeps it); none: the car stays.
            node = _gf23_reachable_station_node(agent, scenario_config, int(pos['node']), station_inventory_by_node, perceived)
            _gf23_fb = node is not None
        elif node is None and bool(charging_cfg.get("depleted_tow_to_nearest_charger", True)):
            node = _nearest_station_node_any_range(graph, node_queue_view, int(pos['node']), perceived, None,
                                                   agent, station_inventory_by_node)  # empty: recovery tow
        station = _choose_station_on_node(selected_node=node, station_inventory_by_node=station_inventory_by_node,
                                          station_queues=station_queues, station_end_times=station_end_times,
                                          current_time_h=float(arrival_h), agent=agent,
                                          current_state_only=_p1_current_state,
                                          free_charger_rule=_evcar_v16_rule,
                                          evcar_v19_layer1=_v19_l1p)  # V16 (point 1); V19 layer 1
    if station is None:
        if float(agent.current_soc_percent) > 1e-9 and _gf22_charger_exists(agent, scenario_config, station_inventory_by_node,
                                                                            int(day), float(arrival_h)):
            # gridfix23 (C): the network has chargers but none the car can reach: a failed intent; the car stays
            return {"stranded": False, "deferred": True, "gf23_no_reachable": True,
                    "deferred_event": _gf23_no_reachable_row(agent, int(day), float(arrival_h), pos, "L0_safety", "predeparture")}
        return None
    # gridfix23 (B): the public safety charge charges to the public cap (fast_charger_target_soc_percent), or to what the
    # day's first trip needs with the established reserve (class floor + safety_margin_fraction_of_battery) when that is
    # more, up to 100 %. gridfix22 used safety_alpha (the trigger complement) as the charge fraction (about 93 %).
    _need = (float(agent.soc_floor_percent) + 100.0 * float(trip_energy_kwh) / max(float(agent.battery_capacity_kwh), 1e-9)
             + 100.0 * float(charging_cfg.get("safety_margin_fraction_of_battery", 0.10)))
    decision = {"will_charge": True, "layer": "L0_safety", "alpha": 1.0,
                "charge_power_kw": None, "station_id": int(station["station_id"]),
                "_gf23_l0_target_soc_percent": min(100.0, max(float(charging_cfg.get("fast_charger_target_soc_percent", 80.0)), _need))}
    if _gf23_fb and scenario_config.get('_gf22_day') is not None:
        _t23 = scenario_config['_gf22_day']['trace']
        _t23["gf23_reachable_fallback"] = int(_t23.get("gf23_reachable_fallback", 0)) + 1
    _v19_pre = None
    if get_access(charging_cfg) is None and _evcar_v19_predeparture_on(scenario_config):
        # V19B (checker R7): while EVCAR is active this safety charge is a public request like any other: the RA
        # (managed set, list, U1 never empty) and the DA umbrella (U1 never 0, energy delivered)
        _v19_pre = yield from _evcar_v19_predeparture_ra_da(
            agent=agent, day=int(day), scenario_config=scenario_config, pos=pos, station=station, decision=decision,
            graph=graph, node_queue_view=node_queue_view, station_inventory_by_node=station_inventory_by_node,
            station_queues=station_queues, station_end_times=station_end_times, distance_lookup=distance_lookup,
            travel_time_lookup=travel_time_lookup, window_h=float(window_h), trip_energy_kwh=float(trip_energy_kwh),
            perceived=perceived, physical=physical, shed=shed, dead=dead, stops=evcar_v19_stops,
            using_population_daily_plan=bool(evcar_v19_population_plan), current_state_only=bool(_p1_current_state))
        if _v19_pre is not None:
            station = _v19_pre['station']
            decision = _v19_pre['decision']
            if _v19_pre.get('deferred_payload') is not None:
                _pd = dict(_v19_pre['deferred_payload'])
                _pd['_evcar_v19_predeparture'] = _v19_pre
                return _pd
    chain = _gf7_new_chain(scenario_config)
    payload = yield from _execute_charge_steps(
        agent=agent, destination_label=label, arrival_time_h=float(arrival_h), parking_duration_h=float(window_h),
        decision=decision, selected_station=station, station_queues=station_queues, station_end_times=station_end_times,
        station_inventory_by_node=station_inventory_by_node, node_queue_view=node_queue_view,
        scenario_config=scenario_config, partial_charge_alpha=partial_charge_alpha,
        outage_active=bool(perceived) or bool(physical), outage_districts=perceived | physical,
        distance_lookup=distance_lookup, travel_time_lookup=travel_time_lookup, unavailable_districts=shed | dead,
        unavailable_district_reasons=protection_reasons,
        tariff_multiplier=_dynamic_pricing_multiplier(
            hour_in_day=float(arrival_h),
            pricing_cfg=(scenario_config.get("dynamic_pricing") or charging_cfg.get("dynamic_pricing") or {})),
        _gf7_chain=chain)
    yield from _gf7_finish_chain(chain)
    if _v19_pre is not None and isinstance(payload, dict):
        payload['_evcar_v19_predeparture'] = _v19_pre
    return payload


def _evcar_v19_predeparture_on(scenario_config: dict) -> bool:
    """V19B (checker R7): route the safety charge before the first trip through the RA and the DA: chronological run,
    EVCAR enabled, the evcar_v19 RA or DA part on (with the engine's own RA or DA switch on), and EVCAR live NOW (the V17
    switch; before onset and after confirmed recovery nothing changes, so the arms stay matched there)."""
    from evcn.recovery import evcar_v19 as _v19
    if not (bool(scenario_config.get('_causal_enabled')) and _v19.any_on(scenario_config)
            and is_evcar_enabled(scenario_config)):
        return False
    evcar = scenario_config.get('evcar') or {}
    ra = _v19.on(scenario_config, 'ra') and bool((evcar.get('redistribution_control') or {}).get('enabled', True))
    da = _v19.on(scenario_config, 'da') and bool((evcar.get('service_control') or {}).get('enabled', True))
    return bool((ra or da) and _evcar_v17_evcar_live_now(scenario_config) is True)


def _evcar_v19_predeparture_ra_da(*, agent, day: int, scenario_config: dict, pos: dict, station: dict, decision: dict, graph,
                              node_queue_view, station_inventory_by_node, station_queues, station_end_times,
                              distance_lookup, travel_time_lookup, window_h: float, trip_energy_kwh: float, perceived,
                              physical, shed, dead, stops, using_population_daily_plan: bool, current_state_only: bool):
    """V19B (checker R7): the EVCAR decision (one controller call in the same time slot as any request), the RA and the
    DA umbrella for the safety charge before the first trip of the day. Returns None when EVCAR is not active, else a
    dict with the (possibly RA chosen) station, the decision with the DA share, and the row inputs."""
    from evcn.recovery import evcar_v19 as _v19
    from evcn.recovery.interface import recovery_active as _recovery_active
    cfg = scenario_config
    rt = cfg['_causal_runtime']
    evcar = cfg.get('evcar') or {}
    hour = float(rt.now) - (int(day) - 1) * 24.0
    origin_node, origin_district = int(pos['node']), int(pos['district'])
    evcar_outage = _evcar_v17_evcar_outage_districts(cfg, physical, perceived)
    chronological = bool(cfg.get('_evcar_chronological_mode', False))
    snapshot = cfg.get('_recovery_activation_state') or {}
    feasible, audit, candidate = None, {}, None
    if chronological and bool(snapshot.get('evcar_active', True)) and bool(evcar.get('ra_vehicle_feasibility_mask', True)):
        feasible, audit = _ra_vehicle_feasible_public_districts(
            agent=agent, day=int(day), activity_node=origin_node, parking_duration_h=float(window_h),
            station_inventory_by_node=station_inventory_by_node, scenario_config=cfg,
            unavailable_districts=set(evcar_outage) | set(shed or ()) | set(dead or ()))
        candidate = set(feasible)
    queue_pressure = _evcar_queue_pressure(node_queue_view, candidate)
    grid_stress = 1.0 if (shed or dead) else 0.0
    use_causal = chronological and str(evcar.get('controller_observation_mode', 'previous_day')).strip().lower() == 'causal_closed_bin'
    state = {
        'per_district_state': _build_per_district_state(
            node_queue_view, evcar_outage, set(shed or ()), set(dead or ()), prev_qos=cfg.get('_prev_district_qos'),
            causal_qos=(cfg.get('_latest_closed_recovery_qos') if use_causal else None), use_causal_service_state=use_causal),
        'time_since_outage_h': float(_controller_time_since_outage_h(cfg, int(day), hour)),
        'evcar_active': bool(snapshot.get('evcar_active', True)),
        'recovery_window_open': ((cfg.get('_recovery_state') or {}).get('recovery_achieved_at_abs_h') is None),
        'ra_vehicle_feasible_public_districts': (None if feasible is None else sorted(int(d) for d in feasible)),
        'ra_vehicle_feasibility': audit,
    }
    if _v19.on(cfg, 'ra'):
        state['evcar_v19_controller_ra_call'] = _v19.settings(cfg, 'ra')['controller_ra_call']
    event_id = f"d{int(day):04d}:t{hour:013.9f}:a{int(agent.agent_id):09d}:evcar_v19_predeparture"
    if chronological:
        from evcn.simulation.lyapunov_chronological import LyapunovDecisionIntent
        rd = yield LyapunovDecisionIntent(
            event_id=event_id, agent_id=int(agent.agent_id), day=int(day), hour_in_day=hour, event_sequence=0,
            soc_percent=float(agent.current_soc_percent), origin_district=origin_district,
            candidate_districts=(None if candidate is None else tuple(sorted(candidate))),
            outage_districts=tuple(sorted(evcar_outage)), queue_pressure=float(queue_pressure),
            grid_stress=float(grid_stress), system_state=state,
            active=bool(_recovery_active(cfg, int(day), hour, system_state=state)))
    else:
        rd = build_recovery_decision(config=cfg, agent_id=int(agent.agent_id), day=int(day), hour_in_day=hour,
                                     soc_percent=float(agent.current_soc_percent), origin_district=origin_district,
                                     candidate_districts=candidate, outage_districts=evcar_outage,
                                     queue_pressure=float(queue_pressure), grid_stress=float(grid_stress), system_state=state)
    if rd is None or not rd.active:
        return None
    ra_on = _v19.on(cfg, 'ra') and bool((evcar.get('redistribution_control') or {}).get('enabled', True))
    da_on = _v19.on(cfg, 'da') and bool((evcar.get('service_control') or {}).get('enabled', True))
    per_km = float(agent.energy_consumption_kwh_100km) / 100.0
    plan = list(stops) if stops else [dict(pos)]
    req = _evcar_v19_request_context(scenario_config=cfg, agent=agent, day=int(day), decision=decision,
                                 parking_h=float(window_h), stops=plan, cur_index=0, distance_lookup=distance_lookup,
                                 travel_time_lookup=travel_time_lookup,
                                 using_population_daily_plan=bool(using_population_daily_plan),
                                 next_trip_distance_km=(float(trip_energy_kwh) / per_km if per_km > 0 else 0.0))
    dark = _evcar_v19_dark_districts(evcar_outage, shed, dead)
    own = station
    info = None
    _evcar_v19_count(cfg, 'predeparture_requests')
    if ra_on:
        info = _evcar_v19_ra_decide(
            scenario_config=cfg, agent=agent, day=int(day), req=req, origin_node=origin_node,
            origin_district=origin_district, own_station=own, graph=graph, node_queue_view=node_queue_view,
            station_inventory_by_node=station_inventory_by_node, station_queues=station_queues,
            station_end_times=station_end_times, now_h=hour, dark=dark, driver_allowed=None,
            distance_lookup=distance_lookup, travel_time_lookup=travel_time_lookup, current_state_only=current_state_only,
            home_rule_inputs=None, controller_context=(getattr(rd, 'system_state', None) or {}).get('v7_role_context'))
        info['_own_station'] = own
        _evcar_v19_count(cfg, 'ra_decisions')
        _evcar_v19_count(cfg, 'ra_managed', int(bool(info['evcar_v19_managed'])))
        _evcar_v19_count(cfg, 'ra_u1_fallback', int(bool(info['evcar_v19_u1_fallback'])))
        if (not info['evcar_v19_sent_to_home_or_work'] and info['station'] is not None
                and int(info['station']['station_id']) != int(station['station_id'])):
            station = info['station']
            decision = dict(decision)
            decision['station_id'] = int(station['station_id'])
    rd_final, da_fields, deferred_payload = rd, None, None
    if da_on:
        service_district = int(station['district_id'])
        rd_final = update_service_for_district(
            rd, config=cfg, agent_id=int(agent.agent_id), day=int(day), hour_in_day=hour,
            service_district=service_district,
            queue_pressure=float(_evcar_queue_pressure(node_queue_view, {service_district})), grid_stress=float(grid_stress))
        rd_final, da_fields = _evcar_v19_apply_da_umbrella(
            rd_final, scenario_config=cfg, agent=agent, req=req, info=info, service_district=service_district,
            station=station, decision=decision, origin_node=origin_node, distance_lookup=distance_lookup,
            station_inventory_by_node=station_inventory_by_node, station_queues=station_queues, dark=dark,
            travel_time_lookup=travel_time_lookup)
        alpha = (float(rd_final.service_alpha_continuous) if rd_final.service_alpha_continuous is not None
                 else float(service_alpha(rd_final.service_tier) or 0.0))
        _evcar_v19_count(cfg, 'da_predeparture')
        decision = dict(decision)
        decision['evcar_service_alpha'] = float(alpha)
        decision['evcar_service_tier'] = str(rd_final.service_tier)
        if da_fields.get('_evcar_v19_energy_guard') is not None:
            decision['evcar_v19_energy_guard'] = dict(da_fields['_evcar_v19_energy_guard'])
        if alpha <= 1e-12:
            # unreachable for a safety charge (U1 is never 0); kept as a DA deferral for completeness
            deferred_payload = {"deferred": True, "stranded": False, "skipped": False, "deferred_event": {
                "agent_id": int(agent.agent_id), "day": int(day), "district_id": service_district,
                "node": int(station.get("node", -1)), "station_id": int(station["station_id"]),
                "arrival_time_h": float(hour), "time_h": float(hour), "hour_in_day": float(hour), "queue_wait_h": 0.0,
                "reason": "evcar_defer", "proximate_cause": "evcar_defer", "layer": "L0_safety",
                "soc_percent": float(agent.current_soc_percent)}}
    return {'station': station, 'decision': decision, 'rd': rd_final, 'req': req, 'info': info, 'da': da_fields,
            'origin_node': origin_node, 'origin_district': origin_district, 'event_id': event_id, 'hour': hour,
            'deferred_payload': deferred_payload}


def _evcar_v19_predeparture_record(*, scenario_config: dict, agent, day: int, payload: dict, recovery_actions,
                               distance_lookup, travel_time_lookup) -> None:
    """V19B (checker R7): the terminal outcome of the safety charge before the first trip and, with the measures on,
    its RA and DA row (request id ending ':evcar_v19_predeparture'); the charging event carries the same request id."""
    pre = payload['_evcar_v19_predeparture']
    request_id = str(pre['event_id'])
    event = payload.get('event') if isinstance(payload.get('event'), dict) else None
    if event is not None:
        outcome = 'served'
    elif payload.get('deferred'):
        reason = str((payload.get('deferred_event') or {}).get('reason', 'unspecified'))
        outcome = 'deferred_by_district_agent' if reason == 'evcar_defer' else f'deferred:{reason}'
    elif payload.get('stranded'):
        outcome = 'stranded:' + str((payload.get('stranded_event') or {}).get('reason', 'unspecified'))
    elif payload.get('skipped'):
        outcome = 'skipped'
    else:
        outcome = 'other_failed:no_terminal_payload'
    if event is not None:
        event['evcar_request_id'] = request_id
        event['evcar_terminal_outcome'] = outcome
        event['evcar_v19_predeparture'] = True
    if recovery_actions is None:
        return
    rd = pre['rd']
    row = rd.action_record(
        request_id=request_id, terminal_outcome=outcome, agent_id=int(agent.agent_id), day=int(day),
        hour_in_day=float(pre['hour']), origin_district=int(pre['origin_district']),
        selected_district=(None if event is None or event.get('district_id') is None else int(event['district_id'])),
        selected_station_id=(None if event is None or event.get('station_id') is None else int(event['station_id'])),
        will_charge_before=True, will_charge_after=bool(outcome == 'served'))
    row.update({'ra_reference_station_id': None, 'ra_extra_drive_km': None, 'ra_extra_drive_h': None,
                'evcar_v19_predeparture': True})
    row.update(_evcar_v19_row_fields(scenario_config=scenario_config, req=pre['req'], info=pre['info'], da_fields=pre['da'],
                                 retry_infos=[], terminal_outcome=outcome, terminal_event=event,
                                 origin_node=int(pre['origin_node']), distance_lookup=distance_lookup,
                                 travel_time_lookup=travel_time_lookup))
    recovery_actions.append(row)


def _execute_charge_steps_core(
    agent: EVAgentState,
    destination_label: str,
    arrival_time_h: float,
    parking_duration_h: float,
    decision: dict,
    selected_station: dict | None,
    station_queues: dict[int, StationQueue],
    station_end_times: dict[int, list[float]],
    station_inventory_by_node: dict[int, list[dict]],
    node_queue_view: dict[int, StationQueue],
    scenario_config: dict,
    partial_charge_alpha: float,
    outage_active: bool,
    outage_districts: set[int] | None = None,
    distance_lookup: dict[tuple[int, int], float] | None = None,
    travel_time_lookup: dict[tuple[int, int], float] | None = None,
    unavailable_districts: set[int] | None = None,
    unavailable_district_reasons: dict[int, str] | None = None,
    allowed_public_districts: set[int] | None = None,
    tariff_multiplier: float | None = None,
    _gf4_return_ctx: dict | None = None,
    _gf22_failed_station_ids=None,
    _public_decision_time_h: float | None = None,
    _public_prior_physical_wait_h: float = 0.0,
) -> dict:
    # gridfix33: retain one charging-intent clock across every physical search
    # attempt. ``arrival_time_h`` is deliberately advanced after a failed
    # attempt, but the public access/search and time-to-plug clocks must still
    # begin at the original decision.  Prior physical queue waits are carried
    # separately so they are not mislabelled as access/search time.
    _public_clock_start_h = (
        float(arrival_time_h)
        if _public_decision_time_h is None
        else float(_public_decision_time_h)
    )
    _public_prior_wait_h = max(0.0, float(_public_prior_physical_wait_h))
    causal = bool(scenario_config.get('_causal_enabled'))
    # gridfix22 (fix 2): chargers that already failed in this search chain; never a relocation target of this attempt
    _gf22_failed = frozenset(int(x) for x in (_gf22_failed_station_ids or ()))
    # gridfix22 (fix 1): L0_safety is the mandatory range safety charge (hierarchical.py: the next known trip cannot be made
    # with the reserve). It is not abandoned under the ordinary queue patience: the car keeps its place in the first come
    # first served queue until it is served or its stay ends (the parking deadline; in the 'free' rule the planned departure
    # minus the drive back). Ordinary voluntary charging (L3) keeps queue_wait_max_h (15 min). gridfix21 applied the L3
    # patience to L0 too and the car then left on the trip it could not make.
    _gf22_mandatory = str(decision.get("layer", "")) == "L0_safety"
    _free_access = causal and _causal_access_mode(scenario_config.get('charging_parameters')) in ('free', 'free_legacy')  # dev10-A
    # gridfix6 (check S16, S1, S8): 'free' = drive from the activity to the charger and back (block below); 'free_legacy'
    # = the gridfix5 code path, untouched
    _drive_free = bool(_free_access and _causal_access_mode(scenario_config.get('charging_parameters')) == 'free'
                       and get_access(scenario_config.get('charging_parameters') or {}) is None)
    if causal:
        deadline=float(arrival_time_h)+float(parking_duration_h)
        arrival_time_h=max(float(arrival_time_h),scenario_config['_causal_runtime'].now-(int(scenario_config['_current_day'])-1)*24.)
        parking_duration_h=max(0.,deadline-arrival_time_h)
        _gf8_idle_hook(scenario_config, agent)  # gridfix8 (S40): idle loss up to this charging attempt
    charging_cfg = scenario_config["charging_parameters"]
    allowed_public_districts = (
        None
        if allowed_public_districts is None
        else {int(district) for district in allowed_public_districts}
    )
    _public_information_mode = _public_selection_information_mode(charging_cfg)
    _p1_current_state = bool(causal and _public_information_mode == "current_state_only")
    # dev23-W1 (moved in dev24 after charging_cfg is assigned; dev23 read it before assignment): an immobile car (SoC at or below the stranded floor) in chronological physical-access Berlin runs cannot
    # leave its stop, so the plan's remaining stay must not bound its charge (it was deferred as missed_parking_window and
    # then retried through chains of short tows); it stays until charged (the session still ends at its target).
    _immobile = bool(causal and not _free_access  # dev27-P3: every physical-access run (was Berlin only)
                     and float(agent.current_soc_percent) <= float(charging_cfg.get('stranded_soc_floor_percent', 5.0)) + 1e-9
                     and bool((charging_cfg.get('exact_road_access') or charging_cfg).get('depleted_tow_to_nearest_charger', True)))
    if _immobile:
        parking_duration_h = max(float(parking_duration_h), float(charging_cfg.get('immobile_min_stay_h', 12.0)))
    charge_efficiency = float(charging_cfg["charge_efficiency"])
    effective_alpha = float(decision.get("alpha", 1.0))
    if outage_active and decision.get("layer") in {"L0_safety", "L3_public"}:
        effective_alpha = min(effective_alpha, partial_charge_alpha)

    outage_set = set(outage_districts or set())

    # block L1_home / L2_work whenever the agent's home/work district is
    # blacked out. Without this, an agent with home_district in outage_districts
    # silently charges at home on a dead feeder.
    if outage_active and outage_set and decision.get("layer") == "L1_home":
        if int(agent.home_district) in outage_set:
            return {  # dev12-P2: failed private attempt, recorded as deferred (strandings are battery-only)
                "stranded": False,
                "deferred": True,
                "deferred_event": {
                    "agent_id": int(agent.agent_id),
                    "day": int(scenario_config["_current_day"]),
                    "time_h": float(arrival_time_h),
                    "district_id": int(agent.home_district),
                    "node_id": int(agent.home_node),
                    "location_label": str(destination_label),
                    "reason": "home_power_outage",
                    "soc_percent": float(agent.current_soc_percent),
                    "private_outage_public_fallback": False,
                },
            }
    if outage_active and outage_set and decision.get("layer") == "L2_work":
        if agent.work_district is not None and int(agent.work_district) in outage_set:
            return {  # dev12-P2: failed private attempt, recorded as deferred (strandings are battery-only)
                "stranded": False,
                "deferred": True,
                "deferred_event": {
                    "agent_id": int(agent.agent_id),
                    "day": int(scenario_config["_current_day"]),
                    "time_h": float(arrival_time_h),
                    "district_id": int(agent.work_district),
                    "node_id": -1 if agent.work_node is None else int(agent.work_node),
                    "location_label": str(destination_label),
                    "reason": "work_power_outage",
                    "soc_percent": float(agent.current_soc_percent),
                    "private_outage_public_fallback": False,
                },
            }

    # Private chargers are also physically unavailable during a protection
    # action.  Preserve the exact cause so all-location reliability can
    # distinguish load shedding from relay isolation.  These are failed
    # charging intents, not zero-battery strandings; the compatibility
    # `stranded_event` alias lets the shared the EVCAR study integrity tests inspect
    # the exact row without changing chronological accounting.
    _unavailable_set = {int(d) for d in (unavailable_districts or set())}
    _unavailable_reasons = {
        int(d): str(reason)
        for d, reason in (unavailable_district_reasons or {}).items()
    }
    _private_district = None
    _private_kind = None
    _private_node = None
    if decision.get("layer") == "L1_home":
        _private_district = int(agent.home_district)
        _private_kind = "home"
        _private_node = int(agent.home_node)
    elif decision.get("layer") == "L2_work" and agent.work_district is not None:
        _private_district = int(agent.work_district)
        _private_kind = "work"
        _private_node = -1 if agent.work_node is None else int(agent.work_node)
    if _private_district is not None and _private_district in _unavailable_set:
        _cause = _unavailable_reasons.get(_private_district, "protection_unavailable")
        _reason = (
            f"{_private_kind}_load_shedding" if _cause == "load_shedding"
            else f"{_private_kind}_relay_isolation" if _cause == "relay_isolation"
            else f"{_private_kind}_protection_unavailable"
        )
        _row = {
            "agent_id": int(agent.agent_id),
            "day": int(scenario_config["_current_day"]),
            "time_h": float(arrival_time_h),
            "district_id": int(_private_district),
            "node_id": int(_private_node),
            "location_label": str(destination_label),
            "reason": _reason,
            "protection_cause": _cause,
            "soc_percent": float(agent.current_soc_percent),
        }
        return {
            "stranded": False,
            "deferred": True,
            "deferred_event": _row,
            "stranded_event": _row,
        }

    location_kind = "public"
    power_kw = None
    station_id = decision.get("station_id")
    district_id = None
    node_id = None
    soc_before_charge_percent = float(agent.current_soc_percent)
    active_sessions_at_arrival = 0
    occupied_ports_at_arrival = 0
    queue_length_at_arrival = 0
    num_chargers_at_station = None
    queue_wait_max_h = None
    original_public_station: dict | None = None
    station_arrival_time_h = float(arrival_time_h)
    reroute_fields = _empty_reroute_fields(None, None)
    if decision["layer"] == "L1_home":
        location_kind = "home"
        power_kw = float(decision["charge_power_kw"])
        district_id = int(agent.home_district)
        station_id = None
        node_id = int(agent.home_node)
    elif decision["layer"] == "L2_work":
        location_kind = "work"
        power_kw = float(decision["charge_power_kw"])
        district_id = int(agent.work_district) if agent.work_district is not None else None
        station_id = None
        node_id = None if agent.work_node is None else int(agent.work_node)
    else:
        if selected_station is None or station_id is None:
            # gridfix22 (fix 4): a public intent without a charger is a failed charging intent (deferred_events.csv,
            # reason no_station_available, counted as before in the all-intent reliability columns,
            # no_station_failures_evt), not a stranding: the battery did not reach 0 %. gridfix21 wrote it as a stranding.
            return {
                "stranded": False,
                "deferred": True,
                "deferred_event": {
                    "agent_id": int(agent.agent_id),
                    "day": int(scenario_config["_current_day"]),
                    "time_h": float(arrival_time_h),
                    "district_id": int(agent.district_for_label(destination_label)),
                    "node_id": int(agent.node_for_label(destination_label)),
                    "location_label": str(destination_label),
                    "reason": "no_station_available",
                    "failure_stage": "pre_submit",
                    "layer": str(decision.get("layer", "")),
                    "soc_percent": float(agent.current_soc_percent),
                },
            }
        location_kind = "public"
        power_kw = _public_power_kw(agent, selected_station, charging_cfg, ac_cap_default=not _gf7.legacy(scenario_config, "ac_power_ignores_vehicle_limit"))
        district_id = int(selected_station["district_id"])
        node_id = int(selected_station["node"])
        original_public_station = dict(selected_station)
        reroute_fields = _empty_reroute_fields(original_public_station, original_public_station)

    def _target_and_energy_from_soc(base_soc_percent: float) -> tuple[float, float]:
        base_soc = float(base_soc_percent)
        target_soc = base_soc + effective_alpha * (
            100.0 - base_soc
        )
        # fast-charger SOC cap. At public DC chargers, L3 sessions stop
        # at fast_charger_target_soc_percent (default 80%) — modelling that real users do
        # not wait for the slow 80->100% tail on a fast charger. Config-overridable.
        # per-session Bernoulli — a `fast_charge_above_80_probability`
        # fraction of agents (default 0.0) ignores the cap and goes to 100 % even on
        # fast chargers; the per model DC curve (gridfix24) gives those sessions their real tail.
        # gridfix24 (vehicles): the gate tests the CHARGER (a public DC charger, _gf24_public_dc_station), not the session
        # power after the vehicle limit (gridfix22: power_kw >= 50), so slow cars (Spring 34 kW, e-Up 37 kW) and cars at a
        # 50 kW charger (45 kW usable) keep the 80 % public stop.
        if decision.get("layer") == "L3_public" and location_kind == "public" and power_kw is not None and _gf24_public_dc_station(selected_station):
            # panic_charge_to_full lifts the 80 % cap to 100 %
            # inside the elevated outage window. The DC curve below (gridfix24)
            # gives the longer charge time at high SOC.
            _in_window_now = is_in_elevated_window(
                scenario_config, int(scenario_config.get("_current_day", 1)),
                float(arrival_time_h)
            )
            _gate = scenario_config.get("_outage_response")  # dev40-B1 (None under the published uniform model)
            _panic_full = (bool(charging_cfg.get("panic_charge_to_full", False)) and _in_window_now
                           and _outage_behaviour_applies(scenario_config)) or (
                _gate is not None and bool(_gate["charge_to_full"]) and _in_window_now)  # competitive drivers charge to full
            if _panic_full:
                fast_cap_pct = 100.0
            else:
                _above_80_p = float(charging_cfg.get("fast_charge_above_80_probability", 0.0))
                if _above_80_p > 0.0 and float(scenario_config.get("_session_random_draw", 1.0)) < _above_80_p:
                    fast_cap_pct = 100.0
                else:
                    fast_cap_pct = float(charging_cfg.get("fast_charger_target_soc_percent", 80.0))
            target_soc = min(target_soc, fast_cap_pct)
        if (decision.get("layer") == "L0_safety" and location_kind == "public"
                and decision.get("_gf23_l0_target_soc_percent") is not None):
            # gridfix23 (B): a public safety charge stops at the public cap (the L3 cap, fast_charger_target_soc_percent),
            # or at what the next known trip needs with the established reserve when that is more, up to 100 %
            # (hierarchical.py; the decision's alpha is 1). gridfix22: 90 % of the deficit (about 93 %), no cap.
            # The L3 above-80 % draw and the outage charge-to-full rules are voluntary L3 behaviour and do not apply.
            target_soc = min(target_soc, float(decision["_gf23_l0_target_soc_percent"]))
        if decision.get("evcar_service_alpha") is not None:
            target_soc = apply_fractional_target_cap(
                float(target_soc),
                float(base_soc),
                float(decision["evcar_service_alpha"]),
            )
        # v5 PARTIAL CHARGING: deliver only `cap_percent` of the requested top-up
        # during the partial-charging window (outage_start + awareness_lag onwards,
        # ending at outage end OR elevated window end depending on `active_window`).
        # No-op when `partial_charging.enabled` is false or window inactive.
        target_soc = apply_partial_charging_cap(
            float(target_soc),
            float(base_soc),
            scenario_config,
            int(scenario_config.get("_current_day", 1)),
            float(arrival_time_h),
        )
        energy_needed = max(
            0.0,
            (target_soc - float(base_soc)) * float(agent.battery_capacity_kwh) / 100.0,
        )
        return float(target_soc), float(energy_needed)

    charge_base_soc_percent = float(agent.current_soc_percent)
    target_soc_percent, energy_needed_kwh = _target_and_energy_from_soc(charge_base_soc_percent)
    min_charge_energy_kwh = float(
        charging_cfg.get(
            "public_min_charge_energy_kwh" if location_kind == "public" else "min_charge_energy_kwh",
            charging_cfg.get("min_charge_energy_kwh", 0.0),
        )
    )
    _v19b_guard_info = None
    _v19b_guard_on = (location_kind == "public" and isinstance(decision.get("evcar_v19_energy_guard"), dict)
                      and decision.get("evcar_service_alpha") is not None)
    _v19b_orig_decision = decision

    def _v19b_guard_apply(base_soc_percent: float) -> tuple[float, float]:
        # V19B (checker R30, R32, R33): "never 0" means energy actually delivered. The umbrella's share is raised at
        # the charger, with the car's exact SoC and own target (this function's own target rule), to the smallest share
        # on the 10 % grid that gives at least the public skip threshold (U1, a car the RA sent, U5, U7) and, for U1,
        # the next stop with the reserve; capped at 1.0. Applied after EVERY computation of the target (before and
        # after the access drive), never lowering a share already raised. Only present when the evcar_v19 umbrella set it.
        nonlocal decision, _v19b_guard_info
        from evcn.recovery import evcar_v19 as _v19g
        guard = dict(_v19b_orig_decision["evcar_v19_energy_guard"])
        alpha0 = float(_v19b_orig_decision["evcar_service_alpha"])
        current = decision

        def _energy_at(share: float) -> tuple[float, float]:
            nonlocal decision
            decision = dict(_v19b_orig_decision, evcar_service_alpha=float(share))
            try:
                return _target_and_energy_from_soc(base_soc_percent)
            finally:
                decision = current

        share, _raised = _v19g.raise_share_for_energy(
            alpha0, _energy_at, threshold_kwh=float(min_charge_energy_kwh),
            energy_floor=bool(guard.get("energy_floor")), need_soc=guard.get("u1_need_soc"))
        share = max(float(share), float(current["evcar_service_alpha"]))
        decision = (dict(_v19b_orig_decision, evcar_service_alpha=float(share)) if share > alpha0 + 1e-9
                    else _v19b_orig_decision)
        was_raised = bool(_v19b_guard_info is not None and _v19b_guard_info["evcar_v19_alpha_raised_at_charger"])
        if share > alpha0 + 1e-9 and not was_raised:
            _v19g_ctr = scenario_config.get("_evcar_v19_counters")
            if isinstance(_v19g_ctr, dict):
                _v19g_ctr["da_share_raised_at_charger"] = int(_v19g_ctr.get("da_share_raised_at_charger", 0)) + 1
        _v19b_guard_info = {"evcar_v19_alpha_umbrella": float(alpha0), "evcar_v19_alpha_executed": float(share),
                            "evcar_v19_alpha_raised_at_charger": bool(share > alpha0 + 1e-9)}
        return _target_and_energy_from_soc(base_soc_percent)

    if _v19b_guard_on:
        target_soc_percent, energy_needed_kwh = _v19b_guard_apply(charge_base_soc_percent)
    if energy_needed_kwh < min_charge_energy_kwh:
        return {
            "stranded": False,
            "skipped": True,
            "skip_reason": "below_min_charge_energy",
            "energy_needed_kwh": float(energy_needed_kwh),
            "min_charge_energy_kwh": float(min_charge_energy_kwh),
        }
    service_start_time_h = float(arrival_time_h)
    queue_wait_h = 0.0
    replace_reserved_slot = False
    if location_kind == "public" and selected_station is not None and station_id is not None:
        queue_wait_max_h = effective_queue_wait_max_h(
            scenario_config,
            int(scenario_config.get("_current_day", 1)),
            float(arrival_time_h),
            charging_cfg,
            soc_percent=float(agent.current_soc_percent),
            agent_id=int(agent.agent_id),
            master_seed=int(scenario_config.get("seed", 0)),
        )
        if _immobile and queue_wait_max_h is not None:  # dev26-B2: record the limit actually applied to an immobile car (dev25-W3)
            queue_wait_max_h = max(float(queue_wait_max_h), float(parking_duration_h))
        if _gf22_mandatory and queue_wait_max_h is not None:  # gridfix22 (fix 1): L0 waits until served or the deadline
            queue_wait_max_h = max(float(queue_wait_max_h), float(parking_duration_h))
        blocked_districts = {int(d) for d in (unavailable_districts or set())}
        blocked_districts |= {int(d) for d in outage_set}
        origin_node = int(agent.node_for_label(destination_label))
        consumption_kwh_per_km = max(
            1e-9,
            float(agent.energy_consumption_kwh_100km) / 100.0,
        )
        full_range_km = (
            float(agent.current_soc_percent) / 100.0
            * float(agent.battery_capacity_kwh)
            / consumption_kwh_per_km
        )
        reach_fraction = float(charging_cfg.get("scheduler_relocation_range_fraction", 0.5))
        reachable_radius_km = max(0.0, full_range_km * reach_fraction)

        def _station_distance_km(station: dict) -> float:
            exact_access = get_access(charging_cfg)
            if exact_access is not None:
                origin = original_public_station.get("_access_origin")
                route = (exact_access.route_to_station(origin[0], origin[1], int(station["station_id"]))
                         if origin else exact_access.route_between_sites(int(original_public_station["station_id"]), int(station["station_id"])))
                return float(route.distance_km)
            if distance_lookup is None:
                return 0.0
            station_node = int(station.get("node", -1))
            distance = distance_lookup.get((origin_node, station_node))
            if distance is None:
                distance = distance_lookup.get((station_node, origin_node))
            return float("inf") if distance is None else float(distance)

        def _all_public_stations() -> list[dict]:
            stations: list[dict] = []
            for station_list in station_inventory_by_node.values():
                stations.extend(dict(station) for station in station_list)
            return stations

        parking_deadline_h = float(arrival_time_h) + float(parking_duration_h)

        def _evaluate_station(candidate_station: dict, request_time_h: float, deadline_h: float | None = None) -> dict:
            candidate_station_id = int(candidate_station["station_id"])
            reservations = _gf21_unexpired_at(station_end_times, int(candidate_station_id), float(request_time_h))  # gridfix21 (S2)
            active = _active_station_reservations(
                reservations,
                float(request_time_h),
            )
            cap = max(1, int(candidate_station["num_chargers"]))
            if not causal:  # gridfix21 (F3): in causal runs this estimate is replaced below; it is not computed there
                active_end_times = sorted(float(end_time) for _start_time, end_time in active)
                service_start = (
                    float(request_time_h)
                    if len(active) < cap
                    else float(min(active_end_times))
                )
            if causal:
                # dev9-G4: include the requests already waiting at this site (causal FIFO estimate)
                _off=(int(scenario_config['_current_day'])-1)*24.
                service_start=scenario_config['_causal_runtime'].predict_service_start(candidate_station_id,_off+float(request_time_h))-_off
            wait_h = max(0.0, service_start - float(request_time_h))
            # gridfix22 (fix 3): the cars really waiting there (chronological runtime: the requests in the station's queue;
            # daily engine: the reservations that have not started); gridfix21 recorded active sessions minus ports, which
            # can never be positive (an active session holds a port)
            if causal:
                _waiting_n = int(scenario_config['_causal_runtime']._waiting_by_station.get(candidate_station_id, 0))
            else:
                _waiting_n = int(sum(1 for _r in reservations if float(_r[0]) > float(request_time_h)))
            available_h = max(
                0.0,
                float(parking_deadline_h if deadline_h is None else deadline_h) - service_start,  # gridfix4: own deadline
            )
            return {
                "station": candidate_station,
                "station_id": candidate_station_id,
                "active": active,
                "reservations": reservations,
                "cap": cap,
                "service_start_time_h": service_start,
                "queue_wait_h": wait_h,
                "available_charge_window_h": available_h,
                "active_sessions_at_arrival": int(len(active)),
                "waiting_at_arrival": _waiting_n,
                "distance_km": _station_distance_km(candidate_station),
                "feasible": bool(wait_h <= queue_wait_max_h + 1e-9 and available_h > 1e-9),
            }

        def _observe_station_now(
            candidate_station: dict,
            deadline_h: float | None = None,
            observation_time_h: float | None = None,
            include_physical_queue: bool = False,
        ) -> dict:
            """Observe present station state without forecasting a release.

            This deliberately does not call ``predict_service_start`` and does
            not read planned release timestamps.  Before departure it exposes
            only occupied compatible points.  At physical arrival the driver
            can additionally observe the actual FCFS line.
            """
            candidate_station_id = int(candidate_station["station_id"])
            cap = max(1, int(candidate_station["num_chargers"]))
            runtime = scenario_config['_causal_runtime']
            visible_state = _visible_public_station_state(
                runtime,
                candidate_station_id,
                cap,
                physical_arrival=include_physical_queue,
            )
            active_n = int(visible_state["occupied_compatible_points"])
            waiting_n = int(visible_state["visible_waiting_line"])
            current_h = (
                float(arrival_time_h)
                if observation_time_h is None
                else float(observation_time_h)
            )
            available_h = max(
                0.0,
                float(parking_deadline_h if deadline_h is None else deadline_h) - current_h,
            )
            return {
                "station": candidate_station,
                "station_id": candidate_station_id,
                "active": [],
                "reservations": [],
                "cap": cap,
                "service_start_time_h": current_h,
                "queue_wait_h": 0.0,
                "available_charge_window_h": available_h,
                "active_sessions_at_arrival": active_n,
                "waiting_at_arrival": waiting_n,
                "distance_km": _station_distance_km(candidate_station),
                "feasible": bool(available_h > 1e-9 and visible_state["immediate_point_available"]),
            }

        def _pretravel_eval(candidate_station: dict, request_time_h: float, deadline_h: float | None = None) -> dict:
            return (
                _observe_station_now(candidate_station, deadline_h)
                if _p1_current_state
                else _evaluate_station(candidate_station, request_time_h, deadline_h)
            )

        chosen_eval = _pretravel_eval(selected_station, float(arrival_time_h))
        original_eval = dict(chosen_eval)
        balance_threshold_h = float(charging_cfg.get("scheduler_load_balance_threshold_h", 0.0))
        needs_load_balance = (
            not bool(chosen_eval["feasible"])
            if _p1_current_state
            else (
                not bool(chosen_eval["feasible"])
                or float(chosen_eval["queue_wait_h"]) > balance_threshold_h + 1e-9
            )
        )
        # dev33-G2 (trust audit F2): with physical exact road access (Berlin) the car drives to the charger, so the
        # scheduler's load balancing (any predicted wait > scheduler_load_balance_threshold_h, default 0) must not send it up
        # to half its range away or score all 4,452 sites with exact routing on every busy arrival. It now relocates only
        # when the chosen charger cannot serve it in time (infeasible), searches the road-nearest chargers from the car's
        # position within min(battery range, physical_access_max_km = 20 km), evaluates each at its own arrival time and
        # takes the least travel time + predicted wait. Free access (RBTS, Papers 1/2 scheduler) keeps the original rule.
        _phys_exact_reloc = bool(causal and not _free_access and get_access(charging_cfg) is not None
                                 and bool((charging_cfg.get("exact_road_access") or {}).get("physical_relocation_bounded", True)))
        if _phys_exact_reloc:
            needs_load_balance = not bool(chosen_eval["feasible"])
            # dev36-H1 (audit A05g, full-population load test): an immobile car may wait its whole stay, so a predicted wait
            # of ~10 h at a single-port charger still counted as feasible and the car was towed there, queued behind long
            # sessions and got nothing (agent 9029: 13.5 h at station 2084 while a 2-port charger 0.3 km away was free). An
            # immobile car is now also relocated when its predicted wait exceeds immobile_relocate_wait_h (default 0.25 h),
            # and only to a charger with a strictly shorter travel time + predicted wait (within the same 20 km cap).
            if (not needs_load_balance and _immobile
                    and float(chosen_eval["queue_wait_h"]) > float((charging_cfg.get("exact_road_access") or {}).get("immobile_relocate_wait_h", 0.25)) + 1e-9):
                needs_load_balance = True
            if needs_load_balance:
                _alts = []
                _pos = scenario_config.get("_causal_position") or {}
                _px, _py = _pos.get("x"), _pos.get("y")
                if (_px is None or _py is None) and original_public_station.get("_access_origin"):
                    _px, _py = original_public_station["_access_origin"][0], original_public_station["_access_origin"][1]
                if _px is not None and _py is not None:
                    _era = (charging_cfg.get("exact_road_access") or {})
                    _cap_km = float(_era.get("physical_access_max_km", 20.0))
                    _batt_km = max(0.0, (float(agent.current_soc_percent) / 100.0 - 0.05) * float(agent.battery_capacity_kwh)) / consumption_kwh_per_km
                    if _immobile:  # dev37-H2: an immobile car is towed, so its (zero) battery range must not bound the search (dev36-H1 found no candidates)
                        _batt_km = _cap_km
                        if float(agent.current_soc_percent) > 1e-9:
                            # gridfix23 (C): a car with energy left is not towed; it may move only to a charger it can
                            # physically reach (its whole remaining energy, strictly)
                            _batt_km = max(0.0, (float(agent.current_soc_percent) / 100.0 * float(agent.battery_capacity_kwh)) / consumption_kwh_per_km * (1.0 - 1e-9) - 1e-9)
                    _by_id = {int(s["station_id"]): s for rows in station_inventory_by_node.values() for s in rows}
                    for _r in get_access(charging_cfg).candidates(float(_px), float(_py), blocked_districts=blocked_districts,
                            maximum_distance_km=min(_batt_km, _cap_km), excluded_station_ids={int(station_id)} | set(_gf22_failed),
                            limit=int(_era.get("physical_relocation_candidates", 12)), fallback_if_empty=False):
                        _cand = _by_id.get(int(_r.station_id))
                        if _cand is None:
                            continue
                        if (
                            allowed_public_districts is not None
                            and int(_cand.get("district_id", -1))
                            not in allowed_public_districts
                        ):
                            continue
                        _ev = _pretravel_eval(dict(_cand), float(arrival_time_h) + float(_r.travel_time_h))
                        if not bool(_ev["feasible"]):
                            continue
                        _alts.append((float(_r.travel_time_h) + float(_ev["queue_wait_h"]), float(_r.distance_km), int(_r.station_id), _ev))
                _best = min(_alts, key=lambda item: item[:3]) if _alts else None  # dev36-H1: move only if strictly better
                if _best is not None and (not bool(chosen_eval["feasible"]) or _best[0] < float(chosen_eval["queue_wait_h"]) - 1e-9):
                    best_eval = _best[3]
                    selected_station = dict(best_eval["station"])
                    station_id = int(best_eval["station_id"])
                    power_kw = _public_power_kw(agent, selected_station, charging_cfg, ac_cap_default=not _gf7.legacy(scenario_config, "ac_power_ignores_vehicle_limit"))
                    district_id = int(selected_station["district_id"])
                    node_id = int(selected_station["node"])
                    decision = dict(decision)
                    decision["station_id"] = int(station_id)
                    chosen_eval = best_eval
        # gridfix3 (review C2, check S1; switch charging_parameters.relocation_rank_with_transfer, default false = the
        # published Papers 1/2 rule below): the free access relocation ranked alternatives on the predicted wait at the
        # request time and moved if that wait was lower, then added the station to station transfer, never re-tested.
        # With the switch on, every candidate is evaluated at its own arrival time (request time + the same deterministic
        # transfer _physical_reroute_fields commits below) and ranked on transfer + predicted wait; the car moves only if
        # that total is strictly below the predicted wait of staying (or staying is infeasible), as the physical (Berlin)
        # path above does. The comparison is recorded in reroute fields relocation_stay_wait_h / relocation_move_total_h.
        # gridfix6: default true in the 'free' rule (the drive is counted); false (the gridfix5 default) in free_legacy,
        # physical and legacy_daily, so those paths are unchanged
        _rank_transfer = bool(charging_cfg.get("relocation_rank_with_transfer", _drive_free))
        # gridfix4 (review C3, check S8; switch charging_parameters.relocation_return_leg, default false = gridfix3): in
        # free access mode a car relocated to another station drives there (access leg below), but its position stayed at
        # the activity, so the next trip started there as if the car had come back for free: the return was never driven
        # (no energy, no time). With the switch on, every free access car that physically drove to another station
        # (physical_reroute_h > 0) (a) must be back at its activity by its planned departure: its charging and queueing
        # window at the other station ends at the parking deadline minus the return travel time (same route back: route
        # registry between the charger node and reroute_fields['original_node']; same travel time and distance as the
        # outbound leg, including the same node transfer rule); a window of zero or less takes the existing 'window too
        # short' path (no_time_after_queue / missed_parking_window after the drive, as when the outbound drive alone used
        # up the stay); (b) drives back after leaving the station on any exit (DriveRequest reason
        # 'public_station_return', energy = distance x consumption, towed with _causal_tow if the battery runs out,
        # horizon as on the access leg; _relocation_return_drive), then stands at its activity as before; (c) with
        # relocation_rank_with_transfer also on, the ranking's move cost is transfer out + predicted wait + transfer
        # back, each candidate's window ends at the deadline minus its return, and relocation_move_total_h includes the
        # return. Berlin (physical access, exact roads) already drives to the charger and moves its position: unchanged.
        _return_leg = bool(causal and _free_access and charging_cfg.get("relocation_return_leg", False))
        _reloc_diag = None
        if needs_load_balance and not _phys_exact_reloc and _rank_transfer and not _drive_free:  # gridfix6: own block below
            alternatives = []
            for candidate_station in _all_public_stations():
                candidate_station_id = int(candidate_station["station_id"])
                if candidate_station_id == int(station_id) or candidate_station_id in _gf22_failed:  # gridfix22 (fix 2)
                    continue
                candidate_district = int(candidate_station.get("district_id", -1))
                if (
                    allowed_public_districts is not None
                    and candidate_district not in allowed_public_districts
                ):
                    continue
                if candidate_district in blocked_districts:
                    continue
                distance_km = _station_distance_km(candidate_station)
                if distance_lookup is not None and distance_km > reachable_radius_km + 1e-9:
                    continue
                _cand_fields, _cand_err = _physical_reroute_fields(
                    agent_id=int(agent.agent_id), day=int(scenario_config["_current_day"]),
                    original_station=original_public_station, final_station=candidate_station, charging_cfg=charging_cfg,
                    distance_lookup=distance_lookup, travel_time_lookup=travel_time_lookup,
                    current_soc_percent=float(agent.current_soc_percent), battery_capacity_kwh=float(agent.battery_capacity_kwh),
                    consumption_kwh_per_km=consumption_kwh_per_km,
                    depleted_tow_available=bool(causal and not _free_access
                        and bool((charging_cfg.get("exact_road_access") or charging_cfg).get("depleted_tow_to_nearest_charger", True))))
                if _cand_err is not None:
                    continue
                transfer_h = float(_cand_fields.get("physical_reroute_h", 0.0))
                if _return_leg:  # gridfix4 (C3): the window there ends at the deadline minus the same transfer back
                    candidate_eval = _pretravel_eval(candidate_station, float(arrival_time_h) + transfer_h,
                                                      float(parking_deadline_h) - transfer_h)
                else:
                    candidate_eval = _pretravel_eval(candidate_station, float(arrival_time_h) + transfer_h)
                if not bool(candidate_eval["feasible"]):
                    continue
                locality_rank = 0 if candidate_district == int(district_id) else 1
                _move_total_h = (transfer_h + float(candidate_eval["queue_wait_h"]) + transfer_h if _return_leg  # gridfix4 (C3)
                                 else transfer_h + float(candidate_eval["queue_wait_h"]))
                alternatives.append((_move_total_h, locality_rank,
                    float(candidate_eval["active_sessions_at_arrival"]) / max(1.0, float(candidate_eval["cap"])),
                    float(candidate_eval["distance_km"]), candidate_station_id, candidate_eval))
            _best = min(alternatives, key=lambda item: item[:5]) if alternatives else None
            _reloc_diag = {"relocation_stay_wait_h": float(chosen_eval["queue_wait_h"]), "relocation_stay_feasible": bool(chosen_eval["feasible"]),
                           "relocation_move_total_h": (None if _best is None else float(_best[0])), "relocation_candidates": len(alternatives)}
            if _best is not None and (not bool(chosen_eval["feasible"]) or _best[0] < float(chosen_eval["queue_wait_h"]) - 1e-9):
                best_eval = _best[5]
                selected_station = dict(best_eval["station"])
                station_id = int(best_eval["station_id"])
                power_kw = _public_power_kw(agent, selected_station, charging_cfg, ac_cap_default=not _gf7.legacy(scenario_config, "ac_power_ignores_vehicle_limit"))
                district_id = int(selected_station["district_id"])
                node_id = int(selected_station["node"])
                decision = dict(decision)
                decision["station_id"] = int(station_id)
                chosen_eval = best_eval
        if needs_load_balance and not _phys_exact_reloc and not _rank_transfer and not _drive_free:  # gridfix6: own block below
            alternatives = []
            for candidate_station in _all_public_stations():
                candidate_station_id = int(candidate_station["station_id"])
                if candidate_station_id == int(station_id) or candidate_station_id in _gf22_failed:  # gridfix22 (fix 2)
                    continue
                candidate_district = int(candidate_station.get("district_id", -1))
                if (
                    allowed_public_districts is not None
                    and candidate_district not in allowed_public_districts
                ):
                    continue
                if candidate_district in blocked_districts:
                    continue
                distance_km = _station_distance_km(candidate_station)
                if distance_lookup is not None and distance_km > reachable_radius_km + 1e-9:
                    continue
                candidate_eval = _pretravel_eval(candidate_station, float(arrival_time_h))
                if not bool(candidate_eval["feasible"]):
                    continue
                locality_rank = 0 if candidate_district == int(district_id) else 1
                alternatives.append(
                    (
                        locality_rank,
                        float(candidate_eval["queue_wait_h"]),
                        float(candidate_eval["active_sessions_at_arrival"])
                        / max(1.0, float(candidate_eval["cap"])),
                        float(candidate_eval["distance_km"]),
                        candidate_station_id,
                        candidate_eval,
                    )
                )
            best_eval = min(alternatives, key=lambda item: item[:5])[5] if alternatives else None
            if best_eval is not None and (
                not bool(chosen_eval["feasible"])
                or float(best_eval["queue_wait_h"]) < float(chosen_eval["queue_wait_h"]) - 1e-9
            ):
                selected_station = dict(best_eval["station"])
                station_id = int(best_eval["station_id"])
                power_kw = _public_power_kw(agent, selected_station, charging_cfg, ac_cap_default=not _gf7.legacy(scenario_config, "ac_power_ignores_vehicle_limit"))
                district_id = int(selected_station["district_id"])
                node_id = int(selected_station["node"])
                decision = dict(decision)
                decision["station_id"] = int(station_id)
                chosen_eval = best_eval

        reroute_fields, reroute_error = _physical_reroute_fields(
            agent_id=int(agent.agent_id),
            day=int(scenario_config["_current_day"]),
            original_station=original_public_station,
            final_station=selected_station,
            charging_cfg=charging_cfg,
            distance_lookup=distance_lookup,
            travel_time_lookup=travel_time_lookup,
            current_soc_percent=float(agent.current_soc_percent),
            battery_capacity_kwh=float(agent.battery_capacity_kwh),
            consumption_kwh_per_km=consumption_kwh_per_km,
            depleted_tow_available=bool(causal and not _free_access  # dev27-P3: every physical-access run
                and bool((charging_cfg.get("exact_road_access") or charging_cfg).get("depleted_tow_to_nearest_charger", True))),
        )
        if _reloc_diag is not None:
            reroute_fields.update(_reloc_diag)  # gridfix3 (C2): only with the switch on
        if reroute_error is not None:
            if bool(original_eval.get("feasible", False)):
                selected_station = dict(original_public_station)
                station_id = int(selected_station["station_id"])
                power_kw = _public_power_kw(agent, selected_station, charging_cfg, ac_cap_default=not _gf7.legacy(scenario_config, "ac_power_ignores_vehicle_limit"))
                district_id = int(selected_station["district_id"])
                node_id = int(selected_station["node"])
                decision = dict(decision)
                decision["station_id"] = int(station_id)
                chosen_eval = original_eval
                reroute_fields = _empty_reroute_fields(original_public_station, original_public_station)
            else:
                failed_fields = dict(reroute_fields)
                failed_fields["station_arrival_time_h"] = float(arrival_time_h)
                return {
                    "stranded": False,
                    "deferred": True,
                    "deferred_event": {
                        "agent_id": int(agent.agent_id),
                        "day": int(scenario_config["_current_day"]),
                        "time_h": float(arrival_time_h),
                        "requested_start_time_h": float(arrival_time_h),
                        "service_start_time_h": float(arrival_time_h),
                        "station_arrival_time_h": float(arrival_time_h),
                        "district_id": int(district_id) if district_id is not None else -1,
                        "node_id": int(node_id) if node_id is not None else -1,
                        "station_id": int(station_id),
                        "location_label": str(destination_label),
                        "reason": str(reroute_error),
                        "failure_stage": "pre_submit",  # dev35-M3
                        "soc_percent": float(agent.current_soc_percent),
                        "queue_wait_h": 0.0,
                        "queue_wait_max_h": float(queue_wait_max_h),
                        "active_sessions_at_arrival": int(chosen_eval.get("active_sessions_at_arrival", 0)),
                        "occupied_ports_at_arrival": int(min(int(chosen_eval.get("active_sessions_at_arrival", 0)), int(chosen_eval.get("cap", 1)))),
                        "queue_length_at_arrival": int(chosen_eval.get("waiting_at_arrival", 0)),  # gridfix22 (fix 3)
                        "num_chargers_at_station": int(chosen_eval.get("cap", 1)),
                        **failed_fields,
                    },
                }

        _gf6_restore = None
        if _drive_free:
            # gridfix6 (check S16, with S1 and S8; rule "to charge in public, you drive there, you drive
            # back, and you choose your charger counting the drive"). Six district free access treated the chosen charger
            # as if it stood at the activity (no drive, no energy, no position change; 62 % of public arrival charges in
            # another district from the parked car), ranked relocations on the wait only (S1) and never drove back (S8).
            # Here, decided at the activity (the car stands there; legacy relocation blocks above are skipped):
            #  1. the first charger is the selector's nearest reachable one by drive time (process_agent_day_steps);
            #  2. it is evaluated at the car's own arrival there (activity -> charger leg, _gf6_access_legs) with its
            #     window ending at the planned departure minus the leg back;
            #  3. when it cannot serve at once (infeasible, or a predicted wait above scheduler_load_balance_threshold_h),
            #     every reachable public charger outside blocked districts is evaluated the same way and ranked on
            #     drive there + predicted wait at its own arrival + drive back; the car goes elsewhere only if that total is
            #     strictly below the first charger's (or the first cannot serve in time), as the Berlin bounded relocation
            #     (dev33-G2/dev36-H1) decides before leaving; relocation_rank_with_transfer=false keeps the published
            #     wait-only ranking at the request time as a sensitivity option (the chosen charger is still driven to);
            #  4. the window at the charger ends at the planned departure minus the drive back
            #     (gridfix4 _relocation_return_window); a window of zero or less before any queue means the driver does not
            #     leave (window too short deferral, no drive);
            #  5. the access drive below is the physical mode's (DriveRequest 'public_station_access', towing, horizon),
            #     the position moves to the charger, and after every exit the gridfix4 return drive
            #     ('public_station_return', towing, horizon) brings it back to the activity.
            # The 5-10 min free access time (dev34-F4) is replaced by the drive.
            if not bool(charging_cfg.get("relocation_return_leg", True)):
                raise ValueError("relocation_return_leg=false is not available with causal_access_mode 'free' (gridfix6); use 'free_legacy'")
            # gridfix7 (fix 1): within a charger chain the car may stand at the charger of the previous attempt; the drive
            # there starts from that charger (_gf7_origin), the drive back always ends at the activity (_gf6_act)
            _gf7_ch = (_gf4_return_ctx or {}).get('chain')
            _gf7_from_charger = bool(_gf7_ch is not None and _gf7_ch.get('pending') is not None)
            _gf6_act = dict(_gf7_ch['activity']) if _gf7_ch is not None else dict(scenario_config['_causal_position'])
            _gf7_origin = dict(scenario_config['_causal_position'])
            _gf6_reg = scenario_config['_route_registry']
            _gf6_day = int(scenario_config['_current_day'])
            _gf6_deadline = float(arrival_time_h) + float(parking_duration_h)  # planned departure from the activity
            _gf6_floor = float(charging_cfg.get("stranded_soc_floor_percent", 5.0))
            if _gf7_from_charger:
                origin_node = int(_gf7_origin['node'])  # relocation reach measured from where the car is

            def _gf6_legs(st: dict) -> dict:
                _l = _gf6_access_legs(_gf6_reg, int(agent.agent_id), _gf6_day, st, int(_gf6_act['node']), charging_cfg)
                if _gf7_from_charger:
                    _l = dict(_l)
                    _l.update(_gf7_transfer_leg(_gf6_reg, int(agent.agent_id), _gf6_day, _gf7_ch.get('at_station_id'),
                                                int(_gf7_origin['node']), st, charging_cfg))
                return _l

            _gf6_l = _gf6_legs(selected_station)
            chosen_eval = _pretravel_eval(selected_station, float(arrival_time_h) + _gf6_l['out_h'],
                                          _gf6_deadline - _gf6_l['back_h'])
            original_eval = dict(chosen_eval)
            _gf6_stay_total = _gf6_l['out_h'] + float(chosen_eval["queue_wait_h"]) + _gf6_l['back_h']
            _gf6_needs = (
                not bool(chosen_eval["feasible"])
                if _p1_current_state
                else (
                    not bool(chosen_eval["feasible"])
                    or float(chosen_eval["queue_wait_h"]) > balance_threshold_h + 1e-9
                )
            )
            _gf6_diag = None
            if _gf6_needs and _rank_transfer:
                _gf6_alts = []
                for candidate_station in _all_public_stations():
                    candidate_station_id = int(candidate_station["station_id"])
                    if candidate_station_id == int(station_id) or candidate_station_id in _gf22_failed:  # gridfix22 (fix 2)
                        continue
                    if _gf7_from_charger and candidate_station_id == int(_gf7_ch.get('at_station_id') or -1):
                        continue  # gridfix7 (fix 1): not the charger the car is leaving
                    candidate_district = int(candidate_station.get("district_id", -1))
                    if (
                        allowed_public_districts is not None
                        and candidate_district not in allowed_public_districts
                    ):
                        continue
                    if candidate_district in blocked_districts:
                        continue
                    if distance_lookup is not None and _station_distance_km(candidate_station) > reachable_radius_km + 1e-9:
                        continue  # the existing relocation reach (scheduler_relocation_range_fraction of the range)
                    _cl = _gf6_legs(candidate_station)
                    _c_drain = 100.0 * _cl['out_km'] * consumption_kwh_per_km / max(1e-9, float(agent.battery_capacity_kwh))
                    if float(agent.current_soc_percent) - _c_drain < _gf6_floor - 1e-9:
                        continue  # the free relocation rule: no candidate the battery cannot reach above the floor
                    candidate_eval = _pretravel_eval(candidate_station, float(arrival_time_h) + _cl['out_h'],
                                                     _gf6_deadline - _cl['back_h'])
                    if not bool(candidate_eval["feasible"]):
                        continue
                    locality_rank = 0 if candidate_district == int(district_id) else 1
                    _gf6_alts.append((_cl['out_h'] + float(candidate_eval["queue_wait_h"]) + _cl['back_h'], locality_rank,
                        float(candidate_eval["active_sessions_at_arrival"]) / max(1.0, float(candidate_eval["cap"])),
                        float(candidate_eval["distance_km"]), candidate_station_id, candidate_eval, _cl))
                _best = min(_gf6_alts, key=lambda item: item[:5]) if _gf6_alts else None
                _gf6_diag = {"relocation_stay_wait_h": float(chosen_eval["queue_wait_h"]),
                             "relocation_stay_feasible": bool(chosen_eval["feasible"]),
                             "relocation_stay_total_h": float(_gf6_stay_total),
                             "relocation_move_total_h": (None if _best is None else float(_best[0])),
                             "relocation_candidates": len(_gf6_alts)}
                if _best is not None and (not bool(chosen_eval["feasible"]) or _best[0] < _gf6_stay_total - 1e-9):
                    chosen_eval = _best[5]; _gf6_l = _best[6]
            elif _gf6_needs:
                # sensitivity option (relocation_rank_with_transfer=false): the published free access ranking (locality,
                # predicted wait at the request time, occupancy, distance); the chosen charger is then driven to and back
                _req_eval = _pretravel_eval(selected_station, float(arrival_time_h))
                _gf6_alts = []
                for candidate_station in _all_public_stations():
                    candidate_station_id = int(candidate_station["station_id"])
                    if candidate_station_id == int(station_id) or candidate_station_id in _gf22_failed:  # gridfix22 (fix 2)
                        continue
                    if _gf7_from_charger and candidate_station_id == int(_gf7_ch.get('at_station_id') or -1):
                        continue  # gridfix7 (fix 1): not the charger the car is leaving
                    candidate_district = int(candidate_station.get("district_id", -1))
                    if (
                        allowed_public_districts is not None
                        and candidate_district not in allowed_public_districts
                    ):
                        continue
                    if candidate_district in blocked_districts:
                        continue
                    if distance_lookup is not None and _station_distance_km(candidate_station) > reachable_radius_km + 1e-9:
                        continue
                    candidate_eval = _pretravel_eval(candidate_station, float(arrival_time_h))
                    if not bool(candidate_eval["feasible"]):
                        continue
                    locality_rank = 0 if candidate_district == int(district_id) else 1
                    _gf6_alts.append((locality_rank, float(candidate_eval["queue_wait_h"]),
                        float(candidate_eval["active_sessions_at_arrival"]) / max(1.0, float(candidate_eval["cap"])),
                        float(candidate_eval["distance_km"]), candidate_station_id, candidate_eval))
                _best = min(_gf6_alts, key=lambda item: item[:5]) if _gf6_alts else None
                if _best is not None and (not bool(_req_eval["feasible"])
                                          or float(_best[5]["queue_wait_h"]) < float(_req_eval["queue_wait_h"]) - 1e-9):
                    _gf6_l = _gf6_legs(_best[5]["station"])
                    chosen_eval = _pretravel_eval(_best[5]["station"], float(arrival_time_h) + _gf6_l['out_h'],
                                                  _gf6_deadline - _gf6_l['back_h'])
            if (float(chosen_eval["queue_wait_h"]) > 1e-9 and bool(chosen_eval["feasible"])
                    and _evcar_v21u_m21_active(scenario_config, (int(scenario_config.get("_current_day", 1)) - 1) * 24.0
                                           + float(arrival_time_h), charging_cfg)):
                # V21U M21 (free charger information): the nearest charger (drive time) with a free port at the
                # driver's own arrival, among the chargers the relocation rule allows; none: the driver queues as before
                _m21_best = None
                for candidate_station in _all_public_stations():
                    candidate_station_id = int(candidate_station["station_id"])
                    if candidate_station_id == int(chosen_eval["station_id"]) or candidate_station_id in _gf22_failed:
                        continue
                    if _gf7_from_charger and candidate_station_id == int(_gf7_ch.get('at_station_id') or -1):
                        continue
                    candidate_district = int(candidate_station.get("district_id", -1))
                    if allowed_public_districts is not None and candidate_district not in allowed_public_districts:
                        continue
                    if candidate_district in blocked_districts:
                        continue
                    if distance_lookup is not None and _station_distance_km(candidate_station) > reachable_radius_km + 1e-9:
                        continue
                    _cl = _gf6_legs(candidate_station)
                    if _m21_best is not None and float(_cl['out_h']) >= _m21_best[0] - 1e-12:
                        continue
                    _c_drain = 100.0 * _cl['out_km'] * consumption_kwh_per_km / max(1e-9, float(agent.battery_capacity_kwh))
                    if float(agent.current_soc_percent) - _c_drain < _gf6_floor - 1e-9:
                        continue
                    candidate_eval = _pretravel_eval(candidate_station, float(arrival_time_h) + _cl['out_h'],
                                                     _gf6_deadline - _cl['back_h'])
                    if not bool(candidate_eval["feasible"]) or float(candidate_eval["queue_wait_h"]) > 1e-9:
                        continue
                    _m21_best = (float(_cl['out_h']), candidate_station_id, candidate_eval, _cl)
                _evcar_v19_count(scenario_config, 'evcar_v21u_m21_busy_arrivals')
                if _m21_best is not None:
                    _evcar_v19_count(scenario_config, 'evcar_v21u_m21_redirected')
                    chosen_eval = _m21_best[2]; _gf6_l = _m21_best[3]
                else:
                    _evcar_v19_count(scenario_config, 'evcar_v21u_m21_no_free_charger')
            if int(chosen_eval["station_id"]) != int(station_id):
                selected_station = dict(chosen_eval["station"])
                station_id = int(chosen_eval["station_id"])
                power_kw = _public_power_kw(agent, selected_station, charging_cfg, ac_cap_default=not _gf7.legacy(scenario_config, "ac_power_ignores_vehicle_limit"))
                district_id = int(selected_station["district_id"])
                node_id = int(selected_station["node"])
                decision = dict(decision)
                decision["station_id"] = int(station_id)
            _gf6_out_e = _gf6_l['out_km'] * consumption_kwh_per_km
            reroute_fields = _empty_reroute_fields(original_public_station, selected_station)
            reroute_fields.update(
                reroute_distance_km=float(_gf6_l['out_km']), reroute_travel_time_h=float(_gf6_l['out_h']),
                physical_reroute_h=float(_gf6_l['out_h']), reroute_energy_kwh=float(_gf6_out_e),
                reroute_soc_drain_percent=100.0 * _gf6_out_e / float(agent.battery_capacity_kwh),
                access_route_id=_gf6_reg.between(int(_gf7_origin['node']), int(node_id))[0],
                access_leg_same_node=bool(_gf6_l['same_node']),
                return_route_id=_gf6_reg.between(int(node_id), int(_gf6_act['node']))[0],
                return_leg_h=float(_gf6_l['back_h']), return_leg_distance_km=float(_gf6_l['back_km']),
                return_leg_energy_kwh=float(_gf6_l['back_km']) * consumption_kwh_per_km,
                return_leg_window_cut_h=min(float(_gf6_l['back_h']), max(0.0, float(parking_duration_h))))
            if _gf6_diag is not None:
                reroute_fields.update(_gf6_diag)
            parking_duration_h = _relocation_return_window(parking_duration_h, _gf6_l['back_h'])
            parking_deadline_h = float(arrival_time_h) + float(parking_duration_h)
            if float(arrival_time_h) + _gf6_l['out_h'] >= parking_deadline_h - 1e-9:
                # no time at the charger even without a queue (stay <= drive there + drive back): the driver does not leave
                return {"stranded": False, "deferred": True, "deferred_event": {
                    "agent_id": int(agent.agent_id), "day": _gf6_day, "time_h": float(arrival_time_h),
                    "district_id": int(district_id), "node_id": int(node_id), "location_label": str(destination_label),
                    "reason": _gf6_window_reason(scenario_config, charging_cfg, float(arrival_time_h)),
                    "failure_stage": "pre_submit", "soc_percent": float(agent.current_soc_percent),
                    "requested_start_time_h": float(arrival_time_h), "service_start_time_h": float(arrival_time_h),
                    "station_arrival_time_h": float(arrival_time_h), "station_id": int(station_id),
                    "queue_wait_h": float(chosen_eval["queue_wait_h"]), "queue_wait_max_h": None if queue_wait_max_h is None else float(queue_wait_max_h),
                    "active_sessions_at_arrival": int(chosen_eval["active_sessions_at_arrival"]),
                    "occupied_ports_at_arrival": int(min(int(chosen_eval["active_sessions_at_arrival"]), int(chosen_eval["cap"]))),
                    "queue_length_at_arrival": int(chosen_eval["waiting_at_arrival"]),  # gridfix22 (fix 3)
                    "num_chargers_at_station": int(chosen_eval["cap"]),
                    **_empty_reroute_fields(original_public_station, selected_station),
                    "access_skipped_no_window": True, "planned_access_h": float(_gf6_l['out_h']),
                    "planned_return_h": float(_gf6_l['back_h'])}}
            _gf6_restore = {'act': _gf6_act, 'back_h': float(_gf6_l['back_h']), 'back_km': float(_gf6_l['back_km'])}
            if _gf7_from_charger:
                reroute_fields['chain_from_station_id'] = _gf7_ch.get('at_station_id')  # gridfix7 (fix 1)

        if causal and _free_access and not _drive_free and float(reroute_fields.get("physical_reroute_h", 0.0)) > 0.0:
            # dev10-A: only the published engine's costed station-to-station reroute is driven
            _ro = reroute_fields.get("original_node")
            reroute_fields["access_route_id"] = scenario_config['_route_registry'].between(
                int(node_id if _ro is None else _ro), int(node_id))[0]
            if _return_leg:
                # gridfix4 (C3 a): the same route back, with the outbound leg's travel time and distance; the stay at the
                # other station ends that much earlier (ChargeRequest deadline and window below)
                _back_h = float(reroute_fields["physical_reroute_h"])
                _back_km = float(reroute_fields.get("reroute_distance_km", 0.0))
                reroute_fields.update(
                    return_route_id=scenario_config['_route_registry'].between(int(node_id), int(node_id if _ro is None else _ro))[0],
                    return_leg_h=_back_h, return_leg_distance_km=_back_km,
                    return_leg_energy_kwh=_back_km * consumption_kwh_per_km,
                    return_leg_window_cut_h=min(_back_h, max(0.0, float(parking_duration_h))))
                parking_duration_h = _relocation_return_window(parking_duration_h, _back_h)
                parking_deadline_h = float(arrival_time_h) + float(parking_duration_h)
        elif causal and not _free_access:
            position = scenario_config['_causal_position']
            destination_xy = None
            if get_access(charging_cfg) is not None:
                site=get_access(charging_cfg).sites[int(station_id)]
                destination_xy=(float(site['x_25832']),float(site['y_25832']))
            access_route_id, access_route = scenario_config['_route_registry'].between(
                position['node'],int(node_id),
                None if position.get('x') is None else (position['x'],position['y']), destination_xy)
            if (get_access(charging_cfg) is None and int(position['node']) == int(node_id)
                    and float(charging_cfg.get("same_node_access_km", 2.0)) > 0.0):
                # dev29-N1: on a node network (RBTS) a charger on the car's own node is still somewhere in that
                # neighbourhood. The access costs a marginal drive: the engine's same-node time range (8-12 min, as for
                # same-node station transfers) and `same_node_access_km` (default 2 km) with its energy. Berlin uses real
                # road routes, so this applies only without exact road access.
                _sn_h = _stable_uniform_h((int(agent.agent_id), int(scenario_config.get("_current_day", 1)), int(station_id), 'access'),
                    float(charging_cfg.get("same_node_station_transfer_min_h", 8.0 / 60.0)),
                    float(charging_cfg.get("same_node_station_transfer_max_h", 12.0 / 60.0)))
                access_route = dict(access_route); access_route['distance_km'] = float(charging_cfg.get("same_node_access_km", 2.0))
                access_route['travel_time_h'] = float(_sn_h)
            access_energy=float(access_route['distance_km'])*consumption_kwh_per_km
            # dev9-G2: no 'reroute_drained_unreachable' dead end for the physical access leg; a vehicle
            # that cannot power it drives until empty and is towed the rest of the way (below).
            reroute_fields.update(reroute_distance_km=float(access_route['distance_km']),
                reroute_travel_time_h=float(access_route['travel_time_h']),physical_reroute_h=float(access_route['travel_time_h']),
                reroute_energy_kwh=access_energy,reroute_soc_drain_percent=100.*access_energy/agent.battery_capacity_kwh,
                access_route_id=access_route_id)
        if float(reroute_fields.get("reroute_soc_drain_percent", 0.0)) > 0.0:
            charge_base_soc_percent = max(
                0.0,
                float(agent.current_soc_percent) - float(reroute_fields["reroute_soc_drain_percent"]),
            )
            soc_before_charge_percent = float(charge_base_soc_percent)
            target_soc_percent, energy_needed_kwh = _target_and_energy_from_soc(charge_base_soc_percent)
            if _v19b_guard_on:  # V19B: the guard again on the recomputed target (after the access drive)
                target_soc_percent, energy_needed_kwh = _v19b_guard_apply(charge_base_soc_percent)
            queue_wait_max_h = effective_queue_wait_max_h(
                scenario_config,
                int(scenario_config.get("_current_day", 1)),
                float(arrival_time_h),
                charging_cfg,
                soc_percent=float(charge_base_soc_percent),
                agent_id=int(agent.agent_id),
                master_seed=int(scenario_config.get("seed", 0)),
            )
            if _immobile and queue_wait_max_h is not None:  # dev26-B2: record the limit actually applied to an immobile car (dev25-W3)
                queue_wait_max_h = max(float(queue_wait_max_h), float(parking_duration_h))
            if _gf22_mandatory and queue_wait_max_h is not None:  # gridfix22 (fix 1)
                queue_wait_max_h = max(float(queue_wait_max_h), float(parking_duration_h))

        station_arrival_time_h = float(arrival_time_h) + float(reroute_fields.get("physical_reroute_h", 0.0))
        if (causal and _free_access and not _drive_free and get_access(charging_cfg) is None  # gridfix6: the drive replaces it
                and float(charging_cfg.get("free_access_time_max_h", 0.0)) > 0.0):
            # dev34-F4 (replaces dev30-F1 and dev32-F3). RBTS free access (Papers 1/2) keeps the charger at the activity;
            # reaching and plugging in takes 5-10 min (free_access_time_min_h/max_h, 2026-09-11), drawn stably per
            # agent, day and station. dev30/dev32 delayed the charge request by that time; at 35,000 EVs this let other cars
            # take the charger chosen by the free-access ranking during the walk (herding: dev32 load test 29,048 queue
            # timeouts in 3 days, success 55%). The charger is now claimed on arrival (the driver is heading to it) and the
            # access time is taken off the charging window instead: the car loses 5-10 min of charging time, it never counts
            # as queue waiting, and no movement, position change or energy is involved. Recorded as access_time_h.
            _fa_h = _stable_uniform_h((int(agent.agent_id), int(scenario_config.get("_current_day", 1)), int(station_id), 'free_access'),
                float(charging_cfg.get("free_access_time_min_h", 5.0 / 60.0)),
                float(charging_cfg.get("free_access_time_max_h", 10.0 / 60.0)))
            _fa_h = min(float(_fa_h), max(0.0, float(parking_duration_h)))
            parking_duration_h = max(0.0, float(parking_duration_h) - float(_fa_h))
            parking_deadline_h = float(arrival_time_h) + float(parking_duration_h)
            reroute_fields["access_time_h"] = float(_fa_h)
        if causal and (not _free_access or float(reroute_fields.get("physical_reroute_h", 0.0)) > 0.0
                       or (_drive_free and float(reroute_fields.get("reroute_distance_km", 0.0)) > 0.0)):  # gridfix6: always driven
            _gf8_idle_hook(scenario_config, agent)  # gridfix8 (S40)
            if (float(agent.current_soc_percent) > 1e-9
                    and _gf22_trip_infeasible(agent, float(reroute_fields.get('reroute_energy_kwh', 0.0)))):
                # gridfix23 (C): never drive toward a charger the battery cannot reach. A car with energy left whose drive
                # to this charger needs at least the energy in its battery does not leave: a failed intent
                # (no_reachable_charger, before any drive), the car stays where it is. gridfix22 drove it, it ran
                # empty on the way (a stranding) and was towed. An empty car keeps the recovery tow (no new stranding).
                _ctx23 = scenario_config.get('_gf22_day')
                if _ctx23 is not None:
                    _ctx23['trace']['gf23_access_guard'] = int(_ctx23['trace'].get('gf23_access_guard', 0)) + 1
                _pos23 = dict(scenario_config['_causal_position'])
                _row23 = _gf23_no_reachable_row(agent, int(scenario_config['_current_day']), float(arrival_time_h), _pos23,
                                                str(decision.get('layer', '')), 'access_guard')
                _row23.update(station_id=int(station_id), planned_access_km=float(reroute_fields.get('reroute_distance_km', 0.0)),
                              planned_access_energy_kwh=float(reroute_fields.get('reroute_energy_kwh', 0.0)),
                              queue_wait_h=0.0, queue_wait_max_h=None if queue_wait_max_h is None else float(queue_wait_max_h))
                return {"stranded": False, "deferred": True, "deferred_event": _row23}
            origin_position=scenario_config['_causal_position']
            offset=(int(scenario_config['_current_day'])-1)*24.
            access_event={'agent_id':int(agent.agent_id),'day':int(scenario_config['_current_day']),
                'origin_node':int(origin_position['node']),'origin_district':int(origin_position['district']),
                'destination_node':int(node_id),'destination_district':int(district_id),
                'distance_km':float(reroute_fields['reroute_distance_km']),
                'soc_start_percent':float(agent.current_soc_percent),
                'route_id':reroute_fields['access_route_id'],'reason':'public_station_access'}
            _gf7_ch2 = (_gf4_return_ctx or {}).get('chain')
            _v19_en_route = getattr(scenario_config['_causal_runtime'], 'evcar_v19_en_route', None)
            if _v19_en_route is not None and location_kind == 'public' and station_id is not None:
                # V19 layer 1 (spec 2): the system knows this car's chosen building and its exact arrival
                _v19_en_route[int(agent.agent_id)] = (int(station_id), offset + float(station_arrival_time_h))
                _evcar_v19_count(scenario_config, 'layer1_registrations')
                _v19c_pending = scenario_config.pop('_evcar_v19c_pending_hold', None)
                _v19c_open = getattr(scenario_config['_causal_runtime'], 'evcar_v19c_hold_open', None)
                _v19c_now = float(scenario_config['_causal_runtime'].now)
                if (_v19c_open is not None and _v19c_pending is not None
                        and not (tuple(_v19c_pending[:2]) == (int(agent.agent_id), int(station_id))
                                 and abs(float(_v19c_pending[2]) - _v19c_now) <= 1e-9)):
                    _evcar_v19_count(scenario_config, 'v19c_hold_pending_not_matched')
                if (_v19c_open is not None and _v19c_pending is not None
                        and tuple(_v19c_pending[:2]) == (int(agent.agent_id), int(station_id))
                        and abs(float(_v19c_pending[2]) - _v19c_now) <= 1e-9):
                    # V19C item 2: a car the RA sent chose this charger: held (hidden from every other car) until
                    # it arrives or cancels
                    _v19_en_route[int(agent.agent_id)] = (int(station_id), offset + float(station_arrival_time_h), True)
                    _v19c_open[int(agent.agent_id)] = {
                        'agent_id': int(agent.agent_id), 'station_id': int(station_id),
                        'start_h': float(scenario_config['_causal_runtime'].now),
                        'expected_arrival_h': offset + float(station_arrival_time_h)}
                    _evcar_v19_count(scenario_config, 'v19c_holds_started')
            drive_result=yield DriveRequest(agent,int(scenario_config['_current_day']),offset+float(arrival_time_h),
                offset+float(station_arrival_time_h),float(reroute_fields['reroute_energy_kwh']),access_event)
            if (_drive_free and _gf7_ch2 is not None and _gf7_ch2.get('pending') is not None
                    and (float(drive_result['fraction']) > 1e-12 or drive_result.get('outcome') != 'simulation_horizon')):
                # gridfix7 (fix 1): the car left the charger of the previous attempt for this one; that attempt's drive back
                # is not driven (the chain drives back once, after the final exit). A drive cut at the horizon before it
                # moved leaves the car, and the pending drive back, at the previous charger.
                _prev = _gf7_ch2.get('pending_row')
                if isinstance(_prev, dict):
                    _prev['return_leg_outcome'] = 'continued_to_next_charger'
                    _prev['chain_next_station_id'] = int(station_id)
                _gf7_ch2['pending'] = None; _gf7_ch2['pending_row'] = None; _gf7_ch2['at_station_id'] = None
                _gf7_ch2['stations_visited'] = int(_gf7_ch2.get('stations_visited', 0)) + 1
            station_arrival_time_h=float(drive_result['end_h'])-offset
            # gridfix22 (fix 4): the access drive's transition to 0 % is a stranding (gridfix21 recorded none on this leg)
            _gf22_record_depletion(scenario_config, agent, float(access_event['soc_start_percent']), station_arrival_time_h,
                                   district_id, node_id, 'public_station', 'public_station_access', station_id=int(station_id),
                                   route_fraction_at_depletion=float(drive_result['fraction']))
            charge_base_soc_percent=float(agent.current_soc_percent)
            soc_before_charge_percent=float(charge_base_soc_percent)
            _access_towed=False
            if (drive_result['fraction']<1.-1e-9 and drive_result.get('outcome')!='simulation_horizon'
                    and scenario_config['_causal_runtime'].now<float(scenario_config['_causal_horizon_h'])-1e-9):
                _rest=1.-float(drive_result['fraction'])
                _tow_end=yield from _causal_tow(scenario_config,agent,int(scenario_config['_current_day']),
                    float(reroute_fields['reroute_distance_km'])*_rest,float(reroute_fields['physical_reroute_h'])*_rest,
                    origin_position,int(node_id),int(district_id),'public_station',reroute_fields['access_route_id'],
                    'battery_depleted_towed_to_charger',route_fraction_start=float(drive_result['fraction']))
                station_arrival_time_h=_tow_end-offset;_access_towed=True
                charge_base_soc_percent=float(agent.current_soc_percent);soc_before_charge_percent=float(charge_base_soc_percent)
            if (drive_result['fraction']<1.-1e-9 and not _access_towed) or scenario_config['_causal_runtime'].now>=float(scenario_config['_causal_horizon_h'])-1e-9:
                return {'stranded':False,'deferred':True,'halt':True,'deferred_event':{
                    'agent_id':int(agent.agent_id),'day':int(scenario_config['_current_day']),
                    'time_h':station_arrival_time_h,'district_id':int(district_id),'station_id':int(station_id),
                    'reason':drive_result['outcome'],'queue_wait_h':0.,'soc_percent':float(agent.current_soc_percent)}}
            if (not _immobile and not _free_access
                    and float(agent.current_soc_percent) <= float(charging_cfg.get('stranded_soc_floor_percent', 5.0)) + 1e-9
                    and bool((charging_cfg.get('exact_road_access') or charging_cfg).get('depleted_tow_to_nearest_charger', True))):
                # dev33-G3 (trust audit F3): immobility was decided before the access drive. A car that ran empty on the way
                # (and was towed) reached the charger after its stay and was deferred, then left at 0%. It is now treated as
                # immobile on arrival: it stays until charged (at least immobile_min_stay_h) and does not abandon the queue.
                _immobile = True
                parking_duration_h = max(float(parking_duration_h),
                                         float(station_arrival_time_h) - float(arrival_time_h) + float(charging_cfg.get('immobile_min_stay_h', 12.0)))
                parking_deadline_h = float(arrival_time_h) + float(parking_duration_h)
                if queue_wait_max_h is not None:
                    queue_wait_max_h = max(float(queue_wait_max_h), float(parking_duration_h))
            if (_return_leg or _drive_free) and _gf4_return_ctx is not None:
                # gridfix4 (C3 b): the car reached the other station; whatever happens there, it drives back afterwards
                # gridfix6: in the 'free' rule every public charge drives back (the return leg of the block above)
                # gridfix7 (fix 1): the activity of the chain (the car may come from another charger)
                _act = _gf6_restore['act'] if (_drive_free and _gf6_restore is not None) else scenario_config['_causal_position']
                _gf4_return_ctx['pending'] = {'agent': agent, 'scenario_config': scenario_config, 'station_id': int(station_id),
                    'station_node': int(node_id), 'station_district': int(district_id),
                    'activity_node': int(_act['node']), 'activity_district': int(_act['district']),
                    'activity_label': str(_act.get('label', destination_label)),
                    'distance_km': float(reroute_fields['return_leg_distance_km']),
                    'travel_time_h': float(reroute_fields['return_leg_h']),
                    'energy_kwh': float(reroute_fields['return_leg_energy_kwh']),
                    'route_id': reroute_fields['return_route_id']}
                if _drive_free and _gf6_restore is not None:
                    _gf4_return_ctx['pending']['restore_position'] = dict(_gf6_restore['act'])
            if _drive_free:
                # gridfix6: the car stands at the charger until it leaves; the return drive restores the activity position
                scenario_config['_causal_position'] = {'node': int(node_id), 'district': int(district_id), 'label': 'public_station'}
            if not _free_access:  # dev10-A: in free mode the car stays at its activity
                scenario_config['_causal_position']={'node':int(node_id),'district':int(district_id),'label':'public_station'}
                if destination_xy is not None:scenario_config['_causal_position'].update(x=destination_xy[0],y=destination_xy[1])
        if float(reroute_fields.get("physical_reroute_h", 0.0)) > 0.0 or causal:
            # gridfix33: in the current-state information mode, arrival never
            # invokes the omniscient future-release predictor.  The car observes
            # only occupancy and the physical FCFS line, submits the real
            # request below, and then actually waits until service or timeout.
            chosen_eval = (
                _observe_station_now(
                    selected_station,
                    observation_time_h=float(station_arrival_time_h),
                    include_physical_queue=True,
                )
                if _p1_current_state
                else _evaluate_station(selected_station, float(station_arrival_time_h))
            )

        active_sessions = list(chosen_eval["active"])
        reservations_at_arrival = list(chosen_eval["reservations"])
        if not causal:
            station_end_times[int(station_id)] = reservations_at_arrival
        num_chargers_at_station = int(chosen_eval["cap"])
        active_sessions_at_arrival = int(chosen_eval["active_sessions_at_arrival"])
        occupied_ports_at_arrival = int(min(active_sessions_at_arrival, num_chargers_at_station))
        queue_length_at_arrival = int(chosen_eval["waiting_at_arrival"])  # gridfix22 (fix 3): cars waiting at arrival
        service_start_time_h = float(chosen_eval["service_start_time_h"])
        queue_wait_h = float(chosen_eval["queue_wait_h"])
        if active_sessions_at_arrival >= num_chargers_at_station:
            replace_reserved_slot = True
            # queue timeout. If the projected wait exceeds queue_wait_max_h
            # (default 0.25 = 15 min), the agent abandons. We log this as a deferred
            # event with reason="queue_timeout" instead of letting them sit idle.
            # Simpler than full retry loop; retries deferred to a future iteration
            # because true retry needs re-running station selection.
            # when the agent's home/work/destination district is in
            # outage_set, allow a longer wait. Real users accept longer queues
            # when they know alternatives are scarce.
            # phase-conditional queue-wait limit. Inside the
            # elevated outage window, every agent (regardless of which district)
            # accepts the longer wait because the system-wide expectation is
            # scarcity. Outside, use the normal 0.25 h limit.
            if queue_wait_h > queue_wait_max_h and not _immobile:  # dev9-G4b; dev23-W2: an immobile car cannot abandon the queue
                return _gf7_supply_first(scenario_config, {
                    "stranded": False,
                    "deferred": True,
                    "deferred_event": {
                        "agent_id": int(agent.agent_id),
                        "day": int(scenario_config["_current_day"]),
                        "time_h": float(arrival_time_h),
                        "requested_start_time_h": float(_public_clock_start_h),
                        "service_start_time_h": float(service_start_time_h),
                        "station_arrival_time_h": float(station_arrival_time_h),
                        "district_id": int(district_id) if district_id is not None else -1,
                        "node_id": int(node_id) if node_id is not None else -1,
                        "station_id": int(station_id),
                        "location_label": str(destination_label),
                        "reason": "queue_timeout",
                        "failure_stage": "pre_submit",  # dev35-M3
                        "soc_percent": float(agent.current_soc_percent),
                        "queue_wait_h": float(queue_wait_h),
                        # This is a projected rejection: no physical waiting
                        # occurred and the vehicle never plugged in.  Preserve
                        # the forecast explicitly without mislabelling it as a
                        # realised physical wait or time-to-plug.
                        "projected_queue_delay_h": float(queue_wait_h),
                        "public_access_search_h": float(max(
                            0.0,
                            station_arrival_time_h
                            - _public_clock_start_h
                            - _public_prior_wait_h,
                        )),
                        "public_physical_wait_h": 0.0,
                        "public_chain_physical_wait_h": float(_public_prior_wait_h),
                        "public_time_to_plug_h": None,
                        "public_elapsed_to_outcome_h": float(max(
                            0.0, station_arrival_time_h - _public_clock_start_h
                        )),
                        "queue_wait_max_h": float(queue_wait_max_h),
                        "active_sessions_at_arrival": int(active_sessions_at_arrival),
                        "occupied_ports_at_arrival": int(occupied_ports_at_arrival),
                        "queue_length_at_arrival": int(queue_length_at_arrival),
                        "num_chargers_at_station": int(num_chargers_at_station),
                        **reroute_fields,
                    },
                })
    # A request that was valid at arrival can be shifted by the queue into a
    # physical outage.  Recheck physical truth at the actual service clock;
    # the driver receives no energy and the failed attempt keeps its identity.
    if (
        not causal
        and district_id is not None
        and int(district_id) in outage_districts_at(
            day=int(scenario_config.get("_current_day", 1)),
            hour_in_day=float(service_start_time_h),
            outage_config=scenario_config.get("outage") or {},
        )
    ):
        return {
            "stranded": False,
            "deferred": True,
            "deferred_event": {
                "agent_id": int(agent.agent_id),
                "day": int(scenario_config["_current_day"]),
                "district_id": int(district_id),
                "node": None if node_id is None else int(node_id),
                "station_id": None if station_id is None else int(station_id),
                "arrival_time_h": float(arrival_time_h),
                "service_start_time_h": float(service_start_time_h),
                "time_h": float(service_start_time_h),
                "reason": "physical_outage_before_service",
                "layer": str(decision.get("layer", "")),
                "soc_percent": float(agent.current_soc_percent),
            },
        }

    # 2026-05-18 fix: bound the charge window by the agent's TRUE
    # parking duration, not the simulation-day boundary. The EV is physically
    # plugged in and charging continues across midnight; truncating at 24.0h
    # under-credited energy/SoC and produced ~1.69M spurious
    # `no_time_after_queue` connection failures (see OPTION1_DESIGN.md). For
    # sessions that already fit before 24h this is a no-op (parking<=24-arrival)
    # so non-boundary behaviour is byte-identical.
    available_charge_window_h = max(0.0, (float(arrival_time_h) + float(parking_duration_h)) - service_start_time_h)
    _legacy_dark_reason_at_start = None
    if not causal:
        available_charge_window_h = available_service_window(
            int(scenario_config.get("_current_day", 1)), service_start_time_h,
            available_charge_window_h, district_id, scenario_config.get("outage"))
        _ldark = scenario_config.get("_legacy_dark")
        if _ldark is not None and district_id is not None and available_charge_window_h > 1e-9:
            # gridfix2 (task 3): a session stops when its district loses supply for a grid reason (shed, relay,
            # voltage collapse, undervoltage) in this day's fixed point schedule, as at a scheduled outage
            _abs_start = (int(scenario_config.get("_current_day", 1)) - 1) * 24.0 + float(service_start_time_h)
            _legacy_dark_reason_at_start = _ldark.reason(int(district_id), _abs_start)
            available_charge_window_h = _ldark.powered(int(district_id), _abs_start, available_charge_window_h)
    else:
        service_start_time_h = float(station_arrival_time_h)
        available_charge_window_h = max(0., float(arrival_time_h)+float(parking_duration_h)-service_start_time_h)
    if available_charge_window_h <= 1e-9:
        # "no_time_after_queue" — the agent's parking window
        # ended before the chosen station became free. In the original code this
        # was lumped into deferred_events.csv with reason="no_time_after_queue".
        # the project'schallenges that semantic: a parking-window miss
        # is closer to "did not attempt charging" than to "tried but queue
        # exceeded timeout" (which is the queue_timeout branch above).
        # Knob `deferral_strict_queue_timeout_only` (default False = back-compat):
        #   False → original behaviour, emit as deferred("no_time_after_queue")
        #   True  → emit a `missed_parking_window` event on the same channel
        #           so it can be filtered out in post-processing without
        #           changing the simulator's downstream control flow.
        # phase-conditional. Outside elevated window the
        # config knob's value applies as documented. Inside elevated window
        # the strict path is FORCED OFF so every queue failure (including
        # parking-window misses) is labelled `no_time_after_queue` and
        # contributes to the event-counted R_conn-evt drop. Result: R_conn-evt
        # shows the worst outage impact rather than masking parking-window
        # misses.
        _reason = _gf26_deferral_window_reason(charging_cfg)
        if _legacy_dark_reason_at_start is not None:  # gridfix2: the charger had no supply at service start
            from evcn.simulation.legacy_grid import DEAD_CHARGER_REASON as _DCR
            _reason = _DCR.get(_legacy_dark_reason_at_start, "relay_tripped_dead_charger")
        return _gf7_supply_first(scenario_config, {
            "stranded": False,
            "deferred": True,
            "deferred_event": {
                "agent_id": int(agent.agent_id),
                "day": int(scenario_config["_current_day"]),
                "time_h": float(arrival_time_h),
                "district_id": int(district_id) if district_id is not None else int(agent.district_for_label(destination_label)),
                "node_id": int(node_id) if node_id is not None else int(agent.node_for_label(destination_label)),
                "location_label": str(destination_label),
                "reason": _reason,
                "failure_stage": "pre_submit",  # dev35-M3
                "soc_percent": float(agent.current_soc_percent),
                "requested_start_time_h": float(
                    _public_clock_start_h if location_kind == "public" else arrival_time_h
                ),
                "service_start_time_h": float(service_start_time_h),
                "station_arrival_time_h": float(station_arrival_time_h),
                "station_id": None if station_id is None else int(station_id),
                "queue_wait_h": float(queue_wait_h),
                "projected_queue_delay_h": (
                    float(queue_wait_h) if location_kind == "public" else None
                ),
                "public_access_search_h": (
                    float(max(
                        0.0,
                        station_arrival_time_h
                        - _public_clock_start_h
                        - _public_prior_wait_h,
                    )) if location_kind == "public" else None
                ),
                "public_physical_wait_h": (
                    0.0 if location_kind == "public" else None
                ),
                "public_chain_physical_wait_h": (
                    float(_public_prior_wait_h) if location_kind == "public" else None
                ),
                "public_time_to_plug_h": None,
                "public_elapsed_to_outcome_h": (
                    float(max(0.0, station_arrival_time_h - _public_clock_start_h))
                    if location_kind == "public" else None
                ),
                "queue_wait_max_h": None if queue_wait_max_h is None else float(queue_wait_max_h),
                "active_sessions_at_arrival": int(active_sessions_at_arrival),
                "occupied_ports_at_arrival": int(occupied_ports_at_arrival),
                "queue_length_at_arrival": int(queue_length_at_arrival),
                "num_chargers_at_station": None if num_chargers_at_station is None else int(num_chargers_at_station),
                **reroute_fields,
            },
        })
    # gridfix24 (vehicles): public DC sessions follow the car's DC curve (evcn.charging.dc_curves). Delivered power at SOC
    # s = min(usable charger power, curve(s), car DC peak); power_kw here is min(usable, peak), the cap. The time to the
    # target is T(target) - T(soc0) from the precomputed table; when the parking window (known now: the window after the
    # predicted wait) is shorter, the SOC at its end comes from the reverse lookup. The session keeps one constant
    # equivalent grid power = energy / (duration x charge_efficiency) (the curve power is battery side, the efficiency is
    # applied once). The rule's inputs go with the ChargeRequest; the runtime recomputes energy and power at admission
    # from the SOC and the remaining window of that moment (causal_runtime._gf11_revise). Replaces the gridfix22 rule
    # (realistic_cv_tail or elevated window, public, session power >= 50 kW: nominal power to 80 %, 0.35 x nominal above;
    # gridfix12.cv_tail_effective_power_kw). AC, home and work sessions keep the constant power branch below.
    _gf12_rule = None  # gridfix12 (S62) / gridfix24: the DC curve inputs carried with the request (None: constant power)
    _gf24_dc = (location_kind == "public" and _gf24_public_dc_station(selected_station)
                and bool(getattr(agent, "dc_curve", True)))
    if _gf24_dc:
        _gf24_plan = _dcc.plan_dc_session(agent.vehicle_model, float(power_kw), float(agent.battery_capacity_kwh),
                                          float(charge_base_soc_percent), float(energy_needed_kwh), charge_efficiency,
                                          window_h=float(available_charge_window_h))
        _gf12_rule = {'kind': 'dc_curve', 'vehicle_model': str(agent.vehicle_model),
                      'charger_power_kw': float(selected_station["power_kw"]),
                      'usable_power_kw': _dcc.usable_charger_power_kw(float(selected_station["power_kw"])),
                      'dc_power_cap_kw': float(power_kw), 'target_soc_percent': float(target_soc_percent)}
        parking_limited_energy_kwh = float(_gf24_plan.energy_kwh)
        energy_added_kwh = float(_gf24_plan.energy_kwh)
        charge_duration_h = float(_gf24_plan.duration_h)
        grid_power_kw = float(_gf24_plan.grid_power_kw)
    else:
        parking_limited_energy_kwh = float(available_charge_window_h) * float(power_kw) * charge_efficiency
        energy_added_kwh = min(energy_needed_kwh, parking_limited_energy_kwh)
        charge_duration_h = 0.0 if power_kw <= 0.0 else energy_added_kwh / (float(power_kw) * charge_efficiency)
        grid_power_kw = float(power_kw)
    if energy_added_kwh < min_charge_energy_kwh:
        return {
            "stranded": False,
            "skipped": True,
            "skip_reason": "below_min_delivered_energy",
            "energy_needed_kwh": float(energy_needed_kwh),
            "energy_kwh": float(energy_added_kwh),
            "min_charge_energy_kwh": float(min_charge_energy_kwh),
        }
    # 2026-05-18 fix: session may end after midnight; cap at the
    # agent's true parking end, not the 24.0h day boundary (events bin by
    # start time, so this registers correctly; SoC/energy already capped by
    # target SoC).
    end_time_h = min(float(arrival_time_h) + float(parking_duration_h),
                     float(service_start_time_h) + float(charge_duration_h))
    causal_result = None
    if causal:
        yield from pause_at(scenario_config, station_arrival_time_h)
        offset = (int(scenario_config['_current_day'])-1)*24.
        causal_result = yield ChargeRequest(agent, int(scenario_config['_current_day']),
            offset+float(station_arrival_time_h), offset+float(arrival_time_h)+float(parking_duration_h),
            int(district_id), None if station_id is None else int(station_id), int(node_id),
            float(grid_power_kw), charge_efficiency, float(energy_needed_kwh),
            # dev25-W3: an immobile car also waits in the runtime queue until its stay ends (dev24 only relaxed the
            # predicted-wait check, so the runtime still timed it out after 15 min and it was towed on to another charger)
            # gridfix22 (fix 1): a mandatory L0 request waits in the runtime queue until served or its deadline
            (None if queue_wait_max_h is None else (max(float(queue_wait_max_h), float(parking_duration_h)) if (_immobile or _gf22_mandatory) else float(queue_wait_max_h))),
            str(location_kind), str(decision['layer']),
            target_soc_percent=float(target_soc_percent), service_power_rule=_gf12_rule,
            capacity_id=_private_capacity_id(scenario_config, agent, str(location_kind)))  # gridfix28 shared private sites
        energy_added_kwh = float(causal_result['energy_kwh'])
        if causal_result.get('idle_loss_before_service_pp') is not None:
            # gridfix11 (S61): the queue wait's idle loss was debited before service; the charge starts from that SOC
            _gf11_soc_at_request = float(soc_before_charge_percent)
            soc_before_charge_percent = float(soc_before_charge_percent) - float(causal_result['idle_loss_before_service_pp'])
        service_start_time_h = float(causal_result['start_h'])-offset
        end_time_h = float(causal_result['end_h'])-offset
        queue_wait_h = float(causal_result['queue_wait_h'])
        resource_wait_h = float(queue_wait_h)
        public_queue_wait_h = float(queue_wait_h) if location_kind == "public" else 0.0
        private_scheduling_delay_h = float(queue_wait_h) if location_kind in {"home", "work"} else 0.0
        available_charge_window_h = max(
            0.0,
            float(arrival_time_h) + float(parking_duration_h) - float(service_start_time_h),
        )
        charge_duration_h = max(0., end_time_h-service_start_time_h)
        if energy_added_kwh <= 1e-9:
            return {'stranded':False,'deferred':True,'deferred_event':{
                'agent_id':int(agent.agent_id),'day':int(scenario_config['_current_day']),
                'time_h':end_time_h,'arrival_time_h':end_time_h,
                'requested_start_time_h':float(
                    _public_clock_start_h if location_kind=='public' else arrival_time_h
                ),'station_arrival_time_h':float(station_arrival_time_h),
                'service_start_time_h':service_start_time_h,'station_id':station_id,'district_id':district_id,
                'node_id':node_id,'reason':causal_result['interruption_reason'],'failure_stage':'runtime',
                'queue_wait_h':public_queue_wait_h,
                'public_access_search_h':(
                    float(max(0.0, end_time_h-_public_clock_start_h
                              - (_public_prior_wait_h+public_queue_wait_h)))
                    if location_kind=='public' else None),
                'public_physical_wait_h':(
                    float(public_queue_wait_h)
                    if location_kind=='public' else None),
                'public_chain_physical_wait_h':(
                    float(_public_prior_wait_h+public_queue_wait_h)
                    if location_kind=='public' else None),
                'public_time_to_plug_h':None,
                'public_elapsed_to_outcome_h':(
                    float(max(0.0,end_time_h-_public_clock_start_h))
                    if location_kind=='public' else None),
                'private_scheduling_delay_h':private_scheduling_delay_h,
                'resource_wait_h':resource_wait_h,
                'soc_percent':float(agent.current_soc_percent), 'energy_needed_kwh':float(energy_needed_kwh),
                **reroute_fields}}
    else:
        resource_wait_h = float(queue_wait_h)
        public_queue_wait_h = float(queue_wait_h) if location_kind == "public" else 0.0
        private_scheduling_delay_h = float(queue_wait_h) if location_kind in {"home", "work"} else 0.0
        agent.current_soc_percent = min(
            100.0, float(charge_base_soc_percent) + 100.0 * energy_added_kwh / float(agent.battery_capacity_kwh))
    soc_after_charge_percent = float(agent.current_soc_percent)

    if location_kind == "public" and selected_station is not None and not causal:
        queue = station_queues[int(station_id)]
        queue.record_arrival(station_arrival_time_h, service_duration_h=max(charge_duration_h, 1e-6))
        elapsed_h = max(station_arrival_time_h, 0.5)
        queue.arrival_rate_per_h = len(queue.arrival_times_h) / elapsed_h
        if queue.service_durations_h:
            queue.service_rate_per_h = len(queue.service_durations_h) / sum(queue.service_durations_h)
        reservations = _unexpired_station_reservations(
            station_end_times[int(station_id)],
            float(station_arrival_time_h),
        )
        if replace_reserved_slot and reservations:
            # The queued EV consumes the charger slot that becomes available at
            # service_start_time_h. Remove exactly one such reservation before
            # adding the new end time; otherwise many queued EVs can all start
            # from the same earliest-free port.
            replace_idx = min(
                range(len(reservations)),
                key=lambda idx: abs(float(reservations[idx][1]) - float(service_start_time_h)),
            )
            reservations.pop(replace_idx)
        reservations.append((float(service_start_time_h), float(end_time_h)))
        station_end_times[int(station_id)] = sorted(reservations)
        active_now = _active_station_reservations(
            station_end_times[int(station_id)],
            float(station_arrival_time_h),
        )
        waiting_now = (
            1
            if float(service_start_time_h) > float(station_arrival_time_h)
            and float(end_time_h) > float(station_arrival_time_h)
            else 0
        )
        queue.current_queue_length = len(active_now) + waiting_now
        _refresh_node_queue_view(
            int(selected_station["node"]),
            node_queue_view,
            station_inventory_by_node,
            station_queues,
        )

    return {
        "stranded": False,
        "event": {
            "agent_id": int(agent.agent_id),
            "day": int(scenario_config["_current_day"]),
            "district_id": int(district_id) if district_id is not None else None,
            "station_id": None if station_id is None else int(station_id),
            "node": int(node_id) if node_id is not None else None,
            "location_kind": str(location_kind),
            "layer": str(decision["layer"]),
            "requested_start_time_h": float(
                _public_clock_start_h if location_kind == "public" else arrival_time_h
            ),
            "station_arrival_time_h": float(station_arrival_time_h),
            "service_start_time_h": float(service_start_time_h),
            "queue_wait_h": float(public_queue_wait_h),
            "public_access_search_h": (
                float(max(
                    0.0,
                    service_start_time_h
                    - _public_clock_start_h
                    - (_public_prior_wait_h + public_queue_wait_h),
                )) if location_kind == "public" else None
            ),
            "public_physical_wait_h": (
                float(_public_prior_wait_h + public_queue_wait_h)
                if location_kind == "public" else None
            ),
            "public_chain_physical_wait_h": (
                float(_public_prior_wait_h + public_queue_wait_h)
                if location_kind == "public" else None
            ),
            "public_time_to_plug_h": (
                float(max(0.0, service_start_time_h - _public_clock_start_h))
                if location_kind == "public" else None
            ),
            "public_elapsed_to_outcome_h": (
                float(max(0.0, service_start_time_h - _public_clock_start_h))
                if location_kind == "public" else None
            ),
            "private_scheduling_delay_h": float(private_scheduling_delay_h),
            "resource_wait_h": float(resource_wait_h),
            "queue_wait_max_h": None if queue_wait_max_h is None else float(queue_wait_max_h),
            "active_sessions_at_arrival": int(active_sessions_at_arrival),
            "occupied_ports_at_arrival": int(occupied_ports_at_arrival),
            "queue_length_at_arrival": int(queue_length_at_arrival),
            "num_chargers_at_station": None if num_chargers_at_station is None else int(num_chargers_at_station),
            "available_charge_window_h": float(available_charge_window_h),
            "start_time_h": float(service_start_time_h),
            "end_time_h": float(end_time_h),
            "power_kw": float(power_kw),
            "grid_power_kw": float(grid_power_kw) if causal_result is None or causal_result.get('service_power_kw') is None
                             else float(causal_result['service_power_kw']),  # gridfix12 (S62): the power the session ran at
            "energy_kwh": float(energy_added_kwh),
            "target_soc_percent": float(target_soc_percent),
            "energy_needed_kwh": float(energy_needed_kwh),
            "soc_before_charge_percent": float(soc_before_charge_percent),
            "soc_after_charge_percent": float(soc_after_charge_percent),
            **(_v19b_guard_info if _v19b_guard_info is not None else {}),  # V19B: the share executed at the charger
            **({"request_id":causal_result['request_id'],"planned_service_duration_h":causal_result['planned_service_duration_h'],"interruption_reason":causal_result['interruption_reason'],"unserved_energy_kwh":causal_result['unserved_energy_kwh']} if causal_result is not None else {}),
            **({"soc_at_request_percent": _gf11_soc_at_request,  # gridfix11 (S61): request revision at service start
                "service_energy_needed_kwh": float(causal_result['service_energy_needed_kwh']),
                "idle_loss_before_service_pp": float(causal_result['idle_loss_before_service_pp']),
                "request_revised": causal_result['request_revised'] is True,
                "requested_grid_power_kw": float(grid_power_kw),  # gridfix12 (S62): the pre-queue estimate
                "service_power_kw": float(causal_result['service_power_kw'])}
               if causal_result is not None and causal_result.get('idle_loss_before_service_pp') is not None else {}),
            **reroute_fields,
            # tariff per layer.
            # L1_home: household rate (selected_station may be irrelevant).
            # L2_work: workplace rate.
            # L3 / L0_safety on public chargers: station tariff.
            "tariff_eur_per_kwh": (
                float(charging_cfg.get("home_charge_tariff_eur_per_kwh", 0.0))
                if location_kind == "home"
                else float(charging_cfg.get("work_charge_tariff_eur_per_kwh", 0.0))
                if location_kind == "work"
                else (0.0 if selected_station is None else float(selected_station["tariff_eur_per_kwh"])
                      # gridfix3 (review C5): the public price the driver weighed includes the time of day multiplier
                      # (and the outage surge factor) of dynamic_pricing; dev44 recorded the bare station tariff.
                      # Passed by the chronological callers only (None in legacy_daily); 1.0 when pricing is off.
                      * (1.0 if tariff_multiplier is None else float(tariff_multiplier)))
            ),
        },
    }

def _refresh_node_queue_view(
    node_id: int,
    node_queue_view: dict[int, StationQueue],
    station_inventory_by_node: dict[int, list[dict]],
    station_queues: dict[int, StationQueue],
) -> StationQueue:
    stations = station_inventory_by_node.get(int(node_id), [])
    if not stations:
        raise KeyError(f"No station inventory exists for node {node_id}.")
    total_chargers = sum(int(station["num_chargers"]) for station in stations)
    arrival_rate_per_h = sum(float(station_queues[int(station["station_id"])].arrival_rate_per_h) for station in stations)
    service_rates = [
        (
            float(station_queues[int(station["station_id"])].service_rate_per_h),
            int(station["num_chargers"]),
        )
        for station in stations
    ]
    weighted_service_rate = sum(rate * weight for rate, weight in service_rates) / max(1, total_chargers)
    queue = node_queue_view.get(int(node_id))
    if queue is None:
        queue = StationQueue(
            station_id=int(node_id),
            node_id=int(node_id),
            num_chargers=int(total_chargers),
            arrival_rate_per_h=float(arrival_rate_per_h),
            service_rate_per_h=float(max(weighted_service_rate, 1e-6)),
        )
        node_queue_view[int(node_id)] = queue
    else:
        queue.num_chargers = int(total_chargers)
        queue.arrival_rate_per_h = float(arrival_rate_per_h)
        queue.service_rate_per_h = float(max(weighted_service_rate, 1e-6))
        queue.current_queue_length = sum(
            int(station_queues[int(station["station_id"])].current_queue_length) for station in stations
        )
    return queue


def _refresh_queue_state_for_time(
    station_queues: dict[int, StationQueue],
    station_end_times: dict[int, list],
    node_queue_view: dict[int, StationQueue],
    station_inventory_by_node: dict[int, list[dict]],
    current_time_h: float,
) -> None:
    # Hot path optimisation. Original implementation iterated every station
    # and every node unconditionally, paying:
    #   - _unexpired_station_reservations (full filter + normalise)
    #   - _active_station_reservations (RE-calls _unexpired_*, second pass)
    #   - a fresh list-comprehension over arrival_times_h with float() casts
    # On a 200-station sim with mostly-idle stations this was ~60s cumulative
    # per case at 1500 agents.
    #
    # Optimisations (semantics-preserving — outputs are bit-identical):
    #   1. Single pass over station_end_times[id]: detect any expired entries
    #      AND count active (start <= current < end) in one loop. The original
    #      did two passes (filter, then count). Result is mathematically
    #      identical because the same entries satisfy both checks.
    #   2. Skip the station_end_times[id] rewrite when nothing expired. The
    #      list is preserved sorted by writers, so leaving the old reference
    #      gives identical content. Saves the list-comp allocation.
    # Note: arrival_times_h is appended in agent-id order (NOT by arrival
    # time), so a sort-based fast path is INVALID. Iterate fully, but skip
    # the per-entry float() cast (record_arrival already stores floats).
    current = float(current_time_h)
    divisor = current if current > 0.5 else 0.5
    for station_id, queue in station_queues.items():
        sid_int = int(station_id)
        ends = station_end_times.get(sid_int, [])
        # --- station_end_times block ---
        if ends:
            need_filter = False
            n_active = 0
            for s_h, e_h in ends:
                if e_h <= current:
                    need_filter = True
                elif s_h <= current:
                    n_active += 1
            if need_filter:
                station_end_times[sid_int] = [r for r in ends if r[1] > current]
            queue.current_queue_length = n_active
        else:
            # Match original: when empty, queue length is 0 and the dict gets
            # an [] entry. Slightly cheaper to only write the missing slots.
            if sid_int not in station_end_times:
                station_end_times[sid_int] = []
            queue.current_queue_length = 0
        # --- arrival_rate_per_h block ---
        ats = queue.arrival_times_h
        past_count = 0
        for t in ats:
            if t <= current:
                past_count += 1
        queue.arrival_rate_per_h = past_count / divisor
    # v4 fused-loop refactor. Replaces ~200 _refresh_node_queue_view calls per
    # refresh with one inlined sweep. Iteration order over `stations` is
    # preserved, so float additions and weighted-service-rate division produce
    # bit-identical floats vs the original (CPython sum() is a left-fold,
    # equivalent to += accumulation in a for-loop). Saves ~5M Python frame
    # overheads per case at scale.
    for node_id, stations in station_inventory_by_node.items():
        if not stations:
            raise KeyError(f"No station inventory exists for node {node_id}.")
        nid_int = int(node_id)
        total_chargers = 0
        arrival_rate_per_h = 0.0
        weighted_numer = 0.0
        cur_len = 0
        for station in stations:
            s_int = int(station["station_id"])
            s_queue = station_queues[s_int]
            n_ch = int(station["num_chargers"])
            total_chargers += n_ch
            arrival_rate_per_h += float(s_queue.arrival_rate_per_h)
            weighted_numer += float(s_queue.service_rate_per_h) * n_ch
            cur_len += int(s_queue.current_queue_length)
        weighted_service_rate = weighted_numer / max(1, total_chargers)
        service_rate = float(max(weighted_service_rate, 1e-6))
        nv = node_queue_view.get(nid_int)
        if nv is None:
            nv = StationQueue(
                station_id=nid_int,
                node_id=nid_int,
                num_chargers=int(total_chargers),
                arrival_rate_per_h=float(arrival_rate_per_h),
                service_rate_per_h=service_rate,
            )
            node_queue_view[nid_int] = nv
        else:
            nv.num_chargers = int(total_chargers)
            nv.arrival_rate_per_h = float(arrival_rate_per_h)
            nv.service_rate_per_h = service_rate
            nv.current_queue_length = cur_len


def _append_state_segment(
    state_segments: list[dict],
    start_time_h: float,
    end_time_h: float,
    state: str,
    district_id: int,
    node_id: int | None,
    location_label: str,
    soc_start_percent: float,
    soc_end_percent: float,
    station_id: int | None = None,
    layer: str | None = None,
    location_kind: str | None = None,
    origin_label: str | None = None,
    destination_label: str | None = None,
) -> None:
    if float(end_time_h) <= float(start_time_h):
        return
    state_segments.append(
        {
            "start_time_h": float(start_time_h),
            "end_time_h": float(end_time_h),
            "state": str(state),
            "district_id": int(district_id),
            "node_id": None if node_id is None else int(node_id),
            "location_label": str(location_label),
            "soc_start_percent": float(soc_start_percent),
            "soc_end_percent": float(soc_end_percent),
            "station_id": None if station_id is None else int(station_id),
            "layer": None if layer is None else str(layer),
            "location_kind": None if location_kind is None else str(location_kind),
            "origin_label": None if origin_label is None else str(origin_label),
            "destination_label": None if destination_label is None else str(destination_label),
        }
    )


def _record_physical_reroute_trace(trace: dict, event: dict) -> None:
    distance_km = float(event.get("reroute_distance_km", 0.0) or 0.0)
    energy_kwh = float(event.get("reroute_energy_kwh", 0.0) or 0.0)
    physical_h = float(event.get("physical_reroute_h", 0.0) or 0.0)
    if distance_km <= 1e-9 and energy_kwh <= 1e-9 and physical_h <= 1e-9:
        return
    trace["distance_km"] = float(trace.get("distance_km", 0.0)) + max(0.0, distance_km)
    trace["driving_energy_kwh"] = float(trace.get("driving_energy_kwh", 0.0)) + max(0.0, energy_kwh)
    trace["physical_reroute_distance_km"] = (
        float(trace.get("physical_reroute_distance_km", 0.0)) + max(0.0, distance_km)
    )
    trace["physical_reroute_energy_kwh"] = (
        float(trace.get("physical_reroute_energy_kwh", 0.0)) + max(0.0, energy_kwh)
    )
    trace["physical_reroute_h"] = (
        float(trace.get("physical_reroute_h", 0.0)) + max(0.0, physical_h)
    )
    trace["physical_reroute_events"] = int(trace.get("physical_reroute_events", 0)) + 1
    soc_before = event.get("soc_before_charge_percent")
    try:
        soc_before_f = float(soc_before)
    except (TypeError, ValueError):
        return
    if np.isfinite(soc_before_f):
        trace["min_soc_percent_during_day"] = min(
            float(trace.get("min_soc_percent_during_day", soc_before_f)),
            soc_before_f,
        )

def _materialize_agent_timestep_states(
    agent_id: int,
    day: int,
    day_type: str,
    time_step_minutes: int,
    state_segments: list[dict],
    outage_config: dict,
    fallback_district: int,
    fallback_node: int,
    fallback_label: str,
    fallback_soc_percent: float,
) -> list[dict]:
    if not state_segments:
        state_segments = [
            {
                "start_time_h": 0.0,
                "end_time_h": 24.0,
                "state": "parking",
                "district_id": int(fallback_district),
                "node_id": int(fallback_node),
                "location_label": str(fallback_label),
                "soc_start_percent": float(fallback_soc_percent),
                "soc_end_percent": float(fallback_soc_percent),
                "station_id": None,
                "layer": None,
                "location_kind": None,
                "origin_label": None,
                "destination_label": None,
            }
        ]
    ordered_segments = sorted(state_segments, key=lambda segment: (segment["start_time_h"], segment["end_time_h"]))
    rows = []
    from evcn.simulation.gridfix7 import bins_per_day as _bpd  # gridfix7 (S27): one bin count
    total_bins = _bpd(time_step_minutes)
    segment_index = 0
    for time_bin in range(total_bins):
        bin_start_h = float(time_bin * time_step_minutes / 60.0)
        hour_of_day = bin_start_h
        midpoint_h = bin_start_h + float(time_step_minutes) / 120.0
        while segment_index + 1 < len(ordered_segments) and midpoint_h >= ordered_segments[segment_index]["end_time_h"]:
            segment_index += 1
        segment = ordered_segments[segment_index]
        if not (float(segment["start_time_h"]) <= midpoint_h < float(segment["end_time_h"])):
            segment = _find_segment_for_time(ordered_segments, midpoint_h) or segment
        duration_h = max(1e-9, float(segment["end_time_h"]) - float(segment["start_time_h"]))
        progress = min(1.0, max(0.0, (midpoint_h - float(segment["start_time_h"])) / duration_h))
        soc_percent = float(segment["soc_start_percent"]) + progress * (
            float(segment["soc_end_percent"]) - float(segment["soc_start_percent"])
        )
        rows.append(
            {
                "agent_id": int(agent_id),
                "day": int(day),
                "day_type": str(day_type),
                "time_bin": int(time_bin),
                "hour_of_day": float(hour_of_day),
                "state": str(segment["state"]),
                "district_id": int(segment["district_id"]),
                "node_id": None if segment["node_id"] is None else int(segment["node_id"]),
                "location_label": str(segment["location_label"]),
                "station_id": None if segment["station_id"] is None else int(segment["station_id"]),
                "layer": "" if segment["layer"] is None else str(segment["layer"]),
                "location_kind": "" if segment["location_kind"] is None else str(segment["location_kind"]),
                "origin_label": "" if segment["origin_label"] is None else str(segment["origin_label"]),
                "destination_label": "" if segment["destination_label"] is None else str(segment["destination_label"]),
                "soc_percent": float(soc_percent),
                "outage_active": bool(
                    outage_districts_at(day=day, hour_in_day=midpoint_h, outage_config=outage_config)
                ),
            }
        )
    return rows

def _find_segment_for_time(state_segments: list[dict], hour_of_day: float) -> dict | None:
    for segment in state_segments:
        if float(segment["start_time_h"]) <= float(hour_of_day) < float(segment["end_time_h"]):
            return segment
    return None

def _gf8_substitute_o_stops(scenario_config: dict, stops: list[dict], known_outage: set, trace: dict) -> list[dict]:
    """gridfix8 (check S38): chronological destination substitution. The day's O activity (every O stop of the chain;
    the chain's O is one place, the agent's shop node) moves to the node outside the known outage districts that is
    fastest to reach from the stop before the first O (registry fastest free flow route; unreachable nodes skipped;
    ties by node id). Only information available now is used (the outage districts the driver knows of at the day's
    first departure, _trip_adaptation_outage_districts). When the O stop already lies outside every known outage
    district, nothing moves (the redirect's purpose is met). The agent's persistent shop node and district are not
    changed. Records trace['o_substitution'] ('moved' / 'already_outside_outage' / 'no_reachable_node')."""
    idx = next((i for i, st in enumerate(stops) if str(st["label"]) == "O"), None)
    if idx is None:
        return stops
    o = stops[idx]
    if int(o["district"]) not in {int(d) for d in known_outage}:
        trace["o_substitution"] = "already_outside_outage"
        return stops
    registry = scenario_config["_route_registry"]
    graph = registry.graph
    origin = int(stops[idx - 1]["node"]) if idx > 0 else int(o["node"])
    best = None
    for n, attrs in graph.nodes(data=True):
        d = int(attrs.get("district_id", attrs.get("district")))
        if d in known_outage or int(n) == origin:
            continue
        try:
            t = float(registry.metrics(origin, int(n))["travel_time_h"])
        except nx.NetworkXNoPath:
            continue
        key = (t, int(n))
        if best is None or key < best[0]:
            best = (key, int(n), d)
    if best is None:
        trace["o_substitution"] = "no_reachable_node"
        return stops
    _, node, district = best
    out = []
    for st in stops:
        if str(st["label"]) == "O":
            st = dict(st, node=int(node), district=int(district), x=None, y=None, source="substituted_destination",
                      substituted_from_node=int(st["node"]), substituted_from_district=int(st["district"]))
        out.append(st)
    trace["o_substitution"] = "moved"
    trace["o_substitution_node"] = int(node)
    return out


def _labels_to_stop_dicts(labels: list[str], agent: EVAgentState) -> list[dict]:
    stops = []
    for label in labels:
        stops.append(
            {
                "label": str(label),
                "node": int(agent.node_for_label(str(label))),
                "district": int(agent.district_for_label(str(label))),
                "x": getattr(agent, f"{str(label).lower()}_x", None),
                "y": getattr(agent, f"{str(label).lower()}_y", None),
                "departure_time_h": None,
                "arrival_time_h": None,
                "source": "synthetic",
            }
        )
    return stops


def _population_daily_plan_stops(
    agent: EVAgentState,
    scenario_config: dict,
) -> list[dict] | None:
    trip_cfg = scenario_config.get("trip_chain", {}) or {}
    if str(trip_cfg.get("source", "")).lower() != "population_daily_plan":
        return None
    raw_plan = getattr(agent, "daily_plan", None)
    if not raw_plan:
        return None
    stops: list[dict] = []
    for raw in raw_plan:
        try:
            label = str(raw.get("label", "O"))
            node = int(raw["node"])
            district = int(raw["district"])
        except (KeyError, TypeError, ValueError):
            continue
        stops.append(
            {
                "label": label,
                "node": node,
                "district": district,
                "x": _optional_float(raw.get("x")),
                "y": _optional_float(raw.get("y")),
                "arrival_time_h": _optional_float(raw.get("arrival_time_h")),
                "departure_time_h": _optional_float(raw.get("departure_time_h")),
                "leg_dist_km_to_next": _optional_float(raw.get("leg_dist_km_to_next")),
                "leg_travel_time_h_to_next": _optional_float(raw.get("leg_travel_time_h_to_next")),
                "activity_type": str(raw.get("activity_type", "")),
                "facility_id": raw.get("facility_id"),
                "matsim_facility_id": raw.get("matsim_facility_id"),
                "facility_id_source": raw.get("facility_id_source"),
                "coordinate_source": raw.get("coordinate_source"),
                # dev17-L2: keep the plan's outside-network flag; the dev16 depleted-car tow to a charger must skip stops
                # outside Berlin, where the network has no chargers (dev16 dropped the flag and towed such cars up to 90 km).
                # gridfix10 (check S57): strict boolean parse of the plan flag (the string "false" was truthy)
                "outside_berlin": _gf10_parse_plan_bool(raw.get("outside_berlin", False)),
                "source": "population_daily_plan",
            }
        )
    if len(stops) < 2:
        return None
    if stops[0].get("departure_time_h") is None:
        stops[0]["departure_time_h"] = 0.0
    # Keep the 24 h simulator contract. Later/negative MATSim times are rare
    # but can appear through malformed source rows; clamp them here rather
    # than letting one bad plan poison the whole run.
    for stop in stops:
        for key in ("arrival_time_h", "departure_time_h"):
            if stop.get(key) is not None:
                stop[key] = min(24.0, max(0.0, float(stop[key])))
    return stops


def _gf10_parse_plan_bool(value) -> bool:
    from evcn.agents.population_schema import parse_bool
    return parse_bool(value)


def _optional_float(value) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out):
        return None
    return out


def _stops_to_chain_type(stops: list[dict]) -> str:
    labels = [str(stop.get("label", "O"))[:1] for stop in stops]
    tokens = [a + b for a, b in zip(labels[:-1], labels[1:])]
    return "-".join(tokens) if tokens else labels[0]
