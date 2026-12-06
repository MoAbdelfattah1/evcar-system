from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable

import math


PowerFlowRunner = Callable[[object], tuple[list[float], list[float], str]]


@dataclass(frozen=True)
class ProtectionAwareEvaluation:
    relay_dead_districts: set[int]
    trace_rows: list[dict]


def evaluate_relay_serviceability(
    net,
    power_config: dict,
    *,
    day: int,
    time_bin: int,
    hour_of_day: float,
    tripped_line_ids: set[int],
    scheduled_outage_districts: set[int],
    run_power_flow: PowerFlowRunner | None,
    options: dict | None = None,
) -> ProtectionAwareEvaluation:
    """Evaluate relay-caused loss of service with a protection-aware abstraction.

    The relay marginal effect is computed by comparing serviceability with the
    relay-tripped lines open against a counterfactual where only those lines are
    reclosed while the scheduled outage and load-shed topology remain fixed.
    """
    opts = options or {}
    voltage_threshold = float(
        opts.get("voltage_service_threshold_pu", power_config.get("undervoltage_threshold_pu", 0.90))
    )
    with_state = _evaluate_state(
        net,
        power_config,
        run_power_flow=run_power_flow,
        options=opts,
        voltage_threshold=voltage_threshold,
    )

    counterfactual_net = deepcopy(net)
    for line_idx in tripped_line_ids:
        if line_idx in counterfactual_net.line.index:
            counterfactual_net.line.loc[line_idx, "in_service"] = True
    without_state = _evaluate_state(
        counterfactual_net,
        power_config,
        run_power_flow=run_power_flow,
        options=opts,
        voltage_threshold=voltage_threshold,
    )

    relay_dead_buses = {
        int(bus_idx)
        for bus_idx, with_row in with_state["bus"].items()
        if (
            not bool(with_row["serviceable"])
            and bool(without_state["bus"].get(int(bus_idx), {}).get("serviceable", False))
        )
    }
    relay_dead_districts = {
        int(bus_idx) + 1
        for bus_idx in relay_dead_buses
        if (int(bus_idx) + 1) not in scheduled_outage_districts and 1 <= int(bus_idx) + 1 <= 6
    }

    tripped_names = _line_names(net, tripped_line_ids)
    trace_rows: list[dict] = []
    for bus_idx in sorted(with_state["bus"]):
        district_id = int(bus_idx) + 1
        if not (1 <= district_id <= 6):
            continue
        with_row = with_state["bus"][bus_idx]
        without_row = without_state["bus"].get(bus_idx, {})
        component = with_state["components"].get(int(with_row["component_id"]), {})
        trace_rows.append(
            {
                "day": int(day),
                "time_bin": int(time_bin),
                "hour_of_day": float(hour_of_day),
                "bus_id": int(bus_idx) + 1,
                "district_id": int(district_id),
                "scheduled_outage": bool(district_id in scheduled_outage_districts),
                "tripped_line_ids": ";".join(str(int(x)) for x in sorted(tripped_line_ids)),
                "tripped_line_names": ";".join(tripped_names),
                "with_serviceable": bool(with_row.get("serviceable", False)),
                "without_serviceable": bool(without_row.get("serviceable", False)),
                "relay_marginal_dead": bool(district_id in relay_dead_districts),
                "with_component_id": int(with_row.get("component_id", -1)),
                "with_has_ext_grid": bool(component.get("has_ext_grid", False)),
                "with_has_generator": bool(component.get("has_generator", False)),
                "with_island_load_mw": float(component.get("load_mw", 0.0)),
                "with_island_generation_capacity_mw": float(component.get("generation_capacity_mw", 0.0)),
                "with_island_generation_adequate": bool(component.get("generation_adequate", False)),
                "with_pf_mode": str(with_state["pf_mode"]),
                "without_pf_mode": str(without_state["pf_mode"]),
                "with_pf_feasible": bool(with_row.get("pf_feasible", False)),
                "without_pf_feasible": bool(without_row.get("pf_feasible", False)),
                "with_vm_pu": float(with_row.get("vm_pu", 0.0)),
                "without_vm_pu": float(without_row.get("vm_pu", 0.0)),
                "voltage_service_threshold_pu": float(voltage_threshold),
            }
        )

    return ProtectionAwareEvaluation(
        relay_dead_districts=relay_dead_districts,
        trace_rows=trace_rows,
    )


def _evaluate_state(
    net,
    power_config: dict,
    *,
    run_power_flow: PowerFlowRunner | None,
    options: dict,
    voltage_threshold: float,
) -> dict:
    components = _component_summaries(net, power_config, options)
    post_pf_enabled = bool(options.get("post_contingency_power_flow", True))
    pf_mode = "not_run"
    vm_by_bus = {int(bus_idx): 1.0 for bus_idx in net.bus.index}
    if post_pf_enabled and run_power_flow is not None:
        pf_net = _prepare_power_flow_net(net, components, options)
        vm, _loading, pf_mode = run_power_flow(pf_net)
        vm_by_bus = {
            int(bus_idx): float(vm[int(bus_idx)]) if int(bus_idx) < len(vm) and math.isfinite(float(vm[int(bus_idx)])) else 0.0
            for bus_idx in net.bus.index
        }

    bus_rows = {}
    require_ac = bool(options.get("require_ac_power_flow", True)) and post_pf_enabled
    for comp_id, component in components.items():
        component_pf_feasible = (not require_ac) or pf_mode == "ac"
        for bus_idx in component["buses"]:
            vm_pu = float(vm_by_bus.get(int(bus_idx), 0.0))
            voltage_ok = (not post_pf_enabled) or (component_pf_feasible and vm_pu >= voltage_threshold)
            serviceable = (
                bool(component["has_supply"])
                and bool(component["generation_adequate"])
                and bool(voltage_ok)
            )
            bus_rows[int(bus_idx)] = {
                "component_id": int(comp_id),
                "serviceable": bool(serviceable),
                "pf_feasible": bool(component_pf_feasible),
                "vm_pu": float(vm_pu),
            }
    return {"components": components, "bus": bus_rows, "pf_mode": pf_mode}


def _component_summaries(net, power_config: dict, options: dict) -> dict[int, dict]:
    components = _connected_components(net)
    ext_grid_buses = _ext_grid_buses(net)
    gen_buses = _gen_buses(net)
    generation_capacity_by_bus = _generation_capacity_by_bus(net, power_config)
    load_by_bus = _load_by_bus(net)
    summaries = {}
    ratio = float(options.get("island_min_generation_load_ratio", 1.0))
    for comp_id, buses in enumerate(components):
        bus_set = set(int(bus) for bus in buses)
        has_ext_grid = bool(bus_set & ext_grid_buses)
        has_generator = bool(bus_set & gen_buses)
        load_mw = sum(float(load_by_bus.get(bus, 0.0)) for bus in bus_set)
        generation_capacity_mw = sum(float(generation_capacity_by_bus.get(bus, 0.0)) for bus in bus_set)
        generation_adequate = bool(has_ext_grid or generation_capacity_mw + 1e-9 >= ratio * load_mw)
        summaries[int(comp_id)] = {
            "buses": sorted(bus_set),
            "has_ext_grid": bool(has_ext_grid),
            "has_generator": bool(has_generator),
            "has_supply": bool(has_ext_grid or has_generator),
            "load_mw": float(load_mw),
            "generation_capacity_mw": float(generation_capacity_mw),
            "generation_adequate": bool(generation_adequate),
        }
    return summaries


def _connected_components(net) -> list[set[int]]:
    buses = {
        int(idx)
        for idx, row in net.bus.iterrows()
        if bool(row.get("in_service", True))
    }
    adjacency = {bus: set() for bus in buses}
    for _idx, line in net.line.iterrows():
        if not bool(line.get("in_service", True)):
            continue
        from_bus = int(line["from_bus"])
        to_bus = int(line["to_bus"])
        if from_bus not in buses or to_bus not in buses:
            continue
        adjacency[from_bus].add(to_bus)
        adjacency[to_bus].add(from_bus)
    components: list[set[int]] = []
    seen: set[int] = set()
    for bus in sorted(buses):
        if bus in seen:
            continue
        stack = [bus]
        comp: set[int] = set()
        seen.add(bus)
        while stack:
            cur = stack.pop()
            comp.add(cur)
            for nxt in adjacency.get(cur, set()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        components.append(comp)
    return components


def _prepare_power_flow_net(net, components: dict[int, dict], options: dict):
    import pandapower as pp

    pf_net = deepcopy(net)
    allow_generator_islands = bool(options.get("allow_generator_islands", True))
    ext_grid_buses = _ext_grid_buses(pf_net)
    gen_buses = _gen_buses(pf_net)
    slack_vm_pu = 1.0
    if len(pf_net.ext_grid):
        # gridfix8 (check S44): no broad catch; a slack without a numeric voltage set point is a data fault (dev44 to
        # gridfix7 replaced it by 1.0 pu silently). Used by the dev44 compatibility legacy_daily power flow only.
        slack_vm_pu = float(pf_net.ext_grid["vm_pu"].iloc[0])

    for component in components.values():
        buses = set(int(bus) for bus in component["buses"])
        if not bool(component["has_supply"]):
            _set_component_out_of_service(pf_net, buses)
            continue
        if not bool(component["generation_adequate"]):
            _set_component_out_of_service(pf_net, buses)
            continue
        if allow_generator_islands and not bool(buses & ext_grid_buses):
            candidate_buses = sorted(buses & gen_buses)
            if candidate_buses:
                pp.create_ext_grid(pf_net, bus=int(candidate_buses[0]), vm_pu=slack_vm_pu)
    return pf_net


def _set_component_out_of_service(net, buses: set[int]) -> None:
    if not buses:
        return
    for bus_idx in buses:
        if bus_idx in net.bus.index:
            net.bus.loc[bus_idx, "in_service"] = False
    for idx, row in net.line.iterrows():
        if int(row["from_bus"]) in buses or int(row["to_bus"]) in buses:
            net.line.loc[idx, "in_service"] = False
    for idx, row in net.load.iterrows():
        if int(row["bus"]) in buses:
            net.load.loc[idx, "in_service"] = False
    if hasattr(net, "gen"):
        for idx, row in net.gen.iterrows():
            if int(row["bus"]) in buses:
                net.gen.loc[idx, "in_service"] = False
    if hasattr(net, "ext_grid"):
        for idx, row in net.ext_grid.iterrows():
            if int(row["bus"]) in buses:
                net.ext_grid.loc[idx, "in_service"] = False


def _ext_grid_buses(net) -> set[int]:
    if not hasattr(net, "ext_grid") or len(net.ext_grid) == 0:
        return set()
    return {
        int(row["bus"])
        for _idx, row in net.ext_grid.iterrows()
        if bool(row.get("in_service", True)) and _bus_in_service(net, int(row["bus"]))
    }


def _gen_buses(net) -> set[int]:
    if not hasattr(net, "gen") or len(net.gen) == 0:
        return set()
    return {
        int(row["bus"])
        for _idx, row in net.gen.iterrows()
        if bool(row.get("in_service", True)) and _bus_in_service(net, int(row["bus"]))
    }


def _bus_in_service(net, bus_idx: int) -> bool:
    return bus_idx in net.bus.index and bool(net.bus.loc[bus_idx].get("in_service", True))


def _generation_capacity_by_bus(net, power_config: dict) -> dict[int, float]:
    in_service_gen_names = set()
    if hasattr(net, "gen") and len(net.gen):
        for _idx, row in net.gen.iterrows():
            if bool(row.get("in_service", True)):
                in_service_gen_names.add(str(row.get("name", "")))
    capacity: dict[int, float] = {}
    for generator in power_config.get("generators", []):
        bus_idx = int(generator["bus"]) - 1
        if not _bus_in_service(net, bus_idx):
            continue
        if bool(generator.get("is_slack", False)):
            continue
        if str(generator.get("name", "")) not in in_service_gen_names:
            continue
        capacity[bus_idx] = capacity.get(bus_idx, 0.0) + float(generator.get("p_mw", 0.0))
    return capacity


def _load_by_bus(net) -> dict[int, float]:
    loads: dict[int, float] = {}
    if not hasattr(net, "load"):
        return loads
    for _idx, row in net.load.iterrows():
        if not bool(row.get("in_service", True)):
            continue
        bus_idx = int(row["bus"])
        if not _bus_in_service(net, bus_idx):
            continue
        loads[bus_idx] = loads.get(bus_idx, 0.0) + float(row.get("p_mw", 0.0))
    return loads


def _line_names(net, line_ids: set[int]) -> list[str]:
    names = []
    for line_idx in sorted(line_ids):
        if line_idx not in net.line.index:
            names.append(str(line_idx))
        elif "name" in net.line.columns:
            names.append(str(net.line.loc[line_idx, "name"]))
        else:
            names.append(str(line_idx))
    return names
