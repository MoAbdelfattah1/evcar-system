from __future__ import annotations

import os
from pathlib import Path
from collections import defaultdict

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path(__import__("tempfile").gettempdir()) / "evcn_mplconfig"))

import pandapower as pp

MIN_VM_PU = 0.80
DEFAULT_FREQUENCY_HZ = 50.0

class SlackBusOutageError(RuntimeError):
    pass

def create_rbts_power_network(power_config: dict) -> pp.pandapowerNet:
    net = pp.create_empty_network(sn_mva=float(power_config["system_mva"]))

    for bus_id in power_config["buses"]:
        pp.create_bus(net, vn_kv=float(power_config["bus_voltage_kv"]), name=f"Bus {int(bus_id)}")

    z_base = float(power_config["bus_voltage_kv"]) ** 2 / float(power_config["system_mva"])
    i_base_ka = float(power_config["system_mva"]) / (
        np.sqrt(3.0) * float(power_config["bus_voltage_kv"])
    )
    frequency_hz = float(power_config.get("frequency_hz", DEFAULT_FREQUENCY_HZ))

    for line in power_config["lines"]:
        pp.create_line_from_parameters(
            net,
            from_bus=int(line["from"]) - 1,
            to_bus=int(line["to"]) - 1,
            length_km=float(line["len_km"]),
            r_ohm_per_km=(float(line["r_pu"]) * z_base) / float(line["len_km"]),
            x_ohm_per_km=(float(line["x_pu"]) * z_base) / float(line["len_km"]),
            c_nf_per_km=((float(line["b_pu"]) / z_base) * 1e9)
            / (2.0 * np.pi * frequency_hz * float(line["len_km"])),
            max_i_ka=float(line["imax_pu"]) * i_base_ka,
            name=str(line["name"]),
        )

    slack_generator = next(generator for generator in power_config["generators"] if generator["is_slack"])
    pp.create_ext_grid(
        net,
        bus=int(slack_generator["bus"]) - 1,
        vm_pu=float(power_config["slack_vm_pu"]),
        name="Slack Grid",
    )

    for generator in power_config["generators"]:
        if generator["is_slack"]:
            continue
        pp.create_gen(
            net,
            bus=int(generator["bus"]) - 1,
            p_mw=float(generator["p_mw"]),
            vm_pu=float(power_config["slack_vm_pu"]),
            name=str(generator["name"]),
            max_q_mvar=float(generator["max_q_mvar"]),
            min_q_mvar=float(generator["min_q_mvar"]),
            max_p_mw=float(generator["p_mw"]),
        )

    for bus_id in power_config["buses"]:
        pp.create_load(net, bus=int(bus_id) - 1, p_mw=0.0, q_mvar=0.0, name=f"Base Load Bus {int(bus_id)}")

    return net

def apply_bus_outage(
    net: pp.pandapowerNet,
    power_config: dict,
    outage_bus_id: int,
    allow_slack_reassignment: bool,
) -> None:
    slack_bus_id = next(int(generator["bus"]) for generator in power_config["generators"] if generator["is_slack"])
    if outage_bus_id == slack_bus_id:
        if not allow_slack_reassignment:
            raise SlackBusOutageError(
                "Outage requested on the slack bus without an explicit reassignment policy."
            )
        replacement_bus_id = _select_replacement_slack_bus(power_config=power_config, outage_bus_id=outage_bus_id)
        if replacement_bus_id is None:
            raise SlackBusOutageError("No replacement generator bus is available for slack reassignment.")
        net.ext_grid.loc[:, "bus"] = int(replacement_bus_id) - 1

    outage_bus_idx = int(outage_bus_id) - 1
    net.bus.loc[outage_bus_idx, "in_service"] = False
    line_mask = (net.line["from_bus"] == outage_bus_idx) | (net.line["to_bus"] == outage_bus_idx)
    net.line.loc[line_mask, "in_service"] = False
    net.load.loc[net.load["bus"] == outage_bus_idx, "in_service"] = False
    if not net.gen.empty:
        net.gen.loc[net.gen["bus"] == outage_bus_idx, "in_service"] = False

def set_proportional_dispatch(net: pp.pandapowerNet, total_load_mw: float, power_config: dict) -> None:
    """Scale non-slack generator dispatch proportionally to total system load.

    Without this, all non-slack generators run at rated MW simultaneously. For the
    RBTS-6 config (~240 MW non-slack + 40 MW slack vs ~205 MW peak load) that creates
    a ~35 MW surplus absorbed by the slack bus in reverse, overloading L1/L3/L6
    (TLR > 1 at baseline). See _MERGE_PLAN/FIXES_CATALOG.md .

    Denominator is non-slack capacity only — the slack is managed by pandapower
    separately. Headroom factor covers line losses; the slack then only absorbs
    the residual (~few MW of losses at peak).
    """
    if net.gen.empty:
        return
    nonslack = [g for g in power_config["generators"] if not g["is_slack"]]
    total_capacity_mw = float(sum(float(g["p_mw"]) for g in nonslack))
    if total_capacity_mw <= 0:
        return
    dispatch_ratio = min(1.0, max(0.0, float(total_load_mw) * 1.03 / total_capacity_mw))
    for gen_idx in net.gen.index:
        rated = float(net.gen.loc[gen_idx, "max_p_mw"])
        net.gen.loc[gen_idx, "p_mw"] = max(0.0, rated * dispatch_ratio)

def run_power_flow(
    net: pp.pandapowerNet,
    outage_active: bool = False,
    outage_buses: set[int] | None = None,
) -> None:
    try:
        pp.runpp(net, max_iteration=50)
    except pp.LoadflowNotConverged:
        try:
            pp.runpp(net, max_iteration=200, init="flat")
        except pp.LoadflowNotConverged as exc:  # pragma: no cover
            raise RuntimeError("Pandapower load flow did not converge.") from exc

    # voltage-floor hard refusal. Catches regressions of .
    vm_pu = net.res_bus["vm_pu"]
    in_service_mask = net.bus["in_service"].astype(bool)
    offender_mask = (vm_pu < MIN_VM_PU) & in_service_mask
    if offender_mask.any():
        offenders = vm_pu[offender_mask]
        if outage_active and outage_buses:
            offenders = offenders.loc[~offenders.index.isin(set(outage_buses))]
        if not offenders.empty:
            raise RuntimeError(
                f"Voltage floor violated (vm_pu < {MIN_VM_PU:.2f}) at buses "
                f"{list(map(int, offenders.index))}: values "
                f"{[round(float(v), 4) for v in offenders.values()]}. "
                "Check proportional dispatch wiring and frequency config."
            )

def _select_replacement_slack_bus(power_config: dict, outage_bus_id: int) -> int | None:
    generation_by_bus: dict[int, float] = defaultdict(float)
    for generator in power_config["generators"]:
        bus_id = int(generator["bus"])
        if bus_id == outage_bus_id:
            continue
        generation_by_bus[bus_id] += float(generator["p_mw"])
    if not generation_by_bus:
        return None
    return max(sorted(generation_by_bus), key=lambda bus_id: generation_by_bus[bus_id])
