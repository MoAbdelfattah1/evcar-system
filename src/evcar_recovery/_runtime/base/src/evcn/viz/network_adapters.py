"""Network topology adapters for the dashboard.

The simulator engine is currently bound to its own 6-district synthetic
topology (built from Sioux-Falls + 6 power-grid buses). This module exposes
*additional* topologies for the visualization layer: IEEE 33-bus and
CIGRE LV are pulled directly from pandapower's built-in cases.

These are visualization-only previews — selecting them in the dashboard
re-renders the map but does NOT change the running simulation. Wiring a
foreign topology into the agent layer requires changes in:

    src/evcn/network/build_network.py     (graph + districts)
    src/evcn/agents/population.py         (home/work assignment)
    src/evcn/network/power_flow.py        (bus-to-district mapping)

That is a substantial refactor and is left as a . See
docs/networks.md for the planned interface.
"""
from __future__ import annotations

import math
from typing import Any


def topology_default(config: dict | None = None) -> dict:
    """The six-district topology the engine simulates.

    gridfix8 (check S43): built from the materialized configuration (``config``: base.yaml merged with a scenario, as
    the run does; default config/base.yaml alone). dev44 to gridfix7 returned hard-coded buses and lines (district 5 at
    25 MW and district 6 at 15 MW where base.yaml has 20/20 MW; seven abstract lines where the grid has nine circuits).
    Now: one bus per configured district with its configured peak load (network.districts.<d>.peak_load_mw), type and
    layout position, the generators connected to its bus, and one entry per configured power circuit
    (power.lines; parallel circuits such as L1/L6 and L2/L7 kept) with its name, length, impedances, per-unit current
    limit and the thermal rating the power flow uses (max_i_ka = imax_pu x system_mva / (sqrt(3) x bus_voltage_kv), as
    network.power_flow.create_rbts_power_network)."""
    if config is None:
        from evcn.config import load_config, project_root, resolve_path  # noqa: PLC0415
        config = load_config(resolve_path("config/base.yaml", project_root()))
    districts = (config.get("network") or {}).get("districts") or {}
    power = config.get("power") or {}
    system_mva = float(power.get("system_mva", 100.0))
    kv = float(power.get("bus_voltage_kv", 230.0))
    i_base_ka = system_mva / (math.sqrt(3.0) * kv)
    gens_by_bus: dict[int, list[dict]] = {}
    for g in power.get("generators") or []:
        gens_by_bus.setdefault(int(g["bus"]), []).append(
            {"name": str(g.get("name", "")), "p_mw": float(g["p_mw"]), "is_slack": bool(g.get("is_slack", False))})
    buses = []
    for key in sorted(districts, key=lambda k: int(k)):
        d = districts[key]
        pos = d.get("pos") or [0.0, 0.0]
        bid = int(key)
        buses.append({
            "id": bid, "x": float(pos[0]), "y": float(pos[1]),
            "config_x": float(pos[0]), "config_y": float(pos[1]),  # configured layout position (network.districts.pos)
            "type": str(d.get("type", "")), "p_mw": float(d["peak_load_mw"]),
            "p_mw_source": f"network.districts.{bid}.peak_load_mw",
            "generators": gens_by_bus.get(bid, []),
            "generation_mw": sum(g["p_mw"] for g in gens_by_bus.get(bid, [])),
        })
    lines = []
    for ln in power.get("lines") or []:
        imax_pu = float(ln["imax_pu"])
        lines.append({
            "name": str(ln.get("name", "")), "from": int(ln["from"]), "to": int(ln["to"]),
            "length_km": float(ln["len_km"]), "r_pu": float(ln["r_pu"]), "x_pu": float(ln["x_pu"]),
            "b_pu": float(ln["b_pu"]), "imax_pu": imax_pu, "max_i_ka": imax_pu * i_base_ka,
            "rating_mva": imax_pu * system_mva,
        })
    return {
        "id": "default",
        "label": "Six-district RBTS case (configured grid)",
        "license": "CC-BY-SA — derived from public Sioux-Falls trip table",
        "source": "materialized configuration (network.districts, power.lines, power.generators)",
        "bus_voltage_kv": kv,
        "system_mva": system_mva,
        "buses": buses,
        "lines": lines,
    }


def _force_layout(adj: list[set[int]], n: int, iterations: int = 200,
                  seed: int = 42) -> list[tuple[float, float]]:
    """Tiny deterministic spring layout. Avoids networkx dep here."""
    import random

    rng = random.Random(seed)
    pos = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]
    k = 1.0 / math.sqrt(max(n, 1))
    for it in range(iterations):
        t = 0.1 * (1.0 - it / iterations)
        disp = [[0.0, 0.0] for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                dx = pos[i][0] - pos[j][0]
                dy = pos[i][1] - pos[j][1]
                d2 = dx * dx + dy * dy + 1e-9
                d = math.sqrt(d2)
                rep = (k * k) / d
                disp[i][0] += dx / d * rep
                disp[i][1] += dy / d * rep
        for i, ns in enumerate(adj):
            for j in ns:
                if j == i:
                    continue
                dx = pos[i][0] - pos[j][0]
                dy = pos[i][1] - pos[j][1]
                d = math.sqrt(dx * dx + dy * dy) + 1e-9
                attr = (d * d) / k
                disp[i][0] -= dx / d * attr
                disp[i][1] -= dy / d * attr
        for i in range(n):
            dx, dy = disp[i]
            mag = math.sqrt(dx * dx + dy * dy) + 1e-9
            mag = min(mag, t)
            pos[i] = (pos[i][0] + (dx / max(mag, 1e-9)) * mag,
                      pos[i][1] + (dy / max(mag, 1e-9)) * mag)
    return pos


def _from_pandapower(net: Any, label: str, network_id: str) -> dict:
    """Extract a {buses, lines} payload from a pandapower network."""
    bus_df = net.bus
    line_df = net.line if hasattr(net, "line") else None
    n = len(bus_df)
    # Build adjacency from line table.
    adj = [set() for _ in range(n)]
    if line_df is not None and len(line_df) > 0:
        index_to_pos = {bid: i for i, bid in enumerate(bus_df.index.tolist())}
        for _, row in line_df.iterrows():
            i = index_to_pos.get(int(row["from_bus"]))
            j = index_to_pos.get(int(row["to_bus"]))
            if i is None or j is None:
                continue
            adj[i].add(j)
            adj[j].add(i)
    # Layout.
    coords = _force_layout(adj, n)
    bus_indices = bus_df.index.tolist()
    p_load_by_bus = {}
    if hasattr(net, "load") and len(net.load) > 0:
        for _, row in net.load.iterrows():
            bid = int(row["bus"])
            p_load_by_bus[bid] = p_load_by_bus.get(bid, 0.0) + float(row.get("p_mw", 0.0))
    buses = []
    for i, bid in enumerate(bus_indices):
        x, y = coords[i]
        buses.append({
            "id": int(bid),
            "x": float(x), "y": float(y),
            "type": "B",
            "p_mw": float(p_load_by_bus.get(int(bid), 0.0)),
        })
    lines = []
    if line_df is not None:
        for _, row in line_df.iterrows():
            lines.append({
                "from": int(row["from_bus"]),
                "to": int(row["to_bus"]),
                "length_km": float(row.get("length_km", 0.0)),
            })
    return {
        "id": network_id, "label": label,
        "license": "BSD-3-Clause (pandapower built-in)",
        "buses": buses, "lines": lines,
    }


def topology_ieee33() -> dict:
    """IEEE 33-bus radial distribution system from pandapower."""
    import pandapower.networks as pn  # local import; heavy
    net = pn.case33bw()
    return _from_pandapower(net, "IEEE 33-bus radial", "ieee33")


def topology_cigre_lv() -> dict:
    """CIGRE LV residential network from pandapower."""
    import pandapower.networks as pn
    net = pn.create_cigre_network_lv()
    return _from_pandapower(net, "CIGRE LV residential", "cigre_lv")


REGISTRY = {
    "default": topology_default,
    "ieee33": topology_ieee33,
    "cigre_lv": topology_cigre_lv,
}


def get(network_id: str) -> dict:
    fn = REGISTRY.get(network_id)
    if fn is None:
        raise KeyError(f"unknown network: {network_id}")
    return fn()
