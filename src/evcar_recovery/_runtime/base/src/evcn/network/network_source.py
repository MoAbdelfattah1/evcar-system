"""Network source abstraction.

The engine has historically been bound to a 6-district synthetic power
topology built from `config['power']`. This module introduces a
*source-of-truth* indirection so a user can run the same agent layer on
top of different power-grid topologies — IEEE 33-bus, CIGRE LV, or a
user-supplied pandapower JSON — by selecting `network.source` in the
scenario YAML.

Design

A `NetworkBundle` packages together everything the engine needs about
the power grid:

  - `pp_net`               : the live pandapower network instance
  - `zone_to_bus`          : map from zone-id (e.g. 1..6) to bus-id used
                             in the pp_net
  - `bus_id_to_pp_index`   : map from the *external* bus id (1-indexed,
                             scenario-facing) to the pandapower 0-indexed
                             bus row
  - `geo`                  : optional list of {bus_id, lat, lon} for the
                             dashboard's map view
  - `label`, `license`     : metadata for the dashboard
  - `engine_supported`     : True when the source can be simulated; this
                             distinguishes preview-only adapters

Crucially, the *agent layer* still operates on the canonical zones
1..6 — only the *power network* changes. Each source provides a
`zone_to_bus` mapping so that "outage district 3" still has a
well-defined meaning for the IEEE-33 swap.

Adding a new source

Register a callable in `_REGISTRY` that returns a `NetworkBundle`. The
default contract is:

    def loader(config: dict) -> NetworkBundle: ...
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import pandapower as pp
import pandapower.networks as pn

from evcn.config import project_root, resolve_path
from evcn.network.power_flow import create_rbts_power_network


@dataclass
class NetworkBundle:
    source_id: str
    label: str
    license: str
    pp_net: pp.pandapowerNet
    zone_to_bus: dict[int, int]            # zone (1..) -> bus_id (external, 1..)
    bus_id_to_pp_index: dict[int, int]     # bus_id (external, 1..) -> pandapower 0-idx
    geo: list[dict] = field(default_factory=list)  # [{bus_id, lat, lon, label?}]
    engine_supported: bool = True
    notes: str = ""

    def pp_index(self, zone_id: int) -> int:
        """Resolve a zone id to the pandapower 0-indexed bus row."""
        return self.bus_id_to_pp_index[self.zone_to_bus[zone_id]]

    def to_topology_dict(self) -> dict:
        """Lightweight dict for `/api/networks/{id}/topology`. Avoids
        pulling in heavy pandapower types on the wire."""
        # Build a deterministic geo lookup
        geo_by_bus = {int(g["bus_id"]): g for g in self.geo}
        # Buses come from pp_net
        bus_df = self.pp_net.bus
        line_df = self.pp_net.line if hasattr(self.pp_net, "line") else None
        # Map pp 0-index -> external bus id
        pp_to_external = {v: k for k, v in self.bus_id_to_pp_index.items()}
        # Aggregate base load per pp index
        load_by_pp = {}
        if hasattr(self.pp_net, "load"):
            for _, row in self.pp_net.load.iterrows():
                load_by_pp[int(row["bus"])] = (
                    load_by_pp.get(int(row["bus"]), 0.0) + float(row.get("p_mw", 0.0))
                )
        buses = []
        for pp_idx in bus_df.index:
            ext_id = pp_to_external.get(int(pp_idx), int(pp_idx) + 1)
            g = geo_by_bus.get(ext_id, {})
            buses.append({
                "id": ext_id,
                "x": float(g.get("lon", g.get("x", 0.0))),
                "y": float(g.get("lat", g.get("y", 0.0))),
                "lat": g.get("lat"),
                "lon": g.get("lon"),
                "label": g.get("label", f"bus {ext_id}"),
                "type": str(g.get("type", "B")),
                "p_mw": float(load_by_pp.get(int(pp_idx), 0.0)),
            })
        lines = []
        if line_df is not None:
            for _, row in line_df.iterrows():
                from_pp, to_pp = int(row["from_bus"]), int(row["to_bus"])
                lines.append({
                    "from": pp_to_external.get(from_pp, from_pp + 1),
                    "to":   pp_to_external.get(to_pp,   to_pp + 1),
                    "length_km": float(row.get("length_km", 0.0)),
                })
        # `geographic` is False for all built-ins because the lat/lon we
        # ship are placeholders (Sioux-Falls / Barcelona / London centres
        # for layout, not real network locations). User-supplied
        # `pandapower_json` networks can opt in by setting
        # `source_options.declared_geographic: true` in their scenario.
        return {
            "id": self.source_id,
            "label": self.label,
            "license": self.license,
            "engine_supported": self.engine_supported,
            "geographic": False,
            "notes": self.notes,
            "buses": buses,
            "lines": lines,
            "zone_to_bus": {int(k): int(v) for k, v in self.zone_to_bus.items()},
        }


# ---------------------------------------------------------------------
# Built-in sources
# ---------------------------------------------------------------------

# Geographic anchor points used by the default 6-district setup.
# Coordinates approximate the published Sioux Falls bounding box so the
# OSM tile layer renders something reasonable. They are placeholders for
# any user who later supplies real geo metadata.
_DEFAULT_GEO = [
    {"bus_id": 1, "lat": 43.5680, "lon": -96.7800, "type": "R", "label": "District 1 (residential)"},
    {"bus_id": 2, "lat": 43.5610, "lon": -96.7350, "type": "I", "label": "District 2 (industrial)"},
    {"bus_id": 3, "lat": 43.5470, "lon": -96.7100, "type": "I", "label": "District 3 (industrial)"},
    {"bus_id": 4, "lat": 43.5320, "lon": -96.7400, "type": "R", "label": "District 4 (residential)"},
    {"bus_id": 5, "lat": 43.5270, "lon": -96.7700, "type": "C", "label": "District 5 (commercial)"},
    {"bus_id": 6, "lat": 43.5550, "lon": -96.7950, "type": "R", "label": "District 6 (residential)"},
]


def _load_six_district(config: dict) -> NetworkBundle:
    """Default network: build the engine's existing pp_net from
    `config['power']`."""
    power_cfg = config.get("power") or {}
    if not power_cfg:
        raise ValueError("config['power'] missing — required for builtin_six_district")
    pp_net = create_rbts_power_network(power_cfg)
    bus_ids = [int(b) for b in power_cfg["buses"]]
    bus_id_to_pp_index = {bid: i for i, bid in enumerate(bus_ids)}
    zone_to_bus = {bid: bid for bid in bus_ids}  # identity for the default
    geo_path = config.get("network", {}).get("geo_overlay")
    geo = list(_DEFAULT_GEO)
    if geo_path:
        # gridfix8 (check S44): a declared geo overlay that cannot be read is an error (dashboard map coordinates only;
        # dev44 to gridfix7 replaced it by the default coordinates silently)
        with open(resolve_path(geo_path, project_root())) as fh:
            geo = json.load(fh)
    return NetworkBundle(
        source_id="builtin_six_district",
        label="Sioux-Falls 6-district synthetic",
        license="MIT (engine) / public-domain (Sioux Falls trip table)",
        pp_net=pp_net,
        zone_to_bus=zone_to_bus,
        bus_id_to_pp_index=bus_id_to_pp_index,
        geo=geo,
        engine_supported=True,
    )


def _augment_pandapower_with_zones(
    net: pp.pandapowerNet,
    *,
    zone_to_pp: dict[int, int],
    base_load_mw_per_zone: dict[int, float],
) -> None:
    """Make a pandapower built-in look like our zone-load contract.

    The engine adds EV load via `net.load.loc[mask, 'p_mw'] = …` keyed
    on the bus index. Built-in pandapower networks already have load
    rows on most buses, but we want a dedicated row per zone so the
    engine's bookkeeping doesn't double-count. We therefore *append* a
    "Zone N" load row per zone with `p_mw=0` initially; the engine sets
    it during the per-bin update.
    """
    for zone_id, pp_idx in zone_to_pp.items():
        pp.create_load(
            net,
            bus=int(pp_idx),
            p_mw=float(base_load_mw_per_zone.get(zone_id, 0.0)),
            q_mvar=0.0,
            name=f"Zone {zone_id} EV+base load",
        )


# A sensible mapping of our 6 zones onto IEEE-33's busbars. Picks 6
# distinct radial buses so each zone has its own line section.
_IEEE33_ZONE_TO_BUS = {1: 6, 2: 13, 3: 20, 4: 27, 5: 33, 6: 25}


def _load_ieee33(config: dict) -> NetworkBundle:
    net = pn.case33bw()
    # pandapower's case33bw uses 1..33 bus indices, but the network bus
    # rows are 0..32. Build the maps explicitly.
    bus_id_to_pp_index = {int(b) + 1: int(b) for b in net.bus.index}
    zone_to_bus = dict(_IEEE33_ZONE_TO_BUS)
    base_load_mw = {
        1: 1.5, 2: 2.0, 3: 4.5, 4: 2.5, 5: 1.8, 6: 1.2,
    }
    _augment_pandapower_with_zones(
        net,
        zone_to_pp={z: bus_id_to_pp_index[b] for z, b in zone_to_bus.items()},
        base_load_mw_per_zone=base_load_mw,
    )
    # IEEE-33 has no pre-defined geo; we project radially around an
    # arbitrary center so the dashboard can show OSM tiles.
    import math
    center_lat, center_lon = 41.40, 2.17  # Barcelona (placeholder)
    n = len(net.bus)
    geo = []
    for i, bid_pp in enumerate(net.bus.index):
        ext = bid_pp + 1
        # spread radially
        angle = 2 * math.pi * i / max(n, 1)
        radius_deg = 0.012  # ~1.3 km
        lat = center_lat + radius_deg * math.sin(angle)
        lon = center_lon + radius_deg * math.cos(angle)
        geo.append({
            "bus_id": int(ext), "lat": lat, "lon": lon,
            "type": "B", "label": f"IEEE-33 bus {int(ext)}",
        })
    return NetworkBundle(
        source_id="builtin_ieee33",
        label="IEEE 33-bus radial (zones mapped onto 6 representative buses)",
        license="BSD-3-Clause (pandapower built-in)",
        pp_net=net,
        zone_to_bus=zone_to_bus,
        bus_id_to_pp_index=bus_id_to_pp_index,
        geo=geo,
        engine_supported=False,  # topology renders; engine swap pending
        notes="6 zones → buses 6/13/20/27/33/25 on the IEEE-33 backbone.",
    )


_CIGRE_LV_ZONE_TO_BUS = {1: 2, 2: 6, 3: 9, 4: 11, 5: 13, 6: 15}


def _load_cigre_lv(config: dict) -> NetworkBundle:
    net = pn.create_cigre_network_lv()
    bus_id_to_pp_index = {int(b) + 1: int(b) for b in net.bus.index}
    zone_to_bus = dict(_CIGRE_LV_ZONE_TO_BUS)
    base_load_mw = {1: 0.05, 2: 0.06, 3: 0.04, 4: 0.05, 5: 0.05, 6: 0.04}
    _augment_pandapower_with_zones(
        net,
        zone_to_pp={z: bus_id_to_pp_index.get(b, 0) for z, b in zone_to_bus.items()},
        base_load_mw_per_zone=base_load_mw,
    )
    import math
    center_lat, center_lon = 51.5074, -0.1278  # London (placeholder)
    n = len(net.bus)
    geo = []
    for i, bid_pp in enumerate(net.bus.index):
        ext = bid_pp + 1
        angle = 2 * math.pi * i / max(n, 1)
        radius_deg = 0.005
        lat = center_lat + radius_deg * math.sin(angle)
        lon = center_lon + radius_deg * math.cos(angle)
        geo.append({
            "bus_id": int(ext), "lat": lat, "lon": lon,
            "type": "B", "label": f"CIGRE-LV bus {int(ext)}",
        })
    return NetworkBundle(
        source_id="builtin_cigre_lv",
        label="CIGRE LV residential (zones mapped onto 6 representative LV buses)",
        license="BSD-3-Clause (pandapower built-in)",
        pp_net=net,
        zone_to_bus=zone_to_bus,
        bus_id_to_pp_index=bus_id_to_pp_index,
        geo=geo,
        engine_supported=False,  # topology renders; engine swap pending
        notes="LV residential demo. 6 zones → 6 selected LV buses.",
    )


def _load_pandapower_json(config: dict) -> NetworkBundle:
    """Load a user-supplied pandapower network from JSON.

    Required config keys (under `network.source_options`):
      - path                : path to the JSON file (project-rooted)
      - zone_to_bus         : {zone_id: external_bus_id} mapping
      - geo (optional)      : list of {bus_id, lat, lon, label?}
    """
    opts = (config.get("network") or {}).get("source_options") or {}
    path = opts.get("path")
    if not path:
        raise ValueError(
            "network.source = pandapower_json but source_options.path is missing"
        )
    full = resolve_path(path, project_root())
    net = pp.from_json(str(full))
    bus_id_to_pp_index = {int(b) + 1: int(b) for b in net.bus.index}
    zone_to_bus_raw = opts.get("zone_to_bus") or {}
    if not zone_to_bus_raw:
        raise ValueError(
            "network.source = pandapower_json but source_options.zone_to_bus "
            "is missing — supply {zone_id: bus_id} mapping (1..N zones)."
        )
    zone_to_bus = {int(k): int(v) for k, v in zone_to_bus_raw.items()}
    geo = opts.get("geo") or []
    return NetworkBundle(
        source_id="pandapower_json",
        label=opts.get("label", f"User network: {Path(full).name}"),
        license=opts.get("license", "user-provided"),
        pp_net=net,
        zone_to_bus=zone_to_bus,
        bus_id_to_pp_index=bus_id_to_pp_index,
        geo=geo,
        engine_supported=False,  # topology renders; engine swap pending
        notes=opts.get("notes", ""),
    )


_REGISTRY: dict[str, Callable[[dict], NetworkBundle]] = {
    "builtin_six_district": _load_six_district,
    "builtin_ieee33":       _load_ieee33,
    "builtin_cigre_lv":     _load_cigre_lv,
    "pandapower_json":      _load_pandapower_json,
}


def list_sources() -> list[dict]:
    """Cheap metadata — does NOT actually instantiate the pp networks.

    `engine_supported` reflects whether the engine can run on the source
    end-to-end (population, power flow, outages). The default network is
    the only one with full engine support today; the rest expose their
    pp_net to the dashboard but don't run the simulation through it.
    """
    return [
        {"id": "builtin_six_district",
         "label": "Sioux-Falls 6-district (project default)",
         "engine_supported": True, "kind": "builtin"},
        {"id": "builtin_ieee33",
         "label": "IEEE 33-bus radial (pandapower built-in, 6-zone overlay)",
         "engine_supported": False, "kind": "builtin",
         "note": "Topology renders correctly and a NetworkBundle exists. "
                 "Engine end-to-end run requires the master.py bundle "
                 "integration tracked under issue #N — set "
                 "`network.source: builtin_ieee33` in a scenario to opt in "
                 "once that ships."},
        {"id": "builtin_cigre_lv",
         "label": "CIGRE LV residential (pandapower built-in, 6-zone overlay)",
         "engine_supported": False, "kind": "builtin",
         "note": "Same as ieee33 — topology renders, engine run pending."},
        {"id": "pandapower_json",
         "label": "Custom pandapower JSON (user-supplied)",
         "engine_supported": False, "kind": "user",
         "note": "Set `network.source = pandapower_json` and supply "
                 "`network.source_options.path` + `zone_to_bus` in your "
                 "scenario. Topology renders; engine run pending."},
    ]


def load_network_bundle(config: dict) -> NetworkBundle:
    """Resolve the active network source and return a NetworkBundle.

    The fallback when `network.source` is unset is the legacy
    six-district behaviour — this keeps existing scenarios working.
    """
    source = (config.get("network") or {}).get("source", "builtin_six_district")
    fn = _REGISTRY.get(source)
    if fn is None:
        raise ValueError(
            f"unknown network.source '{source}'. Known sources: "
            f"{sorted(_REGISTRY)}"
        )
    return fn(config)
