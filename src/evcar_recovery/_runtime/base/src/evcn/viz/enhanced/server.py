"""FastAPI server for the live dashboard.

Endpoints
---------
GET  /                     - serves the SPA from `static/`
GET  /api/scenarios        - list available YAMLs
GET  /api/networks         - list known network presets
POST /api/run              - start a new run (body: {scenario, overrides?})
POST /api/run/{run_id}/stop
GET  /api/run/{run_id}/status
WS   /ws/live/{run_id}     - stream tick events of a running sim
GET  /api/replays          - list completed runs with ticks.jsonl
WS   /ws/replay/{run_dir}  - stream a finished run's ticks.jsonl
GET  /api/health
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import threading
import webbrowser
from pathlib import Path
from typing import Optional

from fastapi import (
    FastAPI, File, Form, HTTPException, Request, UploadFile,
    WebSocket, WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from evcn.viz.runner import RunManager
from evcn.viz.sweep_manager import SweepManager
from evcn.viz import network_adapters, population_validator

from . import case_maps
LOGGER = logging.getLogger(__name__)

from evcn.config import project_root
PROJECT_ROOT = project_root()
STATIC_DIR = Path(__file__).resolve().parent / "static"

from evcn import __version__ as _PACKAGE_VERSION
app = FastAPI(title="EVCN-Simulator Live Dashboard", version=_PACKAGE_VERSION)

# Module-level state. FastAPI's Depends() would be more idiomatic but
# we are running a single uvicorn worker for this app.
_manager: Optional[RunManager] = None


def get_manager() -> RunManager:
    global _manager
    if _manager is None:
        _manager = RunManager(project_root=PROJECT_ROOT)
    return _manager


_sweep_manager: Optional[SweepManager] = None


def get_sweep_manager() -> SweepManager:
    global _sweep_manager
    if _sweep_manager is None:
        _sweep_manager = SweepManager()
    return _sweep_manager


# ---- websocket fan-out: one bus per run_id ----
class WSBus:
    def __init__(self) -> None:
        self.subs: dict[str, set[WebSocket]] = {}
        self.lock = asyncio.Lock()

    async def add(self, run_id: str, ws: WebSocket) -> None:
        async with self.lock:
            self.subs.setdefault(run_id, set()).add(ws)

    async def remove(self, run_id: str, ws: WebSocket) -> None:
        async with self.lock:
            if run_id in self.subs:
                self.subs[run_id].discard(ws)
                if not self.subs[run_id]:
                    del self.subs[run_id]

    async def broadcast(self, run_id: str, payload: str) -> None:
        async with self.lock:
            members = list(self.subs.get(run_id, ()))
        for ws in members:
            try:
                await ws.send_text(payload)
            except Exception:
                pass

    def has(self, run_id: str) -> bool:
        return bool(self.subs.get(run_id))


bus = WSBus()


# ---- queue draining background task ----
async def _drain_queue_for_run(run_id: str) -> None:
    """Move events from the multiprocessing.Queue into the WS bus."""
    mgr = get_manager()
    handle = mgr.runs.get(run_id)
    if handle is None:
        return
    loop = asyncio.get_running_loop()
    while True:
        try:
            event = await loop.run_in_executor(None, handle.queue.get, True, 1.0)
        except Exception:
            # queue.get timeout -> check if process is done
            if handle.process is None or not handle.process.is_alive():
                break
            continue
        if event is None or event.get("type") == "_eof":
            break
        mgr.record(run_id, event)
        try:
            await bus.broadcast(run_id, json.dumps(event, default=str))
        except Exception as exc:
            LOGGER.warning("broadcast failed for %s: %s", run_id, exc)
    # final cleanup
    if handle.process is not None:
        handle.process.join(timeout=2)
    if handle.status not in ("finished", "error", "stopped"):
        handle.status = "finished"


# Canonical district curves are built from exported event/count tables.
@app.get("/api/district-metrics")
async def district_metrics(scope: str, day: int = 0, district: int = 0):
    from .district_metrics import metrics
    return metrics(PROJECT_ROOT, scope, day, district)

@app.get("/api/charging-positions")
async def charging_positions(scope: str, day: int = 1, hour: float = 12, district: int = 0):
    from .charging_positions import positions,load_events
    base=(PROJECT_ROOT/'data/results').resolve();p=(base/scope).resolve()
    if not p.is_relative_to(base)or not(p/'charging_events.csv').is_file():raise HTTPException(404,'Recorded events unavailable')
    from .recordings import describe
    record = describe(str(p), (p/'aggregated_metrics.csv').stat().st_mtime_ns)
    if not record['station_inventory_verified'] and record.get('station_position_policy') != 'verified_events_only':
        return {'case':record['case'], 'year':record['year'], 'day':day, 'hour':hour,
                'positions':[], 'located_events':0, 'unlocated_events':0,
                'method':'Historical station-inventory identity has not been verified for this map. Charging positions are withheld.'}
    _,cfg=load_events(str(p),(p/'charging_events.csv').stat().st_mtime_ns)
    nid='berlin_'+str(cfg.get('access_year','today'))if cfg.get('network',{}).get('source')=='berlin'else'default'
    if record.get('station_position_policy') == 'verified_events_only':
        from .vehicle_positions import positions as verified_positions
        data = verified_positions(PROJECT_ROOT,scope,day,hour,district,await network_road_graph(nid),await network_stations(nid),strict_station_match=True)
        return data
    return positions(PROJECT_ROOT,scope,day,hour,district,await network_road_graph(nid),await network_stations(nid))

@app.get("/api/vehicle-positions")
async def vehicle_positions(scope: str, day: int = 1, hour: float = 12, district: int = 0, max_agents: int = 2500):
    from .recordings import describe
    from .vehicle_positions import positions
    base = (PROJECT_ROOT / 'data/results').resolve()
    path = (base / scope).resolve()
    if not path.is_relative_to(base) or not (path / 'aggregated_metrics.csv').is_file():
        raise HTTPException(404, 'Select a completed simulation recording')
    if day < 1 or not 0 <= hour < 24:
        raise HTTPException(400, 'Day must be positive and hour in [0,24)')
    record = describe(str(path), (path / 'aggregated_metrics.csv').stat().st_mtime_ns)
    if not record['station_inventory_verified'] and record.get('station_position_policy') != 'verified_events_only':
        return {'case': record['case'], 'year': record['year'], 'day':day, 'hour':hour,
                'positions':[], 'state_counts':{}, 'displayed_agents':0, 'sampled_display':False,
                'unlocated_records':0, 'conflicting_agents':0, 'trajectory_available':False,
                'method':'Historical station-inventory identity remains unresolved. Vehicle positions are withheld for this recording; district curves remain available.'}
    network = 'berlin_' + str(record['year']) if record['case'] == 'berlin' else 'default'
    return positions(PROJECT_ROOT, scope, day, hour, district, await network_road_graph(network), await network_stations(network), max_agents, strict_station_match=record.get('station_position_policy') == 'verified_events_only')


@app.get("/api/saved-route")
async def saved_route(scope: str, route_id: str):
    from .recordings import describe
    from .vehicle_positions import _routes, display_point
    base=(PROJECT_ROOT/'data/results').resolve();path=(base/scope).resolve()
    if not path.is_relative_to(base) or not(path/'routes.jsonl').is_file():
        raise HTTPException(404,'This recording has no saved routes')
    route_path=path/'routes.jsonl'
    route=_routes(str(route_path),route_path.stat().st_mtime_ns).get(route_id)
    if route is None:raise HTTPException(404,'Saved route is unavailable')
    record=describe(str(path));network='berlin_'+str(record['year']) if record['case']=='berlin' else 'default'
    road=await network_road_graph(network)
    points=[display_point(point,route.get('coordinate_reference_system'),record['case'],road) for point in route.get('coordinates',[])]
    if not points or any(point is None for point in points):
        raise HTTPException(404,'Saved route coordinates cannot be displayed in this case')
    return {'case':record['case'],'route_id':route_id,'points':points,
            'connector_segments':route.get('connector_segments',[]),'method':route.get('method'),
            'note':'Saved simulated route. Dashed segments are explicit model access connectors, not mapped roads. Surrounding-area trips are retained beyond the Berlin boundary.'}


@app.get("/api/berlin-streets")
async def berlin_streets():
    return case_maps.street_graph()

# ---- HTTP endpoints ----
@app.get("/api/health")
async def health() -> dict:
    return {"ok": True, "version": app.version}


@app.get("/api/scenarios")
async def scenarios() -> list[dict]:
    items=json.loads((Path(__file__).parent/"scenarios.json").read_text())
    from evcn.config import load_config
    for path in sorted((PROJECT_ROOT/"config/scenarios/user").glob("*.yaml")):
        if path.name.startswith("._") or path.stem.startswith(("review_saved", "review_atomic", "qa_", "test_")):continue
        cfg=load_config(path);items.append({"id":path.stem,"label":path.stem.replace("_"," "),"case":"berlin"if cfg.get("network",{}).get("source")=="berlin"else"rbts","year":str(cfg.get("access_year","today")),"config":cfg})
    return items


@app.get("/api/networks")
async def networks() -> list[dict]:
    """List networks visible in the picker.

    Pulled from `evcn.network.network_source.list_sources()` so the engine
    and the dashboard agree on what's available. `engine_supported = True`
    means the engine can actually run a simulation on this topology.
    """
    return [
        {"id":"default","label":"RBTS","engine_supported":True},
        {"id":"berlin","label":"Berlin","engine_supported":True},
    ]


_NETWORK_ID_ALIASES = {
    "default":  "builtin_six_district",
    "ieee33":   "builtin_ieee33",
    "cigre_lv": "builtin_cigre_lv",
}


_AGENT_LOCATION_CACHE: dict[str, dict] = {}


def _compute_agent_locations(population_csv: Path) -> dict:
    """Aggregate per-node home/work/shop counts for an agent population.

    Reads the cache CSV (~35k rows) once and caches the aggregate so the
    dashboard's overlay can re-fetch cheaply. Cache is keyed by the
    file path so swapping populations forces a re-read.
    """
    key = str(population_csv.resolve())
    cached = _AGENT_LOCATION_CACHE.get(key)
    if cached is not None and cached.get("_mtime") == population_csv.stat().st_mtime:
        return cached
    import pandas as _pd
    df = _pd.read_csv(population_csv)
    n = len(df)

    def _agg(col):
        if col not in df.columns:
            return {}
        # drop NaN (e.g., work_node for unemployed agents)
        s = df[col].dropna().astype(int)
        return s.value_counts().to_dict()

    home = _agg("home_node")
    work = _agg("work_node")
    shop = _agg("shop_node")

    home_chg_by_node = {}
    if {"home_node", "has_home_charging"}.issubset(df.columns):
        for node, sub in df.groupby("home_node"):
            home_chg_by_node[int(node)] = int(sub["has_home_charging"].astype(bool).sum())
    work_chg_by_node = {}
    if {"work_node", "has_work_charging"}.issubset(df.columns):
        sub2 = df.dropna(subset=["work_node"])
        for node, ssub in sub2.groupby("work_node"):
            work_chg_by_node[int(node)] = int(ssub["has_work_charging"].astype(bool).sum())

    by_district = lambda col: (
        df[col].dropna().astype(int).value_counts().sort_index().to_dict()
        if col in df.columns else {}
    )

    out = {
        "n_agents": int(n),
        "node_counts": {
            "home": {int(k): int(v) for k, v in home.items()},
            "work": {int(k): int(v) for k, v in work.items()},
            "shop": {int(k): int(v) for k, v in shop.items()},
        },
        "home_charging_by_node": home_chg_by_node,
        "work_charging_by_node": work_chg_by_node,
        "max_per_node": {
            "home": max(home.values(), default=0),
            "work": max(work.values(), default=0),
            "shop": max(shop.values(), default=0),
        },
        "by_district": {
            "home": by_district("home_district"),
            "work": by_district("work_district"),
            "shop": by_district("shop_district"),
        },
        "_mtime": population_csv.stat().st_mtime,
    }
    _AGENT_LOCATION_CACHE[key] = out
    return out


@app.get("/api/networks/{network_id}/agent_locations")
async def network_agent_locations(network_id: str, population: str = "") -> dict:
    """Return per-node home / work / shop / charging counts for the
    selected population CSV.

    `population` is the file stem under `data/population_cache/`. Defaults
    to the first CSV found, which on a fresh checkout is
    `population_35k_seed42`.
    """
    if network_id.startswith("berlin"):
        return {**_compute_agent_locations(PROJECT_ROOT / "data/population_cache" / f"berlin_{case_maps.year(network_id)}_review5000.csv"), "points": case_maps.locations(network_id)}
    canonical = _NETWORK_ID_ALIASES.get(network_id, network_id)
    if canonical != "builtin_six_district" and network_id != "default":
        return {"n_agents": 0, "node_counts": {"home": {}, "work": {}, "shop": {}}}
    pop_dir = PROJECT_ROOT / "data" / "population_cache"
    target: Path | None = None
    if population:
        if "/" in population or ".." in population or population.startswith("._"):
            raise HTTPException(400, "invalid population name")
        cand = pop_dir / f"{population}.csv"
        if cand.exists():
            target = cand
    if target is None:
        candidate=pop_dir/"population_35k_seed42.csv"
        target=candidate if candidate.exists() else None
    if target is not None and target.name.startswith("berlin_"):
        raise HTTPException(400,"Choose an RBTS population for the RBTS map")
    if target is None:
        raise HTTPException(
            404,
            "no population cache found — run `make population` or upload "
            "a CSV via the Population tab.",
        )
    try:
        return _compute_agent_locations(target)
    except Exception as exc:
        raise HTTPException(500, f"agent-location aggregation failed: {exc}")


# Single uniform scale applied to ALL coordinates (raw - global_centroid)
# before rendering. The engine's network packs 6 districts into a tight
# ~0.2 × 0.3 unit area with shared border nodes between adjacent
# districts. The previous build used DIFFERENT scales for inter vs
# intra district, which pulled districts apart and turned shared-border
# connectors into long fake roads. One uniform scale preserves every
# real relationship (shared borders, real edge `length_km`, and the
# spatial arrangement) and only zooms the whole thing to readable size.
_NETWORK_VIZ_SCALE = 30.0


def _load_district_centers() -> dict[int, tuple[float, float]]:
    """Read the engine's district-centre coords from the cache. Used
    only as a hint for the topology endpoint's bus markers; the road
    graph endpoint computes its own viz positions per node."""
    csv_path = PROJECT_ROOT / "data" / "network_cache" / "district_centers.csv"
    if not csv_path.exists():
        for alt in PROJECT_ROOT.glob("data/network_cache*"):
            if (alt / "district_centers.csv").exists():
                csv_path = alt / "district_centers.csv"
                break
    if not csv_path.exists():
        return {}
    import csv as _csv
    centres: dict[int, tuple[float, float]] = {}
    with csv_path.open() as fh:
        for row in _csv.DictReader(fh):
            try:
                centres[int(row["district_id"])] = (
                    float(row["x"]), float(row["y"]),
                )
            except (KeyError, ValueError):
                continue
    return centres


def _global_centroid_and_scale():
    """Compute the cache's centroid (used as viz origin) along with the
    single uniform scale factor. Returns (cx, cy, scale)."""
    raw = _load_district_centers()
    if not raw:
        return (0.0, 0.0, _NETWORK_VIZ_SCALE)
    cx = sum(c[0] for c in raw.values()) / len(raw)
    cy = sum(c[1] for c in raw.values()) / len(raw)
    return (cx, cy, _NETWORK_VIZ_SCALE)


def _viz_district_layout() -> dict[int, tuple[float, float]]:
    """Macro positions for each district under the uniform scale —
    used to anchor the power-grid bus markers in the same frame as the
    road graph."""
    raw = _load_district_centers()
    if not raw:
        return {}
    cx, cy, scale = _global_centroid_and_scale()
    return {
        d: ((rx - cx) * scale, (ry - cy) * scale)
        for d, (rx, ry) in raw.items()
    }


@app.get("/api/networks/{network_id}/road_graph")
async def network_road_graph(network_id: str) -> dict:
    """Return the engine's actual *road* graph — the network agents drive
    on. Default: 123 nodes / 436 edges / 228 stations from the cached
    Sioux-Falls × 6-district build.

    Each node carries TWO coordinate pairs:
      * `x`, `y` (and `lat`, `lon`) — the engine's coordinates from
        `district_nodes.csv`, projected onto a Sioux-Falls bounding box.
        These are NOT used for visualization rendering on the default
        network because they collapse all 6 district replicas onto a
        small region. They remain in the payload for any consumer that
        wants the original spatial layout.
      * `viz_x`, `viz_y` — visualisation coordinates: each district is
        centred on its macro bus position, and intra-district structure
        is recovered by translating the raw coords (scaled by
        `_DISTRICT_VIZ_SCALE`). The dashboard renders against these.

    The engine's per-edge `length_km` is unchanged and remains the
    distance the simulator uses for travel-time, energy consumption,
    and BPR cost calculations.
    """
    if network_id.startswith("berlin"):
        return case_maps.road_graph(network_id)
    canonical = _NETWORK_ID_ALIASES.get(network_id, network_id)
    if canonical != "builtin_six_district" and network_id != "default":
        return {"nodes": [], "edges": [], "stations": [], "bounds": {}}

    cache_dir = PROJECT_ROOT / "data" / "network_cache"
    nodes_csv = cache_dir / "district_nodes.csv"
    links_csv = cache_dir / "district_links.csv"
    stations_csv = cache_dir / "district_stations.csv"
    if not nodes_csv.exists():
        raise HTTPException(
            404,
            "road graph cache not found — run `make population` (which "
            "builds the network as a side-effect) or "
            "`python scripts/build_network.py`.",
        )

    import csv as _csv

    def _read_rows(path):
        out = []
        if not path.exists():
            return out
        with path.open() as fh:
            for row in _csv.DictReader(fh):
                out.append(row)
        return out

    raw_nodes = _read_rows(nodes_csv)
    raw_links = _read_rows(links_csv)
    raw_stations = _read_rows(stations_csv)

    if not raw_nodes:
        return {"nodes": [], "edges": [], "stations": [], "bounds": {}}

    # Single uniform scale applied to (raw - global_centroid). Preserves
    # shared-border nodes (where two districts touch) at zero distance,
    # exactly as the engine builds them.
    # gridfix8 (check S43): the visualization origin (viz_cx, viz_cy: centroid of the district centres) and the
    # geographic projection origin (geo_cx, geo_cy below: centre of the raw node bounds) are separate variables. dev44 to
    # gridfix7 named both cx, cy; the closure below read them only when called, after the second assignment, so every
    # viz coordinate used the bounds centre instead of the documented district-centre centroid.
    viz_cx, viz_cy, scale = _global_centroid_and_scale()

    def _viz_xy(district: int, x: float, y: float) -> tuple[float, float]:
        return ((x - viz_cx) * scale, (y - viz_cy) * scale)

    # -- raw bounds, used for the (still-emitted) lat/lon projection
    xs = [float(r["x"]) for r in raw_nodes]
    ys = [float(r["y"]) for r in raw_nodes]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    span = max(x_max - x_min, y_max - y_min, 1e-6)
    DEG_PER_UNIT = 0.10 / span
    LAT_CENTER, LON_CENTER = 43.5410, -96.7320
    geo_cx = (x_min + x_max) / 2  # gridfix8 (check S43): geographic origin, not shared with _viz_xy
    geo_cy = (y_min + y_max) / 2

    def _to_geo(x, y):
        return (
            LAT_CENTER + (float(y) - geo_cy) * DEG_PER_UNIT,
            LON_CENTER + (float(x) - geo_cx) * DEG_PER_UNIT,
        )

    nodes = []
    pos_by_node = {}
    for r in raw_nodes:
        nid = int(r["node"])
        x = float(r["x"]); y = float(r["y"])
        district = int(r["district_id"])
        vx, vy = _viz_xy(district, x, y)
        lat, lon = _to_geo(x, y)
        pos_by_node[nid] = {"x": x, "y": y, "lat": lat, "lon": lon,
                             "viz_x": vx, "viz_y": vy, "district": district}
        nodes.append({
            "id": nid,
            "x": x, "y": y,
            "viz_x": vx, "viz_y": vy,
            "lat": lat, "lon": lon,
            "district_id": district,
            "district_type": r.get("district_type", ""),
            "is_station": str(r.get("is_station", "False")).lower() == "true",
            "is_district_center":
                str(r.get("is_district_center", "False")).lower() == "true",
            "num_chargers": int(r.get("num_chargers", 0) or 0),
        })

    edges = []
    for r in raw_links:
        a = int(r["init_node"]); b = int(r["term_node"])
        if a not in pos_by_node or b not in pos_by_node:
            continue
        edges.append({
            "from": a, "to": b,
            "length_km": float(r.get("length_km", 0.0) or 0.0),
            "is_interdistrict":
                str(r.get("is_interdistrict", "False")).lower() == "true",
            "district_id": int(r.get("district_id", 0) or 0),
            "speed_limit_kmh": float(r.get("speed_limit_kmh", 0.0) or 0.0),
        })

    stations = []
    for r in raw_stations:
        nid = int(r["node"])
        if nid in pos_by_node:
            p = pos_by_node[nid]
            lat, lon = p["lat"], p["lon"]
            vx, vy = p["viz_x"], p["viz_y"]
        else:
            x = float(r.get("x", 0.0)); y = float(r.get("y", 0.0))
            district = int(r["district_id"])
            lat, lon = _to_geo(x, y)
            vx, vy = _viz_xy(district, x, y)
        stations.append({
            "id": int(r["station_id"]),
            "node": nid,
            "district_id": int(r["district_id"]),
            "x": float(r.get("x", 0.0)),
            "y": float(r.get("y", 0.0)),
            "viz_x": vx, "viz_y": vy,
            "lat": lat, "lon": lon,
            "n_chargers": int(r.get("num_chargers", 1) or 1),
        })

    viz_xs = [n["viz_x"] for n in nodes]
    viz_ys = [n["viz_y"] for n in nodes]
    return {
        "nodes": nodes,
        "edges": edges,
        "stations": stations,
        "bounds": {
            "x_min": x_min, "x_max": x_max,
            "y_min": y_min, "y_max": y_max,
            "viz_x_min": min(viz_xs), "viz_x_max": max(viz_xs),
            "viz_y_min": min(viz_ys), "viz_y_max": max(viz_ys),
            "lat_min": min(n["lat"] for n in nodes),
            "lat_max": max(n["lat"] for n in nodes),
            "lon_min": min(n["lon"] for n in nodes),
            "lon_max": max(n["lon"] for n in nodes),
        },
        "summary": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "station_count": len(stations),
            "districts": sorted(set(n["district_id"] for n in nodes)),
        },
    }


@app.get("/api/networks/{network_id}/stations")
async def network_stations(network_id: str) -> list[dict]:
    """Actual locations and ports, with the core's configured power assignment."""
    if network_id.startswith("berlin"):
        return case_maps.stations(network_id)
    rg=await network_road_graph(network_id)
    rows=sorted(rg.get("stations",[]),key=lambda r:r["id"])
    if not rows:raise HTTPException(404,"Station inventory is unavailable")
    from evcn.simulation.master import _assign_station_power_classes
    from evcn.config import load_config
    cfg=load_config(PROJECT_ROOT/"config/charging.yaml")
    shares={int(k):float(v) for k,v in cfg["charging"]["public_dc_share_by_power_kw"].items()}
    powers=_assign_station_power_classes(len(rows),shares,42)
    return [{**r,"power_kw_max":power,"power_assignment":"Configured station power classes, seed 42"}for r,power in zip(rows,powers)]


def _materialized_dashboard_config(scenario: Optional[str]) -> Optional[dict]:
    """gridfix8 (check S43): base.yaml merged with the named scenario (the dashboard run's materialization,
    viz.runner.materialize_dashboard_config); None without a scenario (topology_default then reads base.yaml)."""
    if not scenario:
        return None
    from evcn.config import load_config
    from evcn.viz.runner import materialize_dashboard_config
    path = get_manager().resolve_scenario(scenario)
    if path is None:
        raise HTTPException(404, f"scenario not found: {scenario}")
    return materialize_dashboard_config(load_config(PROJECT_ROOT / "config" / "base.yaml"), load_config(path), None)


@app.get("/api/networks/{network_id}/topology")
async def network_topology(network_id: str, scenario: Optional[str] = None) -> dict:
    """Bus + line layout for the given network.

    For the default network, the abstract bus coordinates from
    `network_adapters.topology_default()` are augmented with the geo
    overlay in `data/networks/six_district_geo.json` (or the in-code
    fallback) so the dashboard can switch into OSM-tile mode.
    """
    if network_id.startswith("berlin"):
        return case_maps.topology(network_id)
    canonical = _NETWORK_ID_ALIASES.get(network_id, network_id)
    if canonical == "builtin_six_district":
        # gridfix8 (check S43): buses, loads, generators and every configured circuit come from the materialized
        # configuration (base.yaml, or base.yaml + ?scenario=<id>), not from a hard-coded table
        topo = network_adapters.topology_default(_materialized_dashboard_config(scenario))
        # Re-anchor each bus to the engine's actual district-centre
        # position (scaled for visual spread) so power buses, road
        # nodes, and agent layers all share one coordinate system.
        macro_layout = _viz_district_layout()
        for b in topo.get("buses", []):
            bid = int(b["id"])
            if bid in macro_layout:
                # gridfix8 (check S43): the dashboard frame position goes to x, y (as before) and viz_x, viz_y; the
                # configured layout position stays in config_x, config_y
                b["viz_x"], b["viz_y"] = macro_layout[bid]
                b["x"], b["y"] = macro_layout[bid]
        # Geo overlay (lat/lon) — kept so external consumers can read
        # them. `geographic: false` instructs the dashboard to use
        # abstract CRS rather than OSM tiles, since the Sioux-Falls
        # 6-district topology has no real-world georeferencing.
        from evcn.network.network_source import _DEFAULT_GEO
        geo_path = PROJECT_ROOT / "data" / "networks" / "six_district_geo.json"
        if geo_path.exists():
            try:
                geo = json.loads(geo_path.read_text())
            except Exception:
                geo = list(_DEFAULT_GEO)
        else:
            geo = list(_DEFAULT_GEO)
        geo_by_bus = {int(g["bus_id"]): g for g in geo}
        for b in topo.get("buses", []):
            g = geo_by_bus.get(int(b["id"]))
            if g:
                b["lat"] = float(g["lat"])
                b["lon"] = float(g["lon"])
                b["label"] = g.get("label", b.get("label", f"bus {b['id']}"))
        topo["engine_supported"] = True
        topo["geographic"] = False
        return topo
    # Non-default sources go through the bundle (which already returns geo).
    try:
        from evcn.network.network_source import load_network_bundle
        bundle = load_network_bundle({"network": {"source": canonical}})
        return bundle.to_topology_dict()
    except KeyError:
        pass
    except Exception as exc:
        LOGGER.warning("bundle topology fetch failed for %s: %s", canonical, exc)
    # Fallback: the original lightweight adapter
    try:
        return network_adapters.get(canonical if canonical in network_adapters.REGISTRY else network_id)
    except KeyError:
        raise HTTPException(404, f"unknown network: {network_id}")
    except Exception as exc:
        raise HTTPException(500, f"failed to load network: {exc}")



def full_berlin_population(year: str) -> Path | None:
    """Find an installed full case input without reducing the requested sample."""
    import os
    configured = os.environ.get('EVCN_BERLIN_DATA_ROOT')
    roots = [Path(configured)] if configured else []
    roots.extend([PROJECT_ROOT / 'data/berlin_populations',
                  PROJECT_ROOT.parent.parent / 'berlin_repair',
                  PROJECT_ROOT.parent.parent.parent / 'iteration2_20260909/berlin_repair'])
    for root in roots:
        path = root / ('full_' + year) / 'population_corrected.csv'
        if path.is_file():
            return path.resolve()
    return None


def prepare_case_overrides(scenario, overrides):
    from evcn.config import load_config
    path=get_manager().resolve_scenario(scenario)
    if path is None:raise HTTPException(404,"Select an available scenario")
    cfg=load_config(path)
    # UI fields are nested mappings; API callers may also supply dotted paths.
    expanded={}
    for key,value in overrides.items():
        current=expanded
        parts=key.split(".")
        for part in parts[:-1]:
            current=current.setdefault(part,{})
        if isinstance(value,dict) and isinstance(current.get(parts[-1]),dict):
            current[parts[-1]]={**current[parts[-1]],**value}
        else:
            current[parts[-1]]=value
    overrides=expanded
    sim=overrides.get("simulation",{})
    if sim.get("execution_mode","chronological") != "chronological":
        raise HTTPException(400,"New dashboard runs use chronological execution. Historical recordings retain their original mode.")
    if sim.get("grid_coupling","interval_average") != "interval_average":
        raise HTTPException(400,"New dashboard runs use interval_average grid coupling. Event-level AC remains a separate bounded reference configuration.")
    def check_runtime_options(mapping):
        for key,value in mapping.items():
            if isinstance(value,dict):
                check_runtime_options(value)
            elif any(part in key.lower() for part in ["resume_from_checkpoint","hot_swap","checkpoint_dir"]) and value:
                raise HTTPException(400,"Legacy checkpoint resume and hot-swap are not supported by the shared chronological runtime.")
            elif "workers_within" in key.lower() and int(value)>1:
                raise HTTPException(400,"Chronological execution uses one shared event runtime; chunked within-run workers are unsupported.")
    check_runtime_options(overrides)
    overrides={**overrides,"simulation":{**sim,"execution_mode":"chronological","grid_coupling":"interval_average"}}
    if cfg.get("network",{}).get("source") == "berlin" and int(overrides.get("population_sample_size",cfg.get("population_sample_size",200))) > 5000 and "population_cache" not in overrides:
        year=str(cfg.get("access_year","today"));full=full_berlin_population(year)
        if full is None:raise HTTPException(400,"Full corrected Berlin input is not installed. Set EVCN_BERLIN_DATA_ROOT to the folder containing full_today, full_2030 and full_2040. The 5,000-row pool will not be substituted.")
        maximum={"today":65719,"2030":168595,"2040":860261}[year]
        if int(overrides["population_sample_size"])>maximum:raise HTTPException(400,f"This horizon contains {maximum:,} valid EV records")
        overrides={**overrides,"population_cache":str(full)}
    if "population_cache" in overrides:
        import pandas as pd
        path=Path(overrides["population_cache"]);path=path if path.is_absolute()else PROJECT_ROOT/path
        if not path.is_file():raise HTTPException(400,"Selected population file is unavailable")
        header=pd.read_csv(path,nrows=0).columns
        is_berlin="daily_plan_json"in header
        if is_berlin!=(cfg.get("network",{}).get("source")=="berlin"):
            raise HTTPException(400,"Population and network case must match; Berlin requires recorded activity plans")
    return overrides

_PREVIEW_ONLY_NETWORKS = {
    "ieee33", "cigre_lv",
    "builtin_ieee33", "builtin_cigre_lv", "pandapower_json",
}


@app.post("/api/run")
async def start_run(req: Request) -> dict:
    body = await req.json()
    scenario = str(body.get("scenario", "")).strip()
    overrides = body.get("overrides") or {}
    overrides = prepare_case_overrides(scenario, overrides)
    network = str(body.get("network", "default")).strip() or "default"
    if not scenario:
        raise HTTPException(400, "scenario required")
    if network in _PREVIEW_ONLY_NETWORKS:
        raise HTTPException(
            400,
            f"network '{network}' is map-preview only — the engine cannot run "
            "a simulation on it. Pick the default network, or see docs/networks.md "
            "for the full-swap roadmap.",
        )
    mgr = get_manager()
    # pre-flight: validation that surfaces as a 400 instead of an engine crash
    try:
        precheck = mgr.preflight(scenario_id=scenario, overrides=overrides)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if not precheck.get("ok", False):
        raise HTTPException(400, "; ".join(precheck.get("errors", [])))
    if precheck.get("warnings"):
        # warnings are returned to the client but don't block the run
        pass
    try:
        h = mgr.start(scenario_id=scenario, overrides=overrides)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except RuntimeError as exc:
        raise HTTPException(429, str(exc))
    asyncio.create_task(_drain_queue_for_run(h.run_id))
    return {
        "run_id": h.run_id, "scenario_id": h.scenario_id, "status": h.status,
        "warnings": precheck.get("warnings", []),
        "results_scope": h.results_scope,
    }


@app.post("/api/run/preflight")
async def preflight(req: Request) -> dict:
    """Run pre-flight checks without starting a simulation.

    Returns ok/errors/warnings. Lets the frontend show issues before the user
    clicks Start. No side-effects.
    """
    body = await req.json()
    scenario = str(body.get("scenario", "")).strip()
    overrides = body.get("overrides") or {}
    overrides = prepare_case_overrides(scenario, overrides)
    if not scenario:
        raise HTTPException(400, "scenario required")
    try:
        return get_manager().preflight(scenario_id=scenario, overrides=overrides)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        # validation error — return as 200 with ok=False so the UI can render it
        return {"ok": False, "errors": [str(exc)], "warnings": []}


@app.post("/api/run/{run_id}/stop")
async def stop_run(run_id: str) -> dict:
    ok = get_manager().stop(run_id)
    if not ok:
        raise HTTPException(404, "no such run")
    return {"run_id": run_id, "status": "stopped"}


@app.get("/api/run/{run_id}/status")
async def run_status(run_id: str) -> dict:
    s = get_manager().status(run_id)
    if s is None:
        raise HTTPException(404, "no such run")
    return s


@app.get("/api/run/{scope:path}/diagnostics")
async def run_diagnostics(scope: str) -> dict:
    """Read a finished run's outputs and surface health checks.

    `scope` is the relative path under `data/results/`, e.g.
    `quickstart/<run_id>` or just `quickstart` (most-recent run for that
    scenario). Returns:
      * energy_balance — residual; should be ≈0
      * voltage — observed minimum and any violations
      * events — deferred / stranded counts
      * lines — peak loading
      * issues[] — human-readable warnings to surface in the UI
      * outputs[] — list of CSVs available for download / inspection
    """
    results_root = (PROJECT_ROOT / "data" / "results").resolve()
    target = (results_root / scope).resolve()
    if not target.is_relative_to(results_root):
        raise HTTPException(400, "invalid path (outside results dir)")
    if not target.exists():
        # try sub-runs of this scenario, pick most recent
        if (results_root / scope).is_dir():
            sub = sorted([p for p in (results_root / scope).iterdir() if p.is_dir()],
                         key=lambda p: p.stat().st_mtime, reverse=True)
            if sub:
                target = sub[0]
        if not target.exists():
            raise HTTPException(404, f"run not found: {scope}")
    if not target.is_dir():
        raise HTTPException(400, "run path is not a directory")

    issues: list[str] = []
    diag: dict = {"path": str(target.relative_to(results_root))}

    # 1) run_metadata.json — engine summary (if present)
    rm = target / "run_metadata.json"
    if rm.exists():
        try:
            diag["metadata"] = json.loads(rm.read_text())
        except Exception:
            issues.append("run_metadata.json present but unparseable")

    # 2) energy_balance_per_bin.csv — residual should be ≈ 0
    eb = target / "energy_balance_per_bin.csv"
    if eb.exists():
        try:
            import pandas as _pd
            df = _pd.read_csv(eb)
            col = (
                "residual_kwh" if "residual_kwh" in df.columns
                else "residual" if "residual" in df.columns
                else None
            )
            if col is not None:
                resid = df[col].abs().max()
                ok = bool(resid < 1e-3)
                diag["energy_balance"] = {
                    "max_abs_residual_kwh": float(resid),
                    "ok": ok,
                }
                if not ok:
                    issues.append(
                        f"Energy balance residual {resid:.2e} kWh exceeds 1e-3 "
                        "tolerance — possible bug in charge accounting."
                    )
        except Exception as exc:
            issues.append(f"could not read energy balance: {exc}")
    else:
        diag["energy_balance"] = {"max_abs_residual_kwh": None, "ok": None}
        issues.append("energy_balance_per_bin.csv missing")

    # 3) line_loading.csv — peak loading_percent
    ll = target / "line_loading.csv"
    if ll.exists():
        try:
            import pandas as _pd
            df = _pd.read_csv(ll)
            if "loading_percent" in df.columns:
                peak = float(df["loading_percent"].max())
                diag["lines"] = {
                    "peak_loading_percent": peak,
                    "ok": peak < 120.0,
                }
                if peak >= 120:
                    issues.append(
                        f"Line loading peaked at {peak:.1f}% — relays would have "
                        "tripped at 120% (check relay_state policy)."
                    )
        except Exception as exc:
            issues.append(f"could not read line loading: {exc}")

    # 4) system_time_series.csv — voltages
    sts = target / "system_time_series.csv"
    if sts.exists():
        try:
            import pandas as _pd
            df = _pd.read_csv(sts)
            for cand in ("min_vm_pu", "system_min_vm_pu"):
                if cand in df.columns:
                    vmin = float(df[cand].min())
                    diag["voltage"] = {
                        "min_vm_pu_observed": vmin,
                        "ok": vmin >= 0.85,
                    }
                    if vmin < 0.85:
                        issues.append(
                            f"Min nodal voltage dropped to {vmin:.3f} pu — "
                            "below the 0.85 floor; results may be unreliable."
                        )
                    break
        except Exception as exc:
            issues.append(f"could not read system time series: {exc}")

    # 5) deferred / stranded events
    for kind in ("deferred", "stranded"):
        f = target / f"{kind}_events.csv"
        if f.exists():
            try:
                import pandas as _pd
                df = _pd.read_csv(f)
                diag[f"n_{kind}"] = int(len(df))
            except Exception:
                diag[f"n_{kind}"] = None
        else:
            diag[f"n_{kind}"] = None

    # 6) outputs list (for the UI to surface as download links)
    outputs = []
    for p in sorted(target.iterdir()):
        if p.is_file() and p.suffix in (".csv", ".json", ".jsonl"):
            outputs.append({
                "name": p.name,
                "size_bytes": p.stat().st_size,
                "rel_path": str(p.relative_to(results_root)),
            })
    diag["outputs"] = outputs
    diag["issues"] = issues
    diag["overall_ok"] = (
        len(issues) == 0
        and (diag.get("energy_balance", {}).get("ok") is not False)
        and (diag.get("voltage", {}).get("ok") is not False)
    )
    return diag


@app.get("/api/run/{scope:path}/csv")
async def run_csv(scope: str, name: str, max_rows: int = 5000) -> dict:
    """Parse one of a run's CSV outputs and return columns + rows for
    client-side plotting. Cap on rows keeps the browser responsive on
    multi-MB files (e.g. station_queue_history can be ~10 MB).
    """
    results_root = (PROJECT_ROOT / "data" / "results").resolve()
    if "/" in name or ".." in name:
        raise HTTPException(400, "invalid file name")
    # Allow scope to refer to a scenario directory (auto-pick most recent run)
    target_dir = (results_root / scope).resolve()
    if not target_dir.is_relative_to(results_root):
        raise HTTPException(400, "invalid path")
    if not target_dir.exists():
        raise HTTPException(404, f"run not found: {scope}")
    if not target_dir.is_dir():
        raise HTTPException(400, "scope is not a directory")
    target = (target_dir / name).resolve()
    if not target.is_relative_to(results_root):
        raise HTTPException(400, "invalid path")
    if not target.exists():
        # try to pick most recent sub-run that has the file
        for sub in sorted(target_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if sub.is_dir() and (sub / name).exists():
                target = sub / name
                break
    if not target.exists():
        raise HTTPException(404, "file not found")
    if target.suffix.lower() not in (".csv",):
        raise HTTPException(400, "only CSV supported here; use /file for raw download")
    import pandas as _pd
    try:
        df = _pd.read_csv(target, nrows=max_rows + 1)
    except Exception as exc:
        raise HTTPException(500, f"failed to parse CSV: {exc}")
    truncated = len(df) > max_rows
    if truncated:
        df = df.iloc[:max_rows]
    # NaN -> None so JSON survives
    df = df.where(_pd.notnull(df), None)
    return {
        "name": name,
        "columns": list(df.columns),
        "rows": df.to_dict(orient="records"),
        "n_rows": int(len(df)),
        "truncated": truncated,
    }


@app.get("/api/run/{scope:path}/file")
async def run_file(scope: str, name: str) -> Response:
    """Stream a single output CSV/JSON for the given run. Used by the
    dashboard's "View this metric" picker."""
    results_root = (PROJECT_ROOT / "data" / "results").resolve()
    if "/" in name or ".." in name:
        raise HTTPException(400, "invalid file name")
    target_dir = (results_root / scope).resolve()
    if not target_dir.is_relative_to(results_root):
        raise HTTPException(400, "invalid path")
    target = (target_dir / name).resolve()
    if not target.is_relative_to(results_root):
        raise HTTPException(400, "invalid path")
    if not target.exists() or not target.is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(str(target))


@app.get("/api/replays")
async def replays() -> list[dict]:
    from .recordings import catalog
    return catalog(PROJECT_ROOT)


# ------------------------------------------------------------------
# Save-as scenario
# ------------------------------------------------------------------

import re as _re  # local alias to avoid polluting top-level imports
_SAFE_NAME = _re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_\-]{0,63}$")


@app.post("/api/scenarios")
async def create_scenario(req: Request) -> dict:
    """Create a new scenario YAML by deep-merging the chosen base scenario
    with `overrides` and writing the result to config/scenarios/{name}.yaml.
    """
    import yaml as _yaml  # local; pyyaml is a project dep
    body = await req.json()
    name = str(body.get("name", "")).strip()
    base_id = str(body.get("base", "")).strip()
    overrides = body.get("overrides") or {}
    if not name:
        raise HTTPException(400, "name is required")
    if not _SAFE_NAME.match(name):
        raise HTTPException(
            400,
            "name must match [A-Za-z0-9][A-Za-z0-9_-]{0,63} (no slashes/spaces/dots)",
        )
    if not base_id:
        raise HTTPException(400, "base scenario id is required")
    mgr = get_manager()
    base_path = mgr.resolve_scenario(base_id)
    if base_path is None:
        raise HTTPException(404, f"base scenario not found: {base_id}")

    from evcn.config import load_config, merge_dicts
    base_cfg = load_config(base_path)
    merged = dict(base_cfg)
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = merge_dicts(merged[k], v)
        else:
            merged[k] = v
    merged["scenario_id"] = name

    target = PROJECT_ROOT / "config" / "scenarios" / "user" / f"{name}.yaml"
    if target.exists():
        raise HTTPException(409, f"scenario {name} already exists")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".yaml.tmp")
    temporary.write_text(
        "# Saved by /api/scenarios. Edit freely; the dashboard "
        "re-discovers files in this directory.\n"
        + _yaml.safe_dump(merged, sort_keys=False)
    )
    temporary.replace(target)
    return {"ok": True, "id": name, "path": str(target)}


# ------------------------------------------------------------------
# Sweep
# ------------------------------------------------------------------


@app.post("/api/sweep")
async def start_sweep(req: Request) -> dict:
    body = await req.json()
    scenario = str(body.get("scenario", "")).strip()
    key = str(body.get("key", "")).strip()
    values = body.get("values") or []
    base_overrides = prepare_case_overrides(scenario, body.get("base_overrides") or {})
    if not scenario:
        raise HTTPException(400, "scenario required")
    if not key:
        raise HTTPException(400, "key required (dotted path, e.g. simulation.num_days)")
    if not isinstance(values, list) or not values:
        raise HTTPException(400, "values must be a non-empty list")

    for value in values:
        checked=prepare_case_overrides(scenario,{**base_overrides,key:value})
        if key == "population_sample_size" and "population_cache" in checked:
            base_overrides["population_cache"]=checked["population_cache"]
    if key.startswith("network.") or key == "access_year":
        raise HTTPException(400,"Choose the case and horizon before launching a sweep; vary a parameter within that case.")
    mgr = get_manager()
    if mgr.resolve_scenario(scenario) is None:
        raise HTTPException(404, f"scenario not found: {scenario}")
    sm = get_sweep_manager()
    handle = sm.start(
        scenario_id=scenario, key=key, values=values, base_overrides=base_overrides,
    )
    asyncio.create_task(sm.execute(handle, run_manager=mgr))
    # also drain the (per-run) queues as they fire — the sweep coroutine
    # spawns runs sequentially, so we attach a single drainer that polls
    # the manager and starts a per-run drainer when a new run_id appears.
    asyncio.create_task(_drain_sweep_queues(handle.sweep_id))
    return handle.to_dict()


async def _drain_sweep_queues(sweep_id: str) -> None:
    sm = get_sweep_manager()
    seen: set[str] = set()
    while True:
        h = sm.sweeps.get(sweep_id)
        if h is None:
            return
        for r in h.runs:
            if r.run_id and r.run_id not in seen:
                seen.add(r.run_id)
                asyncio.create_task(_drain_queue_for_run(r.run_id))
        if h.status in ("finished", "stopped"):
            return
        await asyncio.sleep(1.0)


@app.get("/api/sweeps")
async def list_sweeps() -> list[dict]:
    return get_sweep_manager().list()


@app.get("/api/sweep/{sweep_id}")
async def sweep_status(sweep_id: str) -> dict:
    s = get_sweep_manager().get(sweep_id)
    if s is None:
        raise HTTPException(404, "no such sweep")
    return s


@app.post("/api/sweep/{sweep_id}/stop")
async def stop_sweep(sweep_id: str) -> dict:
    ok = get_sweep_manager().cancel(sweep_id)
    if not ok:
        raise HTTPException(404, "no such sweep")
    return {"ok": True, "sweep_id": sweep_id}


# ------------------------------------------------------------------
# Population upload + validation
# ------------------------------------------------------------------


_POP_ROW_COUNT_CACHE: dict[str, tuple[float, int]] = {}


def _csv_row_count(path: Path) -> int | None:
    """Cheap header-aware row count for a CSV. Cached by mtime."""
    try:
        key = str(path.resolve())
        mtime = path.stat().st_mtime
        cached = _POP_ROW_COUNT_CACHE.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        with path.open("rb") as fh:
            n = sum(1 for _ in fh) - 1   # subtract header
        _POP_ROW_COUNT_CACHE[key] = (mtime, max(0, n))
        return max(0, n)
    except Exception:
        return None


@app.get("/api/population")
async def list_populations() -> list[dict]:
    pop_dir = PROJECT_ROOT / "data" / "population_cache"
    out = []
    if pop_dir.exists():
        for p in sorted(pop_dir.glob("*.csv")):
            if p.name.startswith("._"):
                continue
            import csv
            with p.open()as fh:header=next(csv.reader(fh))
            is_berlin="daily_plan_json"in header
            pop_year="2040"if"2040"in p.stem else"2030"if"2030"in p.stem else"today"
            out.append({
                "case":"berlin"if is_berlin else"rbts","year":pop_year,
                "name": p.stem,
                "path": str(p.relative_to(PROJECT_ROOT)),
                "size_bytes": p.stat().st_size,
                "n_rows": _csv_row_count(p),
            })
    return out


@app.get("/api/population/example.csv")
async def population_example_csv() -> Response:
    df = population_validator.example_dataframe(20)
    csv = df.to_csv(index=False)
    return Response(
        csv, media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="population_example.csv"'},
    )


@app.get("/api/population/schema")
async def population_schema() -> dict:
    return {
        "required_columns": population_validator.REQUIRED_COLUMNS,
        "optional_columns": population_validator.OPTIONAL_COLUMNS,
        "allowed_occupations": sorted(population_validator.ALLOWED_OCCUPATIONS),
        "allowed_vehicle_classes": sorted(population_validator.ALLOWED_VEHICLE_CLASSES),
        "ranges": {
            "initial_soc": [0, 100],
            "battery_capacity_kwh": "(0, 250]",
            "energy_consumption_kwh_100km": "(0, 60]",
            "max_charge_power_dc_kw": [0, 400],
            "max_charge_power_ac_kw": [0, 50],
        },
        "default_districts": [1, 2, 3, 4, 5, 6],
    }


@app.post("/api/population/validate")
async def population_validate(file: UploadFile = File(...)) -> dict:
    import pandas as _pd
    import io as _io
    raw = await file.read()
    try:
        df = _pd.read_csv(_io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(400, f"failed to parse CSV: {exc}")
    res = population_validator.validate(df, allowed_districts=[1, 2, 3, 4, 5, 6])
    return res.as_dict()


@app.post("/api/population/generate")
async def population_generate(req: Request) -> dict:
    """Generate a fresh population CSV from dashboard parameters.

    Body fields (all optional except `name`):
      name                     str     filename stem (CSV saved to data/population_cache/)
      num_agents               int     total agent count
      seed                     int     RNG seed (default 42)
      occupation_distribution  dict    {full-time, part-time, unemployed} → share
      vehicle_class_distribution dict  {small, medium, large} → share
      home_district_shares     dict    {zone_id → share}
      home_access_by_district  dict    {zone_id → home-charging access share}
      work_access_by_district  dict    {zone_id → work-charging access share}

    Defaults are read from `config/population.yaml`; any field provided
    overrides that. Unknown extra keys are ignored.
    """
    body = await req.json()
    name = str(body.get("name", "")).strip()
    if not name or not _SAFE_NAME.match(name):
        raise HTTPException(400, "name must match [A-Za-z0-9][A-Za-z0-9_-]{0,63}")

    target_dir = PROJECT_ROOT / "data" / "population_cache"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{name}.csv"
    if target.exists():
        raise HTTPException(409, f"population {name} already exists")

    # Load default population config + apply overrides
    from evcn.config import load_config
    pop_cfg_path = PROJECT_ROOT / "config" / "population.yaml"
    if not pop_cfg_path.exists():
        raise HTTPException(500, "config/population.yaml missing")
    base = load_config(pop_cfg_path)
    cfg = dict(base.get("population", {}))

    def _norm_dict(raw):
        try:
            return {str(k): float(v) for k, v in (raw or {}).items()}
        except Exception:
            return None

    if body.get("num_agents") is not None:
        try:
            cfg["num_agents"] = int(body["num_agents"])
        except Exception:
            raise HTTPException(400, "num_agents must be an integer")
    if cfg.get("num_agents", 0) <= 0:
        raise HTTPException(400, "num_agents must be positive")

    seed = int(body.get("seed", 42))

    for k in ("occupation_distribution", "vehicle_class_distribution"):
        if k in body and body[k] is not None:
            d = _norm_dict(body[k])
            if d is None:
                raise HTTPException(400, f"{k} must be a {{label: float}} dict")
            total = sum(d.values()) or 1.0
            d = {kk: vv / total for kk, vv in d.items()}
            cfg[k] = d

    if "home_district_shares" in body and body["home_district_shares"] is not None:
        d = _norm_dict(body["home_district_shares"])
        if d is None:
            raise HTTPException(400, "home_district_shares must be {zone: share}")
        total = sum(d.values()) or 1.0
        cfg["home_district_shares"] = {k: v / total for k, v in d.items()}

    for key in ("home_access_by_district", "work_access_by_district"):
        if key in body and body[key] is not None:
            d = _norm_dict(body[key])
            if d is None:
                raise HTTPException(400, f"{key} must be {{zone: share}}")
            cfg[key] = d

    # Build / load the road graph the generator needs
    from evcn.config import load_config as _lc
    base_cfg = _lc(PROJECT_ROOT / "config" / "base.yaml")
    from evcn.network.build_network import build_or_load_district_network
    try:
        graph, _dl, _nd, _ld, _sd, _summary = build_or_load_district_network(
            config=base_cfg,
            cache_dir=PROJECT_ROOT / "data" / "network_cache",
            force_rebuild=False,
        )
    except Exception as exc:
        raise HTTPException(500, f"failed to load road graph: {exc}")

    from evcn.agents.population import generate_population
    try:
        df, metadata = generate_population(
            population_config={"population": cfg},
            graph=graph,
            seed=seed,
        )
    except Exception as exc:
        raise HTTPException(400, f"generation failed: {exc}")
    df.to_csv(target, index=False)

    # Drop the cache so /api/networks/.../agent_locations re-reads.
    _AGENT_LOCATION_CACHE.pop(str(target.resolve()), None)

    summary = {
        "n_agents": int(len(df)),
        "occupation_mix": (
            df["occupation"].value_counts(normalize=True).round(3).to_dict()
            if "occupation" in df.columns else {}
        ),
        "home_district_share": (
            df["home_district"].value_counts(normalize=True).round(3).sort_index().to_dict()
            if "home_district" in df.columns else {}
        ),
        "has_home_charging": (
            float(round(df["has_home_charging"].astype(bool).mean(), 3))
            if "has_home_charging" in df.columns else None
        ),
        "has_work_charging": (
            float(round(df["has_work_charging"].astype(bool).mean(), 3))
            if "has_work_charging" in df.columns else None
        ),
    }
    return {
        "ok": True,
        "name": name,
        "path": str(target.relative_to(PROJECT_ROOT)),
        "summary": summary,
    }


@app.post("/api/population/upload")
async def population_upload(
    file: UploadFile = File(...),
    name: str = Form(...),
    case: str = Form("rbts"),
    year: str = Form("today"),
) -> dict:
    import pandas as _pd
    import io as _io
    name = name.strip()
    if not _SAFE_NAME.match(name):
        raise HTTPException(400, "name must match [A-Za-z0-9][A-Za-z0-9_-]{0,63}")
    raw = await file.read()
    try:
        df = _pd.read_csv(_io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(400, f"failed to parse CSV: {exc}")
    res = population_validator.validate(df, allowed_districts=list(range(1,59)) if case=="berlin" else list(range(1,7)))
    if case=="berlin" and not {"daily_plan_json","home_x","home_y"}.issubset(df.columns):raise HTTPException(400,"Berlin inputs require recorded activity plans and home coordinates")
    if case=="berlin" and year not in name:raise HTTPException(400,"Include the selected horizon (today,2030,2040) in the Berlin population name")
    if not res.ok:
        return {"ok": False, **res.as_dict()}
    target_dir = PROJECT_ROOT / "data" / "population_cache"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{name}.csv"
    if target.exists():
        raise HTTPException(409, f"population {name} already exists")
    df.to_csv(target, index=False)
    return {
        "ok": True,
        "name": name,
        "path": str(target.relative_to(PROJECT_ROOT)),
        **res.as_dict(),
    }


# ---- websockets ----
@app.websocket("/ws/live/{run_id}")
async def ws_live(ws: WebSocket, run_id: str) -> None:
    await ws.accept()
    mgr = get_manager()
    handle = mgr.runs.get(run_id)
    if handle is None:
        await ws.send_text(json.dumps({"type": "error", "error": "no such run"}))
        await ws.close()
        return
    await bus.add(run_id, ws)
    try:
        # replay history so a late subscriber catches up
        for evt in list(handle.history):
            await ws.send_text(json.dumps(evt, default=str))
        while True:
            # we don't expect client messages; just keep the socket alive
            try:
                await asyncio.wait_for(ws.receive_text(), timeout=30.0)
            except asyncio.TimeoutError:
                if handle.status in ("finished", "error", "stopped") and not bus.has(run_id):
                    break
                continue
            except WebSocketDisconnect:
                break
    finally:
        await bus.remove(run_id, ws)


@app.websocket("/ws/replay/{run_dir:path}")
async def ws_replay(ws: WebSocket, run_dir: str) -> None:
    await ws.accept()
    # resolve run_dir under data/results (defense-in-depth: no path traversal)
    results_root = (PROJECT_ROOT / "data" / "results").resolve()
    target = (results_root / run_dir).resolve()
    if not target.is_relative_to(results_root):
        await ws.send_text(json.dumps({"type": "error", "error": "invalid path"}))
        await ws.close()
        return
    ticks_file = (target / "ticks.jsonl").resolve()
    if not ticks_file.is_relative_to(results_root):
        await ws.send_text(json.dumps({"type": "error", "error": "invalid path"}))
        await ws.close()
        return
    if not ticks_file.exists():
        await ws.send_text(json.dumps({"type": "error", "error": "ticks.jsonl not found"}))
        await ws.close()
        return
    try:
        with ticks_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                await ws.send_text(line)
                await asyncio.sleep(0.0)  # cooperative yield
        await ws.send_text(json.dumps({"type": "_replay_eof"}))
    except WebSocketDisconnect:
        return


# ---- static + index ----
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        return JSONResponse({"error": "frontend not built"}, status_code=500)
    return FileResponse(idx)


# ---- CLI ----
def main() -> int:
    parser = argparse.ArgumentParser(description="EVCN-Simulator live dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8785)
    parser.add_argument("--scenario", default=None,
                        help="Scenario id to auto-start when the page loads")
    parser.add_argument("--replay", default=None,
                        help="Path under data/results/ to auto-replay")
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    import uvicorn

    required_assets=[STATIC_DIR/"vendor/leaflet/leaflet.js",STATIC_DIR/"vendor/leaflet/leaflet.css",STATIC_DIR/"vendor/plotly/plotly-basic.min.js"]
    missing=[str(p.relative_to(STATIC_DIR)) for p in required_assets if not p.is_file()]
    if missing:
        raise RuntimeError("Bundled dashboard assets are missing: "+", ".join(missing)+". Restore them from the review source archive; startup does not download assets.")

    if args.scenario:
        # The frontend reads ?scenario=... and auto-starts.
        url = f"http://{args.host}:{args.port}/?scenario={args.scenario}"
    elif args.replay:
        url = f"http://{args.host}:{args.port}/?replay={args.replay}"
    else:
        url = f"http://{args.host}:{args.port}/"

    if args.open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    # Long-lived WebSocket settings: ping every 20 s and accept up to 60 s of
    # silence before closing. The frontend wrapper reconnects automatically on
    # close, but generous pings keep the live view smooth across short network
    # blips and computer sleep.
    uvicorn.run(
        app,
        host=args.host, port=args.port,
        log_level=args.log_level,
        reload=False,
        ws_ping_interval=20.0,
        ws_ping_timeout=60.0,
        timeout_keep_alive=30,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
