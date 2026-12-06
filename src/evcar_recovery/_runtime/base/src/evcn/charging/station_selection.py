from __future__ import annotations

import hashlib
import itertools
import logging
import math
from bisect import bisect_right
import pickle
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from weakref import WeakKeyDictionary

import networkx as nx

from evcn.config import load_config, project_root, resolve_path

LOGGER = logging.getLogger(__name__)

def _selection_config() -> dict:
    # gridfix8 (check S48): the run's effective queuing rules (config/queuing.yaml merged with the scenario's
    # queuing block, evcn.config_effective); dev44 to gridfix7 read the engine file through an unkeyed process cache, so
    # a scenario queuing block (e.g. outage_k_shortest_paths) was recorded but ignored
    from evcn import config_effective as _cfg_eff
    return _cfg_eff.block("queuing")

_STATION_PATH_CACHE: dict | None = None
_STATION_PATH_CACHE_FINGERPRINT: str | None = None
_STATIC_GRAPH_HASHES = WeakKeyDictionary()

def _uncached_graph_hasher(graph: nx.DiGraph):
    """Return the existing topology/weight hash before the station-set suffix."""
    h = hashlib.sha256()
    for node in sorted(graph.nodes):
        h.update(f"n:{node}:{graph.nodes[node].get('district', '')}\n".encode())
    for init_node, term_node, data in sorted(graph.edges(data=True), key=lambda e: (e[0], e[1])):
        travel_h = float(data.get("free_flow_time_h", 0.0))
        length_km = float(data.get("length_km", 0.0))
        h.update(f"e:{init_node}-{term_node}:{travel_h:.6f}:{length_km:.6f}\n".encode())
    return h


@contextmanager
def static_station_path_graph(graph: nx.DiGraph):
    """Reuse the graph hash during a run that keeps transport paths unchanged.

    Grid outages filter eligible stations; they do not edit road topology or
    free-flow path weights. The caller must honour that static-road contract.
    An exit check rejects a run that violates it. Outside this explicit scope,
    ordinary callers still hash the current graph on every cache lookup.
    """
    previous = _STATIC_GRAPH_HASHES.get(graph)
    pinned = previous if previous is not None else _uncached_graph_hasher(graph)
    _STATIC_GRAPH_HASHES[graph] = pinned
    try:
        yield
        if _uncached_graph_hasher(graph).digest() != pinned.digest():
            raise RuntimeError("Transport graph changed inside a static station-path run")
    finally:
        if previous is None:
            _STATIC_GRAPH_HASHES.pop(graph, None)
        else:
            _STATIC_GRAPH_HASHES[graph] = previous


_GF18_MEMO: dict = {}  # gridfix18: results of pure functions of the pinned (static) graph, keyed by the pin's identity


def _gf18_memo(pinned, key, compute):
    """gridfix18: memo of a pure function of the pinned graph (static_station_path_graph) and hashable arguments. The pin
    object is stored with the value, so a reused id() of a released pin never matches."""
    full = (id(pinned),) + key
    hit = _GF18_MEMO.get(full)
    if hit is not None and hit[0] is pinned:
        return hit[1]
    if len(_GF18_MEMO) > 4096:
        _GF18_MEMO.clear()
    value = compute()
    _GF18_MEMO[full] = (pinned, value)
    return value


def _graph_fingerprint(graph: nx.DiGraph, station_nodes) -> str:
    """Hash the graph topology, path weights, districts, and unique station nodes."""
    pinned = _STATIC_GRAPH_HASHES.get(graph)

    def compute():
        h = pinned.copy() if pinned is not None else _uncached_graph_hasher(graph)
        for station_node in sorted({int(x) for x in station_nodes}):
            h.update(f"s:{station_node}\n".encode())
        return h.hexdigest()
    if pinned is None:
        return compute()
    # gridfix18: inside a static run the digest depends only on the pin and the station set (memoised; same value)
    return _gf18_memo(pinned, ("fingerprint", tuple(station_nodes)), compute)

def _path_cache_path() -> Path:
    return Path(resolve_path("data/station_path_cache/cache.pkl", project_root()))

def build_station_path_cache(graph: nx.DiGraph, station_nodes: list[int], k: int = 5) -> dict:
    """Build top-K station path candidates for every road node.

    Runtime outage station selection only filters by reachability, outage
    districts, allowed districts, and live queue state. The path list itself is
    static for a given graph + station set, so caching removes the repeated
    Yen-shortest-path enumeration from every agent decision.
    """
    if graph.graph.get("case_id") == "berlin":
        unique_stations = sorted({int(x) for x in station_nodes})
        cache = {}
        for origin in graph.nodes:
            _, paths = nx.single_source_dijkstra(graph, int(origin), weight="free_flow_time_h")
            rows = []
            for node in unique_stations:
                if node in paths:
                    travel_h, distance_km = _path_metrics(graph, paths[node])
                    rows.append((node, int(graph.nodes[node]["district"]), float(travel_h), float(distance_km)))
            cache[int(origin)] = rows
        return {"fingerprint": _graph_fingerprint(graph, unique_stations), "k": int(k), "path_mode": "best_time_path_per_station", "cache": cache}
    unique_stations = sorted({int(x) for x in station_nodes})
    LOGGER.info(
        "Building station-path cache for %d nodes x %d unique stations x K=%d",
        graph.number_of_nodes(),
        len(unique_stations),
        k,
    )
    station_districts = {
        int(station_node): int(graph.nodes[station_node].get("district", -1))
        for station_node in unique_stations
    }
    cache: dict[int, list[tuple[int, int, float, float]]] = {}
    for origin in graph.nodes:
        per_origin: list[tuple[int, int, float, float]] = []
        for station_node in unique_stations:
            try:
                for path in itertools.islice(
                    nx.shortest_simple_paths(
                        graph,
                        int(origin),
                        int(station_node),
                        weight="free_flow_time_h",
                    ),
                    int(k),
                ):
                    travel_time_h, distance_km = _path_metrics(graph, path)
                    per_origin.append(
                        (
                            int(station_node),
                            int(station_districts[int(station_node)]),
                            float(travel_time_h),
                            float(distance_km),
                        )
                    )
            except (nx.NetworkXNoPath, StopIteration):
                continue
        per_origin.sort(key=lambda item: (item[2], item[0]))
        cache[int(origin)] = per_origin
    return {
        "fingerprint": _graph_fingerprint(graph, unique_stations),
        "k": int(k),
        "cache": cache,
    }

def _save_cache(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)

# gridfix8 (check S44): the path cache fallbacks are explicit. A stored cache that cannot be read (truncated, corrupt or
# written by another library version: OSError, EOFError, pickle.UnpicklingError, AttributeError, ImportError,
# ValueError) is rebuilt from the graph (identical candidates by construction) and counted; a cache that cannot be
# saved is used from memory and counted; every other exception is a programming or data fault and propagates (dev44 to
# gridfix7 caught every exception and switched to a live search, silently). The counts are written to
# config_provenance.json (station_path_cache_events). GF8_SILENT_FALLBACKS = True (legacy switch
# decision_fallbacks_silent, set by master) restores the old broad handlers.
GF8_SILENT_FALLBACKS = False
PATH_CACHE_EVENTS: dict = {"load_failed_rebuilt": 0, "save_failed_used_in_memory": 0}
_CACHE_READ_ERRORS = (OSError, EOFError, pickle.UnpicklingError, AttributeError, ImportError, ValueError)


def _load_cache(path: Path) -> dict | None:
    if not path.exists():
        return None
    if GF8_SILENT_FALLBACKS:
        try:
            with path.open("rb") as handle:
                return pickle.load(handle)
        except Exception as exc:
            LOGGER.warning("station-path cache failed to load: %s", exc)
            return None
    try:
        with path.open("rb") as handle:
            return pickle.load(handle)
    except _CACHE_READ_ERRORS as exc:
        PATH_CACHE_EVENTS["load_failed_rebuilt"] += 1
        LOGGER.warning("station-path cache %s could not be read (%s: %s); rebuilt from the graph", path, type(exc).__name__, exc)
        return None

def get_or_build_path_cache(graph: nx.DiGraph, station_nodes: list[int], k: int = 5) -> dict:
    """Return a valid path cache, preferring the prebuilt on-disk pickle."""
    global _STATION_PATH_CACHE, _STATION_PATH_CACHE_FINGERPRINT
    fingerprint = _graph_fingerprint(graph, station_nodes)
    if (
        _STATION_PATH_CACHE is not None
        and _STATION_PATH_CACHE_FINGERPRINT == fingerprint
        and int(_STATION_PATH_CACHE.get("k", 0)) >= int(k)
    ):
        return _STATION_PATH_CACHE

    path = _path_cache_path().with_name(f"{fingerprint}.pkl")
    on_disk = _load_cache(path)
    if (
        on_disk is not None
        and on_disk.get("fingerprint") == fingerprint
        and int(on_disk.get("k", 0)) >= int(k)
    ):
        LOGGER.info("station-path cache hit (fingerprint=%s)", fingerprint[:12])
        _prepare_candidate_indexes(on_disk)
        _STATION_PATH_CACHE = on_disk
        _STATION_PATH_CACHE_FINGERPRINT = fingerprint
        return on_disk

    LOGGER.info(
        "station-path cache miss (fingerprint=%s on-disk=%s) - rebuilding",
        fingerprint[:12],
        (on_disk or {}).get("fingerprint", "none")[:12] if on_disk else "none",
    )
    payload = build_station_path_cache(graph, station_nodes, k=int(k))
    if GF8_SILENT_FALLBACKS:
        _save_cache(payload, path)
    else:
        try:
            _save_cache(payload, path)
        except OSError as exc:  # gridfix8 (S44): a read-only or full disk; the payload is used from memory, counted
            PATH_CACHE_EVENTS["save_failed_used_in_memory"] += 1
            LOGGER.warning("station-path cache %s could not be saved (%s); used from memory", path, exc)
    _prepare_candidate_indexes(payload)
    _STATION_PATH_CACHE = payload
    _STATION_PATH_CACHE_FINGERPRINT = fingerprint
    return payload

def _prepare_candidate_indexes(payload: dict) -> None:
    """Freeze runtime path rows; the persisted path-cache bytes stay unchanged.

    These rows are static graph results, not live station availability or queue
    choices. Mutable/ad-hoc payloads retain the reference scan unless explicitly
    prepared. Replacing an origin's rows also returns that origin to the scan.
    """
    rows_by_origin = {
        origin: tuple(tuple(row) for row in rows)
        for origin, rows in payload.get("cache", {}).items()
    }
    payload["cache"] = rows_by_origin
    payload["_immutable_candidate_rows"] = dict(rows_by_origin)
    payload["_candidate_prefix_indexes"] = {}


def _build_candidate_prefix_index(rows: tuple) -> tuple | None:
    """Index the exact minimum (time, distance, source order) within a radius.

    Each station/district group stores only distance thresholds at which its
    best admissible route changes. Source order resolves equal numeric values,
    including signed zero, exactly as the reference's strict-less-than update.
    Nonfinite or nonnumeric rows retain the reference implementation.
    """
    groups = {}
    try:
        for ordinal, (node, district, travel, distance) in enumerate(rows):
            node, district = int(node), int(district)
            travel, distance = float(travel), float(distance)
            if not math.isfinite(travel) or not math.isfinite(distance):
                return None
            groups.setdefault((node, district), []).append((distance, travel, ordinal))
    except (TypeError, ValueError, OverflowError):
        return None
    index = []
    for (node, district), values in groups.items():
        values.sort(key=lambda value: value[0])
        thresholds, prefix_best = [], []
        best = None
        for distance, travel, ordinal in values:
            candidate = (travel, distance, ordinal)
            if best is None or candidate < best:
                best = candidate
                thresholds.append(distance)
                prefix_best.append((node, travel, distance, ordinal))
        index.append((node, district, tuple(thresholds), tuple(prefix_best)))
    return tuple(index)


# gridfix23 (D): the route the car drives. The cache holds up to K free flow time paths per (origin, station) (Yen,
# sorted by time). gridfix22 and earlier admitted a station through any of them whose length fitted the radius and
# ranked it on that path's time, but the car then drives the registry's fastest route (RouteRegistry.metrics; gridfix7
# S25 RouteConsistentDistance): when the fastest route was longer than the radius, a station admitted on a slower,
# shorter alternative was out of range on the route actually driven (the outage access strandings of gridfix22).
# Now reachability and ranking use only the fastest path of each station, the route the car drives. Counted per run in
# GF23_ROUTE_EVENTS (selections; choices the K-path rule would have made differently), written to config_provenance.json.
GF23_ROUTE_EVENTS: dict = {"selections": 0, "kpath_choice_differs": 0}


def _gf23_fastest_rows(cache_payload: dict, current_node: int) -> tuple:
    """gridfix23 (D): the fastest cached path of each station from current_node, as (travel_h, distance_km, node, district),
    sorted by (travel, distance, node). The fastest is the minimum (travel, distance, source order) of the station's rows
    (Yen's first path). Memoised per origin for a prepared (immutable) payload."""
    origin = int(current_node)
    rows = cache_payload.get("cache", {}).get(origin)
    if not rows:
        return ()
    immutable = cache_payload.get("_immutable_candidate_rows", {}).get(origin)
    memo = cache_payload.setdefault("_gf23_fastest", {}) if rows is immutable else None
    if memo is not None and origin in memo:
        return memo[origin]
    best: dict = {}
    for ordinal, (node, district, travel, distance) in enumerate(rows):
        key = (float(travel), float(distance), ordinal)
        cur = best.get(int(node))
        if cur is None or key < cur[0]:
            best[int(node)] = (key, int(district))
    out = tuple(sorted(((k[0], k[1], n, d) for n, (k, d) in best.items()), key=lambda r: (r[0], r[1], r[2])))
    if memo is not None:
        memo[origin] = out
    return out


def _candidates_from_cache(
    cache_payload: dict,
    current_node: int,
    outage_districts: set[int],
    allowed_station_nodes: set[int],
    maximum_distance_km: float,
    k_paths: int,
    best_only: bool = False,
) -> list[tuple[int, float, float]]:
    """gridfix23 (D): the stations whose fastest path (the route the car drives) is within maximum_distance_km, as
    (node, travel_h, distance_km) of that path, sorted by (travel, distance, node); best_only returns the first only."""
    try:
        radius = float(maximum_distance_km)
    except (TypeError, ValueError, OverflowError):
        return []
    out = []
    for travel, distance, node, district in _gf23_fastest_rows(cache_payload, current_node):
        if node not in allowed_station_nodes or district in outage_districts or not (distance <= radius):
            continue
        out.append((node, travel, distance))
        if best_only:
            break
    return out


def _gf22_candidates_from_cache(
    cache_payload: dict,
    current_node: int,
    outage_districts: set[int],
    allowed_station_nodes: set[int],
    maximum_distance_km: float,
    k_paths: int,
    best_only: bool = False,
) -> list[tuple[int, float, float]]:
    """gridfix22 and earlier (any cached path within the radius). gridfix23: used only to count the selections it
    would have made differently (GF23_ROUTE_EVENTS); no decision reads it.
    gridfix18: best_only=True returns only the first element of the sorted list (the minimum of the same key), as a
    one-element list; the caller that reads only that element skips the sort."""
    origin = int(current_node)
    rows = cache_payload.get("cache", {}).get(origin)
    if not rows:
        return []
    immutable_rows = cache_payload.get("_immutable_candidate_rows", {}).get(origin)
    try:
        finite_radius = math.isfinite(float(maximum_distance_km))
    except (TypeError, ValueError, OverflowError):
        finite_radius = False
    if rows is not immutable_rows or not finite_radius:
        return _candidates_from_cache_scan(
            cache_payload, current_node, outage_districts, allowed_station_nodes,
            maximum_distance_km, k_paths, best_only=best_only,
        )
    indexes = cache_payload["_candidate_prefix_indexes"]
    if origin not in indexes:
        indexes[origin] = _build_candidate_prefix_index(rows)
    index = indexes[origin]
    if index is None:
        return _candidates_from_cache_scan(
            cache_payload, current_node, outage_districts, allowed_station_nodes,
            maximum_distance_km, k_paths, best_only=best_only,
        )
    radius = float(maximum_distance_km)
    if best_only:
        # gridfix18: the result is the minimum by (travel, distance, node) of the prefix entries whose threshold is within
        # the radius (each group's chosen entry is its minimum among those). The entries of an origin are kept sorted by
        # that key, so the first admissible one is the answer (the same tuple the sorted list starts with).
        orders = cache_payload.setdefault("_gf18_best_order", {})
        order = orders.get(origin)
        if order is None:
            order = orders[origin] = sorted(
                (travel, distance, node, district, threshold)
                for node, district, thresholds, prefix_best in index
                for threshold, (_n, travel, distance, _o) in zip(thresholds, prefix_best))
        for travel, distance, node, district, threshold in order:
            if threshold <= radius and node in allowed_station_nodes and district not in outage_districts:
                return [(node, travel, distance)]
        return []
    best_by_station = {}
    for node, district, thresholds, prefix_best in index:
        if node not in allowed_station_nodes or district in outage_districts:
            continue
        position = bisect_right(thresholds, radius) - 1
        if position < 0:
            continue
        candidate = prefix_best[position]
        current = best_by_station.get(node)
        if current is None or candidate[1:] < current[1:]:
            best_by_station[node] = candidate
    # k_paths is intentionally not applied here: the existing caller takes its
    # top-K only after all reachable stations have been considered.
    if best_only:  # gridfix18: sorted(...)[0] without the sort (keys are unique: one candidate per station)
        return [min((candidate[:3] for candidate in best_by_station.values()), key=lambda item: (item[1], item[2], item[0]))] if best_by_station else []
    return sorted(
        (candidate[:3] for candidate in best_by_station.values()),
        key=lambda item: (item[1], item[2], item[0]),
    )


def _candidates_from_cache_scan(
    cache_payload: dict,
    current_node: int,
    outage_districts: set[int],
    allowed_station_nodes: set[int],
    maximum_distance_km: float,
    k_paths: int,
    best_only: bool = False,
) -> list[tuple[int, float, float]]:
    rows = cache_payload.get("cache", {}).get(int(current_node))
    if not rows:
        return []
    best_by_station: dict[int, tuple[int, float, float]] = {}
    for station_node, station_district, travel_time_h, distance_km in rows:
        station_node = int(station_node)
        if station_node not in allowed_station_nodes:
            continue
        if int(station_district) in outage_districts:
            continue
        if float(distance_km) > float(maximum_distance_km):
            continue
        candidate = (station_node, float(travel_time_h), float(distance_km))
        current = best_by_station.get(station_node)
        if current is None or (candidate[1], candidate[2]) < (current[1], current[2]):
            best_by_station[station_node] = candidate
    if best_only and all(math.isfinite(c[1]) and math.isfinite(c[2]) for c in best_by_station.values()):
        # gridfix18: sorted(...)[0] without the sort (finite keys only; NaN keys keep the sort)
        return [min(best_by_station.values(), key=lambda item: (item[1], item[2], item[0]))] if best_by_station else []
    return sorted(best_by_station.values(), key=lambda item: (item[1], item[2], item[0]))

def select_station_normal(
    agent: dict,
    current_node: int,
    graph: nx.DiGraph,
    station_queues: dict,
    saturation_aware: bool = False,
    excluded_nodes: set[int] | None = None,
    allowed_districts: set[int] | None = None,
    current_state_only: bool = True,
) -> int | None:
    station_nodes = list(station_queues.keys()) if station_queues else graph.graph.get("station_nodes", [])
    if excluded_nodes:
        station_nodes = [n for n in station_nodes if int(n) not in excluded_nodes]
    # restrict to "districts the agent already knows" — home / work / shop
    # only when the scenario opts in. Models the realistic "I only think about
    # chargers in places where I already go" behaviour.
    _pin18 = _STATIC_GRAPH_HASHES.get(graph)
    if allowed_districts is not None and len(allowed_districts) > 0:
        _f18 = lambda: [n for n in station_nodes if int(graph.nodes[n].get("district", -1)) in allowed_districts]
        station_nodes = (list(_gf18_memo(_pin18, ("allowed", tuple(station_nodes), frozenset(allowed_districts)), _f18))
                         if _pin18 is not None else _f18())  # gridfix18: memoised in a static run (same list)

    selection_cfg = _selection_config()
    reachable_candidates: list[tuple[int, float, float]] = []
    if bool(selection_cfg.get("use_path_cache", True)):
        all_stations = list(station_queues.keys()) if station_queues else graph.graph.get("station_nodes", [])
        cache_k = max(int(selection_cfg.get("path_cache_k", 1)), 1)
        if GF8_SILENT_FALLBACKS:
            try:
                cache_payload = get_or_build_path_cache(graph, all_stations, k=cache_k)
            except Exception as exc:
                LOGGER.warning("normal path cache unavailable, falling back to live search: %s", exc)
                cache_payload = None
        else:
            cache_payload = get_or_build_path_cache(graph, all_stations, k=cache_k)  # gridfix8 (S44): faults propagate
        if cache_payload is not None:
            # Normal search needs only the fastest path per station. The cached
            # K-path table is still useful because it avoids scanning the graph
            # for every agent/station decision.
            _gf23_allowed = (_gf18_memo(_pin18, ("node_set", tuple(station_nodes)), lambda: frozenset(int(n) for n in station_nodes))
                             if _pin18 is not None else {int(station_node) for station_node in station_nodes})
            _gf23_radius = _reachable_distance_km(agent)
            reachable_candidates = _candidates_from_cache(
                cache_payload=cache_payload,
                current_node=int(current_node),
                outage_districts=set(),
                allowed_station_nodes=_gf23_allowed,
                maximum_distance_km=_gf23_radius,
                k_paths=1,
                best_only=not saturation_aware,
            )
            if not saturation_aware:  # gridfix23 (D): count the choices the K-path rule would have made differently
                _old = _gf22_candidates_from_cache(cache_payload, int(current_node), set(), _gf23_allowed, _gf23_radius, 1,
                                                   best_only=True)
                GF23_ROUTE_EVENTS["selections"] += 1
                if (_old[0][0] if _old else None) != (reachable_candidates[0][0] if reachable_candidates else None):
                    GF23_ROUTE_EVENTS["kpath_choice_differs"] += 1

    if not reachable_candidates:
        reachable_candidates = _reachable_station_candidates(
            agent=agent,
            current_node=current_node,
            graph=graph,
            station_nodes=station_nodes,
        )
    if not reachable_candidates:
        return None
    # Saturation-aware ranking retained for explicitly non-physical legacy
    # callers. Physical access uses nearest reachable and physical-arrival
    # FCFS: no en-route knowledge, claim, predicted entitlement or booking.
    if saturation_aware:
        def _rank_key(item):
            station_node, travel_h, _ = item
            queue = station_queues.get(station_node)
            if queue is None:
                return (0.0, 0.0, travel_h)
            if current_state_only:
                # A driver/app may observe current compatible-point occupancy,
                # but not the remote physical line or exact future releases.
                # Chronological queues expose ``current_active_count``.  Older
                # non-chronological adapters expose only a combined
                # ``current_queue_length``; cap that fallback at the number of
                # positions so waiting cars never become remotely visible.
                active = max(
                    int(getattr(queue, "current_active_count", 0)),
                    min(int(queue.num_chargers), int(queue.current_queue_length)),
                )
                live_occupancy = float(active) / max(1.0, float(queue.num_chargers))
                return (live_occupancy, 0.0, travel_h)
            live_occupancy = float(queue.current_queue_length) / max(1.0, float(queue.num_chargers))
            wait_p = float(queue.waiting_probability())
            return (live_occupancy, wait_p, travel_h)
        return min(reachable_candidates, key=_rank_key)[0]
    return min(reachable_candidates, key=lambda item: item[1])[0]

def select_station_outage(
    agent: dict,
    current_node: int,
    graph: nx.DiGraph,
    station_queues: dict,
    outage_districts: set[int],
    saturation_aware: bool = True,
    excluded_nodes: set[int] | None = None,
    allowed_districts: set[int] | None = None,
    current_state_only: bool = True,
) -> int | None:
    selection_cfg = _selection_config()
    k_paths = int(selection_cfg["outage_k_shortest_paths"])
    station_nodes = [
        station_node
        for station_node in (list(station_queues.keys()) if station_queues else graph.graph.get("station_nodes", []))
        if int(graph.nodes[station_node]["district"]) not in outage_districts
    ]
    if excluded_nodes:
        station_nodes = [n for n in station_nodes if int(n) not in excluded_nodes]
    if allowed_districts is not None and len(allowed_districts) > 0:
        station_nodes = [n for n in station_nodes if int(graph.nodes[n].get("district", -1)) in allowed_districts]

    use_cache = bool(selection_cfg.get("use_path_cache", True))
    cache_k = max(int(selection_cfg.get("path_cache_k", k_paths)), k_paths)
    if use_cache:
        all_stations = list(station_queues.keys()) if station_queues else graph.graph.get("station_nodes", [])
        if GF8_SILENT_FALLBACKS:
            try:
                cache_payload = get_or_build_path_cache(graph, all_stations, k=cache_k)
            except Exception as exc:
                LOGGER.warning("path cache unavailable, falling back to live search: %s", exc)
                cache_payload = None
        else:
            cache_payload = get_or_build_path_cache(graph, all_stations, k=cache_k)  # gridfix8 (S44): faults propagate
        if cache_payload is not None:
            reachable_candidates = _candidates_from_cache(
                cache_payload=cache_payload,
                current_node=int(current_node),
                outage_districts={int(district_id) for district_id in outage_districts},
                allowed_station_nodes={int(station_node) for station_node in station_nodes},
                maximum_distance_km=_reachable_distance_km(agent),
                k_paths=k_paths,
            )
            # gridfix23 (D): count the choices the K-path rule (gridfix22) would have made differently
            _old = _gf22_candidates_from_cache(cache_payload, int(current_node), {int(d) for d in outage_districts},
                                               {int(n) for n in station_nodes}, _reachable_distance_km(agent), k_paths)
            _old_choice = (_rank_outage_top_k(_old[:k_paths], station_queues=station_queues, selection_cfg=selection_cfg,
                                              saturation_aware=saturation_aware,
                                              current_state_only=current_state_only) if _old else None)
            GF23_ROUTE_EVENTS["selections"] += 1
            if not reachable_candidates:
                if _old_choice is not None:
                    GF23_ROUTE_EVENTS["kpath_choice_differs"] += 1
                return None
            top_k = reachable_candidates[:k_paths]
            _choice = _rank_outage_top_k(
                top_k,
                station_queues=station_queues,
                selection_cfg=selection_cfg,
                saturation_aware=saturation_aware,
                current_state_only=current_state_only,
            )
            if _choice != _old_choice:
                GF23_ROUTE_EVENTS["kpath_choice_differs"] += 1
            return _choice

    reachable_candidates = _reachable_station_candidates(
        agent=agent,
        current_node=current_node,
        graph=graph,
        station_nodes=station_nodes,
        use_yen_paths=True,
    )
    if not reachable_candidates:
        return None
    top_k = sorted(reachable_candidates, key=lambda item: (item[1], item[0]))[:k_paths]
    return _rank_outage_top_k(
        top_k,
        station_queues=station_queues,
        selection_cfg=selection_cfg,
        saturation_aware=saturation_aware,
        current_state_only=current_state_only,
    )

def reachable_station_nodes_by_travel_time(
    agent: dict,
    current_node: int,
    graph: nx.DiGraph,
    station_queues: dict,
    outage_districts: set[int] | None = None,
    excluded_nodes: set[int] | None = None,
    allowed_districts: set[int] | None = None,
) -> list[tuple[int, float, float]]:
    """V16 (point 1, station_selection.choice_rule = 'nearest_with_free_charger').

    Every reachable station node, as (node, travel_h, distance_km) sorted by (travel time, distance, node), with exactly
    the filters and the travel time measure of select_station_normal (no outage) and select_station_outage (outage):
    the same candidate station list, outage districts, excluded nodes, allowed (known) districts, reachability radius
    and fastest cached path. It does not rank, does not read occupancy and does not touch the GF23 diagnostic counters.
    The first element is the node today's selector returns in normal operation."""
    selection_cfg = _selection_config()
    outage = {int(d) for d in (outage_districts or ())}
    station_nodes = list(station_queues.keys()) if station_queues else graph.graph.get("station_nodes", [])
    if outage:
        station_nodes = [n for n in station_nodes if int(graph.nodes[n]["district"]) not in outage]
    if excluded_nodes:
        station_nodes = [n for n in station_nodes if int(n) not in excluded_nodes]
    if allowed_districts is not None and len(allowed_districts) > 0:
        station_nodes = [n for n in station_nodes if int(graph.nodes[n].get("district", -1)) in allowed_districts]
    if bool(selection_cfg.get("use_path_cache", True)):
        all_stations = list(station_queues.keys()) if station_queues else graph.graph.get("station_nodes", [])
        if outage:
            k_paths = int(selection_cfg["outage_k_shortest_paths"])
            cache_k = max(int(selection_cfg.get("path_cache_k", k_paths)), k_paths)
        else:
            cache_k = max(int(selection_cfg.get("path_cache_k", 1)), 1)
        if GF8_SILENT_FALLBACKS:
            try:
                cache_payload = get_or_build_path_cache(graph, all_stations, k=cache_k)
            except Exception as exc:
                LOGGER.warning("path cache unavailable, falling back to live search: %s", exc)
                cache_payload = None
        else:
            cache_payload = get_or_build_path_cache(graph, all_stations, k=cache_k)
        if cache_payload is not None:
            candidates = _candidates_from_cache(
                cache_payload=cache_payload,
                current_node=int(current_node),
                outage_districts=outage,
                allowed_station_nodes={int(n) for n in station_nodes},
                maximum_distance_km=_reachable_distance_km(agent),
                k_paths=1,
            )
            if candidates or outage:
                # select_station_outage returns no station when the cache finds none; select_station_normal then
                # tries the live search below
                return list(candidates)
    return _reachable_station_candidates(
        agent=agent,
        current_node=current_node,
        graph=graph,
        station_nodes=station_nodes,
        use_yen_paths=bool(outage),
    )


def _rank_outage_top_k(
    top_k: list[tuple[int, float, float]],
    station_queues: dict,
    selection_cfg: dict,
    saturation_aware: bool,
    current_state_only: bool = True,
) -> int | None:
    ranked = []
    for station_node, travel_time_h, _distance_km in top_k:
        queue = station_queues.get(station_node)
        waiting_probability = queue.waiting_probability() if queue is not None else 0.0
        if queue is None:
            live_occupancy = 0.0
        elif current_state_only:
            active = max(
                int(getattr(queue, "current_active_count", 0)),
                min(int(queue.num_chargers), int(queue.current_queue_length)),
            )
            live_occupancy = float(active) / max(1.0, float(queue.num_chargers))
        else:
            live_occupancy = float(queue.current_queue_length) / max(1.0, float(queue.num_chargers))
        ranked.append((station_node, waiting_probability, live_occupancy, travel_time_h))
    viable = list(ranked) if current_state_only else [
        item
        for item in ranked
        if item[1] < float(selection_cfg["blocking_probability_reject_threshold"])
    ]
    if not viable:
        return None
    if current_state_only:
        viable.sort(key=lambda item: (
            0 if item[2] < 1.0 - 1e-12 else 1,
            item[3],
            item[2],
            item[0],
        ))
    elif saturation_aware:
        viable.sort(key=lambda item: (item[2], item[1], item[3], item[0]))
    else:
        viable.sort(key=lambda item: (item[3], item[0]))
    return int(viable[0][0])

# gridfix7 (check S25): the live fallback search below paired the fastest travel time with the shortest distance (two
# different routes). True (default): both are measured along the one fastest free flow time path; False = the gridfix5
# pairing (legacy switch lookahead_independent_minima, set per run by master).
ROUTE_CONSISTENT_FALLBACK = True


def _reachable_station_candidates(
    agent: dict,
    current_node: int,
    graph: nx.DiGraph,
    station_nodes: list[int],
    use_yen_paths: bool = False,
) -> list[tuple[int, float, float]]:
    cfg = _selection_config()
    k_paths = int(cfg.get("outage_k_shortest_paths", 5))
    maximum_distance_km = _reachable_distance_km(agent)
    best_by_station: dict[int, tuple[int, float, float]] = {}
    for station_node in station_nodes:
        try:
            if use_yen_paths:
                # true Yen K-shortest-paths enumeration. Previous `next(...)`
                # only took K=1 regardless of config; outage recovery therefore
                # had no alternative routing. `islice` actually consumes the
                # generator up to K.
                # gridfix23 (D): only the fastest path (Yen's first), the route the car drives, decides reachability and
                # rank; a slower alternative path within the radius no longer admits a station the car would reach on its
                # fastest route only beyond the radius
                for path in itertools.islice(
                    nx.shortest_simple_paths(
                        graph, current_node, station_node, weight="free_flow_time_h"
                    ),
                    1,
                ):
                    travel_time_h, distance_km = _path_metrics(graph, path)
                    if distance_km <= maximum_distance_km:
                        candidate = (int(station_node), float(travel_time_h), float(distance_km))
                        current = best_by_station.get(int(station_node))
                        if current is None or (candidate[1], candidate[2]) < (current[1], current[2]):
                            best_by_station[int(station_node)] = candidate
            elif ROUTE_CONSISTENT_FALLBACK:
                # gridfix7 (S25): time and distance of the one fastest path (the route the car drives)
                # gridfix21 (F3): inside the static-graph run the pair's result is memoised (the same path on the same graph)
                _m = _gf21_fastest_metrics(graph, current_node, station_node)
                if _m is None:
                    continue
                travel_time_h, distance_km = _m
                if distance_km <= maximum_distance_km:
                    best_by_station[int(station_node)] = (int(station_node), float(travel_time_h), float(distance_km))
            else:
                travel_time_h = float(nx.shortest_path_length(graph, current_node, station_node, weight="free_flow_time_h"))
                distance_km = float(nx.shortest_path_length(graph, current_node, station_node, weight="length_km"))
                if distance_km <= maximum_distance_km:
                    best_by_station[int(station_node)] = (int(station_node), travel_time_h, distance_km)
        except (nx.NetworkXNoPath, StopIteration):
            continue
    return sorted(best_by_station.values(), key=lambda item: (item[1], item[2], item[0]))

_GF21_FASTEST: dict = {}


def _gf21_fastest_metrics(graph, current_node, station_node):
    """gridfix21 (F3): _path_metrics of nx.shortest_path(graph, current_node, station_node, weight='free_flow_time_h'), or
    None when there is no path. Inside static_station_path_graph (the pinned static road graph of a run) the result is
    memoised per (pin, origin, station); the pin object is stored with the value so a reused id() never matches.
    Outside that scope it is computed every time, as before."""
    pinned = _STATIC_GRAPH_HASHES.get(graph)
    key = (id(pinned), int(current_node), int(station_node))
    if pinned is not None:
        hit = _GF21_FASTEST.get(key)
        if hit is not None and hit[0] is pinned:
            return hit[1]
    try:
        value = _path_metrics(graph, nx.shortest_path(graph, current_node, station_node, weight="free_flow_time_h"))
    except nx.NetworkXNoPath:
        value = None
    if pinned is not None:
        if len(_GF21_FASTEST) > 1_000_000:
            _GF21_FASTEST.clear()
        _GF21_FASTEST[key] = (pinned, value)
    return value


def _reachable_distance_km(agent: dict) -> float:
    cfg = _selection_config()
    available_energy_kwh = (float(agent["current_soc_percent"]) / 100.0) * float(agent["battery_capacity_kwh"])
    safety_margin_kwh = float(cfg["reachability_margin_fraction_of_battery"]) * float(agent["battery_capacity_kwh"])
    usable_energy_kwh = max(0.0, available_energy_kwh - safety_margin_kwh)
    return usable_energy_kwh * 100.0 / float(agent["energy_consumption_kwh_100km"])

def _path_metrics(graph: nx.DiGraph, path: list[int]) -> tuple[float, float]:
    travel_time_h = 0.0
    distance_km = 0.0
    for init_node, term_node in zip(path[:-1], path[1:]):
        edge = graph[init_node][term_node]
        travel_time_h += float(edge["free_flow_time_h"])
        distance_km += float(edge["length_km"])
    return travel_time_h, distance_km
