"""Berlin network loader.

The simulator's legacy _load_cache reads district definitions from
config/base.yaml (the 6-district synthetic). For Berlin we have 58 PGR-based
districts defined in district_nodes.csv directly. This module loads those
without touching base.yaml.

Returns the same six-tuple as build_or_load_district_network so the rest of
the engine doesn't notice the swap:

    (graph, distance_lookup, nodes_df, links_df, stations_df, summary)

Usage:

    from evcn.network.berlin_builder import build_or_load_berlin_network
    g, dl, nodes, links, stations, summary = build_or_load_berlin_network(config)

The cache path is read from config['network']['cache_dir'] (must be the Berlin
cache directory).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import networkx as nx
import pandas as pd

from evcn.config import project_root, resolve_path

NODES_FILE     = "district_nodes.csv"
LINKS_FILE     = "district_links.csv"
STATIONS_FILE  = "district_stations.csv"
DISTANCES_FILE = "all_pairs_shortest_paths.csv"
SUMMARY_FILE   = "network_summary.json"
CENTERS_FILE   = "district_centers.csv"
PATHS_FILE     = "district_shortest_paths.csv"
CITY_FILE      = "city_network.json"
SP_FILE        = "shortest_paths.pkl"


def _required_files(cache_dir: Path) -> list[Path]:
    return [cache_dir / f for f in (
        NODES_FILE, LINKS_FILE, STATIONS_FILE, DISTANCES_FILE,
        SUMMARY_FILE, CENTERS_FILE, PATHS_FILE,
    )]


def cache_exists(cache_dir: Path) -> bool:
    return all(p.exists() for p in _required_files(cache_dir))


def build_or_load_berlin_network(
    config: dict,
    cache_dir: Path | None = None,
    force_rebuild: bool = False,
) -> tuple[nx.DiGraph, dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load the precomputed Berlin cache. force_rebuild is a no-op for Berlin
    (the cache is built upstream by the Berlin pipeline)."""
    cache_dir = Path(cache_dir or resolve_path(
        config.get("network", {}).get("cache_dir", "data/network_cache_berlin"),
        project_root(),
    ))
    if not cache_exists(cache_dir):
        missing = [p.name for p in _required_files(cache_dir) if not p.exists()]
        raise FileNotFoundError(
            f"Berlin cache incomplete at {cache_dir}; missing files: {missing}. "
            f"Build it by running scripts 01-09 in the Berlin_evcn_preps pipeline."
        )

    # gridfix7 (S26): the Berlin cache is built upstream (no engine inputs to key); its files are verified against a key
    # file when one exists and its tables against its own summary counts, and their hashes are recorded
    _verdict = verify_berlin_cache(cache_dir)
    if isinstance(config, dict):
        config["_gf7_network_cache"] = _verdict
    nodes_df    = pd.read_csv(cache_dir / NODES_FILE)
    links_df    = pd.read_csv(cache_dir / LINKS_FILE)
    stations_df = pd.read_csv(cache_dir / STATIONS_FILE)
    distances_df= pd.read_csv(cache_dir / DISTANCES_FILE)
    centers_df  = pd.read_csv(cache_dir / CENTERS_FILE)
    paths_df    = pd.read_csv(cache_dir / PATHS_FILE)
    summary     = json.loads((cache_dir / SUMMARY_FILE).read_text(encoding="utf-8"))

    distance_lookup = {
        (int(row["origin"]), int(row["destination"])): float(row["distance_km"])
        for _, row in distances_df.iterrows()
    }
    travel_time_lookup = {
        (int(row["origin"]), int(row["destination"])): float(row["travel_time_h"])
        for _, row in distances_df.iterrows()
    }

    # Build a directed graph keyed on the integer node ids.
    graph: nx.DiGraph = nx.DiGraph()
    for _, row in nodes_df.iterrows():
        graph.add_node(
            int(row["node"]),
            district_id=int(row["district_id"]), district=int(row["district_id"]),
            district_type=str(row.get("district_type", "R")),
            x=float(row["x"]), y=float(row["y"]),
            peak_load_mw=float(row.get("peak_load_mw", 0.0)),
            activity_weight=float(row.get("activity_weight", 1.0)),
            station_score=int(row.get("station_score", 0)),
            gateway_degree=int(row.get("gateway_degree", 0)),
            is_station=bool(row.get("is_station", False)),
            num_chargers=int(row.get("num_chargers", 0)),
            station_count=int(row.get("station_count", 0)),
            is_district_center=bool(row.get("is_district_center", True)),
        )
    for _, row in links_df.iterrows():
        graph.add_edge(
            int(row["init_node"]), int(row["term_node"]),
            length_km=float(row["length_km"]),
            free_flow_time_h=float(row["free_flow_time_h"]),
            capacity_vph=float(row.get("capacity_vph", 2000)),
            speed_limit_kmh=float(row.get("speed_limit_kmh", 30)),
            bpr_alpha=float(row.get("bpr_alpha", 0.15)),
            bpr_beta=float(row.get("bpr_beta", 4.0)),
        )

    # Attach the engine-required graph attributes
    graph.graph["case_id"] = "berlin"
    graph.graph["cache_dir"]                  = str(cache_dir)
    graph.graph["network_summary"]            = summary
    graph.graph["travel_time_lookup"]         = travel_time_lookup
    graph.graph["district_center_nodes"]      = {
        int(row["district_id"]): int(row["center_node"])
        for _, row in centers_df.iterrows()
    }
    graph.graph["district_distance_lookup"]   = {
        (int(row["origin_district"]), int(row["destination_district"])):
            float(row["distance_km"])
        for _, row in paths_df.iterrows()
    }
    graph.graph["district_travel_time_lookup"]= {
        (int(row["origin_district"]), int(row["destination_district"])):
            float(row["travel_time_h"])
        for _, row in paths_df.iterrows()
    }
    graph.graph["verification"] = summary  # use the cache's own counts
    graph.graph["station_nodes"] = stations_df["node"].astype(int).tolist() if not stations_df.empty else []
    if not stations_df.empty and "district_id" in stations_df.columns:
        graph.graph["station_nodes_by_district"] = {
            int(district): sorted(set(group["node"].astype(int).tolist()))
            for district, group in stations_df.groupby("district_id")
        }
    else:
        graph.graph["station_nodes_by_district"] = {}

    # Per-district interior-node lookup needed by population sampling
    by_dist: dict[int, list[int]] = {}
    for n, attrs in graph.nodes(data=True):
        by_dist.setdefault(int(attrs["district_id"]), []).append(int(n))
    graph.graph["district_interior_nodes"] = by_dist

    return graph, distance_lookup, nodes_df, links_df, stations_df, summary


def verify_berlin_cache(cache_dir: Path) -> dict:
    """gridfix7 (S26): Berlin cache check. With a network_cache_key.json (cache_files_sha256) every file must keep its
    hash; in any case the node, link and station tables must have the counts the cache's network_summary.json states.
    Raises on mismatch; returns the file hashes."""
    import hashlib
    cache_dir = Path(cache_dir)
    if not cache_exists(cache_dir):
        raise FileNotFoundError(f"Berlin cache incomplete at {cache_dir}")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in _required_files(cache_dir)}
    key_file = cache_dir / "network_cache_key.json"
    status = "berlin_cache_counts_verified"
    if key_file.exists():
        recorded = json.loads(key_file.read_text(encoding="utf-8")).get("cache_files_sha256") or {}
        changed = sorted(n for n, h in recorded.items() if hashes.get(n) != h)
        if changed:
            raise ValueError(f"Berlin network cache {cache_dir}: files changed after the key was written: {changed} (gridfix7, S26)")
        status = "berlin_cache_verified_by_key"
    summary = json.loads((cache_dir / SUMMARY_FILE).read_text(encoding="utf-8"))
    counts = {"n_nodes": len(pd.read_csv(cache_dir / NODES_FILE, usecols=[0])),
              "n_links": len(pd.read_csv(cache_dir / LINKS_FILE, usecols=[0])),
              "n_station_rows": len(pd.read_csv(cache_dir / STATIONS_FILE, usecols=[0]))}
    bad = {k: (summary.get(k), v) for k, v in counts.items() if k in summary and int(summary[k]) != int(v)}
    if bad:
        raise ValueError(f"Berlin network cache {cache_dir} tables disagree with its summary counts {bad} (gridfix7, S26)")
    return {"cache_dir": str(cache_dir), "status": status, "cache_files_sha256": hashes}
