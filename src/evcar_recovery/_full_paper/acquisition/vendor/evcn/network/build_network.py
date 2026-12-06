from __future__ import annotations

import json
import math
import pickle
from itertools import count
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from evcn.config import load_config, project_root, resolve_path
from evcn.network.bpr import bpr_travel_time

NODES_FILE = "district_nodes.csv"
LINKS_FILE = "district_links.csv"
STATIONS_FILE = "district_stations.csv"
DISTANCES_FILE = "all_pairs_shortest_paths.csv"
SUMMARY_FILE = "network_summary.json"
DISTRICT_CENTERS_FILE = "district_centers.csv"
DISTRICT_PATHS_FILE = "district_shortest_paths.csv"
CITY_NETWORK_FILE = "city_network.json"
SHORTEST_PATHS_FILE = "shortest_paths.pkl"

def build_or_load_district_network(
    config: dict,
    cache_dir: Path | None = None,
    force_rebuild: bool = False,
) -> tuple[nx.DiGraph, dict[tuple[int, int], float], pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    if config.get("network", {}).get("source") == "berlin":
        from evcn.network.berlin_builder import build_or_load_berlin_network
        return build_or_load_berlin_network(config, cache_dir=cache_dir, force_rebuild=force_rebuild)

    network_config = config["network"]
    cache_dir = Path(cache_dir or resolve_path(network_config["cache_dir"], project_root()))
    if not force_rebuild and _cache_exists(cache_dir) and _legacy_cache(config):
        # gridfix7 legacy switch network_cache_trusted_by_presence: the gridfix5 rule (any complete cache is loaded)
        return _load_cache(cache_dir)
    if not force_rebuild and _cache_exists(cache_dir):
        # gridfix7 (check S26): a complete cache directory was trusted by file presence, so a scenario could
        # record one network and simulate another. The cache is now verified against the effective network inputs before
        # it is loaded (verify_network_cache: key manifest, or for caches written before gridfix7 an in-memory rebuild
        # compared with the cached tables), a mismatch is an error, and the reconstruction uses the effective config.
        verdict = verify_network_cache(cache_dir, config)
        if isinstance(config, dict):
            config["_gf7_network_cache"] = verdict
        return _load_cache(cache_dir, config)

    (
        graph,
        distance_lookup,
        nodes_df,
        links_df,
        stations_df,
        summary,
        district_centers_df,
        district_paths_df,
        travel_time_lookup,
    ) = build_six_district_network(config=config)
    _export_cache(
        cache_dir=cache_dir,
        graph=graph,
        nodes_df=nodes_df,
        links_df=links_df,
        stations_df=stations_df,
        distance_lookup=distance_lookup,
        travel_time_lookup=travel_time_lookup,
        district_centers_df=district_centers_df,
        district_paths_df=district_paths_df,
        summary=summary,
    )
    _write_cache_key(cache_dir, config)  # gridfix7 (S26): the cache records the inputs it was built from
    if isinstance(config, dict):
        config["_gf7_network_cache"] = {"cache_dir": str(cache_dir), "status": "built_now", "key": network_cache_key(config)}
    return graph, distance_lookup, nodes_df, links_df, stations_df, summary

def build_six_district_network(
    config: dict,
) -> tuple[
    nx.DiGraph,
    dict[tuple[int, int], float],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict,
    pd.DataFrame,
    pd.DataFrame,
    dict[tuple[int, int], float],
]:
    network_config = config["network"]
    districts = {int(key): value for key, value in network_config["districts"].items()}
    district_streets = [tuple(int(item) for item in pair) for pair in network_config["district_streets"]]
    fixed_chargers_by_district = {
        int(key): int(value) for key, value in network_config["fixed_chargers_by_district"].items()
    }
    road_type_parameters = _load_road_type_parameters(network_config)
    sioux_falls_dir = resolve_path(network_config["sioux_falls_dir"], project_root())

    base_nodes = _parse_sioux_falls_nodes(sioux_falls_dir / "SiouxFalls_node.tntp")
    base_links = _parse_sioux_falls_links(sioux_falls_dir / "SiouxFalls_net.tntp")
    base_graph = _build_base_graph(base_nodes, base_links, float(network_config["length_scale"]))
    base_undirected = base_graph.to_undirected()
    closeness = nx.closeness_centrality(base_undirected, distance="weight")
    activity_weight_by_orig = _normalize(
        {int(node): float(score) for node, score in closeness.items()},
        floor=0.2,
    )

    # length_scale aligns the Sioux-Falls geometry with the intended RBTS city extent.
    # district_layout_scale, boundary_fraction, and anchor_weight together produce the
    # 123-node contiguous tiled graph; they are tuned to keep all districts traversable
    # within an EV trip horizon (BPR-corrected travel times stay below 60 minutes).
    layout_span = max(
        float(base_nodes["x"].max() - base_nodes["x"].min()),
        float(base_nodes["y"].max() - base_nodes["y"].min()),
    )
    abstract_edge_lengths = [math.dist(districts[u]["pos"], districts[v]["pos"]) for u, v in district_streets]
    layout_unit = (
        float(network_config["district_layout_scale"])
        * layout_span
        / float(np.median(abstract_edge_lengths))
    )
    centered_x = (base_nodes["x"] - float(base_nodes["x"].mean())) * float(
        network_config["district_layout_scale"]
    )
    centered_y = (base_nodes["y"] - float(base_nodes["y"].mean())) * float(
        network_config["district_layout_scale"]
    )
    centered_positions = {
        int(node): (float(x), float(y))
        for node, x, y in zip(base_nodes["orig_node"], centered_x, centered_y)
    }
    target_district_centers = {
        district_id: (
            float(district_data["pos"][0]) * layout_unit,
            float(district_data["pos"][1]) * layout_unit,
        )
        for district_id, district_data in districts.items()
    }

    nodes_per_district = len(base_nodes)
    local_node_ids = [
        _local_node_id(district_id, int(orig_node), nodes_per_district)
        for district_id in districts
        for orig_node in base_nodes["orig_node"]
    ]
    parent, rank = _initialize_union_find(local_node_ids)
    shared_border_pairs = []
    used_boundary_orig_nodes = {district_id: set() for district_id in districts}

    for district_u, district_v in district_streets:
        pos_u = target_district_centers[district_u]
        pos_v = target_district_centers[district_v]
        direction_uv = (pos_v[0] - pos_u[0], pos_v[1] - pos_u[1])
        direction_vu = (-direction_uv[0], -direction_uv[1])
        src_orig_nodes = [
            orig_node
            for orig_node in _select_boundary_orig_nodes(
                base_nodes=base_nodes,
                centered_positions=centered_positions,
                direction=direction_uv,
                frac=float(network_config["boundary_fraction"]),
                max_nodes=int(network_config["max_shared_nodes_per_border"]),
            )
            if orig_node not in used_boundary_orig_nodes[district_u]
        ]
        tgt_orig_nodes = [
            orig_node
            for orig_node in _select_boundary_orig_nodes(
                base_nodes=base_nodes,
                centered_positions=centered_positions,
                direction=direction_vu,
                frac=float(network_config["boundary_fraction"]),
                max_nodes=int(network_config["max_shared_nodes_per_border"]),
            )
            if orig_node not in used_boundary_orig_nodes[district_v]
        ]
        for orig_u, orig_v in _pair_boundary_orig_nodes(
            src_orig_nodes=src_orig_nodes,
            tgt_orig_nodes=tgt_orig_nodes,
            centered_positions=centered_positions,
            direction=direction_uv,
        ):
            local_u = _local_node_id(district_u, orig_u, nodes_per_district)
            local_v = _local_node_id(district_v, orig_v, nodes_per_district)
            _union(parent, rank, local_u, local_v)
            shared_border_pairs.append((district_u, district_v, orig_u, orig_v))
            used_boundary_orig_nodes[district_u].add(orig_u)
            used_boundary_orig_nodes[district_v].add(orig_v)

    district_translations = _solve_district_translations(
        centered_positions=centered_positions,
        shared_border_pairs=shared_border_pairs,
        target_centers=target_district_centers,
        border_weight=float(network_config["border_weight"]),
        anchor_weight=float(network_config["anchor_weight"]),
        district_ids=sorted(districts),
    )

    local_positions = {}
    local_meta = {}
    for district_id, district_data in districts.items():
        center_x, center_y = district_translations[district_id]
        for orig_node, (x_offset, y_offset) in centered_positions.items():
            local_id = _local_node_id(district_id, orig_node, nodes_per_district)
            local_positions[local_id] = (center_x + x_offset, center_y + y_offset)
            local_meta[local_id] = {
                "district_id": district_id,
                "orig_node": orig_node,
                "type": str(district_data["type"]),
                "peak_load_mw": float(district_data["peak_load_mw"]),
            }
    shared_border_alignment_rmse, shared_border_alignment_max_error = _compute_shared_border_alignment_stats(
        translations=district_translations,
        centered_positions=centered_positions,
        shared_border_pairs=shared_border_pairs,
    )

    members_by_root: dict[int, list[int]] = {}
    for local_id in local_node_ids:
        root = _find(parent, local_id)
        members_by_root.setdefault(root, []).append(local_id)

    global_id_by_root = {root: node_id for root, node_id in zip(sorted(members_by_root), count(1))}
    global_of_local = {}
    node_rows = []
    for root, members in members_by_root.items():
        global_node_id = global_id_by_root[root]
        for local_id in members:
            global_of_local[local_id] = global_node_id
        member_districts = sorted({local_meta[local_id]["district_id"] for local_id in members})
        member_orig_nodes = sorted({local_meta[local_id]["orig_node"] for local_id in members})
        primary_district = int(member_districts[0])
        coords = np.array([local_positions[local_id] for local_id in members], dtype=float)
        node_rows.append(
            {
                "node": global_node_id,
                "district_id": primary_district,
                "districts": ";".join(str(district) for district in member_districts),
                "district_count": len(member_districts),
                "district_type": str(districts[primary_district]["type"]),
                "original_node": int(member_orig_nodes[0]),
                "original_nodes": ";".join(str(node) for node in member_orig_nodes),
                "x": float(coords[:, 0].mean()),
                "y": float(coords[:, 1].mean()),
                "peak_load_mw": float(max(local_meta[local_id]["peak_load_mw"] for local_id in members)),
                "activity_weight": float(
                    np.mean([activity_weight_by_orig[local_meta[local_id]["orig_node"]] for local_id in members])
                ),
                "station_score": 0.0,
                "gateway_degree": max(0, len(member_districts) - 1),
                "is_shared_border": len(member_districts) > 1,
                "is_station": False,
                "num_chargers": 0,
                "station_count": 0,
                "is_district_center": False,
            }
        )

    nodes_df = pd.DataFrame(node_rows).sort_values("node").reset_index(drop=True)
    gateway_score = _normalize({int(row["node"]): float(row["gateway_degree"]) for _, row in nodes_df.iterrows()}, floor=0.0)
    nodes_df["station_score"] = nodes_df.apply(
        lambda row: 0.72 * float(row["activity_weight"]) + 0.28 * (0.1 + gateway_score.get(int(row["node"]), 0.0)),
        axis=1,
    )

    edge_map: dict[tuple[int, int], dict] = {}
    for district_id, district_data in districts.items():
        district_type = str(district_data["type"])
        type_parameters = road_type_parameters[district_type]
        for _, row in base_links.iterrows():
            init_local = _local_node_id(district_id, int(row["init_node"]), nodes_per_district)
            term_local = _local_node_id(district_id, int(row["term_node"]), nodes_per_district)
            init_node = global_of_local[init_local]
            term_node = global_of_local[term_local]
            if init_node == term_node:
                continue

            length_km = float(row["length_km"]) * float(network_config["length_scale"])
            edge_key = (init_node, term_node)
            if edge_key not in edge_map:
                edge_map[edge_key] = {
                    "init_node": init_node,
                    "term_node": term_node,
                    "district_id": district_id,
                    "district_type": district_type,
                    "district_membership": {district_id},
                    "length_km": length_km,
                    "lanes": 2,
                    "capacity_vph": float(type_parameters["capacity_vph"]),
                    "total_capacity_vph": float(type_parameters["capacity_vph"]) * 2.0,
                    "speed_limit_kmh": float(type_parameters["speed_limit_kmh"]),
                    "free_flow_time_h": length_km / float(type_parameters["speed_limit_kmh"]),
                    "is_interdistrict": False,
                    "bpr_alpha": float(network_config["bpr"]["alpha"]),
                    "bpr_beta": float(network_config["bpr"]["beta"]),
                }
            else:
                edge_map[edge_key]["district_membership"].add(district_id)
                edge_map[edge_key]["lanes"] += 2
                edge_map[edge_key]["total_capacity_vph"] += float(type_parameters["capacity_vph"]) * 2.0

    link_rows = []
    for edge_data in edge_map.values():
        link_rows.append(
            {
                "init_node": edge_data["init_node"],
                "term_node": edge_data["term_node"],
                "district_id": edge_data["district_id"],
                "district_type": edge_data["district_type"],
                "length_km": edge_data["length_km"],
                "free_flow_time_h": edge_data["free_flow_time_h"],
                "lanes": edge_data["lanes"],
                "capacity_vph": edge_data["capacity_vph"],
                "total_capacity_vph": edge_data["total_capacity_vph"],
                "speed_limit_kmh": edge_data["speed_limit_kmh"],
                "is_interdistrict": edge_data["is_interdistrict"],
                "district_membership": ";".join(
                    str(district) for district in sorted(edge_data["district_membership"])
                ),
                "bpr_alpha": edge_data["bpr_alpha"],
                "bpr_beta": edge_data["bpr_beta"],
            }
        )
    links_df = pd.DataFrame(link_rows).sort_values(["init_node", "term_node"]).reset_index(drop=True)

    full_graph = _build_graph_from_frames(nodes_df=nodes_df, links_df=links_df, stations_df=pd.DataFrame(), districts=districts, fixed_chargers_by_district=fixed_chargers_by_district, district_streets=district_streets)
    distance_lookup, travel_time_lookup = _compute_all_pairs_metrics(full_graph)
    district_centers_df = _select_district_center_nodes(
        nodes_df=nodes_df,
        distance_lookup=distance_lookup,
        districts=sorted(districts),
    )
    nodes_df["is_district_center"] = nodes_df["node"].isin(district_centers_df["center_node"])

    stations = []
    station_id = 1
    rng = np.random.default_rng(station_siting_seed(config))  # gridfix7 (S26): an explicit network input
    for district_id in sorted(districts):
        district_nodes_df = nodes_df[
            (nodes_df["district_id"] == district_id) & (~nodes_df["is_shared_border"])
        ].copy()
        if district_nodes_df.empty:
            district_nodes_df = nodes_df[
                nodes_df["districts"].apply(lambda raw: district_id in _parse_membership_list(raw))
            ].copy()
        chargers_total = fixed_chargers_by_district[district_id]
        station_count = _determine_station_count(
            total_chargers=chargers_total,
            min_chargers_per_station=int(network_config["station_siting"]["min_chargers_per_station"]),
            max_chargers_per_station=int(network_config["station_siting"]["max_chargers_per_station"]),
            target_avg_chargers_per_station=float(network_config["station_siting"]["target_avg_chargers_per_station"]),
        )
        unique_node_count = min(
            len(district_nodes_df),
            max(int(network_config["min_unique_station_nodes_per_district"]), math.ceil(station_count * 0.55)),
        )
        score_by_node = {
            int(row["node"]): float(row["station_score"])
            for _, row in district_nodes_df.iterrows()
        }
        placement_cfg = network_config.get("station_placement", {"node_score_weight": 0.55, "spread_score_weight": 0.45})
        selected_nodes = _select_station_sites(
            district_nodes_df=district_nodes_df,
            site_count=unique_node_count,
            score_by_node=score_by_node,
            distance_lookup=distance_lookup,
            node_score_weight=float(placement_cfg.get("node_score_weight", 0.55)),
            spread_score_weight=float(placement_cfg.get("spread_score_weight", 0.45)),
        )
        station_nodes = _assign_station_nodes(
            station_count=station_count,
            selected_nodes=selected_nodes,
            score_by_node=score_by_node,
            rng=rng,
        )
        charger_split = _random_station_charger_split(
            total_chargers=chargers_total,
            station_count=station_count,
            rng=rng,
            min_chargers_per_station=int(network_config["station_siting"]["min_chargers_per_station"]),
            max_chargers_per_station=int(network_config["station_siting"]["max_chargers_per_station"]),
        )
        for node, num_chargers in zip(station_nodes, charger_split):
            row = district_nodes_df[district_nodes_df["node"] == node].iloc[0]
            stations.append(
                {
                    "station_id": station_id,
                    "node": int(node),
                    "district_id": district_id,
                    "district_type": row["district_type"],
                    "original_node": int(row["original_node"]),
                    "num_chargers": int(num_chargers),
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "station_score": float(score_by_node[node]),
                    "gateway_degree": int(row["gateway_degree"]),
                }
            )
            station_id += 1

    stations_df = pd.DataFrame(stations).sort_values("station_id").reset_index(drop=True)
    station_charger_lookup = stations_df.groupby("node")["num_chargers"].sum().to_dict()
    station_count_lookup = stations_df.groupby("node").size().to_dict()
    nodes_df["is_station"] = nodes_df["node"].isin(stations_df["node"])
    nodes_df["num_chargers"] = nodes_df["node"].map(lambda node: int(station_charger_lookup.get(int(node), 0)))
    nodes_df["station_count"] = nodes_df["node"].map(lambda node: int(station_count_lookup.get(int(node), 0)))

    full_graph = _build_graph_from_frames(
        nodes_df=nodes_df,
        links_df=links_df,
        stations_df=stations_df,
        districts=districts,
        fixed_chargers_by_district=fixed_chargers_by_district,
        district_streets=district_streets,
    )
    distance_lookup, travel_time_lookup = _compute_all_pairs_metrics(full_graph)
    district_paths_df = _build_district_shortest_paths(
        district_centers_df=district_centers_df,
        distance_lookup=distance_lookup,
        travel_time_lookup=travel_time_lookup,
        districts=sorted(districts),
    )
    district_center_nodes = {
        int(row["district_id"]): int(row["center_node"]) for _, row in district_centers_df.iterrows()
    }

    station_node_lookup = nodes_df.set_index("node")[["x", "y"]].to_dict("index")
    station_coordinate_mismatch_count = 0
    station_nodes_missing_from_graph = 0
    station_nodes_zero_degree = 0
    for _, row in stations_df.iterrows():
        node = int(row["node"])
        node_meta = station_node_lookup.get(node)
        if node_meta is None:
            station_nodes_missing_from_graph += 1
            continue
        if (
            abs(float(row["x"]) - float(node_meta["x"])) > 1e-12
            or abs(float(row["y"]) - float(node_meta["y"])) > 1e-12
        ):
            station_coordinate_mismatch_count += 1
        if full_graph.degree(node) == 0:
            station_nodes_zero_degree += 1

    sampled_lengths = []
    graph_nodes = list(full_graph.nodes())
    for _ in range(200):
        origin, destination = rng.choice(graph_nodes, 2, replace=False)
        distance = distance_lookup.get((int(origin), int(destination)))
        if distance is not None:
            sampled_lengths.append(distance)

    summary = {
        "node_count": int(full_graph.number_of_nodes()),
        "edge_count": int(full_graph.number_of_edges()),
        "station_count": int(len(stations_df)),
        "is_weakly_connected": bool(nx.is_weakly_connected(full_graph)),
        "length_scale": float(network_config["length_scale"]),
        "station_counts_by_district": {
            str(int(district)): int(count_value)
            for district, count_value in stations_df.groupby("district_id").size().to_dict().items()
        },
        "charger_totals_by_district": {
            str(int(district)): int(total_value)
            for district, total_value in stations_df.groupby("district_id")["num_chargers"].sum().to_dict().items()
        },
        "chargers_per_station_bounds": [
            int(network_config["station_siting"]["min_chargers_per_station"]),
            int(network_config["station_siting"]["max_chargers_per_station"]),
        ],
        "mean_chargers_per_station": float(stations_df["num_chargers"].mean()),
        "max_chargers_per_station": int(stations_df["num_chargers"].max()),
        "min_chargers_per_station": int(stations_df["num_chargers"].min()),
        "station_coordinate_mismatch_count": int(station_coordinate_mismatch_count),
        "station_nodes_missing_from_graph": int(station_nodes_missing_from_graph),
        "station_nodes_zero_degree": int(station_nodes_zero_degree),
        "district_center_nodes": {str(key): int(value) for key, value in district_center_nodes.items()},
        "shared_border_node_count": int(nodes_df["is_shared_border"].sum()),
        "shared_border_pair_count": int(len(shared_border_pairs)),
        "shared_border_alignment_rmse": float(shared_border_alignment_rmse),
        "shared_border_alignment_max_error": float(shared_border_alignment_max_error),
        "sampled_shortest_path_mean_km": float(np.mean(sampled_lengths)) if sampled_lengths else 0.0,
        "sampled_shortest_path_p95_km": float(np.percentile(sampled_lengths, 95)) if sampled_lengths else 0.0,
        "sampled_shortest_path_max_km": float(np.max(sampled_lengths)) if sampled_lengths else 0.0,
    }

    full_graph.graph["cache_dir"] = str(resolve_path(network_config["cache_dir"], project_root()))
    full_graph.graph["network_summary"] = summary
    full_graph.graph["travel_time_lookup"] = travel_time_lookup
    full_graph.graph["district_center_nodes"] = district_center_nodes
    full_graph.graph["district_distance_lookup"] = {
        (int(row["origin_district"]), int(row["destination_district"])): float(row["distance_km"])
        for _, row in district_paths_df.iterrows()
    }
    full_graph.graph["district_travel_time_lookup"] = {
        (int(row["origin_district"]), int(row["destination_district"])): float(row["travel_time_h"])
        for _, row in district_paths_df.iterrows()
    }
    full_graph.graph["verification"] = network_config["verification"]
    return (
        full_graph,
        distance_lookup,
        nodes_df,
        links_df,
        stations_df,
        summary,
        district_centers_df,
        district_paths_df,
        travel_time_lookup,
    )

def run_basic_equation_checks(
    graph: nx.DiGraph,
    nodes_df: pd.DataFrame,
    links_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    summary: dict,
) -> dict:
    verification = graph.graph["verification"]
    route_origin = int(verification["representative_route"]["origin"])
    route_destination = int(verification["representative_route"]["destination"])
    route = nx.shortest_path(graph, route_origin, route_destination, weight="free_flow_time_h")
    route_distance_km = 0.0
    route_time_h = 0.0
    for init_node, term_node in zip(route[:-1], route[1:]):
        edge_data = graph[init_node][term_node]
        route_distance_km += float(edge_data["length_km"])
        route_time_h += float(edge_data["free_flow_time_h"])

    checks = []
    checks.append(
        {
            "name": "network_is_weakly_connected",
            "passed": bool(nx.is_weakly_connected(graph)),
            "node_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
        }
    )
    checks.append(
        {
            "name": "node_count_matches_expected",
            "passed": int(summary["node_count"]) == int(verification["expected_node_count"]),
            "actual": int(summary["node_count"]),
            "expected": int(verification["expected_node_count"]),
        }
    )
    checks.append(
        {
            "name": "edge_count_matches_expected",
            "passed": int(summary["edge_count"]) == int(verification["expected_edge_count"]),
            "actual": int(summary["edge_count"]),
            "expected": int(verification["expected_edge_count"]),
        }
    )
    checks.append(
        {
            "name": "station_count_matches_expected",
            "passed": int(summary["station_count"]) == int(verification["expected_station_count"]),
            "actual": int(summary["station_count"]),
            "expected": int(verification["expected_station_count"]),
        }
    )
    checks.append(
        {
            "name": "district_centers_match_expected",
            "passed": summary["district_center_nodes"] == verification["district_center_nodes"],
            "actual": summary["district_center_nodes"],
            "expected": verification["district_center_nodes"],
        }
    )
    checks.append({"name": "representative_route_exists", "passed": bool(route), "route": route})
    checks.append(
        {
            "name": "route_distance_is_positive",
            "passed": route_distance_km > 0.0,
            "route_distance_km": route_distance_km,
        }
    )
    checks.append(
        {
            "name": "route_time_matches_shortest_path_length",
            "passed": abs(route_time_h - nx.shortest_path_length(graph, route_origin, route_destination, weight="free_flow_time_h")) < 1e-12,
            "route_time_h": route_time_h,
        }
    )
    checks.append(
        {
            "name": "residential_speed_limit_is_30_kmh",
            "passed": bool((links_df[links_df["district_type"] == "R"]["speed_limit_kmh"] == 30.0).all()),
        }
    )
    checks.append(
        {
            "name": "commercial_speed_limit_is_30_kmh",
            "passed": bool((links_df[links_df["district_type"] == "C"]["speed_limit_kmh"] == 30.0).all()),
        }
    )
    checks.append(
        {
            "name": "industrial_speed_limit_is_50_kmh",
            "passed": bool((links_df[links_df["district_type"] == "I"]["speed_limit_kmh"] == 50.0).all()),
        }
    )
    checks.append(
        {
            "name": "residential_capacity_is_1400_vph",
            "passed": bool((links_df[links_df["district_type"] == "R"]["capacity_vph"] == 1400.0).all()),
        }
    )
    checks.append(
        {
            "name": "commercial_capacity_is_1600_vph",
            "passed": bool((links_df[links_df["district_type"] == "C"]["capacity_vph"] == 1600.0).all()),
        }
    )
    checks.append(
        {
            "name": "industrial_capacity_is_1800_vph",
            "passed": bool((links_df[links_df["district_type"] == "I"]["capacity_vph"] == 1800.0).all()),
        }
    )
    representative_edge = links_df.iloc[0].to_dict()
    checks.append(
        {
            "name": "bpr_free_flow_identity",
            "passed": abs(bpr_travel_time(representative_edge, 0.0) - float(representative_edge["free_flow_time_h"])) < 1e-12,
        }
    )
    checks.append(
        {
            "name": "bpr_capacity_multiplier_matches_a16",
            "passed": abs(
                bpr_travel_time(representative_edge, float(representative_edge["total_capacity_vph"]))
                - float(representative_edge["free_flow_time_h"]) * 1.15
            )
            < 1e-12,
        }
    )
    checks.append(
        {
            "name": "station_min_charger_bound_respected",
            "passed": int(stations_df["num_chargers"].min()) >= int(summary["chargers_per_station_bounds"][0]),
        }
    )
    checks.append(
        {
            "name": "station_max_charger_bound_respected",
            "passed": int(stations_df["num_chargers"].max()) <= int(summary["chargers_per_station_bounds"][1]),
        }
    )
    checks.append(
        {
            "name": "station_nodes_are_present_in_graph",
            "passed": int(summary["station_nodes_missing_from_graph"]) == 0,
        }
    )
    checks.append(
        {
            "name": "station_nodes_have_nonzero_degree",
            "passed": int(summary["station_nodes_zero_degree"]) == 0,
        }
    )
    checks.append(
        {
            "name": "station_coordinates_match_host_node",
            "passed": int(summary["station_coordinate_mismatch_count"]) == 0,
        }
    )
    checks.append(
        {
            "name": "all_station_districts_have_positive_counts",
            "passed": all(int(value) > 0 for value in summary["station_counts_by_district"].values()),
        }
    )
    checks.append(
        {
            "name": "shared_border_nodes_exist",
            "passed": int(summary["shared_border_node_count"]) > 0,
        }
    )
    checks.append(
        {
            "name": "sampled_shortest_paths_are_positive",
            "passed": float(summary["sampled_shortest_path_mean_km"]) > 0.0,
        }
    )

    passed_checks = sum(1 for item in checks if item["passed"])
    failed_checks = len(checks) - passed_checks
    return {
        "origin": route_origin,
        "destination": route_destination,
        "route": route,
        "route_distance_km": route_distance_km,
        "route_time_h": route_time_h,
        "passed_checks": passed_checks,
        "failed_checks": failed_checks,
        "all_passed": failed_checks == 0,
        "checks": checks,
    }

def _parse_sioux_falls_nodes(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = []
    header_seen = False
    for line in lines:
        raw_line = line.strip()
        if not raw_line:
            continue
        if raw_line.lower().startswith("node"):
            header_seen = True
            continue
        if not header_seen:
            continue
        parts = raw_line.replace(";", "").split()
        if len(parts) < 3:
            continue
        rows.append({"orig_node": int(parts[0]), "x": float(parts[1]), "y": float(parts[2])})
    return pd.DataFrame(rows).sort_values("orig_node").reset_index(drop=True)

def _parse_sioux_falls_links(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = []
    start = 0
    for idx, line in enumerate(lines):
        if "<END OF METADATA>" in line:
            start = idx + 1
            break
    for line in lines[start:]:
        raw_line = line.strip()
        if not raw_line or raw_line.startswith("~") or raw_line.startswith("<"):
            continue
        parts = raw_line.replace(";", "").split()
        if len(parts) < 10:
            continue
        rows.append(
            {
                "init_node": int(parts[0]),
                "term_node": int(parts[1]),
                "length_km": float(parts[3]),
            }
        )
    return pd.DataFrame(rows)

def _load_road_type_parameters(network_config: dict) -> dict[str, dict[str, float]]:
    speed_df = pd.read_csv(resolve_path(network_config["road_speed_source"], project_root()), comment="#")
    capacity_df = pd.read_csv(resolve_path(network_config["road_capacity_source"], project_root()), comment="#")
    speed_lookup = dict(zip(speed_df["road_context"], speed_df["speed_limit_kmh"]))
    capacity_lookup = dict(zip(capacity_df["road_type"], capacity_df["capacity_vph_per_lane"]))
    road_type_parameters = {}
    for district_type, mapping in network_config["road_type_mapping"].items():
        road_type_parameters[district_type] = {
            "speed_limit_kmh": float(speed_lookup[mapping["speed_context"]]),
            "capacity_vph": float(capacity_lookup[mapping["capacity_context"]]),
        }
    return road_type_parameters

def _normalize(values: dict[int, float], floor: float = 0.1) -> dict[int, float]:
    if not values:
        return {}
    arr = np.array(list(values.values()), dtype=float)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-12:
        return {key: 1.0 for key in values}
    return {key: floor + (1.0 - floor) * ((val - lo) / (hi - lo)) for key, val in values.items()}

def _build_base_graph(base_nodes: pd.DataFrame, base_links: pd.DataFrame, length_scale: float) -> nx.DiGraph:
    graph = nx.DiGraph()
    for _, row in base_nodes.iterrows():
        graph.add_node(int(row["orig_node"]), x=float(row["x"]), y=float(row["y"]))
    for _, row in base_links.iterrows():
        scaled_length = float(row["length_km"]) * length_scale
        graph.add_edge(
            int(row["init_node"]),
            int(row["term_node"]),
            weight=scaled_length,
            length_km=scaled_length,
        )
    return graph

def _local_node_id(district_id: int, orig_node: int, nodes_per_district: int) -> int:
    return (district_id - 1) * nodes_per_district + orig_node

def _parse_membership_list(raw_value: str | list[int] | tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(raw_value, str):
        return tuple(sorted(int(item) for item in raw_value.split(";") if item))
    if isinstance(raw_value, (list, tuple)):
        return tuple(sorted(int(item) for item in raw_value))
    return tuple()

def _select_boundary_orig_nodes(
    base_nodes: pd.DataFrame,
    centered_positions: dict[int, tuple[float, float]],
    direction: tuple[float, float],
    frac: float,
    max_nodes: int,
) -> list[int]:
    dx, dy = direction
    norm = math.hypot(dx, dy)
    if norm == 0.0:
        return [int(base_nodes["orig_node"].iloc[0])]
    ux, uy = dx / norm, dy / norm
    projection_rows = [(orig_node, x * ux + y * uy) for orig_node, (x, y) in centered_positions.items()]
    projection_rows.sort(key=lambda item: item[1], reverse=True)
    max_proj = projection_rows[0][1]
    min_proj = projection_rows[-1][1]
    span_proj = max(1e-9, max_proj - min_proj)
    threshold = max_proj - frac * span_proj
    selected = [orig_node for orig_node, proj in projection_rows if proj >= threshold]
    if len(selected) < min(max_nodes, len(projection_rows)):
        selected = [orig_node for orig_node, _ in projection_rows[: min(max_nodes, len(projection_rows))]]
    return selected[:max_nodes]

def _pair_boundary_orig_nodes(
    src_orig_nodes: list[int],
    tgt_orig_nodes: list[int],
    centered_positions: dict[int, tuple[float, float]],
    direction: tuple[float, float],
) -> list[tuple[int, int]]:
    dx, dy = direction
    norm = math.hypot(dx, dy)
    ux, uy = (1.0, 0.0) if norm == 0.0 else (dx / norm, dy / norm)
    px, py = -uy, ux

    def perp_coord(orig_node: int) -> float:
        x, y = centered_positions[orig_node]
        return x * px + y * py

    src_sorted = sorted(src_orig_nodes, key=perp_coord)
    tgt_sorted = sorted(tgt_orig_nodes, key=perp_coord)
    pair_count = min(len(src_sorted), len(tgt_sorted))
    return list(zip(src_sorted[:pair_count], tgt_sorted[:pair_count]))

def _solve_district_translations(
    centered_positions: dict[int, tuple[float, float]],
    shared_border_pairs: list[tuple[int, int, int, int]],
    target_centers: dict[int, tuple[float, float]],
    border_weight: float,
    anchor_weight: float,
    district_ids: list[int],
) -> dict[int, tuple[float, float]]:
    district_index = {district_id: idx for idx, district_id in enumerate(district_ids)}
    num_districts = len(district_ids)

    def solve_axis(axis: int) -> np.ndarray:
        rows = []
        rhs = []
        sqrt_border_weight = math.sqrt(border_weight)
        sqrt_anchor_weight = math.sqrt(anchor_weight)
        for district_u, district_v, orig_u, orig_v in shared_border_pairs:
            row = np.zeros(num_districts, dtype=float)
            row[district_index[district_u]] = sqrt_border_weight
            row[district_index[district_v]] = -sqrt_border_weight
            rows.append(row)
            rhs.append(
                sqrt_border_weight * (centered_positions[orig_v][axis] - centered_positions[orig_u][axis])
            )
        for district_id in district_ids:
            row = np.zeros(num_districts, dtype=float)
            row[district_index[district_id]] = sqrt_anchor_weight
            rows.append(row)
            rhs.append(sqrt_anchor_weight * target_centers[district_id][axis])
        solution, *_ = np.linalg.lstsq(np.vstack(rows), np.array(rhs, dtype=float), rcond=None)
        return solution

    tx = solve_axis(axis=0)
    ty = solve_axis(axis=1)
    return {
        district_id: (float(tx[district_index[district_id]]), float(ty[district_index[district_id]]))
        for district_id in district_ids
    }

def _compute_shared_border_alignment_stats(
    translations: dict[int, tuple[float, float]],
    centered_positions: dict[int, tuple[float, float]],
    shared_border_pairs: list[tuple[int, int, int, int]],
) -> tuple[float, float]:
    if not shared_border_pairs:
        return 0.0, 0.0
    errors = []
    for district_u, district_v, orig_u, orig_v in shared_border_pairs:
        x_u = translations[district_u][0] + centered_positions[orig_u][0]
        y_u = translations[district_u][1] + centered_positions[orig_u][1]
        x_v = translations[district_v][0] + centered_positions[orig_v][0]
        y_v = translations[district_v][1] + centered_positions[orig_v][1]
        errors.append(math.hypot(x_u - x_v, y_u - y_v))
    errors_arr = np.array(errors, dtype=float)
    return float(np.sqrt(np.mean(errors_arr**2))), float(np.max(errors_arr))

def _initialize_union_find(local_node_ids: list[int]) -> tuple[dict[int, int], dict[int, int]]:
    return ({node_id: node_id for node_id in local_node_ids}, {node_id: 0 for node_id in local_node_ids})

def _find(parent: dict[int, int], node_id: int) -> int:
    if parent[node_id] != node_id:
        parent[node_id] = _find(parent, parent[node_id])
    return parent[node_id]

def _union(parent: dict[int, int], rank: dict[int, int], node_u: int, node_v: int) -> None:
    root_u = _find(parent, node_u)
    root_v = _find(parent, node_v)
    if root_u == root_v:
        return
    if rank[root_u] < rank[root_v]:
        parent[root_u] = root_v
    elif rank[root_u] > rank[root_v]:
        parent[root_v] = root_u
    else:
        parent[root_v] = root_u
        rank[root_u] += 1

def _select_station_sites(
    district_nodes_df: pd.DataFrame,
    site_count: int,
    score_by_node: dict[int, float],
    distance_lookup: dict[tuple[int, int], float],
    node_score_weight: float = 0.55,
    spread_score_weight: float = 0.45,
) -> list[int]:
    if district_nodes_df.empty:
        return []
    # blend weights are config-driven (network.station_placement.*).
    # Defaults preserve prior 0.55/0.45 blend exactly.
    if abs(float(node_score_weight) + float(spread_score_weight) - 1.0) > 1e-6:
        raise ValueError(
            "node_score_weight + spread_score_weight must equal 1.0; "
            f"got {float(node_score_weight)} + {float(spread_score_weight)}."
        )
    w_node = float(node_score_weight)
    w_spread = float(spread_score_weight)
    candidates = district_nodes_df["node"].astype(int).tolist()
    if len(candidates) <= site_count:
        return candidates
    selected = [max(candidates, key=lambda node: score_by_node[node])]
    remaining = [node for node in candidates if node not in selected]
    while remaining and len(selected) < site_count:
        best_node = None
        best_value = -1.0
        max_min_dist = 1.0
        min_distances = {}
        for node in remaining:
            min_distance = min(distance_lookup.get((node, chosen), 0.0) for chosen in selected)
            min_distances[node] = min_distance
            max_min_dist = max(max_min_dist, min_distance)
        for node in remaining:
            spread_score = min_distances[node] / max_min_dist
            combined_score = w_node * score_by_node[node] + w_spread * spread_score
            if combined_score > best_value:
                best_value = combined_score
                best_node = node
        selected.append(int(best_node))
        remaining.remove(int(best_node))
    return selected

def _determine_station_count(
    total_chargers: int,
    min_chargers_per_station: int,
    max_chargers_per_station: int,
    target_avg_chargers_per_station: float,
) -> int:
    min_stations = math.ceil(total_chargers / max_chargers_per_station)
    max_stations = total_chargers // min_chargers_per_station
    target = int(round(total_chargers / target_avg_chargers_per_station))
    return max(min_stations, min(max_stations, target))

def _random_station_charger_split(
    total_chargers: int,
    station_count: int,
    rng: np.random.Generator,
    min_chargers_per_station: int,
    max_chargers_per_station: int,
) -> list[int]:
    chargers = [min_chargers_per_station] * station_count
    remaining = total_chargers - station_count * min_chargers_per_station
    headroom = [max_chargers_per_station - min_chargers_per_station] * station_count
    while remaining > 0:
        candidates = [idx for idx, room in enumerate(headroom) if room > 0]
        idx = int(rng.choice(candidates))
        add = int(rng.integers(1, min(headroom[idx], remaining) + 1))
        chargers[idx] += add
        headroom[idx] -= add
        remaining -= add
    rng.shuffle(chargers)
    return chargers

def _assign_station_nodes(
    station_count: int,
    selected_nodes: list[int],
    score_by_node: dict[int, float],
    rng: np.random.Generator,
) -> list[int]:
    if station_count <= 0 or not selected_nodes:
        return []
    assigned = []
    coverage_count = min(len(selected_nodes), station_count)
    assigned.extend(selected_nodes[:coverage_count])
    if station_count > coverage_count:
        weights = np.array([score_by_node[node] for node in selected_nodes], dtype=float)
        weights = weights / weights.sum()
        extra = rng.choice(selected_nodes, size=station_count - coverage_count, p=weights, replace=True)
        assigned.extend(int(node) for node in extra.tolist())
    rng.shuffle(assigned)
    return assigned

def _compute_all_pairs_metrics(
    graph: nx.DiGraph,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    distance_lookup = {
        (int(origin), int(destination)): float(distance)
        for origin, destinations in nx.all_pairs_dijkstra_path_length(graph, weight="length_km")
        for destination, distance in destinations.items()
        if origin != destination
    }
    travel_time_lookup = {
        (int(origin), int(destination)): float(time_h)
        for origin, destinations in nx.all_pairs_dijkstra_path_length(graph, weight="free_flow_time_h")
        for destination, time_h in destinations.items()
        if origin != destination
    }
    return distance_lookup, travel_time_lookup

def _select_district_center_nodes(
    nodes_df: pd.DataFrame,
    distance_lookup: dict[tuple[int, int], float],
    districts: list[int],
) -> pd.DataFrame:
    node_weights = nodes_df.set_index("node")["activity_weight"].to_dict()
    center_rows = []
    for district_id in districts:
        district_nodes = nodes_df[
            (nodes_df["district_id"] == district_id) & (nodes_df["district_count"] == 1)
        ]["node"].astype(int).tolist()
        if not district_nodes:
            district_nodes = nodes_df[
                nodes_df["districts"].apply(lambda raw: district_id in _parse_membership_list(raw))
            ]["node"].astype(int).tolist()
        best_node = None
        best_score = float("inf")
        for node in district_nodes:
            score = 0.0
            for other in district_nodes:
                if node == other:
                    continue
                score += distance_lookup.get((node, other), 0.0) * node_weights[other]
            if score < best_score:
                best_score = score
                best_node = node
        row = nodes_df[nodes_df["node"] == best_node].iloc[0]
        center_rows.append(
            {
                "district_id": district_id,
                "center_node": int(best_node),
                "district_type": row["district_type"],
                "x": float(row["x"]),
                "y": float(row["y"]),
                "weighted_within_district_score": float(best_score),
            }
        )
    return pd.DataFrame(center_rows)

def _build_district_shortest_paths(
    district_centers_df: pd.DataFrame,
    distance_lookup: dict[tuple[int, int], float],
    travel_time_lookup: dict[tuple[int, int], float],
    districts: list[int],
) -> pd.DataFrame:
    center_node_by_district = dict(
        zip(district_centers_df["district_id"].astype(int), district_centers_df["center_node"].astype(int))
    )
    rows = []
    for origin_district in districts:
        for destination_district in districts:
            origin_node = center_node_by_district[origin_district]
            destination_node = center_node_by_district[destination_district]
            if origin_district == destination_district:
                distance_km = 0.0
                travel_time_h = 0.0
            else:
                distance_km = float(distance_lookup[(origin_node, destination_node)])
                travel_time_h = float(travel_time_lookup[(origin_node, destination_node)])
            rows.append(
                {
                    "origin_district": origin_district,
                    "destination_district": destination_district,
                    "origin_center_node": origin_node,
                    "destination_center_node": destination_node,
                    "distance_km": distance_km,
                    "travel_time_h": travel_time_h,
                }
            )
    return pd.DataFrame(rows)

def _build_graph_from_frames(
    nodes_df: pd.DataFrame,
    links_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    districts: dict[int, dict],
    fixed_chargers_by_district: dict[int, int],
    district_streets: list[tuple[int, int]],
) -> nx.DiGraph:
    graph = nx.DiGraph()
    district_interior_nodes = {district_id: [] for district_id in districts}
    district_all_nodes = {district_id: [] for district_id in districts}
    for _, row in nodes_df.iterrows():
        member_districts = _parse_membership_list(row.get("districts", str(int(row["district_id"]))))
        primary_district = int(row["district_id"])
        is_shared_border = bool(row.get("is_shared_border", len(member_districts) > 1))
        graph.add_node(
            int(row["node"]),
            x=float(row["x"]),
            y=float(row["y"]),
            district=primary_district,
            districts=member_districts,
            district_count=int(row["district_count"]),
            district_type=str(row["district_type"]),
            original_node=int(row["original_node"]),
            original_nodes=_parse_membership_list(row.get("original_nodes", str(int(row["original_node"])))),
            peak_load_mw=float(row["peak_load_mw"]),
            activity_weight=float(row["activity_weight"]),
            station_score=float(row["station_score"]),
            gateway_degree=int(row["gateway_degree"]),
            is_shared_border=is_shared_border,
            is_station=bool(row["is_station"]),
            num_chargers=int(row["num_chargers"]),
            station_count=int(row["station_count"]),
            is_district_center=bool(row["is_district_center"]),
        )
        for district_id in member_districts:
            district_all_nodes[district_id].append(int(row["node"]))
        if not is_shared_border:
            district_interior_nodes[primary_district].append(int(row["node"]))
    for _, row in links_df.iterrows():
        graph.add_edge(
            int(row["init_node"]),
            int(row["term_node"]),
            weight=float(row["length_km"]),
            length_km=float(row["length_km"]),
            free_flow_time_h=float(row["free_flow_time_h"]),
            lanes=int(row["lanes"]),
            capacity_vph=float(row["capacity_vph"]),
            total_capacity_vph=float(row["total_capacity_vph"]),
            speed_limit_kmh=float(row["speed_limit_kmh"]),
            district_type=str(row["district_type"]),
            is_interdistrict=bool(row["is_interdistrict"]),
            bpr_alpha=float(row["bpr_alpha"]),
            bpr_beta=float(row["bpr_beta"]),
        )
    station_nodes_by_district = {}
    if not stations_df.empty and "district_id" in stations_df.columns:
        station_nodes_by_district = {
            int(district): sorted(set(group["node"].astype(int).tolist()))
            for district, group in stations_df.groupby("district_id")
        }
    graph.graph["station_nodes_by_district"] = station_nodes_by_district
    graph.graph["station_nodes"] = stations_df["node"].astype(int).tolist() if not stations_df.empty else []
    graph.graph["fixed_chargers_by_district"] = dict(fixed_chargers_by_district)
    graph.graph["district_interior_nodes"] = district_interior_nodes
    graph.graph["district_all_nodes"] = district_all_nodes
    graph.graph["district_neighbors"] = {
        district_id: sorted(
            {
                neighbor
                for u, v in district_streets
                for neighbor in ([v] if u == district_id else ([u] if v == district_id else []))
            }
        )
        for district_id in districts
    }
    return graph

def _export_cache(
    cache_dir: Path,
    graph: nx.DiGraph,
    nodes_df: pd.DataFrame,
    links_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    distance_lookup: dict[tuple[int, int], float],
    travel_time_lookup: dict[tuple[int, int], float],
    district_centers_df: pd.DataFrame,
    district_paths_df: pd.DataFrame,
    summary: dict,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    nodes_df.to_csv(cache_dir / NODES_FILE, index=False)
    links_df.to_csv(cache_dir / LINKS_FILE, index=False)
    stations_df.to_csv(cache_dir / STATIONS_FILE, index=False)
    pd.DataFrame(
        [
            {
                "origin": origin,
                "destination": destination,
                "distance_km": distance,
                "travel_time_h": travel_time_lookup[(origin, destination)],
            }
            for (origin, destination), distance in sorted(distance_lookup.items())
        ]
    ).to_csv(cache_dir / DISTANCES_FILE, index=False)
    district_centers_df.to_csv(cache_dir / DISTRICT_CENTERS_FILE, index=False)
    district_paths_df.to_csv(cache_dir / DISTRICT_PATHS_FILE, index=False)
    (cache_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    city_network_payload = {
        "summary": summary,
        "nodes": nodes_df.sort_values("node").to_dict("records"),
        "links": links_df.sort_values(["init_node", "term_node"]).to_dict("records"),
        "stations": stations_df.sort_values("station_id").to_dict("records"),
        "district_centers": district_centers_df.sort_values("district_id").to_dict("records"),
        "district_paths": district_paths_df.sort_values(["origin_district", "destination_district"]).to_dict("records"),
        "distance_lookup": [
            {
                "origin": origin,
                "destination": destination,
                "distance_km": distance,
                "travel_time_h": travel_time_lookup[(origin, destination)],
            }
            for (origin, destination), distance in sorted(distance_lookup.items())
        ],
    }
    (cache_dir / CITY_NETWORK_FILE).write_text(
        json.dumps(city_network_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    shortest_paths = {
        int(origin): {int(destination): path for destination, path in destinations.items()}
        for origin, destinations in nx.all_pairs_dijkstra_path(graph, weight="free_flow_time_h")
    }
    with (cache_dir / SHORTEST_PATHS_FILE).open("wb") as handle:
        pickle.dump(shortest_paths, handle, protocol=pickle.HIGHEST_PROTOCOL)

def _load_cache(
    cache_dir: Path,
    config: dict | None = None,
) -> tuple[nx.DiGraph, dict[tuple[int, int], float], pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    nodes_df = pd.read_csv(cache_dir / NODES_FILE)
    links_df = pd.read_csv(cache_dir / LINKS_FILE)
    stations_df = pd.read_csv(cache_dir / STATIONS_FILE)
    distances_df = pd.read_csv(cache_dir / DISTANCES_FILE)
    district_centers_df = pd.read_csv(cache_dir / DISTRICT_CENTERS_FILE)
    district_paths_df = pd.read_csv(cache_dir / DISTRICT_PATHS_FILE)
    summary = json.loads((cache_dir / SUMMARY_FILE).read_text(encoding="utf-8"))
    # gridfix7 (S26): graph metadata from the effective configuration (dev44 to gridfix6 reloaded config/base.yaml here,
    # so a scenario's district map, charger counts or streets never reached the reconstructed graph)
    _net = (config or {}).get("network") if config is not None else None
    base_config = {"network": _net} if _net else load_config(resolve_path("config/base.yaml", project_root()))
    verification = base_config["network"]["verification"]
    districts = {int(key): value for key, value in base_config["network"]["districts"].items()}
    fixed_chargers_by_district = {
        int(key): int(value) for key, value in base_config["network"]["fixed_chargers_by_district"].items()
    }
    district_streets = [
        tuple(int(item) for item in pair) for pair in base_config["network"]["district_streets"]
    ]
    distance_lookup = {
        (int(row["origin"]), int(row["destination"])): float(row["distance_km"])
        for _, row in distances_df.iterrows()
    }
    travel_time_lookup = {
        (int(row["origin"]), int(row["destination"])): float(row["travel_time_h"])
        for _, row in distances_df.iterrows()
    }
    graph = _build_graph_from_frames(
        nodes_df=nodes_df,
        links_df=links_df,
        stations_df=stations_df,
        districts=districts,
        fixed_chargers_by_district=fixed_chargers_by_district,
        district_streets=district_streets,
    )
    graph.graph["cache_dir"] = str(cache_dir)
    graph.graph["network_summary"] = summary
    graph.graph["travel_time_lookup"] = travel_time_lookup
    graph.graph["district_center_nodes"] = {
        int(row["district_id"]): int(row["center_node"]) for _, row in district_centers_df.iterrows()
    }
    graph.graph["district_distance_lookup"] = {
        (int(row["origin_district"]), int(row["destination_district"])): float(row["distance_km"])
        for _, row in district_paths_df.iterrows()
    }
    graph.graph["district_travel_time_lookup"] = {
        (int(row["origin_district"]), int(row["destination_district"])): float(row["travel_time_h"])
        for _, row in district_paths_df.iterrows()
    }
    graph.graph["verification"] = verification
    return graph, distance_lookup, nodes_df, links_df, stations_df, summary

def _cache_exists(cache_dir: Path) -> bool:
    required = [
        NODES_FILE,
        LINKS_FILE,
        STATIONS_FILE,
        DISTANCES_FILE,
        SUMMARY_FILE,
        DISTRICT_CENTERS_FILE,
        DISTRICT_PATHS_FILE,
        CITY_NETWORK_FILE,
        SHORTEST_PATHS_FILE,
    ]
    return all((cache_dir / filename).exists() for filename in required)


# ---------------------------------------------------------------------------------------------- gridfix7 (S26)
CACHE_KEY_FILE = "network_cache_key.json"
DEFAULT_LAYOUT_SEED = 42


def _legacy_cache(config) -> bool:
    flags = (config or {}).get("_gf7_legacy") or {}
    return bool(flags.get("network_cache_trusted_by_presence", False))


def station_siting_seed(config) -> int:
    """gridfix7 (S26): seed of the station siting (sites and ports per site) of the six district network.

    dev44 to gridfix6 drew it from metadata.seed, the run's seed, but a run loaded any complete cache, so every
    production run used the layout of the run that first built its cache directory: seed 42 for data/network_cache_ls2p0,
    network_cache_ix_ports075 and network_cache_ix_ports150 (verified by rebuilding each with seeds 42, 100042, 200042
    against the production caches, read only: only 42 matches). The siting seed is now an explicit network input,
    network.layout_seed, default 42, part of the cache key, so a cache can be verified and a rebuild gives the production
    layout. The run seed still shuffles the 50/150/350 kW classes over the sites (master._build_station_inventory).
    Legacy switch network_cache_trusted_by_presence: metadata.seed, as before."""
    if _legacy_cache(config):
        return int(config["metadata"]["seed"])
    return int((config.get("network") or {}).get("layout_seed", DEFAULT_LAYOUT_SEED))
_KEY_EXCLUDED = {"cache_dir", "verification", "source"}


def _sha256_path(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def network_cache_inputs(config: dict) -> dict:
    """Every input the six district network builder reads: the network block (without the cache location, the
    verification targets and documentation keys) and the hashes of its source files."""
    net = config["network"]
    params = {str(k): net[k] for k in sorted(net, key=str) if str(k) not in _KEY_EXCLUDED and not str(k).startswith("_")}
    params["layout_seed"] = station_siting_seed(config)
    files = {}
    sioux = resolve_path(net["sioux_falls_dir"], project_root())
    for name in ("SiouxFalls_node.tntp", "SiouxFalls_net.tntp"):
        files[f"sioux_falls_dir/{name}"] = _sha256_path(sioux / name)
    for key in ("road_speed_source", "road_capacity_source"):
        if key in net:
            files[key] = _sha256_path(resolve_path(net[key], project_root()))
    return {"network_parameters": json.loads(json.dumps(params, sort_keys=True, default=str)), "source_files": files}


def network_cache_key(config: dict) -> str:
    import hashlib
    payload = json.dumps(network_cache_inputs(config), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def _cache_file_hashes(cache_dir: Path) -> dict:
    return {name: _sha256_path(cache_dir / name) for name in (NODES_FILE, LINKS_FILE, STATIONS_FILE, DISTANCES_FILE,
                                                               SUMMARY_FILE, DISTRICT_CENTERS_FILE, DISTRICT_PATHS_FILE)}


def _write_cache_key(cache_dir: Path, config: dict) -> None:
    payload = {"key": network_cache_key(config), "inputs": network_cache_inputs(config),
               "cache_files_sha256": _cache_file_hashes(cache_dir), "written_by": "evcn gridfix7 build_or_load_district_network"}
    (cache_dir / CACHE_KEY_FILE).write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def _frames_equal(cached: pd.DataFrame, rebuilt: pd.DataFrame, tol: float = 1e-9) -> tuple[bool, str]:
    import io
    rebuilt = pd.read_csv(io.StringIO(rebuilt.to_csv(index=False)))
    if list(cached.columns) != list(rebuilt.columns) or cached.shape != rebuilt.shape:
        return False, f"columns/shape {list(cached.columns)} {cached.shape} vs {list(rebuilt.columns)} {rebuilt.shape}"
    for col in cached.columns:
        a, b = cached[col], rebuilt[col]
        if pd.api.types.is_float_dtype(a) or pd.api.types.is_float_dtype(b):
            try:
                diff = (a.astype(float) - b.astype(float)).abs()
            except (TypeError, ValueError):
                return False, f"column {col} not numeric in both"
            scale = a.astype(float).abs().clip(lower=1.0)
            if bool(((diff > tol * scale) & ~(a.isna() & b.isna())).any()):
                return False, f"column {col} differs (max {float(diff.max()):.3e})"
        elif not a.astype(str).equals(b.astype(str)):
            return False, f"column {col} differs"
    return True, ""


def verify_network_cache(cache_dir: Path, config: dict) -> dict:
    """gridfix7 (S26): verify a complete six district cache against the effective network inputs; raise on mismatch.

    A cache written by gridfix7 carries network_cache_key.json: its key must equal the key of the effective inputs and
    its files must still have the recorded hashes. A cache written before gridfix7 (the production caches
    data/network_cache_ls2p0 and data/network_cache_test_congested) has no key file: the network is rebuilt in memory
    from the effective configuration (about 0.1 s) and the cached node, link, station, distance and summary tables must
    equal the rebuilt ones (floating point within 1e-9 relative: the cached coordinates carry 1e-16 noise). Nothing is
    written into an existing cache; the cached tables, not the rebuilt ones, are loaded, so verified runs behave as
    before."""
    cache_dir = Path(cache_dir)
    key = network_cache_key(config)
    key_file = cache_dir / CACHE_KEY_FILE
    if key_file.exists():
        recorded = json.loads(key_file.read_text(encoding="utf-8"))
        if recorded.get("key") != key:
            raise ValueError(f"network cache {cache_dir} was built from other network inputs (recorded key "
                             f"{str(recorded.get('key'))[:16]}..., effective {key[:16]}...); set network_override."
                             "force_rebuild_cache_key to a new name or remove the cache (gridfix7, S26)")
        now = _cache_file_hashes(cache_dir)
        changed = sorted(n for n, h in (recorded.get("cache_files_sha256") or {}).items() if now.get(n) != h)
        if changed:
            raise ValueError(f"network cache {cache_dir}: files changed after the cache was written: {changed} (gridfix7, S26)")
        return {"cache_dir": str(cache_dir), "status": "verified_by_key", "key": key}
    graph, distance_lookup, nodes_df, links_df, stations_df, summary, centers_df, paths_df, tt = build_six_district_network(config)
    problems = []
    for name, rebuilt in ((NODES_FILE, nodes_df), (LINKS_FILE, links_df), (STATIONS_FILE, stations_df),
                          (DISTRICT_CENTERS_FILE, centers_df), (DISTRICT_PATHS_FILE, paths_df)):
        ok, why = _frames_equal(pd.read_csv(cache_dir / name), rebuilt)
        if not ok:
            problems.append(f"{name}: {why}")
    cached_d = pd.read_csv(cache_dir / DISTANCES_FILE)
    rebuilt_d = pd.DataFrame([{"origin": o, "destination": d, "distance_km": v, "travel_time_h": tt[(o, d)]}
                              for (o, d), v in sorted(distance_lookup.items())])
    ok, why = _frames_equal(cached_d, rebuilt_d)
    if not ok:
        problems.append(f"{DISTANCES_FILE}: {why}")
    cached_s = json.loads((cache_dir / SUMMARY_FILE).read_text(encoding="utf-8"))
    rebuilt_s = json.loads(json.dumps(summary, sort_keys=True, default=str))
    for k in sorted(set(cached_s) | set(rebuilt_s)):
        a, b = cached_s.get(k), rebuilt_s.get(k)
        if isinstance(a, float) or isinstance(b, float):
            if a is None or b is None or abs(float(a) - float(b)) > 1e-9 * max(1.0, abs(float(a))):
                problems.append(f"{SUMMARY_FILE}: {k} {a!r} vs {b!r}")
        elif a != b:
            problems.append(f"{SUMMARY_FILE}: {k} {a!r} vs {b!r}")
    if problems:
        raise ValueError(f"network cache {cache_dir} does not match the effective network configuration (gridfix7, S26): "
                         + "; ".join(problems[:6]))
    return {"cache_dir": str(cache_dir), "status": "legacy_cache_verified_by_rebuild", "key": key}


def network_cache_verdict(config: dict) -> dict:
    """gridfix7 (S26), read only (dry validation): what a run of this configuration would do with its network cache."""
    net = config.get("network") or {}
    cache_dir = resolve_path(net.get("cache_dir", "data/network_cache"), project_root())
    try:
        if str(net.get("source", "")) == "berlin":
            from evcn.network.berlin_builder import verify_berlin_cache
            return verify_berlin_cache(Path(cache_dir))
        if not _cache_exists(Path(cache_dir)):
            return {"cache_dir": str(cache_dir), "status": "absent_would_build", "key": network_cache_key(config)}
        return verify_network_cache(Path(cache_dir), config)
    except Exception as exc:  # reported, not raised: the dry validation lists every configuration's verdict
        return {"cache_dir": str(cache_dir), "status": "error", "error": f"{type(exc).__name__}: {exc}"}
