"""Add the roads, charging stations, homes, workplaces and shops of the six district case to the EVCAR results dashboard.

The dashboard draws the six district case with the district outlines only, because its road layout is adapted from the
Sioux Falls test network, which Transportation Networks for Research provides for academic research use without an open
licence; the software therefore leaves it out. The six district dataset holds the road and station tables and the
population of the EVCAR examples (the inputs that `evcar prepare` checks). This command reads them from the user's own copy
of the dataset, builds the map in the way the dashboard was built, and writes it to `evcar_dashboard/data/maps_local.js`.
The dashboard then draws it.

The map holds, for each road node, its position on the dashboard map; for each road, its two end nodes; for each of the
132 charging stations, in the order of its id, the position of its road node; and the number of homes of EV owners,
workplaces and shops and other destinations at each road node (from the population of 3,500 EVs). Map positions are the
network coordinates relative to the centre of the network, times 30, rounded to five decimals. The command first checks the
four input files against their stored checksums, then checks the result against checksums of the original map of the
dashboard, and writes nothing when either differs. It runs no simulation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
REFERENCE = PACKAGE / "_dashboard_map" / "original_map.json"
FILE_NAME = "maps_local.js"
DATA_NAME = "maps_local"
SCALE = 30.0
PARTS = ("nodes", "edges", "stations", "places", "places_max")
NETWORK = "evcar_surrogate3500/network_cache_exp19/"
INPUTS = {"nodes": NETWORK + "district_nodes.csv", "links": NETWORK + "district_links.csv",
          "stations": NETWORK + "district_stations.csv",
          "population": "evcar_surrogate3500/population/population_3500_seed42_surrogate_exp5.csv"}


def add_parser(sub) -> None:
    p = sub.add_parser("dashboard-map", help="Add the roads, charging stations, homes, workplaces and shops of the six district "
                                             "case to the dashboard map, from your own copy of the six district dataset; runs no "
                                             "simulation.")
    p.add_argument("--data-dir", required=True, help="The EVCAR inputs of the six district dataset, as for prepare "
                                                     "(evcn_case_data/six_district_recovery).")
    p.add_argument("--dashboard", help="Dashboard folder (the folder with index.html); default: evcar_dashboard of this source copy.")
    p.add_argument("--replace", action="store_true", help="Replace a map file of the dashboard that differs from the new one.")


def _dashboard(value) -> Path:
    folder = Path(value).expanduser().resolve() if value else PACKAGE.parent.parent / "evcar_dashboard"
    if not (folder / "index.html").is_file() or not (folder / "data" / "maps.js").is_file():
        raise ValueError(f"No results dashboard in {folder}; name the dashboard folder with --dashboard.")
    return folder


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def input_files(data_dir) -> dict:
    """The four input files in the dataset, each checked against the checksum stored for the EVCAR examples."""
    from .cli import HERE, data_mapping
    mapping = data_mapping(data_dir, include_saved_routes=False)
    expected = json.loads((HERE / "_inputs" / "data_identity.json").read_text())
    files, missing, different = {}, [], []
    for key, rel in INPUTS.items():
        groups = [g for g in mapping if rel.startswith(g + "/")]
        path = mapping[max(groups, key=len)] / rel[len(max(groups, key=len)) + 1:] if groups else None
        if path is None or not path.is_file():
            missing.append(rel.rsplit("/", 1)[-1])
        elif _digest(path) != expected[rel]:
            different.append(rel.rsplit("/", 1)[-1])
        else:
            files[key] = path
    if missing:
        raise ValueError("The six district data hold no " + ", ".join(missing) + ". Name the EVCAR inputs of the six district "
                         "dataset (evcn_case_data/six_district_recovery) with --data-dir.")
    if different:
        raise ValueError("These files differ from the inputs of the EVCAR examples: " + ", ".join(different) + "; nothing was written.")
    return files


def _rows(path: Path) -> list:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def place_counts(population_csv: Path) -> tuple:
    """Homes, workplaces and shops at each road node, most frequent first, counted as the dashboard was built."""
    import pandas as pd
    table = pd.read_csv(population_csv, usecols=lambda name: name in {"home_node", "work_node", "shop_node"})
    places = {}
    for kind in ("home", "work", "shop"):
        column = kind + "_node"
        counts = table[column].dropna().astype(int).value_counts().to_dict() if column in table.columns else {}
        places[kind] = {str(int(node)): int(n) for node, n in counts.items()}
    return places, {kind: max(places[kind].values(), default=0) for kind in places}


def build_layer(nodes_csv: Path, links_csv: Path, stations_csv: Path, population_csv: Path) -> dict:
    nodes_raw = _rows(nodes_csv)
    xs = [float(r["x"]) for r in nodes_raw]
    ys = [float(r["y"]) for r in nodes_raw]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2

    def position(x: float, y: float) -> tuple:
        return (x - cx) * SCALE, (y - cy) * SCALE

    where, nodes = {}, []
    for r in nodes_raw:
        node = int(r["node"])
        where[node] = position(float(r["x"]), float(r["y"]))
        nodes.append([node, round(where[node][0], 5), round(where[node][1], 5)])
    edges = [[int(r["init_node"]), int(r["term_node"])] for r in _rows(links_csv)
             if int(r["init_node"]) in where and int(r["term_node"]) in where]
    stations = []
    for r in sorted(_rows(stations_csv), key=lambda r: int(r["station_id"])):
        node = int(r["node"])
        x, y = where[node] if node in where else position(float(r.get("x", 0.0)), float(r.get("y", 0.0)))
        stations.append([round(x, 5), round(y, 5)])
    places, places_max = place_counts(population_csv)
    return {"nodes": nodes, "edges": edges, "stations": stations, "places": places, "places_max": places_max}


def part_checksum(value, sort_keys: bool = False) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), allow_nan=False, sort_keys=sort_keys).encode()).hexdigest()


def differing_parts(layer: dict, reference: dict) -> list:
    """Parts that differ from the original map; the counts per node are compared regardless of their order."""
    return [name for name in PARTS if part_checksum(layer.get(name), name == "places") != reference["parts"].get(name)]


def data_file_text(layer: dict) -> str:
    return (f'window.EVCAR_DATA=window.EVCAR_DATA||{{}};window.EVCAR_DATA["{DATA_NAME}"]='
            + json.dumps(layer, separators=(",", ":"), allow_nan=False) + ";\n")


def main(args) -> int:
    target = _dashboard(args.dashboard) / "data" / FILE_NAME
    files = input_files(args.data_dir)
    layer = build_layer(files["nodes"], files["links"], files["stations"], files["population"])
    differ = differing_parts(layer, json.loads(REFERENCE.read_text(encoding="utf-8")))
    if differ:
        raise ValueError("The map built from these files differs from the original map of the dashboard ("
                         + ", ".join(differ) + "); nothing was written.")
    text = data_file_text(layer)
    status = "written"
    if target.exists():
        if target.read_text(encoding="utf-8") == text:
            status = "unchanged, the dashboard already holds this map"
        elif not args.replace:
            raise ValueError(f"{target} exists and differs from the new map; add --replace to replace it.")
    if status == "written":
        temporary = target.with_name(target.name + ".partial")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, target)
    print(json.dumps({"dashboard_map": str(target), "status": status, "input_check": "passed",
                      "equal_to_the_original_dashboard_map": True,
                      "road_nodes": len(layer["nodes"]), "roads": len(layer["edges"]), "charging_stations": len(layer["stations"]),
                      "nodes_with_homes_workplaces_shops": {k: len(v) for k, v in layer["places"].items()},
                      "simulation_started": False}, indent=2))
    return 0
