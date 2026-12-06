from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from evcn.config import project_root, resolve_path, sha256_file

@dataclass(frozen=True)
class EVAgent:
    agent_id: int
    occupation: str
    has_job: bool
    vehicle_class: str
    vehicle_model: str
    soc_floor_percent: int
    battery_capacity_kwh: float
    energy_consumption_kwh_100km: float
    max_charge_power_dc_kw: int
    max_charge_power_ac_kw: int
    home_node: int
    home_district: int
    work_node: int | None
    work_district: int | None
    shop_node: int
    shop_district: int
    has_home_charging: bool
    has_work_charging: bool
    initial_soc: float
    home_charging_trigger_soc_percent: float = 70.0

def generate_population(
    population_config: dict,
    graph: nx.DiGraph,
    seed: int,
) -> tuple[pd.DataFrame, dict]:
    cfg = population_config["population"]
    rng = np.random.default_rng(seed)
    manufacturers = _load_manufacturer_soc_floors(cfg)
    node_weights = _build_node_weight_lookup(graph)
    occupation_labels, occupation_probs = _distribution_arrays(cfg["occupation_distribution"])
    vehicle_labels, vehicle_probs = _distribution_arrays(cfg["vehicle_class_distribution"])
    home_labels, home_probs = _distribution_arrays(cfg["home_district_shares"])
    records = []

    # These class-specific battery and consumption ranges come from –4.2
    # and are surfaced through config to keep the generator free of hidden numbers.
    # Home/work access rates follow D3 and final occupation shares follow D7 / A-50.
    for agent_id in range(1, int(cfg["num_agents"]) + 1):
        occupation = str(rng.choice(occupation_labels, p=occupation_probs))
        has_job = occupation != "unemployed"
        vehicle_class = str(rng.choice(vehicle_labels, p=vehicle_probs))
        model_row = _sample_manufacturer_row(rng, manufacturers[vehicle_class])
        class_cfg = cfg["vehicle_classes"][vehicle_class]
        home_district = int(rng.choice(home_labels, p=home_probs))
        home_node = _weighted_choice(
            rng=rng,
            values=graph.graph["district_interior_nodes"][home_district],
            weights=node_weights[home_district],
        )
        if has_job:
            work_district = _sample_work_district(rng, graph, cfg, home_district)
            work_node = _weighted_choice(
                rng=rng,
                values=graph.graph["district_interior_nodes"][work_district],
                weights=node_weights[work_district],
            )
            has_work_charging = rng.random() < float(cfg["work_access_by_district"][str(work_district)])
        else:
            work_district = None
            work_node = None
            has_work_charging = False
        shop_district = int(cfg["shop_district"])
        shop_node = _weighted_choice(
            rng=rng,
            values=graph.graph["district_interior_nodes"][shop_district],
            weights=node_weights[shop_district],
        )
        has_home_charging = rng.random() < float(cfg["home_access_by_district"][str(home_district)])

        # BUG-9: sample a per-agent home-charging trigger SOC (truncated normal).
        # Without per-agent triggers, every agent uses the same global threshold and
        # the "charge until ~90 %" plateau becomes a degenerate boundary: an agent
        # at 87 % SOC still fires home charging to 90 %. Spec: N(mean, std) clamped
        # to [min, max]; falls back to spec defaults if the config block is missing.
        trigger_spec = cfg.get(
            "home_charging_trigger_soc_percent",
            {"mean": 70.0, "std": 10.0, "min": 40.0, "max": 85.0},
        )
        home_charging_trigger_soc_percent = _sample_truncated_normal(rng, trigger_spec)

        agent = EVAgent(
            agent_id=agent_id,
            occupation=occupation,
            has_job=has_job,
            vehicle_class=vehicle_class,
            vehicle_model=str(model_row["model"]),
            soc_floor_percent=int(model_row["soc_floor_percent"]),
            battery_capacity_kwh=_sample_truncated_normal(rng, class_cfg["battery_capacity_kwh"]),
            energy_consumption_kwh_100km=_sample_truncated_normal(
                rng, class_cfg["energy_consumption_kwh_100km"]
            ),
            max_charge_power_dc_kw=int(class_cfg["max_charge_power_dc_kw"]),
            max_charge_power_ac_kw=int(class_cfg["max_charge_power_ac_kw"]),
            home_node=int(home_node),
            home_district=home_district,
            work_node=work_node,
            work_district=work_district,
            shop_node=int(shop_node),
            shop_district=shop_district,
            has_home_charging=bool(has_home_charging),
            has_work_charging=bool(has_work_charging),
            initial_soc=_sample_initial_soc(rng, cfg["initial_soc"]),
            home_charging_trigger_soc_percent=float(home_charging_trigger_soc_percent),
        )
        records.append(asdict(agent))

    population_df = pd.DataFrame(records).sort_values("agent_id").reset_index(drop=True)
    population_df["work_node"] = population_df["work_node"].astype("Int64")
    population_df["work_district"] = population_df["work_district"].astype("Int64")
    metadata = _build_population_metadata(population_df, cfg, seed)
    return population_df, metadata

def run_population_sanity_checks(
    population_df: pd.DataFrame,
    graph: nx.DiGraph,
    population_config: dict,
) -> dict:
    cfg = population_config["population"]
    checks = []
    checks.append(
        {
            "name": "total_agents_match_expected",
            "passed": len(population_df) == int(cfg["num_agents"]),
            "actual": len(population_df),
            "expected": int(cfg["num_agents"]),
        }
    )
    home_shares = population_df["home_district"].value_counts(normalize=True).to_dict()
    target_home_shares = {int(key): float(value) for key, value in cfg["home_district_shares"].items()}
    checks.append(
        {
            "name": "home_district_shares_match_expected",
            "passed": all(abs(home_shares.get(key, 0.0) - target_value) <= 0.01 for key, target_value in target_home_shares.items()),
            "actual": home_shares,
            "expected": target_home_shares,
        }
    )
    checks.append(
        {
            "name": "home_nodes_are_residential",
            "passed": bool(
                population_df["home_node"].map(lambda node: graph.nodes[int(node)]["district_type"] == "R").all()
            ),
        }
    )
    checks.append(
        {
            "name": "work_nodes_are_industrial_or_null",
            "passed": bool(
                population_df["work_node"]
                .dropna()
                .map(lambda node: graph.nodes[int(node)]["district_type"] == "I")
                .all()
            ),
        }
    )
    employed_mask = population_df["has_job"]
    checks.append(
        {
            "name": "employed_agents_have_work_nodes",
            "passed": bool(population_df.loc[employed_mask, "work_node"].notna().all()),
        }
    )
    unemployed_mask = population_df["occupation"] == "unemployed"
    checks.append(
        {
            "name": "unemployed_agents_have_no_work_assignment_or_work_charging",
            "passed": bool(
                population_df.loc[unemployed_mask, "work_node"].isna().all()
                and (population_df.loc[unemployed_mask, "has_work_charging"] == False).all()
            ),
        }
    )
    checks.append(
        {
            "name": "vehicle_battery_capacities_are_in_range",
            "passed": _vehicle_ranges_hold(population_df, cfg, field_name="battery_capacity_kwh"),
        }
    )
    checks.append(
        {
            "name": "home_and_work_nodes_are_not_identical",
            "passed": bool((
                population_df.loc[population_df["work_node"].notna(), "home_node"].astype(int)
                != population_df.loc[population_df["work_node"].notna(), "work_node"].astype(int)
            ).all()),
        }
    )
    expected_home_access = sum(
        float(cfg["home_district_shares"][district]) * float(cfg["home_access_by_district"][district])
        for district in cfg["home_district_shares"]
    )
    checks.append(
        {
            "name": "aggregate_home_access_matches_expected",
            "passed": abs(float(population_df["has_home_charging"].mean()) - expected_home_access) <= 0.02,
            "actual": float(population_df["has_home_charging"].mean()),
            "expected": expected_home_access,
        }
    )
    employed_work_access = float(population_df.loc[employed_mask, "has_work_charging"].mean())
    checks.append(
        {
            "name": "aggregate_work_access_among_employed_is_near_32_percent",
            "passed": abs(employed_work_access - 0.32) <= 0.03,
            "actual": employed_work_access,
            "expected": 0.32,
        }
    )
    passed_checks = sum(1 for item in checks if item["passed"])
    failed_checks = len(checks) - passed_checks
    return {
        "passed_checks": passed_checks,
        "failed_checks": failed_checks,
        "all_passed": failed_checks == 0,
        "checks": checks,
    }

def write_population_outputs(
    population_df: pd.DataFrame,
    metadata: dict,
    output_dir: str | Path,
    seed: int,
) -> dict[str, str]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    population_path = out_dir / f"population_35k_seed{seed}.csv"
    # metadata is written as JSON (json.dumps below); use the .json
    # extension so downstream tools can dispatch on extension correctly.
    metadata_path = out_dir / f"population_35k_seed{seed}.json"
    ordered_columns = [
        "agent_id",
        "occupation",
        "has_job",
        "vehicle_class",
        "vehicle_model",
        "soc_floor_percent",
        "battery_capacity_kwh",
        "energy_consumption_kwh_100km",
        "max_charge_power_dc_kw",
        "max_charge_power_ac_kw",
        "home_node",
        "home_district",
        "work_node",
        "work_district",
        "shop_node",
        "shop_district",
        "has_home_charging",
        "has_work_charging",
        "initial_soc",
        "home_charging_trigger_soc_percent",
    ]
    population_df[ordered_columns].to_csv(
        population_path,
        index=False,
        float_format="%.6f",
        lineterminator="\n",
    )
    metadata = dict(metadata)
    metadata["population_sha256"] = sha256_file(population_path)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "population_path": str(population_path),
        "metadata_path": str(metadata_path),
        "population_sha256": metadata["population_sha256"],
    }

def _build_population_metadata(population_df: pd.DataFrame, cfg: dict, seed: int) -> dict:
    network_cache_path = resolve_path(cfg["network_cache"], project_root())
    return {
        "population_metadata": {
            "version": "1.0",
            "generator_seed": seed,
            "generator_script": "src/evcn/agents/population.py",
            "num_agents": int(cfg["num_agents"]),
            "phase": cfg["phase"],
            "distributions": {
                "occupation": cfg["occupation_distribution"],
                "vehicle_class": cfg["vehicle_class_distribution"],
                "home_access_by_district": cfg["home_access_by_district"],
                "work_access_by_district": cfg["work_access_by_district"],
                "ev_share_by_residential_district": cfg["home_district_shares"],
            },
            "sources": cfg["sources"],
            "network_cache_hash": sha256_file(network_cache_path) if network_cache_path.exists() else None,
            "population_rows": int(len(population_df)),
        }
    }

def _load_manufacturer_soc_floors(cfg: dict) -> dict[str, list[dict]]:
    source_path = resolve_path(cfg["manufacturer_soc_source"], project_root())
    df = pd.read_csv(source_path, comment="#")
    df["class"] = df["class"].str.lower()
    return {
        vehicle_class: group.to_dict("records")
        for vehicle_class, group in df.groupby("class")
    }

def _build_node_weight_lookup(graph: nx.DiGraph) -> dict[int, np.ndarray]:
    weights = {}
    for district_id, nodes in graph.graph["district_interior_nodes"].items():
        node_weights = np.array([float(graph.nodes[int(node)]["activity_weight"]) for node in nodes], dtype=float)
        node_weights = node_weights / node_weights.sum()
        weights[int(district_id)] = node_weights
    return weights

def _distribution_arrays(distribution: dict[str, float]) -> tuple[list, np.ndarray]:
    labels = [int(label) if str(label).isdigit() else label for label in distribution.keys()]
    probabilities = np.array([float(probability) for probability in distribution.values()], dtype=float)
    return labels, probabilities / probabilities.sum()

def _sample_manufacturer_row(rng: np.random.Generator, rows: list[dict]) -> dict:
    return rows[int(rng.integers(0, len(rows)))]

def _sample_truncated_normal(rng: np.random.Generator, spec: dict) -> float:
    mean = float(spec["mean"])
    std = float(spec["std"])
    min_value = float(spec["min"])
    max_value = float(spec["max"])
    for _ in range(500):
        sampled_value = float(rng.normal(mean, std))
        if min_value <= sampled_value <= max_value:
            return sampled_value
    return float(np.clip(sampled_value, min_value, max_value))

def _sample_initial_soc(rng: np.random.Generator, spec) -> float:
    """Per-agent initial SOC. Accepts either a scalar (legacy single value)
    or a truncated-normal dict {distribution, mean, std, min, max}.

    default is truncnorm(55, 15) clip [20, 80] so
    most agents start in [30, 80] with a small low-SOC tail.
    """
    if isinstance(spec, (int, float)):
        return float(spec)
    if isinstance(spec, dict):
        dist = str(spec.get("distribution", "truncnorm")).lower()
        if dist in ("truncnorm", "truncated_normal", "tn"):
            return _sample_truncated_normal(rng, spec)
        if dist == "uniform":
            return float(rng.uniform(float(spec["min"]), float(spec["max"])))
    raise ValueError(f"Unrecognised initial_soc spec: {spec!r}")

def _weighted_choice(rng: np.random.Generator, values: list[int], weights: np.ndarray) -> int:
    return int(rng.choice(np.array(values, dtype=int), p=weights))

def _sample_work_district(
    rng: np.random.Generator,
    graph: nx.DiGraph,
    cfg: dict,
    home_district: int,
) -> int:
    tau = float(cfg["commute_tau_km"])
    candidate_weights = []
    candidate_districts = []
    for district_label, peak_load_mw in cfg["work_district_peak_loads_mw"].items():
        work_district = int(district_label)
        candidate_districts.append(work_district)
        distance_km = float(graph.graph["district_distance_lookup"][(home_district, work_district)])
        candidate_weights.append(float(peak_load_mw) * np.exp(-distance_km / tau))
    probabilities = np.array(candidate_weights, dtype=float)
    probabilities = probabilities / probabilities.sum()
    return int(rng.choice(np.array(candidate_districts, dtype=int), p=probabilities))

def _vehicle_ranges_hold(population_df: pd.DataFrame, cfg: dict, field_name: str) -> bool:
    for vehicle_class, class_cfg in cfg["vehicle_classes"].items():
        minimum = float(class_cfg[field_name]["min"])
        maximum = float(class_cfg[field_name]["max"])
        subset = population_df[population_df["vehicle_class"] == vehicle_class][field_name]
        if subset.empty:
            return False
        if not ((subset >= minimum) & (subset <= maximum)).all():
            return False
    return True
