"""Console-script entry points exposed by ``pyproject.toml`` ([project.scripts]).

gridfix7 (check S24): dev44 to gridfix6 wrapped scripts under ``<engine>/scripts/`` that this engine does not ship, so
every installed command failed with FileNotFoundError before doing any work. The commands are now implemented here and
call the engine directly:

    evcn-run CONFIG [--out DIR] [--sample N] [--days D] [--validate-only]
    evcn-generate-population [--config CONFIG] --out DIR [--seed S] [--num-agents N]
    evcn-build-network [--config CONFIG] [--cache-dir DIR]
    evcn-viz [...]                      (needs the optional extra 'viz': fastapi, uvicorn)

Relative paths inside configurations are resolved against the engine folder (evcn.config.project_root()), as in every
run of this engine.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load_any(path: str) -> dict:
    from evcn.config import load_config_like
    return dict(load_config_like(Path(path).resolve()))


def run_scenario_main(argv: list[str] | None = None) -> int:
    """Run one scenario configuration (JSON or YAML), or only validate it (``--validate-only``)."""
    p = argparse.ArgumentParser(prog="evcn-run", description="Run one EVCN scenario configuration.")
    p.add_argument("config", help="scenario configuration file (JSON or YAML)")
    p.add_argument("--out", help="output folder of this run (its name becomes the scenario id); default: the "
                                 "configuration's results_dir/scenario_id")
    p.add_argument("--sample", type=int, help="run a smoke sample of N drivers (run_mode smoke)")
    p.add_argument("--days", type=int, help="simulate D days instead of simulation.num_days")
    p.add_argument("--validate-only", action="store_true",
                   help="load, merge and validate the configuration (no simulation) and print the effective charging "
                        "parameters with their sources")
    a = p.parse_args(argv)
    cfg = _load_any(a.config)
    if a.out:
        out = Path(a.out).resolve()
        cfg["results_dir"] = str(out.parent)
        cfg["scenario_id"] = out.name
    if a.sample is not None:
        cfg["population_sample_size"] = int(a.sample); cfg["run_mode"] = "smoke"; cfg["allow_small_sample"] = True
    if a.days is not None:
        cfg.setdefault("simulation", {})["num_days"] = int(a.days)
        cfg.setdefault("audit", {})["simulation_num_days_override"] = int(a.days)
    if a.validate_only:
        from evcn.simulation.master import dry_validate_config
        res = dry_validate_config(cfg)
        print(json.dumps({"status": "valid", **res}, indent=1, sort_keys=True, default=str))
        return 0
    from evcn.simulation.master import run_simulation
    paths = run_simulation(cfg)
    print(json.dumps({"status": "done", "outputs": sorted(paths)}, indent=1))
    return 0


def generate_population_main(argv: list[str] | None = None) -> int:
    """Generate a deterministic EV population (config/population.yaml) on the scenario's network."""
    p = argparse.ArgumentParser(prog="evcn-generate-population", description="Generate an EV population file.")
    p.add_argument("--config", help="scenario configuration whose network is used (default: config/base.yaml)")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-agents", type=int, help="number of drivers (default: config/population.yaml)")
    p.add_argument("--cache-dir", help="network cache folder (default: the configuration's network.cache_dir)")
    a = p.parse_args(argv)
    from evcn.agents.population import generate_population, write_population_outputs
    from evcn.config import load_config, project_root, resolve_path
    from evcn.network.build_network import build_or_load_district_network
    from evcn.simulation.master import _materialize_runtime_config
    cfg = _materialize_runtime_config(_load_any(a.config) if a.config else {})
    if a.cache_dir:
        cfg["network"] = {**cfg["network"], "cache_dir": str(Path(a.cache_dir).resolve())}
    graph, *_ = build_or_load_district_network(cfg)
    pop_cfg = load_config(resolve_path("config/population.yaml", project_root()))
    if a.num_agents is not None:
        pop_cfg["population"]["num_agents"] = int(a.num_agents)
    df, meta = generate_population(pop_cfg, graph, int(a.seed))
    paths = write_population_outputs(df, meta, a.out, int(a.seed))
    print(json.dumps({"status": "done", "agents": int(len(df)), "outputs": paths}, indent=1, default=str))
    return 0


def build_network_main(argv: list[str] | None = None) -> int:
    """Build (or verify and load) the six district network cache of a configuration."""
    p = argparse.ArgumentParser(prog="evcn-build-network", description="Build or verify a network cache.")
    p.add_argument("--config", help="scenario configuration (default: config/base.yaml)")
    p.add_argument("--cache-dir", help="cache folder (default: the configuration's network.cache_dir)")
    a = p.parse_args(argv)
    from evcn.network.build_network import build_or_load_district_network
    from evcn.simulation.master import _materialize_runtime_config
    cfg = _materialize_runtime_config(_load_any(a.config) if a.config else {})
    if a.cache_dir:
        cfg["network"] = {**cfg["network"], "cache_dir": str(Path(a.cache_dir).resolve())}
    graph, _d, nodes, links, stations, summary = build_or_load_district_network(cfg)
    print(json.dumps({"status": "done", "cache": cfg.get("_gf7_network_cache"), "nodes": int(len(nodes)),
                      "links": int(len(links)), "stations": int(len(stations))}, indent=1, default=str))
    return 0


def viz_main(argv: list[str] | None = None) -> int:
    """Live dashboard (optional extra 'viz')."""
    try:
        from evcn.viz.enhanced import server
    except ModuleNotFoundError as exc:
        print(f"evcn-viz needs the optional dependencies of the 'viz' extra (pip install 'evcn-simulator[viz]'): {exc}",
              file=sys.stderr)
        return 2
    if argv is not None:
        sys.argv = [sys.argv[0], *argv]
    return int(server.main() or 0)


if __name__ == "__main__":
    sys.exit(run_scenario_main())
