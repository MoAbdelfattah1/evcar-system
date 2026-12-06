"""Read-only recording catalog with explicit case and run-window identity."""
from pathlib import Path
from functools import lru_cache
import json
import pandas as pd

@lru_cache(maxsize=64)
def _describe(path, stamp):
    p = Path(path)
    cfg = json.loads((p / "config_snapshot.json").read_text())
    sidecar = p / "dashboard_recording.json"
    extra = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    case = "berlin" if cfg.get("network", {}).get("source") == "berlin" else "rbts"
    year = str(cfg["access_year"]) if "access_year" in cfg else (None if case == "berlin" else "today")
    frame = pd.read_csv(p / "aggregated_metrics.csv", usecols=["day"])
    days = sorted(int(x) for x in frame.day.unique())
    warmup = int(cfg.get("simulation", {}).get("warmup_days", 0))
    sample = cfg.get("population_sample_size")
    simulation_days = len(days)
    name = cfg.get("scenario_id", p.name)
    operation = "Outage operation" if cfg.get("outage", {}).get("enabled") else "Normal operation"
    horizon = f" · {year or 'unspecified horizon'}" if case == "berlin" else ""
    sample_label = f"{int(sample):,}" if sample is not None else "Unspecified"
    label = extra.get("label", f"{case.upper() if case == 'rbts' else 'Berlin'}{horizon} · {operation} · {sample_label} EVs · {simulation_days} days")
    return {
        "case": case, "year": year, "label": label, "scenario": name,
        "sample_size": sample, "days": days, "warmup_days": warmup,
        "production_days": sum(day > warmup for day in days),
        "seed": cfg.get("seed", cfg.get("metadata", {}).get("seed")),
        "lineage": extra.get("lineage", "Run source and configuration are stored with this recording."),
        "trajectory_available": (p / "movement_events.csv").is_file() and (p / "routes.jsonl").is_file(),
        "station_position_policy": extra.get("station_position_policy", "complete_inventory"),
        "station_inventory_verified": extra.get("station_inventory_verified", not bool(extra.get("imported_from"))),
        "replay_available": (p / "ticks.jsonl").is_file(),
        "trajectory_status": extra.get("trajectory_status", "Complete saved routes are required for driving-position replay."),
    }

def describe(path, stamp=None):
    p = Path(path)
    names = ['aggregated_metrics.csv', 'config_snapshot.json', 'dashboard_recording.json',
             'movement_events.csv', 'routes.jsonl', 'causal_execution_manifest.json']
    current = tuple((p / name).stat().st_mtime_ns if (p / name).exists() else 0 for name in names)
    return _describe(str(p), current)


def catalog(engine):
    base = Path(engine) / "data/results"
    out = []
    for metrics in base.rglob("aggregated_metrics.csv"):
        if not (metrics.parent / "config_snapshot.json").is_file():
            continue
        try:
            item = describe(str(metrics.parent), metrics.stat().st_mtime_ns)
            ticks = metrics.parent / "ticks.jsonl"
            out.append({**item, "id": str(metrics.parent.relative_to(base)),
                        "abs_dir": str(metrics.parent), "mtime": metrics.stat().st_mtime,
                        "size_bytes": ticks.stat().st_size if ticks.exists() else 0})
        except (ValueError, KeyError, OSError):
            continue
    return sorted(out, key=lambda item: (item["production_days"] >= 7, item["trajectory_available"], item["mtime"]), reverse=True)
