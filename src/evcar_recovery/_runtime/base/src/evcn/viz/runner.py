"""Subprocess-based run manager.

We spawn the simulator in a child Python process and stream tick events back
over a multiprocessing.Queue. This:
  - keeps numpy/pandapower's heavy import cost out of the FastAPI worker
  - isolates the (potentially long-running, possibly crashing) simulation
  - lets us terminate cleanly via SIGTERM

The child process registers a callback observer that puts events onto the
queue. The parent (FastAPI app) drains the queue and broadcasts to all
WebSocket subscribers.
"""
from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

LOGGER = logging.getLogger(__name__)


def materialize_dashboard_config(base_cfg: dict, scenario_cfg: dict, overrides: dict | None) -> dict:
    """gridfix8 (check S41): base.yaml < scenario < dashboard overrides, merged recursively with the engine's
    authoritative evcn.config.merge_dicts at every nesting level. dev44 to gridfix7 replaced nested mappings one level
    deep in both the worker and preflight, so an override of charging_parameters_override.public_cost_normalization.min
    deleted the sibling max. Used by _worker_main and RunManager.preflight, so both see the same materialized config."""
    from evcn.config import merge_dicts  # noqa: PLC0415
    return merge_dicts(merge_dicts(base_cfg, scenario_cfg), dict(overrides or {}))


def _worker_main(
    *,
    config_path: str,
    overrides: dict,
    out_queue: "mp.Queue[Any]",
    src_root: str,
) -> None:
    """Child-process entrypoint. Imports happen here, not in the parent."""
    if src_root not in sys.path:
        sys.path.insert(0, src_root)
    try:
        from evcn.config import load_config, merge_dicts  # noqa: PLC0415
        from evcn.observability import (  # noqa: PLC0415
            JSONLinesObserver,
            register_observer,
        )
        from evcn.simulation.master import run_simulation  # noqa: PLC0415

        # Build runtime config from base + scenario, apply overrides
        project_root = Path(src_root).parent
        base_cfg = load_config(project_root / "config" / "base.yaml")
        scenario_cfg = load_config(config_path)
        # gridfix8 (check S41): the authoritative recursive merge (shared with preflight), not a one-level replacement
        runtime_cfg = materialize_dashboard_config(base_cfg, scenario_cfg, overrides)

        def _observer(event: dict) -> None:
            try:
                out_queue.put(event, timeout=5.0)
            except Exception:
                pass

        register_observer(_observer)

        # Persist a ticks.jsonl alongside the run so finished runs are replay-able.
        scenario_id = runtime_cfg.get("scenario_id", "unknown")
        results_dir = Path(runtime_cfg.get("results_dir", "data/results"))
        if not results_dir.is_absolute():
            results_dir = project_root / results_dir
        ticks_path = results_dir / scenario_id / "ticks.jsonl"
        try:
            jsonl_obs = JSONLinesObserver(ticks_path)
            register_observer(jsonl_obs)
        except Exception:
            jsonl_obs = None
        try:
            run_simulation(runtime_cfg)
        except Exception as exc:
            out_queue.put({
                "schema_version": 1, "type": "error",
                "run_id": runtime_cfg.get("scenario_id", "unknown"),
                "scenario_id": runtime_cfg.get("scenario_id", "unknown"),
                "wall_time": time.time(),
                "error": f"{type(exc).__name__}: {exc}"[:1000],
            })
    finally:
        try:
            if 'jsonl_obs' in locals() and jsonl_obs is not None:
                jsonl_obs.close()
        except Exception:
            pass
        try:
            out_queue.put({"type": "_eof"})
        except Exception:
            pass


@dataclass
class RunHandle:
    run_id: str
    scenario_id: str
    process: Optional[mp.Process]
    queue: "mp.Queue[Any]"
    status: str = "starting"  # starting | running | finished | error | stopped
    started_at: float = field(default_factory=time.time)
    last_event_at: float = field(default_factory=time.time)
    error: Optional[str] = None
    history: list[dict] = field(default_factory=list)  # last N events for late subscribers
    results_scope: str = ""


class RunManager:
    """Owns running and finished simulations.

    Concurrent-run cap is enforced. Finished runs keep a bounded history of
    the last few events so a late WebSocket subscriber can catch up.
    """

    def __init__(self, *, project_root: Path, max_concurrent: int = 2,
                 history_size: int = 200) -> None:
        self.project_root = project_root
        self.src_root = str(project_root / "src")
        self.max_concurrent = max_concurrent
        self.history_size = history_size
        self.runs: dict[str, RunHandle] = {}

    # ---- scenario discovery ----
    def list_scenarios(self) -> list[dict]:
        scenarios_dir = self.project_root / "config" / "scenarios"
        items = []
        if scenarios_dir.exists():
            for p in sorted(scenarios_dir.rglob("*.yaml")):
                if p.name.startswith("._"):
                    continue
                rel = p.relative_to(scenarios_dir)
                items.append({"id": p.stem, "path": str(rel), "abs": str(p)})
        return items

    def resolve_scenario(self, scenario_id: str) -> Optional[Path]:
        scenarios_dir = self.project_root / "config" / "scenarios"
        for p in scenarios_dir.rglob(f"{scenario_id}.yaml"):
            return p
        # fallback: treat as a path
        candidate = Path(scenario_id)
        if candidate.exists():
            return candidate
        return None

    # ---- preflight ----
    def preflight(self, scenario_id: str,
                  overrides: Optional[dict] = None) -> dict:
        """Validate that a scenario can run before spawning the worker.

        Catches the most common foot-guns surfaced from the issue tracker:
          * scenario YAML is missing or malformed
          * population_cache file does not exist on disk
          * population_sample_size is below the smoke-mode minimum
          * num_days / outage settings are out of range
          * outage districts reference unknown buses (default network only)

        Returns a dict {ok, errors, warnings, summary}. `errors` is a list of
        human-readable strings; non-empty errors means Start should be blocked.
        `warnings` are advisory and do not block.
        """
        from evcn.config import load_config, merge_dicts  # local import

        errors: list[str] = []
        warnings: list[str] = []

        config_path = self.resolve_scenario(scenario_id)
        if config_path is None:
            raise FileNotFoundError(f"scenario not found: {scenario_id}")
        try:
            scenario_cfg = load_config(config_path)
        except Exception as exc:
            return {
                "ok": False,
                "errors": [f"scenario YAML parse failed: {exc}"],
                "warnings": [],
                "summary": {},
            }
        try:
            base_cfg = load_config(self.project_root / "config" / "base.yaml")
        except Exception as exc:
            return {
                "ok": False,
                "errors": [f"config/base.yaml parse failed: {exc}"],
                "warnings": [],
                "summary": {},
            }
        # gridfix8 (check S41): the same recursive merge as the worker, so preflight checks the configuration that runs
        runtime_cfg = materialize_dashboard_config(base_cfg, scenario_cfg, overrides)

        # 1) population cache file exists
        pop_rel = runtime_cfg.get(
            "population_cache",
            "data/population_cache/population_35k_seed42.csv",
        )
        pop_path = Path(pop_rel)
        if not pop_path.is_absolute():
            pop_path = self.project_root / pop_path
        if not pop_path.exists():
            errors.append(
                f"population cache not found: {pop_rel}\n"
                "Run `make population` (or `python scripts/generate_population.py "
                "--population-config config/quickstart_population.yaml`) before starting."
            )

        # 2) population_sample_size vs smoke-mode minimum
        sample = int(runtime_cfg.get("population_sample_size", 0) or 0)
        run_mode = str(runtime_cfg.get("run_mode", "")).lower()
        allow_small = bool(runtime_cfg.get("allow_small_sample", False))
        if sample > 0 and sample < 3500 and not allow_small:
            errors.append(
                f"population_sample_size={sample} is below the smoke-mode "
                "minimum (3500) and allow_small_sample is not set. Either raise "
                "the sample, or set allow_small_sample: true (smoke mode)."
            )
        if sample <= 0:
            warnings.append(
                "population_sample_size is 0 or unset — the engine will use "
                "the full population from the cache."
            )

        # 3) num_days is a positive integer in a reasonable range
        sim = runtime_cfg.get("simulation", {}) or {}
        n_days = sim.get("num_days")
        if not isinstance(n_days, int) or n_days <= 0:
            errors.append(
                f"simulation.num_days must be a positive int (got {n_days!r})."
            )
        elif n_days > 60:
            warnings.append(
                f"simulation.num_days={n_days} is high — wall-time will be long."
            )

        # 4) outage block sanity
        outage = runtime_cfg.get("outage", {}) or {}
        if outage.get("enabled"):
            districts = outage.get("outage_districts") or []
            if not districts:
                errors.append(
                    "outage.enabled=True but outage_districts is empty."
                )
            # Resolve allowed zone ids from the active network bundle.
            allowed_zones: set[int]
            try:
                from evcn.network.network_source import load_network_bundle
                bundle = load_network_bundle(runtime_cfg)
                allowed_zones = set(int(z) for z in bundle.zone_to_bus.keys())
            except Exception:
                allowed_zones = set(range(1,59)) if runtime_cfg.get("network",{}).get("source")=="berlin" else {1, 2, 3, 4, 5, 6}
            for d in districts:
                if not isinstance(d, int) or d not in allowed_zones:
                    errors.append(
                        f"outage_districts contains invalid id {d!r} — the "
                        f"active network defines zones {sorted(allowed_zones)}."
                    )
            duration = outage.get("outage_duration_h", 0)
            if duration is None or float(duration) <= 0:
                errors.append(
                    "outage.enabled=True but outage_duration_h is not positive."
                )
            start = outage.get("outage_start_hour", 0)
            if start is None or not (0 <= float(start) < 24):
                errors.append(
                    f"outage_start_hour must be in [0, 24) (got {start!r})."
                )

        # 5) injection day vs num_days
        inj = outage.get("injection_day") if outage.get("enabled") else None
        if isinstance(inj, int) and isinstance(n_days, int) and (
            inj < 1 or inj > n_days
        ):
            errors.append(
                f"outage.injection_day={inj} is outside [1, {n_days}]."
            )

        # 6) network.source — block experimental sources until engine integration ships
        net_cfg = runtime_cfg.get("network", {}) or {}
        net_source = str(net_cfg.get("source", "builtin_six_district") or "builtin_six_district")
        ENGINE_SUPPORTED_NET_SOURCES = {"builtin_six_district", "berlin"}
        if net_source not in ENGINE_SUPPORTED_NET_SOURCES:
            errors.append(
                f"network.source = '{net_source}' is not yet engine-supported. "
                f"Supported: {sorted(ENGINE_SUPPORTED_NET_SOURCES)}. "
                "The dashboard renders the topology for the others, but "
                "running the simulation on them requires the engine swap "
                "(tracked under docs/networks.md). Pick the default to run."
            )

        # 7) results dir is writable
        results_rel = runtime_cfg.get("results_dir", "data/results")
        results_path = Path(results_rel)
        if not results_path.is_absolute():
            results_path = self.project_root / results_path
        try:
            results_path.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            errors.append(f"results_dir not writable: {exc}")

        summary = {
            "scenario_id": scenario_id,
            "config_path": str(config_path),
            "num_days": n_days,
            "population_cache": str(pop_path),
            "population_sample_size": sample,
            "outage_enabled": bool(outage.get("enabled")),
        }
        return {
            "ok": not errors,
            "errors": errors,
            "warnings": warnings,
            "summary": summary,
            # gridfix8 (check S41): the fully materialized configuration preflight approved (the worker builds the same)
            "materialized_config": runtime_cfg,
        }

    # ---- lifecycle ----
    def active_runs(self) -> list[RunHandle]:
        return [r for r in self.runs.values() if r.status in ("starting", "running")]

    def start(self, scenario_id: str, overrides: Optional[dict] = None) -> RunHandle:
        if len(self.active_runs()) >= self.max_concurrent:
            raise RuntimeError(f"max_concurrent ({self.max_concurrent}) reached")
        config_path = self.resolve_scenario(scenario_id)
        if config_path is None:
            raise FileNotFoundError(f"scenario not found: {scenario_id}")

        run_id = uuid.uuid4().hex[:12]
        ctx = mp.get_context("spawn")
        q: mp.Queue[Any] = ctx.Queue(maxsize=1024)
        # propagate run_id into the runtime config so the engine emits it
        ov = dict(overrides or {})
        ov["run_id"] = run_id
        # Each dashboard run owns a distinct output root; the engine appends scenario_id.
        ov["results_dir"] = str(self.project_root / "data" / "results" / "runs" / run_id)
        proc = ctx.Process(
            target=_worker_main,
            kwargs={
                "config_path": str(config_path),
                "overrides": ov,
                "out_queue": q,
                "src_root": self.src_root,
            },
            daemon=True,
        )
        proc.start()
        handle = RunHandle(
            run_id=run_id, scenario_id=scenario_id, process=proc, queue=q, status="running",
            results_scope=f"runs/{run_id}/{scenario_id}",
        )
        self.runs[run_id] = handle
        LOGGER.info("started run %s scenario=%s pid=%s", run_id, scenario_id, proc.pid)
        return handle

    def stop(self, run_id: str) -> bool:
        h = self.runs.get(run_id)
        if h is None or h.process is None:
            return False
        if h.process.is_alive():
            h.process.terminate()
            h.process.join(timeout=5)
            if h.process.is_alive():
                h.process.kill()
        h.status = "stopped"
        return True

    def status(self, run_id: str) -> Optional[dict]:
        h = self.runs.get(run_id)
        if h is None:
            return None
        return {
            "run_id": h.run_id,
            "scenario_id": h.scenario_id,
            "status": h.status,
            "started_at": h.started_at,
            "last_event_at": h.last_event_at,
            "error": h.error,
            "alive": bool(h.process and h.process.is_alive()),
        }

    def record(self, run_id: str, event: dict) -> None:
        h = self.runs.get(run_id)
        if h is None:
            return
        h.last_event_at = time.time()
        if event.get("type") == "error":
            h.status = "error"
            h.error = event.get("error")
        elif event.get("type") == "run_end":
            h.status = "finished"
        if len(h.history) >= self.history_size:
            h.history.pop(0)
        h.history.append(event)
