"""Parameter sweep coordinator.

A sweep is a list of N runs that share a base scenario but each apply a
different value for a single parameter (dotted path, e.g.
`charging_parameters_override.queue_wait_max_h`). The runs execute
sequentially through the existing `RunManager`, so the per-run cap and
isolation guarantees are preserved.

Sweep state lives in memory only — finished runs are also persisted to disk
by the engine itself (ticks.jsonl + run_metadata.json), so a server restart
loses the sweep timeline but not the underlying run results.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

LOGGER = logging.getLogger(__name__)


@dataclass
class SweepRun:
    value: Any
    overrides: dict
    run_id: Optional[str] = None
    status: str = "queued"   # queued | running | finished | error | stopped
    error: Optional[str] = None
    started_at: Optional[float] = None
    finished_at: Optional[float] = None


@dataclass
class SweepHandle:
    sweep_id: str
    scenario_id: str
    key: str
    base_overrides: dict
    runs: list[SweepRun]
    started_at: float = field(default_factory=time.time)
    status: str = "running"   # running | finished | stopped
    cancel_requested: bool = False

    def to_dict(self) -> dict:
        return {
            "sweep_id": self.sweep_id,
            "scenario_id": self.scenario_id,
            "key": self.key,
            "status": self.status,
            "started_at": self.started_at,
            "n_total": len(self.runs),
            "n_done": sum(1 for r in self.runs if r.status in ("finished", "error", "stopped")),
            "runs": [
                {
                    "value": r.value,
                    "run_id": r.run_id,
                    "status": r.status,
                    "error": r.error,
                    "started_at": r.started_at,
                    "finished_at": r.finished_at,
                } for r in self.runs
            ],
        }


def _set_dotted(d: dict, path: str, value: Any) -> None:
    """Set a dotted path on a nested dict, creating sub-dicts as needed."""
    keys = path.split(".")
    cur = d
    for k in keys[:-1]:
        nxt = cur.get(k)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[k] = nxt
        cur = nxt
    cur[keys[-1]] = value


class SweepManager:
    """Owns active and recent sweeps."""

    def __init__(self) -> None:
        self.sweeps: dict[str, SweepHandle] = {}

    def list(self) -> list[dict]:
        return [s.to_dict() for s in self.sweeps.values()]

    def get(self, sweep_id: str) -> Optional[dict]:
        s = self.sweeps.get(sweep_id)
        return s.to_dict() if s is not None else None

    def cancel(self, sweep_id: str) -> bool:
        s = self.sweeps.get(sweep_id)
        if s is None:
            return False
        s.cancel_requested = True
        return True

    def start(
        self,
        *,
        scenario_id: str,
        key: str,
        values: list[Any],
        base_overrides: Optional[dict] = None,
    ) -> SweepHandle:
        if not key or "." not in key and key.strip() == "":
            raise ValueError("key must be a non-empty (optionally dotted) path")
        if not values:
            raise ValueError("values must be a non-empty list")
        sweep_id = "sw_" + uuid.uuid4().hex[:10]
        runs: list[SweepRun] = []
        for v in values:
            ov = deepcopy(base_overrides or {})
            # Each run owns every nested parameter mapping; later values
            # must not mutate an earlier queued run or the saved base.
            _set_dotted(ov, key, v)
            runs.append(SweepRun(value=v, overrides=ov))
        handle = SweepHandle(
            sweep_id=sweep_id,
            scenario_id=scenario_id,
            key=key,
            base_overrides=deepcopy(base_overrides or {}),
            runs=runs,
        )
        self.sweeps[sweep_id] = handle
        LOGGER.info("sweep %s queued: %d runs over %s", sweep_id, len(runs), key)
        return handle

    async def execute(
        self,
        handle: SweepHandle,
        *,
        run_manager,           # avoid circular import via duck-typing
        wait_between_polls: float = 1.0,
    ) -> None:
        """Drive runs sequentially; coroutine that returns when sweep ends.

        We poll the RunManager's run handle for completion. The engine
        already produces ticks.jsonl + run_metadata.json on completion, so
        the sweep doesn't need to capture metrics here — the consumer can
        cross-reference each run by `run_id` afterwards.
        """
        for run in handle.runs:
            if handle.cancel_requested:
                run.status = "stopped"
                continue
            try:
                run.started_at = time.time()
                run.status = "running"
                rh = run_manager.start(
                    scenario_id=handle.scenario_id,
                    overrides=run.overrides,
                )
                run.run_id = rh.run_id
            except Exception as exc:
                run.status = "error"
                run.error = f"{type(exc).__name__}: {exc}"
                run.finished_at = time.time()
                LOGGER.warning("sweep run failed to start: %s", exc)
                continue
            # poll until the run finishes / errors / is stopped
            while True:
                if handle.cancel_requested:
                    run_manager.stop(rh.run_id)
                rh = run_manager.runs.get(run.run_id)
                if rh is None:
                    run.status = "error"
                    run.error = "run handle disappeared"
                    break
                if rh.status in ("finished", "error", "stopped"):
                    run.status = rh.status
                    run.error = rh.error
                    run.finished_at = time.time()
                    break
                await asyncio.sleep(wait_between_polls)
        handle.status = "stopped" if handle.cancel_requested else "finished"
        LOGGER.info("sweep %s ended (status=%s)", handle.sweep_id, handle.status)
