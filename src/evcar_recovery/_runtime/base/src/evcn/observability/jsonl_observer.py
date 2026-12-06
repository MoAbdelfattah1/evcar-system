"""JSON-Lines (ndjson) observer.

Writes one JSON object per line to a `ticks.jsonl` file under the run's
results directory. The viz layer's replay mode reads this file to animate
finished runs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


class JSONLinesObserver:
    """Append-only ndjson writer.

    Usage:
        obs = JSONLinesObserver("data/results/runs/<id>/ticks.jsonl")
        register_observer(obs)
        # ... run engine ...
        obs.close()

    The file is opened lazily on the first event so that creating the
    observer does not touch the filesystem.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fh: Optional[object] = None

    def __call__(self, event: dict) -> None:
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a", encoding="utf-8")
        line = json.dumps(event, separators=(",", ":"), default=str)
        self._fh.write(line + "\n")  # type: ignore[attr-defined]
        self._fh.flush()  # type: ignore[attr-defined]

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()  # type: ignore[attr-defined]
            finally:
                self._fh = None
