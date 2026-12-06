from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import pandas as pd
from pandas.api.types import pandas_dtype
from pandas.core.dtypes.cast import find_common_type


_CSV_KWARGS = {
    "index": False,
    "float_format": "%.6f",
    "lineterminator": "\n",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _csv_shape(path: Path) -> tuple[list[str], int]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            return [], 0
        return header, sum(1 for _ in reader)


class DailyCsvSpool:
    """Crash-safe daily CSV spool with atomic canonical finalization.

    Each daily frame is rendered once with the simulator's canonical CSV
    settings. Finalization concatenates the already-rendered bytes and never
    holds either all daily frames or a second full output frame in memory.
    A manifest is committed atomically after each part, allowing an interrupted
    run to replace the repeated day rather than duplicate it.
    """

    FORMAT = "evcn_daily_csv_spool_v1"

    def __init__(
        self,
        results_root: Path,
        dataset: str,
        *,
        reset: bool = False,
        resume: bool = False,
        sort_by: list[str] | None = None,
    ) -> None:
        self.results_root = Path(results_root)
        self.dataset = str(dataset)
        self.sort_by = list(sort_by or [])
        self.spool_root = self.results_root / ".evcn_output_spool_v31"
        self.manifest_path = self.spool_root / f"{self.dataset}.manifest.json"
        self.final_path = self.results_root / f"{self.dataset}.csv"
        self.spool_root.mkdir(parents=True, exist_ok=True)
        if reset:
            self._reset_dataset()
        self._manifest = self._load_manifest()
        if resume and not self._manifest["parts"] and self.final_path.exists():
            self._adopt_existing_final()

    @property
    def has_parts(self) -> bool:
        return bool(self._manifest["parts"])

    def _empty_manifest(self) -> dict:
        return {
            "format": self.FORMAT,
            "dataset": self.dataset,
            "sort_by": self.sort_by,
            "parts": [],
        }

    def _load_manifest(self) -> dict:
        if not self.manifest_path.exists():
            return self._empty_manifest()
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") != self.FORMAT or manifest.get("dataset") != self.dataset:
            raise ValueError(f"Incompatible spool manifest: {self.manifest_path}")
        if list(manifest.get("sort_by") or []) != self.sort_by:
            raise ValueError(f"Spool sort contract changed: {self.manifest_path}")
        return manifest

    def _reset_dataset(self) -> None:
        prefix = f"{self.dataset}."
        for path in self.spool_root.glob(f"{prefix}*"):
            if path.is_file():
                path.unlink()
        if self.final_path.exists():
            self.final_path.unlink()

    def _commit_manifest(self) -> None:
        temp_path = self.manifest_path.with_suffix(".json.tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(self._manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, self.manifest_path)

    def _adopt_existing_final(self) -> None:
        header, row_count = _csv_shape(self.final_path)
        if not header:
            return
        part_path = self.spool_root / f"{self.dataset}.sequence_000000.csv"
        temp_path = part_path.with_suffix(".csv.tmp")
        shutil.copyfile(self.final_path, temp_path)
        os.replace(temp_path, part_path)
        self._manifest["parts"] = [{
            "sequence": 0,
            "day": 0,
            "filename": part_path.name,
            "rows": row_count,
            "header": header,
            "sha256": _sha256(part_path),
            "adopted_final": True,
        }]
        self._commit_manifest()

    def write_day(self, day: int, frame: pd.DataFrame) -> None:
        day = int(day)
        existing = {int(part["day"]): part for part in self._manifest["parts"]}
        previous = existing.pop(day, None)
        if previous is not None:
            previous_path = self.spool_root / previous["filename"]
            if previous_path.exists():
                previous_path.unlink()
        if frame is None or frame.empty:
            self._manifest["parts"] = sorted(existing.values(), key=lambda item: int(item["sequence"]))
            self._commit_manifest()
            return
        rendered = frame
        if self.sort_by:
            missing = [column for column in self.sort_by if column not in rendered.columns]
            if missing:
                raise ValueError(f"Missing spool sort columns for {self.dataset}: {missing}")
            rendered = rendered.sort_values(self.sort_by).reset_index(drop=True)
        sequence = day + 1
        part_path = self.spool_root / f"{self.dataset}.day_{day:06d}.csv"
        temp_path = part_path.with_suffix(".csv.tmp")
        rendered.to_csv(temp_path, **_CSV_KWARGS)
        os.replace(temp_path, part_path)
        header, row_count = _csv_shape(part_path)
        existing[day] = {
            "sequence": sequence,
            "day": day,
            "filename": part_path.name,
            "rows": row_count,
            "header": header,
            "sha256": _sha256(part_path),
            "adopted_final": False,
        }
        self._manifest["parts"] = sorted(existing.values(), key=lambda item: int(item["sequence"]))
        self._commit_manifest()

    def finalize(self, *, cleanup: bool = True) -> Path | None:
        parts = sorted(self._manifest["parts"], key=lambda item: int(item["sequence"]))
        if not parts:
            existing = self.final_path if self.final_path.exists() else None
            if cleanup:
                if self.manifest_path.exists():
                    self.manifest_path.unlink()
                try:
                    self.spool_root.rmdir()
                except OSError:
                    pass
            return existing
        expected_header: list[str] | None = None
        expected_rows = 0
        temp_final = self.final_path.with_suffix(".csv.v31.tmp")
        with temp_final.open("wb") as target:
            for index, part in enumerate(parts):
                part_path = self.spool_root / part["filename"]
                if not part_path.exists():
                    raise FileNotFoundError(f"Missing spool part: {part_path}")
                if _sha256(part_path) != part["sha256"]:
                    raise ValueError(f"Spool part hash mismatch: {part_path}")
                header, row_count = _csv_shape(part_path)
                if header != part["header"] or row_count != int(part["rows"]):
                    raise ValueError(f"Spool part shape mismatch: {part_path}")
                if expected_header is None:
                    expected_header = header
                elif header != expected_header:
                    raise ValueError(f"Spool header mismatch: {part_path}")
                expected_rows += row_count
                with part_path.open("rb") as source:
                    if index:
                        source.readline()
                    shutil.copyfileobj(source, target, length=1024 * 1024)
            target.flush()
            os.fsync(target.fileno())
        final_header, final_rows = _csv_shape(temp_final)
        if final_header != expected_header or final_rows != expected_rows:
            raise ValueError(
                f"Final spool verification failed for {self.dataset}: "
                f"header={final_header == expected_header}, rows={final_rows}/{expected_rows}"
            )
        os.replace(temp_final, self.final_path)
        verified_header, verified_rows = _csv_shape(self.final_path)
        if verified_header != expected_header or verified_rows != expected_rows:
            raise ValueError(f"Canonical output verification failed: {self.final_path}")
        if cleanup:
            for part in parts:
                part_path = self.spool_root / part["filename"]
                if part_path.exists():
                    part_path.unlink()
            if self.manifest_path.exists():
                self.manifest_path.unlink()
            self._manifest = self._empty_manifest()
            try:
                self.spool_root.rmdir()
            except OSError:
                pass
        return self.final_path


class DailyFrameSpool:
    """Crash-safe daily DataFrame spool with schema-aware CSV finalization.

    Pickle parts preserve the exact pandas dtypes needed to reproduce legacy
    ``pd.concat(...).to_csv(...)`` output even when columns appear only on
    later days. Finalization computes the promoted schema from lightweight
    manifest metadata, then converts and writes one daily part at a time.
    """

    FORMAT = "evcn_daily_frame_spool_v1"

    def __init__(
        self,
        results_root: Path,
        dataset: str,
        *,
        reset: bool = False,
        resume: bool = False,
        sort_by: list[str] | None = None,
    ) -> None:
        self.results_root = Path(results_root)
        self.dataset = str(dataset)
        self.sort_by = list(sort_by or [])
        self.spool_root = self.results_root / ".evcn_output_spool_v32"
        self.manifest_path = self.spool_root / f"{self.dataset}.manifest.json"
        self.final_path = self.results_root / f"{self.dataset}.csv"
        self.spool_root.mkdir(parents=True, exist_ok=True)
        had_manifest = self.manifest_path.exists()
        if reset:
            self._reset_dataset()
            had_manifest = False
        self._manifest = self._load_manifest()
        if resume and not had_manifest and not self._manifest["parts"] and self.final_path.exists():
            raise ValueError(
                f"Cannot safely resume {self.dataset}: canonical CSV exists "
                "without the v32 typed spool manifest"
            )

    def _empty_manifest(self) -> dict:
        return {
            "format": self.FORMAT,
            "dataset": self.dataset,
            "sort_by": self.sort_by,
            "parts": [],
        }

    def _load_manifest(self) -> dict:
        if not self.manifest_path.exists():
            return self._empty_manifest()
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") != self.FORMAT or manifest.get("dataset") != self.dataset:
            raise ValueError(f"Incompatible typed spool manifest: {self.manifest_path}")
        if list(manifest.get("sort_by") or []) != self.sort_by:
            raise ValueError(f"Typed spool sort contract changed: {self.manifest_path}")
        return manifest

    def _reset_dataset(self) -> None:
        for path in self.spool_root.glob(f"{self.dataset}.*"):
            if path.is_file():
                path.unlink()
        if self.final_path.exists():
            self.final_path.unlink()

    def _commit_manifest(self) -> None:
        temp_path = self.manifest_path.with_suffix(".json.tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(self._manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, self.manifest_path)

    def write_day(self, day: int, frame: pd.DataFrame) -> None:
        day = int(day)
        existing = {int(part["day"]): part for part in self._manifest["parts"]}
        previous = existing.pop(day, None)
        if previous is not None:
            previous_path = self.spool_root / previous["filename"]
            if previous_path.exists():
                previous_path.unlink()
        if frame is None or frame.empty:
            self._manifest["parts"] = sorted(existing.values(), key=lambda item: int(item["sequence"]))
            self._commit_manifest()
            return
        rendered = frame
        if self.sort_by:
            missing = [column for column in self.sort_by if column not in rendered.columns]
            if missing:
                raise ValueError(f"Missing typed spool sort columns for {self.dataset}: {missing}")
            rendered = rendered.sort_values(self.sort_by).reset_index(drop=True)
        part_path = self.spool_root / f"{self.dataset}.day_{day:06d}.pkl"
        temp_path = part_path.with_suffix(".pkl.tmp")
        rendered.to_pickle(temp_path)
        os.replace(temp_path, part_path)
        existing[day] = {
            "sequence": day + 1,
            "day": day,
            "filename": part_path.name,
            "rows": int(len(rendered)),
            "columns": list(rendered.columns),
            "dtypes": {column: str(dtype) for column, dtype in rendered.dtypes.items()},
            "sha256": _sha256(part_path),
        }
        self._manifest["parts"] = sorted(existing.values(), key=lambda item: int(item["sequence"]))
        self._commit_manifest()

    @staticmethod
    def _promoted_schema(parts: list[dict]) -> tuple[list[str], dict[str, object]]:
        columns: list[str] = []
        for part in parts:
            for column in part["columns"]:
                if column not in columns:
                    columns.append(column)
        dtypes: dict[str, object] = {}
        for column in columns:
            candidates = []
            missing_rows = False
            for part in parts:
                if column in part["dtypes"]:
                    candidates.append(pandas_dtype(part["dtypes"][column]))
                elif int(part["rows"]) > 0:
                    missing_rows = True
            dtype = find_common_type(candidates)
            if missing_rows and getattr(dtype, "kind", "O") in "iub":
                dtype = pandas_dtype("float64")
            dtypes[column] = dtype
        return columns, dtypes

    def finalize(self, *, cleanup: bool = True) -> Path | None:
        parts = sorted(self._manifest["parts"], key=lambda item: int(item["sequence"]))
        if not parts:
            existing = self.final_path if self.final_path.exists() else None
            if cleanup:
                if self.manifest_path.exists():
                    self.manifest_path.unlink()
                try:
                    self.spool_root.rmdir()
                except OSError:
                    pass
            return existing
        columns, dtypes = self._promoted_schema(parts)
        expected_rows = sum(int(part["rows"]) for part in parts)
        temp_final = self.final_path.with_suffix(".csv.v32.tmp")
        first = True
        try:
            for part in parts:
                part_path = self.spool_root / part["filename"]
                if not part_path.exists():
                    raise FileNotFoundError(f"Missing typed spool part: {part_path}")
                if _sha256(part_path) != part["sha256"]:
                    raise ValueError(f"Typed spool part hash mismatch: {part_path}")
                frame = pd.read_pickle(part_path)
                if len(frame) != int(part["rows"]) or list(frame.columns) != list(part["columns"]):
                    raise ValueError(f"Typed spool part shape mismatch: {part_path}")
                frame = frame.reindex(columns=columns)
                for column, dtype in dtypes.items():
                    frame[column] = frame[column].astype(dtype)
                frame.to_csv(
                    temp_final,
                    mode="w" if first else "a",
                    header=first,
                    **_CSV_KWARGS,
                )
                first = False
                del frame
            header, rows = _csv_shape(temp_final)
            if header != columns or rows != expected_rows:
                raise ValueError(
                    f"Typed spool final verification failed for {self.dataset}: "
                    f"header={header == columns}, rows={rows}/{expected_rows}"
                )
            os.replace(temp_final, self.final_path)
        except Exception:
            if temp_final.exists():
                temp_final.unlink()
            raise
        if cleanup:
            for part in parts:
                part_path = self.spool_root / part["filename"]
                if part_path.exists():
                    part_path.unlink()
            if self.manifest_path.exists():
                self.manifest_path.unlink()
            self._manifest = self._empty_manifest()
            try:
                self.spool_root.rmdir()
            except OSError:
                pass
        return self.final_path
