#!/usr/bin/env python3
"""The EVCAR study NSGA-II calibration (folder 113): run ONE simulation task and keep only its compact metrics.

Called by evcar_nsga_calibrate.py (never by hand during a calibration). Usage: python3 -B evcar_nsga_run_one.py TASK.json

Steps: write the policy file and the run configuration into the task's work folder; check the engine source tree hash;
run the engine (python -m evcn.cli CONFIG, PYTHONPATH = ENGINE/src, cwd = ENGINE); check the required output files;
extract the metrics (evcar_nsga_extract); then either delete the raw run folder ('delete', the search) or pack the files
no analysis reads and keep the folder ('lean', references and evaluations; folder 111 lean pack); finally write the
result JSON atomically (its existence marks the task as done). A failure writes <result>.failed.json with the log tail
and removes the raw folder (the log is kept under failed_logs/).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evcar_nsga_common as C  # noqa: E402

REQUIRED = ("charging_requests.csv", "charging_events.csv", "recovery_public_intentions.csv", "aggregated_metrics.csv",
            "recovery_activation_manifest.json", "system_time_series.csv", "config_snapshot.json", "run_metadata.json")
KEEP_SMALL = ("evcar_v19_recovery_windows.csv", "evcar_v19_counters.json")
# folder 111 evcar_prod_common.AUDIT_ONLY_FILES: files no analysis reads
AUDIT_ONLY_FILES = ("driver_decision_timeline.csv", "movement_events.csv", "station_queue_history.csv",
                    "activity_intervals.csv", "battery_adjustments.csv", "agent_day_traces.csv",
                    "recovery_committed_slots.csv", "routes.jsonl")


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def tail(path: Path, n: int = 40) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except Exception:
        return ""


def lean_pack(run: Path) -> dict:
    """Folder 111 launcher lean_pack: tar + zstd (gzip without zstd) of the audit only files, read back and compared
    member by member before the plain copies are removed."""
    files = [n for n in AUDIT_ONLY_FILES if (run / n).is_file()]
    if not files:
        return {"packed": []}
    use_zstd = shutil.which("zstd") is not None
    pack = run / ("audit_only.tar.zst" if use_zstd else "audit_only.tar.gz")
    tmp = pack.with_name(pack.name + ".partial")
    orig = {n: ((run / n).stat().st_size, C.sha256_file(run / n)) for n in files}
    if use_zstd:
        tar = subprocess.Popen(["tar", "-cf", "-", "-C", str(run), *files], stdout=subprocess.PIPE,
                               env=dict(os.environ, COPYFILE_DISABLE="1"))
        z = subprocess.run(["zstd", "-q", "-10", "-T2", "-o", str(tmp), "-f"], stdin=tar.stdout)
        tar.stdout.close()
        if tar.wait() != 0 or z.returncode != 0:
            tmp.unlink(missing_ok=True)
            raise RuntimeError("audit pack failed")
        p = subprocess.Popen(["zstd", "-dcq", str(tmp)], stdout=subprocess.PIPE)
        tf = tarfile.open(fileobj=p.stdout, mode="r|")
    else:
        with tarfile.open(tmp, "w:gz", compresslevel=6) as t:
            for n in files:
                t.add(run / n, arcname=n)
        p = None
        tf = tarfile.open(tmp, mode="r:gz")
    back = {}
    for m in tf:
        if m.isfile():
            h = hashlib.sha256()
            f = tf.extractfile(m)
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
            back[m.name] = (m.size, h.hexdigest())
    tf.close()
    if p is not None:
        p.stdout.close()
        p.wait()
    if back != orig:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("audit pack read back differs; plain files kept")
    tmp.replace(pack)
    C.write_json(run / "audit_only_manifest.json", {"pack": pack.name, "members": {n: {"bytes": s, "sha256": h}
                                                                                    for n, (s, h) in orig.items()}})
    for n in files:
        (run / n).unlink()
    return {"packed": files, "pack": pack.name}


def du(path: Path) -> int:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def main(task_path: str) -> int:
    task = C.read_json(task_path)
    t0 = time.time()
    work = Path(task["work_dir"])
    result_path = Path(task["result_path"])
    failed_path = result_path.with_name(result_path.name.replace(".json", ".failed.json"))
    engine = Path(task["engine"])
    run_name = task["run_name"]
    log = work / "engine.log"
    status = {"task_key": task["task_key"], "kind": task["kind"], "case": task.get("case"), "root": task["root"],
              "host": socket.gethostname(), "started_at": now(), "attempt": task.get("attempt", 1)}
    try:
        if work.exists():
            shutil.rmtree(work)
        (work / "run").mkdir(parents=True)
        policy_path = None
        if task["kind"] == "NSGA":
            policy_path = work / "policy.json"
            C.write_json(policy_path, task["policy"])
        cfg = C.materialise(kind=task["kind"], case=task.get("case"), root=int(task["root"]), run_name=run_name,
                            results_dir=work / "run", lines=Path(task["lines"]), thresholds=Path(task["thresholds"]),
                            policy_path=policy_path, switches=task.get("switches"),
                            extra_evcar_v19=task.get("extra_evcar_v19"), provenance=task.get("provenance"))
        cfg_path = work / "config.json"
        cfg_sha = C.write_json(cfg_path, cfg)
        eng_sha, _ = C.engine_tree_sha256(engine)
        if eng_sha != task["engine_sha256"]:
            raise RuntimeError(f"ENGINE_CHANGED: tree hash {eng_sha} differs from {task['engine_sha256']}")
        env = dict(os.environ, PYTHONPATH=str(engine / "src"), PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
        with open(log, "w") as lf:
            lf.write(f"=== start {now()} task={task['task_key']} engine_tree_sha256={eng_sha} config_sha256={cfg_sha}\n")
            lf.flush()
            rc = subprocess.run([task["python"], "-m", "evcn.cli", str(cfg_path)], cwd=str(engine), env=env,
                                stdout=lf, stderr=subprocess.STDOUT).returncode
        run = work / "run" / run_name
        missing = [n for n in REQUIRED if not (run / n).is_file()]
        if rc != 0 or missing:
            raise RuntimeError(f"engine exit {rc}" + (f", missing {missing}" if missing else ""))
        sys.path.insert(0, str(engine / "src"))
        import evcar_nsga_extract as X
        if task["kind"] == "NORMAL":
            metrics = X.extract_normal(run, task["windows"])
        else:
            metrics = X.extract_case(run, task["timing"], kind=task["kind"])
        small = {}
        for n in KEEP_SMALL:
            if (run / n).is_file():
                small[n] = (run / n).read_text()
        raw_bytes = du(run)
        kept = None
        if task["keep_raw"] == "lean":
            info = lean_pack(run)
            dest = Path(task["kept_runs_dir"]) / run_name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                shutil.rmtree(dest)
            shutil.move(str(run), str(dest))
            shutil.copy2(cfg_path, dest / "evcar_nsga_config.json")
            if policy_path:
                shutil.copy2(policy_path, dest / "evcar_nsga_policy.json")
            kept = {"path": str(dest), "bytes_after_lean": du(dest), "lean": info}
        result = {"schema": "evcar_nsga_task_result_v1", "status": "OK", **status, "finished_at": now(),
                  "minutes": round((time.time() - t0) / 60.0, 3), "engine_tree_sha256": eng_sha,
                  "config_sha256": cfg_sha, "policy_phenotype_sha256": (task["policy"] or {}).get("phenotype_sha256")
                  if task.get("policy") else None, "run_name": run_name, "raw_bytes": raw_bytes, "kept": kept,
                  "task": {k: v for k, v in task.items() if k not in ("policy",)}, "policy": task.get("policy"),
                  "metrics": metrics, "small_files": small, "engine_log_tail": tail(log, 5)}
        shutil.rmtree(work, ignore_errors=True)
        C.write_json(result_path, result)
        failed_path.unlink(missing_ok=True)
        return 0
    except BaseException as e:  # noqa: BLE001 (every failure must leave a record)
        logs = Path(task["failed_logs_dir"])
        logs.mkdir(parents=True, exist_ok=True)
        keep_log = logs / f"{task['task_key']}.attempt{task.get('attempt', 1)}.log"
        if log.is_file():
            shutil.copy2(log, keep_log)
        C.write_json(failed_path, {"schema": "evcar_nsga_task_result_v1", "status": "FAILED", **status,
                                   "finished_at": now(), "minutes": round((time.time() - t0) / 60.0, 3),
                                   "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-4000:],
                                   "engine_log_tail": tail(log, 60), "engine_log_kept": str(keep_log)})
        shutil.rmtree(work, ignore_errors=True)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
