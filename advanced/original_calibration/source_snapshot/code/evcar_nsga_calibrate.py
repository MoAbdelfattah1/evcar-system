#!/usr/bin/env python3
"""The EVCAR study NSGA-II calibration (folder 113): the per machine script. It never starts anything by itself; every
simulation starts only through the 'run', 'evaluate' or 'score-runs' subcommands typed by the operator.

Subcommands
  check      engine tree hash, the NSGA engine hook (functional test, no simulation), templates, lines, thresholds,
             and the engine's --validate-only on one NSGA and one no EVCAR configuration
  run        the references (normal run and no EVCAR runs of the training cases, training root) and every search of
             this machine (machine plan): NSGA-II searches and random search streams, interleaved on one worker pool
  status     progress of a machine's output folder
  evaluate   a policy file (the knee from evcar_nsga_combine.py) on the validation, holdout or final cases and roots, with
             its references (raw runs kept, lean)
  score-runs score finished run folders (for example the five fixed methods of the production runs) with the same
             objective code, so that they can be drawn on the same axes as the front

Behaviour of run and evaluate
  * resumable: a task is done when its result JSON exists; finished tasks are never repeated. Every generation and
    random batch is rebuilt deterministically from its seed, so a stop at any point loses at most the running tasks
  * identical policies (same decoded content) on the same case, root and engine are simulated once (cache)
  * engine: --engine is a parameter (develop on V19D, run on V19E); its source tree hash is computed at start, checked
    against --expect-engine-sha256, written into every task and checked again before every launch
  * disk: raw run folders of the search are deleted after the metrics are extracted (compact JSON kept); no task starts
    while the output disk or the work disk has less than min_free_gib (25 GiB) free; the script then stops (exit 3)
    and the same command continues later
  * a failed task is retried once; after max_failed_evaluations_before_stop final failures the script stops (exit 4)
  * Ctrl-C once: no new launches, running tasks finish, then exit 2. Twice: exit now; the running tasks continue alone
    and the next 'run' adopts them
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evcar_nsga_common as C  # noqa: E402
import evcar_nsga_core as K  # noqa: E402
import evcar_nsga_objectives as O  # noqa: E402

GIB = 1024 ** 3
PLAN_DEFAULT = C.PACKAGE / "configs" / "machine_plan_default.json"


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def free_gib(path: Path) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / GIB


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# ================================================================================================ context
class Ctx:
    """Everything a task key depends on, plus the output layout."""

    def __init__(self, args, params, *, smoke=False):
        self.args = args
        self.params = params
        self.smoke = smoke
        self.engine = Path(args.engine).resolve()
        self.out = Path(args.output_root).resolve()
        self.work = Path(args.work_dir).resolve() if getattr(args, "work_dir", None) else self.out / "work"
        self.python = args.python or params["execution"].get("python") or sys.executable
        self.machine = args.machine
        self.thresholds = Path(args.thresholds).resolve()
        if args.lines:
            self.lines = Path(args.lines).resolve()
        else:
            self.lines = self.engine / C.PROVISIONAL_LINES_NAME
            print(f"WARNING: no --lines given; using the engine's PROVISIONAL lines {self.lines} (tests only; the "
                  "calibration must use the final normal lines of the production block A9)", flush=True)
        for p in (self.thresholds, self.lines):
            if not p.is_file():
                raise SystemExit(f"missing file: {p}")
        self.lines_sha = C.sha256_file(self.lines)
        if getattr(args, "lines_sha256", None) and args.lines_sha256 != self.lines_sha:
            raise SystemExit(f"--lines sha256 {self.lines_sha} differs from --lines-sha256 {args.lines_sha256}")
        self.thresholds_sha = C.sha256_file(self.thresholds)
        self.templates_sha = {k: C.sha256_file(v) for k, v in C.TEMPLATES.items()}
        self.engine_sha, self.engine_files = C.engine_tree_sha256(self.engine)
        if getattr(args, "expect_engine_sha256", None) and args.expect_engine_sha256 != self.engine_sha:
            raise SystemExit(f"engine tree hash {self.engine_sha} differs from --expect-engine-sha256 "
                             f"{args.expect_engine_sha256}")
        self.identity = {"engine_tree_sha256": self.engine_sha, "lines_sha256": self.lines_sha,
                         "thresholds_sha256": self.thresholds_sha, "templates_sha256": self.templates_sha,
                         "switches": {"v19c": C.V19C_SWITCHES, "extra": params.get("evcar_v19_extra_switches") or {}}}
        for d in ("tasks", "results/references", "results/evals", "searches", "status", "failed_logs", "kept_runs"):
            (self.out / d).mkdir(parents=True, exist_ok=True)
        self.work.mkdir(parents=True, exist_ok=True)
        self.timings = {c: C.case_timing(c) for c in C.CASES}

    # ---------------------------------------------------------------------------------------- tasks
    def _key(self, prefix: str, payload: dict) -> str:
        return f"{prefix}_{C.sha256_json({**self.identity, **payload})[:16]}"

    def normal_task(self, root: int, keep: str) -> dict:
        key = self._key(f"NORMAL_R{root:06d}", {"kind": "NORMAL", "root": root})
        return self._task(key, "NORMAL", None, root, None, keep, ref=True)

    def noevcar_task(self, case: str, root: int, keep: str) -> dict:
        key = self._key(f"NOEVCAR_{case}_R{root:06d}", {"kind": "NO_EVCAR", "case": case, "root": root})
        return self._task(key, "NO_EVCAR", case, root, None, keep, ref=True)

    def nsga_task(self, case: str, root: int, policy: dict, keep: str) -> dict:
        key = self._key(f"NSGA_{case}_R{root:06d}",
                        {"kind": "NSGA", "case": case, "root": root, "phenotype": policy["phenotype_sha256"]})
        return self._task(key, "NSGA", case, root, policy, keep, ref=False)

    def _task(self, key, kind, case, root, policy, keep, ref):
        res_dir = self.out / "results" / ("references" if ref else "evals")
        prefix = "TEST_ONLY_SMOKE_" if self.smoke else ""
        return {"schema": "evcar_nsga_task_v1", "task_key": key, "kind": kind, "case": case, "root": int(root),
                "run_name": prefix + key, "timing": (self.timings[case] if case else None),
                "windows": (self.timings if kind == "NORMAL" else None), "policy": policy,
                "engine": str(self.engine), "engine_sha256": self.engine_sha, "python": self.python,
                "lines": str(self.lines), "thresholds": str(self.thresholds), "switches": None,
                "extra_evcar_v19": self.params.get("evcar_v19_extra_switches") or {},
                "work_dir": str(self.work / key), "result_path": str(res_dir / f"{key}.json"),
                "keep_raw": keep, "kept_runs_dir": str(self.out / "kept_runs"),
                "failed_logs_dir": str(self.out / "failed_logs"),
                "provenance": {"package": str(C.PACKAGE), "task_key": key, "machine": self.machine,
                               "test_only": bool(self.smoke), **self.identity}}

    def result(self, task) -> dict | None:
        p = Path(task["result_path"])
        return C.read_json(p) if p.is_file() else None

    def final_failed(self, task) -> bool:
        return Path(task["result_path"].replace(".json", ".final_failed.json")).is_file()


# ================================================================================================ scheduler
class Scheduler:
    def __init__(self, ctx: Ctx, parallel: int, log):
        self.ctx, self.parallel, self.log = ctx, parallel, log
        self.queue: list[dict] = []
        self.queued: set[str] = set()
        self.running: dict[str, dict] = {}
        self.stop_reason = None
        self.hard_exit = False
        self.final_failures = 0
        self.launched = 0
        self.max_fail = int(ctx.params["constraints"]["max_failed_evaluations_before_stop"])
        self.retries = int(ctx.params["execution"]["retries"])
        self.min_free = float(getattr(ctx.args, "min_free_gib", None) or ctx.params["execution"]["min_free_gib"])
        self._adopt()

    def _lock(self, key):
        return self.ctx.out / "tasks" / f"{key}.lock"

    def _attempts_file(self, key):
        return self.ctx.out / "tasks" / f"{key}.attempts"

    def attempts(self, key) -> int:
        f = self._attempts_file(key)
        return int(f.read_text()) if f.is_file() else 0

    def _adopt(self):
        for lk in (self.ctx.out / "tasks").glob("*.lock"):
            info = json.loads(lk.read_text())
            key = lk.name[:-5]
            if info.get("host") == socket.gethostname() and pid_alive(int(info["pid"])):
                task = C.read_json(self.ctx.out / "tasks" / f"{key}.json")
                self.running[key] = {"task": task, "proc": None, "pid": int(info["pid"]), "t0": time.time()}
                self.log(f"adopted running task {key} (pid {info['pid']})")
            else:
                lk.unlink()

    def need(self, task) -> str:
        """DONE, FAILED (final), or PENDING (queued or running now)."""
        key = task["task_key"]
        if self.ctx.result(task) is not None:
            return "DONE"
        if self.ctx.final_failed(task):
            return "FAILED"
        if key not in self.queued and key not in self.running:
            self.queue.append(task)
            self.queued.add(key)
        return "PENDING"

    def _launch(self, task):
        key = task["task_key"]
        n = self.attempts(key) + 1
        self._attempts_file(key).write_text(str(n))
        task = dict(task, attempt=n)
        tpath = self.ctx.out / "tasks" / f"{key}.json"
        C.write_json(tpath, task)
        logf = open(self.ctx.out / "tasks" / f"{key}.runner.log", "a")
        p = subprocess.Popen([self.ctx.python, "-B", str(HERE / "evcar_nsga_run_one.py"), str(tpath)],
                             stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, cwd=str(HERE))
        logf.close()
        C.write_json(self._lock(key), {"pid": p.pid, "host": socket.gethostname(), "started_at": now(), "attempt": n})
        self.running[key] = {"task": task, "proc": p, "pid": p.pid, "t0": time.time()}
        self.launched += 1
        self.log(f"START {key} attempt {n} ({len(self.running)} running, {len(self.queue)} queued)")

    def poll(self):
        for key, job in list(self.running.items()):
            if job["proc"] is not None:
                if job["proc"].poll() is None:
                    continue
            elif pid_alive(job["pid"]):
                continue
            del self.running[key]
            self._lock(key).unlink(missing_ok=True)
            task = job["task"]
            mins = (time.time() - job["t0"]) / 60.0
            if self.ctx.result(task) is not None:
                self.log(f"DONE {key} {mins:.1f} min")
                continue
            fp = Path(task["result_path"].replace(".json", ".failed.json"))
            err = C.read_json(fp).get("error") if fp.is_file() else "no result written"
            if err and "ENGINE_CHANGED" in err:
                self.stop_reason = f"ENGINE_CHANGED during {key}: {err}"
            if self.attempts(key) <= self.retries and not self.stop_reason:
                self.log(f"FAILED {key} ({err}); retry")
                self.queue.insert(0, task)
                self.queued.add(key)
            else:
                C.write_json(Path(task["result_path"].replace(".json", ".final_failed.json")),
                             {"task_key": key, "attempts": self.attempts(key), "error": err, "at": now()})
                self.final_failures += 1
                self.log(f"FAILED FINALLY {key} ({err})")
                if self.final_failures >= self.max_fail:
                    self.stop_reason = f"TOO_MANY_FAILURES ({self.final_failures})"

    def fill(self):
        while self.queue and len(self.running) < self.parallel and not self.stop_reason:
            for where in (self.ctx.out, self.ctx.work):
                fg = free_gib(where)
                if fg < self.min_free:
                    self.stop_reason = f"STOPPED_LOW_DISK ({fg:.1f} GiB free on {where} < {self.min_free})"
                    return
            eng, _ = C.engine_tree_sha256(self.ctx.engine)
            if eng != self.ctx.engine_sha:
                self.stop_reason = f"ENGINE_CHANGED ({eng} against {self.ctx.engine_sha} at start)"
                return
            task = self.queue.pop(0)
            self.queued.discard(task["task_key"])
            if self.ctx.result(task) is not None:
                continue
            self._launch(task)

    def idle(self) -> bool:
        return not self.queue and not self.running


# ================================================================================================ references
def reference_tasks(ctx: Ctx, cases, roots, keep):
    tasks = [ctx.normal_task(r, keep) for r in roots]
    tasks += [ctx.noevcar_task(c, r, keep) for r in roots for c in cases]
    return tasks


def references(ctx: Ctx, case: str, root: int):
    n = ctx.result(ctx.normal_task(root, "x"))
    x = ctx.result(ctx.noevcar_task(case, root, "x"))
    if n is None or x is None:
        return None
    return n["metrics"]["cases"][case], x["metrics"]


def score_policy(ctx: Ctx, policy: dict, cases, root) -> dict | None:
    """Objectives of one policy over the cases (None while a task is missing)."""
    per_case, keys = {}, {}
    failed = False
    for case in cases:
        t = ctx.nsga_task(case, root, policy, "x")
        keys[case] = t["task_key"]
        if ctx.final_failed(t):
            failed = True
            continue
        r = ctx.result(t)
        refs = references(ctx, case, root)
        if r is None or refs is None:
            return None
        per_case[case] = O.score_case(r["metrics"], refs[0], refs[1], ctx.params)
    if failed:
        rec = O.failed_record(ctx.params)
        rec.update({"per_case": per_case, "task_keys": keys, "failed_run": True})
        return rec
    rec = O.combine_cases(per_case, ctx.params)
    if not rec["objectives_finite"]:
        f = O.failed_record(ctx.params)
        f["objectives_raw"] = rec["objectives"]
        rec = {**rec, **f}
    rec.update({"per_case": per_case, "task_keys": keys})
    return rec


def hv_bounds(ctx: Ctx, cases):
    b = ctx.params["hypervolume"]["bounds"]
    rec_hi = b["recovery_h"][1]
    if rec_hi is None:
        rec_hi = max(C.case_timing(c)["censored_recovery_h"] for c in cases)
    lower = [b["service"][0], b["recovery_h"][0]]
    upper = [b["service"][1], rec_hi]
    if ctx.params["objectives"].get("grid_objective"):
        lower.append(b["grid"][0])
        upper.append(b["grid"][1])
    return lower, upper


# ================================================================================================ searches
class Search:
    """Common part of an NSGA-II search and a random search stream: batches of 'population' candidates, each
    evaluated on the training cases; the cumulative feasible archive and its hypervolume after every batch."""

    kind = "base"

    def __init__(self, ctx: Ctx, seed: int, cases, root, population, log):
        self.ctx, self.seed, self.cases, self.root, self.N, self.log = ctx, int(seed), list(cases), int(root), int(population), log
        self.name = f"{self.kind}_s{self.seed}"
        self.dir = ctx.out / "searches" / self.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lower, self.upper = hv_bounds(ctx, self.cases)
        self.ref_point = float(ctx.params["hypervolume"]["reference_point"])

    def finished(self) -> bool:
        return (self.dir / "FINISHED.json").is_file()

    def _gen_path(self, g):
        return self.dir / f"generation_{g:03d}.json"

    def _batch_path(self, g):
        return self.dir / f"batch_{g:03d}.json"

    def next_index(self) -> int:
        g = 0
        while self._gen_path(g).is_file():
            g += 1
        return g

    def make_batch_genes(self, g) -> list:
        raise NotImplementedError

    def batch(self, g) -> list[dict]:
        p = self._batch_path(g)
        if p.is_file():
            return C.read_json(p)["candidates"]
        genes = self.make_batch_genes(g)
        cands = []
        for i, gv in enumerate(genes):
            dec = C.decode(gv, self.ctx.params)
            cid = f"{self.name}_g{g:03d}_c{i:02d}"
            pol = C.policy_file(dec, policy_id=cid, provenance={"search": self.name, "generation": g, "slot": i,
                                                                 "genes": gv, "test_only": self.ctx.smoke})
            cands.append({"candidate_id": cid, "genes": gv, "decoded": dec, "phenotype": pol["phenotype_sha256"],
                          "policy": pol})
        C.write_json(p, {"search": self.name, "generation": g, "seed": self.seed, "candidates": cands,
                         "params_sha256": self.ctx.params["_sha256"], "engine_tree_sha256": self.ctx.engine_sha,
                         "created_at": now()})
        return cands

    def step(self, sched: Scheduler) -> bool:
        """Queue what the current batch needs; finalise it when complete. Returns True while the search is active."""
        if self.finished():
            return False
        g = self.next_index()
        cands = self.batch(g)
        missing = False
        for t in reference_tasks(self.ctx, self.cases, [self.root], self.ctx.params["execution"]["keep_raw"]["references"]
                                 if not self.ctx.smoke else "delete"):
            st = sched.need(t)
            missing |= st == "PENDING"
            if st == "FAILED":
                sched.stop_reason = sched.stop_reason or f"TOO_MANY_FAILURES (reference task {t['task_key']} failed twice)"
                return False
        keep = "delete"
        for c in cands:
            for case in self.cases:
                missing |= sched.need(self.ctx.nsga_task(case, self.root, c["policy"], keep)) == "PENDING"
        if missing:
            return True
        self.finalise(g, cands)
        return not self.finished()

    def records(self, cands):
        out = []
        for c in cands:
            s = score_policy(self.ctx, c["policy"], self.cases, self.root)
            assert s is not None
            out.append({"candidate_id": c["candidate_id"], "genes": c["genes"], "decoded": c["decoded"],
                        "phenotype": c["phenotype"], **s})
        return out

    def archive_hv(self, upto_g, current_records):
        seen = {}
        for g in range(upto_g + 1):
            recs = current_records if g == upto_g else C.read_json(self._gen_path(g))["evaluated_batch"]
            for r in recs:
                if r["feasible"] and r["phenotype"] not in seen:
                    seen[r["phenotype"]] = tuple(r["objectives"])
        hv, npar = K.archive_hypervolume(list(seen.values()), self.lower, self.upper, self.ref_point)
        return hv, npar, len(seen)

    def hv_of(self, g):
        return C.read_json(self._gen_path(g))["hypervolume"]

    def write_hv_csv(self):
        rows = []
        g = 0
        while self._gen_path(g).is_file():
            x = C.read_json(self._gen_path(g))
            rows.append({"search": self.name, "kind": self.kind, "seed": self.seed, "generation": g,
                         "evaluations": (g + 1) * self.N, "feasible_unique": x["feasible_unique"],
                         "pareto_count": x["pareto_count"], "hypervolume": x["hypervolume"],
                         "growth_over_window": x.get("hv_growth"), "stop_rule_met": x.get("stop_rule_met"),
                         "feasible_in_batch": sum(r["feasible"] for r in x["evaluated_batch"])})
            g += 1
        with open(self.dir / "hypervolume.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    def status(self) -> dict:
        g = self.next_index()
        last = C.read_json(self._gen_path(g - 1)) if g > 0 else {}
        return {"search": self.name, "finished": self.finished(), "generations_done": g,
                "evaluations_done": g * self.N, "hypervolume": last.get("hypervolume"),
                "growth": last.get("hv_growth"), "pareto_count": last.get("pareto_count"),
                "stop_reason": (C.read_json(self.dir / "FINISHED.json").get("reason") if self.finished() else None)}


class NSGASearch(Search):
    kind = "nsga"

    def make_batch_genes(self, g):
        if g == 0:
            return K.random_genes(self.seed, 0, K.TAG_INIT, self.N, C.n_genes())
        parents = [K.Candidate(p["candidate_id"], tuple(p["genes"]), tuple(p["objectives"]), float(p["violation"]))
                   for p in C.read_json(self._gen_path(g - 1))["selected_population"]]
        return K.make_offspring(parents, seed=self.seed, generation=g, size=self.N, ops=self.ctx.params["operators"],
                                mutation_probability=C.mutation_probability(self.ctx.params))

    def finalise(self, g, cands):
        recs = self.records(cands)
        pool = [K.Candidate(r["candidate_id"], tuple(r["genes"]), tuple(r["objectives"]), float(r["violation"]))
                for r in recs]
        if g > 0:
            prev = C.read_json(self._gen_path(g - 1))["selected_population"]
            pool = [K.Candidate(p["candidate_id"], tuple(p["genes"]), tuple(p["objectives"]), float(p["violation"]))
                    for p in prev] + pool
        sel = K.environmental_selection(pool, self.N)
        ranks, _ = K.rank_and_crowding(sel)
        hv, npar, nfeas = self.archive_hv(g, recs)
        P = self.ctx.params
        win = int(P["hv_stop"]["window_generations"])
        growth = K.hv_growth(hv, self.hv_of(g - win) if g - win >= 0 else None)
        stop = bool(g + 1 >= int(P["min_generations"]) and growth is not None
                    and growth < float(P["hv_stop"]["min_relative_growth"]))
        C.write_json(self._gen_path(g), {
            "schema": "evcar_nsga_generation_v1", "search": self.name, "kind": self.kind, "seed": self.seed,
            "generation": g, "population_size": self.N, "cases": self.cases, "root": self.root,
            "objective_names": O.objective_names(P), "evaluated_batch": recs,
            "selected_population": [{"candidate_id": c.candidate_id, "genes": list(c.genes),
                                     "objectives": list(c.objectives), "violation": c.violation,
                                     "rank": ranks[i]} for i, c in enumerate(sel)],
            "hypervolume": hv, "hv_bounds": {"lower": self.lower, "upper": self.upper,
                                             "reference_point": self.ref_point},
            "pareto_count": npar, "feasible_unique": nfeas, "hv_growth": growth, "stop_rule_met": stop,
            "params_sha256": P["_sha256"], "engine_tree_sha256": self.ctx.engine_sha, "finalised_at": now()})
        self.write_hv_csv()
        self.log(f"{self.name}: generation {g} done, HV {hv:.6f}, growth {growth}, feasible {nfeas}, front {npar}")
        reason = None
        if stop:
            reason = f"HV(g)/HV(g-{win})-1 = {growth:.6g} < {P['hv_stop']['min_relative_growth']} at generation {g}"
        elif g + 1 >= int(P["max_generations"]):
            reason = f"maximum {P['max_generations']} generations reached"
        if reason:
            C.write_json(self.dir / "FINISHED.json", {"reason": reason, "generations": g + 1,
                                                      "evaluations": (g + 1) * self.N, "at": now()})
            self.log(f"{self.name}: FINISHED ({reason})")


class RandomSearch(Search):
    kind = "random"

    def __init__(self, *a, budget: int, **k):
        super().__init__(*a, **k)
        self.budget = int(budget)

    def make_batch_genes(self, g):
        return K.random_genes(self.seed, g, K.TAG_RANDOM, self.N, C.n_genes())

    def finalise(self, g, cands):
        recs = self.records(cands)
        hv, npar, nfeas = self.archive_hv(g, recs)
        C.write_json(self._gen_path(g), {
            "schema": "evcar_nsga_generation_v1", "search": self.name, "kind": self.kind, "seed": self.seed,
            "generation": g, "population_size": self.N, "cases": self.cases, "root": self.root,
            "objective_names": O.objective_names(self.ctx.params), "evaluated_batch": recs,
            "selected_population": [], "hypervolume": hv,
            "hv_bounds": {"lower": self.lower, "upper": self.upper, "reference_point": self.ref_point},
            "pareto_count": npar, "feasible_unique": nfeas, "hv_growth": None, "stop_rule_met": False,
            "params_sha256": self.ctx.params["_sha256"], "engine_tree_sha256": self.ctx.engine_sha,
            "finalised_at": now()})
        self.write_hv_csv()
        self.log(f"{self.name}: batch {g} done, HV {hv:.6f}, feasible {nfeas}, front {npar}")
        if (g + 1) * self.N >= self.budget:
            C.write_json(self.dir / "FINISHED.json", {"reason": f"budget of {self.budget} evaluations reached",
                                                      "generations": g + 1, "evaluations": (g + 1) * self.N,
                                                      "at": now()})
            self.log(f"{self.name}: FINISHED (budget)")


# ================================================================================================ driver loop
def drive(ctx: Ctx, sched: Scheduler, steppers, status_fn) -> int:
    def on_sig(signum, frame):
        if sched.stop_reason:
            sched.hard_exit = True
        else:
            sched.stop_reason = "STOPPED_BY_OPERATOR"
            print("\nno new launches; running tasks finish. Ctrl-C again to leave them running alone.", flush=True)
    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)
    last_status = 0.0
    while True:
        sched.poll()
        active = False
        if not sched.stop_reason:
            for s in steppers:
                active |= bool(s())
        sched.fill()
        if time.time() - last_status > 20:
            status_fn()
            last_status = time.time()
        if sched.hard_exit:
            status_fn()
            return 2
        if sched.stop_reason and not sched.running:
            status_fn()
            sched.log(f"stopped: {sched.stop_reason}")
            r = sched.stop_reason
            return 3 if r.startswith("STOPPED_LOW_DISK") else 4 if r.startswith(("TOO_MANY", "ENGINE")) else 2
        if not active and sched.idle():
            status_fn()
            return 0
        time.sleep(2)


def make_logger(ctx: Ctx, name: str):
    path = ctx.out / "status" / f"EVENTS_{name}.log"

    def log(msg):
        line = f"{now()} {msg}"
        print(line, flush=True)
        with open(path, "a") as f:
            f.write(line + "\n")
    return log


def write_manifest(ctx: Ctx, extra: dict):
    path = ctx.out / "MANIFEST.json"
    m = C.read_json(path) if path.is_file() else {"sessions": []}
    fixed = {"package": str(C.PACKAGE), "engine": str(ctx.engine), "engine_tree_sha256": ctx.engine_sha,
             "engine_py_files": ctx.engine_files, "lines": str(ctx.lines), "lines_sha256": ctx.lines_sha,
             "thresholds": str(ctx.thresholds), "thresholds_sha256": ctx.thresholds_sha,
             "templates_sha256": ctx.templates_sha, "params": ctx.params["_path"],
             "params_sha256": ctx.params["_sha256"], "machine": ctx.machine, "test_only": ctx.smoke}
    for k, v in fixed.items():
        if k in m and m[k] != v and k not in ("engine", "lines", "thresholds", "package", "params"):
            raise SystemExit(f"output folder {ctx.out} was started with a different {k}: {m[k]} (now {v}). "
                             "Use a new output folder.")
        m[k] = v
    m["sessions"].append({"started_at": now(), "host": socket.gethostname(), "platform": platform.platform(),
                          "python": ctx.python, "argv": sys.argv, **extra})
    C.write_json(path, m)


# ================================================================================================ subcommands
def common_ctx(args, smoke=False):
    params = C.load_parameters(args.params)
    if smoke:
        params = smoke_params(params, args)
    return Ctx(args, params, smoke=smoke)


def smoke_params(params, args):
    """TEST ONLY: population 4, one generation, one case, one NSGA search, no random search."""
    p = json.loads(json.dumps(params))
    p["population"] = 4
    p["min_generations"] = 1
    p["max_generations"] = 1
    p["training_cases"] = [args.smoke_case]
    p["nsga_optimizer_seeds"] = [p["nsga_optimizer_seeds"][0]]
    p["random_search_seeds"] = []
    p["decode"]["stress_measure"] = args.smoke_stress_measure
    if args.smoke_stress_measure == "envelope":
        p["evcar_v19_extra_switches"] = {}
    p["_smoke"] = True
    p["_path"] = params["_path"] + " (smoke overrides: population 4, 1 generation, case " + args.smoke_case + ")"
    p["_sha256"] = C.sha256_json({k: v for k, v in p.items() if not k.startswith("_")})
    return p


def cmd_run(args):
    smoke = bool(args.smoke)
    ctx = common_ctx(args, smoke=smoke)
    P = ctx.params
    hook = hook_check(ctx)
    if not hook["ok"]:
        raise SystemExit("the engine lacks the NSGA hook (evcar_nsga_hook_v1): " + hook["detail"] +
                         f"\napply {C.PACKAGE / 'engine_hook'} (APPLY_ENGINE_HOOK.md) to the engine first")
    plan = C.read_json(args.plan or PLAN_DEFAULT)
    mp = plan["single_machine" if (args.machine == "single_machine") else args.machine] if not smoke else \
        {"nsga_seeds": P["nsga_optimizer_seeds"], "random_seeds": []}
    for s in mp["nsga_seeds"]:
        if s not in P["nsga_optimizer_seeds"]:
            raise SystemExit(f"plan seed {s} is not in the parameter file's nsga_optimizer_seeds")
    for s in mp["random_seeds"]:
        if s not in P["random_search_seeds"]:
            raise SystemExit(f"plan random seed {s} is not in the parameter file's random_search_seeds")
    for where in (ctx.out, ctx.work):
        if free_gib(where) < float(args.min_free_gib or P["execution"]["min_free_gib"]):
            raise SystemExit(f"only {free_gib(where):.1f} GiB free on {where}")
    write_manifest(ctx, {"plan": mp, "smoke": smoke, "hook": hook})
    log = make_logger(ctx, ctx.machine)
    parallel = int(args.parallel or P["execution"]["parallel"].get(args.machine, 10))
    log(f"engine {ctx.engine} tree sha256 {ctx.engine_sha}; lines {ctx.lines} ({ctx.lines_sha[:12]}); "
        f"params {P['_sha256'][:12]}; parallel {parallel}; plan {mp}" + ("; SMOKE TEST ONLY" if smoke else ""))
    sched = Scheduler(ctx, parallel, log)
    searches = [NSGASearch(ctx, s, P["training_cases"], P["training_root"], P["population"], log)
                for s in mp["nsga_seeds"]]
    searches += [RandomSearch(ctx, s, P["training_cases"], P["training_root"], P["population"], log,
                              budget=P["random_budget_evaluations_per_seed"]) for s in mp["random_seeds"]]

    def status_fn():
        C.write_json(ctx.out / "status" / f"STATUS_{ctx.machine}.json", {
            "updated_at": now(), "machine": ctx.machine, "engine_tree_sha256": ctx.engine_sha,
            "running": len(sched.running), "queued": len(sched.queue), "launched_this_session": sched.launched,
            "final_failures": sched.final_failures, "stop_reason": sched.stop_reason,
            "free_gib_output": round(free_gib(ctx.out), 1), "free_gib_work": round(free_gib(ctx.work), 1),
            "searches": [s.status() for s in searches]})
    rc = drive(ctx, sched, [(lambda s=s: s.step(sched)) for s in searches], status_fn)
    log(f"run finished with exit code {rc}")
    return rc


def cmd_status(args):
    out = Path(args.output_root)
    for p in sorted((out / "status").glob("STATUS_*.json")):
        s = C.read_json(p)
        print(f"{p.name}: updated {s['updated_at']}, running {s['running']}, queued {s['queued']}, "
              f"failures {s['final_failures']}, stop {s['stop_reason']}, free {s['free_gib_output']} GiB")
        for x in s["searches"]:
            print(f"  {x['search']}: generations {x['generations_done']}, evaluations {x['evaluations_done']}, "
                  f"HV {x['hypervolume']}, growth {x['growth']}, finished {x['finished']} {x['stop_reason'] or ''}")
    n_ok = len(list((out / "results" / "evals").glob("*.json")))
    print(f"compact evaluation results: {n_ok} files; free on output disk {free_gib(out):.1f} GiB")
    return 0


HOOK_SNIPPET = r"""
import json, sys
from pathlib import Path
from types import SimpleNamespace as NS
from evcn.recovery.v2.full import nsga2_offline as M
from evcn.recovery.v2.full.common import normal_envelope_score
res = {"module_hook_version": getattr(M, "EVCAR_NSGA_HOOK_VERSION", None)}
pol_path, thr, measure = sys.argv[1], sys.argv[2], sys.argv[3]
base = {"nsga2_policy_path": pol_path, "nsga2_allow_unvalidated_policy": True, "per_district_thresholds_path": thr,
        "seed": 0}
pol = json.load(open(pol_path))["knee"]
b1, b2 = pol["evcar_nsga"]["stress_boundaries"]
op = pol["evcar_nsga"]["openings_by_stress_level"]
ctrl0 = M.NSGA2OfflineController(base)
def ob(d, s, outage=False):
    t = ctrl0.thresholds[d]
    return NS(district_id=d, r_conn=float(t["rconn"]) - (s / 5.0 if measure == "envelope" else 0.0),
              utilization_factor=0.0, line_loading=0.0, voltage_deviation=0.0, mean_wait_h=0.0, outage_active=outage,
              queue_pressure=0.0)
checks, ok = [], True
for s, level in ((b1 * 0.5, "near_normal"), ((b1 + b2) / 2, "moderate"), (b2 + 0.2, "heavy")):
    o = ob(2, s)
    if measure == "envelope":
        ctrl = ctrl0
        sc = normal_envelope_score(o, ctrl.thresholds[2])
        val, det = ctrl.district_opening(o)
    else:
        ctrl = M.NSGA2OfflineController({**base, "role": "da", "evcar_nsga_relative_excess": s})
        sc = s
        val, det = ctrl.district_opening_relative(o, {"excess": s, "has_live": True})
    da = ctrl.decide_DA(o, "medium")
    exp_da = pol["alpha_normal"][2] if sc <= b1 else pol["alpha_stressed"][2]
    good = (det.get("level") == level and abs(val - op[level]) < 1e-9 and abs(da.served_alpha - exp_da) < 1e-9)
    ok = ok and good
    checks.append({"score": sc, "level": det.get("level"), "expected_level": level, "opening": val,
                   "expected_opening": op[level], "da_alpha_medium": da.served_alpha, "expected_da": exp_da,
                   "pass": good})
if measure == "relative":
    # fail closed: without the wiring the controller must refuse, not fall back
    for label, call in (("opening_without_relative", lambda: ctrl0.district_opening(ob(2, 0.0))),
                        ("da_without_relative", lambda: M.NSGA2OfflineController({**base, "role": "da"}).decide_DA(
                            ob(2, 0.0), "medium"))):
        try:
            call()
            ok = False
            checks.append({label: "did not raise"})
        except RuntimeError:
            checks.append({label: "raises (fail closed)"})
    src = Path(M.__file__).resolve().parents[2]
    disp = (src / "evcar_v19d_openings.py").read_text()
    bridge = (src / "v2" / "bridge.py").read_text()
    wired = ('cid == "nsga2_offline_v3"' in disp and "district_opening_relative" in disp
             and "evcar_nsga_relative_excess" in bridge)
    checks.append({"v19e_wiring_present": wired})
    ok = ok and wired
res.update({"checks": checks, "ok": bool(ok and res["module_hook_version"] == "evcar_nsga_hook_v1"),
            "measure": measure})
print(json.dumps(res))
"""


def hook_check(ctx: Ctx) -> dict:
    """Functional test of the engine hook with a synthetic policy (b1 = 0.2, b2 = 0.5, openings 1.0 / 0.5 / 0.2,
    near normal and stressed allowance vectors that differ in the medium class), for the stress measure of the
    parameter file; for 'relative' also the fail closed behaviour and the presence of the V19E wiring. No simulation."""
    measure = ctx.params["decode"].get("stress_measure", "relative")
    dec = {"alpha_near_normal": [1.0, 1.0, 0.9, 0.8], "alpha_stressed": [0.9, 0.7, 0.4, 0.2],
           "openings_by_stress_level": {"near_normal": 1.0, "moderate": 0.5, "heavy": 0.2},
           "stress_boundaries": [0.2, 0.5], "stress_measure": measure}
    pol = C.policy_file(dec, policy_id="HOOK_CHECK", provenance={"purpose": "hook check"})
    pp = ctx.out / "status" / "hook_check_policy.json"
    C.write_json(pp, pol)
    env = dict(os.environ, PYTHONPATH=str(ctx.engine / "src"), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([ctx.python, "-c", HOOK_SNIPPET, str(pp), str(ctx.thresholds), measure], cwd=str(ctx.engine),
                       env=env, capture_output=True, text=True)
    if r.returncode != 0:
        return {"ok": False, "measure": measure, "detail": (r.stderr or r.stdout).strip()[-800:]}
    res = json.loads(r.stdout.strip().splitlines()[-1])
    res["detail"] = "pass" if res["ok"] else json.dumps(res)[:1200]
    return res


def cmd_check(args):
    ctx = common_ctx(args)
    print(f"engine {ctx.engine}\n  tree sha256 {ctx.engine_sha} ({ctx.engine_files} files)")
    print(f"lines {ctx.lines}\n  sha256 {ctx.lines_sha}")
    print(f"thresholds {ctx.thresholds}\n  sha256 {ctx.thresholds_sha}")
    for k, v in ctx.templates_sha.items():
        print(f"template {k}: {v}")
    hook = hook_check(ctx)
    print(f"engine NSGA hook (evcar_nsga_hook_v1, stress measure {hook.get('measure')}): "
          f"{'PASS' if hook['ok'] else 'MISSING OR FAILED'}"
          + ("" if hook["ok"] else f"\n  {hook['detail']}"))
    # --validate-only of one NSGA and one no EVCAR config (no simulation)
    dec = C.decode([0.5] * C.n_genes(), ctx.params)
    pol = C.policy_file(dec, policy_id="CHECK", provenance={"purpose": "check"})
    vdir = ctx.out / "status" / "check"
    vdir.mkdir(parents=True, exist_ok=True)
    C.write_json(vdir / "policy.json", pol)
    ok = hook["ok"]
    env = dict(os.environ, PYTHONPATH=str(ctx.engine / "src"), PYTHONDONTWRITEBYTECODE="1")
    for kind, case in (("NSGA", ctx.params["training_cases"][0]), ("NO_EVCAR", ctx.params["training_cases"][0]),
                       ("NORMAL", None)):
        cfg = C.materialise(kind=kind, case=case, root=ctx.params["training_root"], run_name=f"CHECK_{kind}",
                            results_dir=vdir / "never_written", lines=ctx.lines, thresholds=ctx.thresholds,
                            policy_path=vdir / "policy.json", extra_evcar_v19=ctx.params.get("evcar_v19_extra_switches"),
                            provenance={"purpose": "check"})
        cp = vdir / f"config_{kind}.json"
        C.write_json(cp, cfg)
        r = subprocess.run([ctx.python, "-m", "evcn.cli", str(cp), "--validate-only"], cwd=str(ctx.engine), env=env,
                           capture_output=True, text=True)
        valid = r.returncode == 0 and '"status": "valid"' in r.stdout
        ok &= valid
        print(f"--validate-only {kind}: exit {r.returncode}, {'valid' if valid else 'NOT VALID'}")
        if not valid:
            print((r.stdout + r.stderr)[-1500:])
    print(f"free: output {free_gib(ctx.out):.1f} GiB, work {free_gib(ctx.work):.1f} GiB")
    print("CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def load_policy_files(paths) -> list[dict]:
    pols = []
    for p in paths:
        x = C.read_json(p)
        if x.get("schema") != "evcar_nsga_policy_v1" or "decoded" not in x:
            raise SystemExit(f"{p}: not a evcar_nsga policy file")
        if C.phenotype_hash(x["decoded"]) != x["phenotype_sha256"]:
            raise SystemExit(f"{p}: phenotype hash differs from its content")
        pols.append(x)
    return pols


def cmd_evaluate(args):
    ctx = common_ctx(args)
    P = ctx.params
    hook = hook_check(ctx)
    if not hook["ok"]:
        raise SystemExit("the engine lacks the NSGA hook: " + hook["detail"])
    stage = args.stage
    cases = args.cases.split(",") if args.cases else {"validation": P["validation_cases"], "holdout": P["holdout_cases"],
                                                       "final": P["final_cases"], "training": P["training_cases"]}[stage]
    roots = [int(x) for x in args.roots.split(",")] if args.roots else (
        P["final_roots"] if stage == "final" else [P["training_root"]])
    pols = load_policy_files(args.policy)
    write_manifest(ctx, {"evaluate": {"stage": stage, "cases": cases, "roots": roots,
                                      "policies": [p["policy_id"] for p in pols]}})
    log = make_logger(ctx, f"{ctx.machine}_evaluate_{stage}")
    sched = Scheduler(ctx, int(args.parallel or P["execution"]["parallel"].get(args.machine, 10)), log)
    keep = P["execution"]["keep_raw"]["evaluate"]
    tasks = reference_tasks(ctx, cases, roots, P["execution"]["keep_raw"]["references"])
    tasks += [ctx.nsga_task(c, r, p, keep) for p in pols for c in cases for r in roots]

    def stepper():
        states = [sched.need(t) for t in tasks]
        if any(st == "FAILED" for st in states):
            sched.stop_reason = sched.stop_reason or "TOO_MANY_FAILURES (a reference or evaluation task failed twice)"
        return any(st == "PENDING" for st in states)

    def status_fn():
        pass
    rc = drive(ctx, sched, [stepper], status_fn)
    if rc != 0:
        return rc
    rows = []
    for r in roots:
        for c in cases:
            n, x = references(ctx, c, r)
            rec_x, cens_x = O.recovery_value(x)
            rows.append({"stage": stage, "policy": "NO_EVCAR", "case": c, "root": r, "service": 1.0,
                         "recovery_h": rec_x, "recovery_censored": cens_x, "feasible": None, "violation": None})
            for p in pols:
                t = ctx.nsga_task(c, r, p, keep)
                res = ctx.result(t)
                if res is None:
                    rows.append({"stage": stage, "policy": p["policy_id"], "case": c, "root": r, "status": "FAILED"})
                    continue
                s = O.score_case(res["metrics"], n, x, P)
                rows.append({"stage": stage, "policy": p["policy_id"], "case": c, "root": r, "service": s["service"],
                             "recovery_h": s["recovery_h"], "recovery_censored": s["recovery_censored"],
                             **{k: s["terms"][k] for k in O.TERM_KEYS},
                             "violation": s["constraints"]["violation"],
                             "failed_constraints": ";".join(s["constraints"]["failed"]),
                             "feasible": s["constraints"]["violation"] == 0.0,
                             "uf_p95": res["metrics"]["outage"]["uf_p95"],
                             "reliability_on_arrival": res["metrics"]["outage"]["reliability_on_arrival"],
                             "attempt_wait_p95_min": res["metrics"]["outage"]["attempt_wait_p95_min"],
                             "long_waits_over_30min": res["metrics"]["outage"]["long_waits_over_30min"],
                             "tlr_max_after_onset": res["metrics"]["after_onset_grid"]["tlr_max"],
                             "nvd_delta_max_after_onset": res["metrics"]["after_onset_grid"]["nvd_delta_max"],
                             "kept_run": (res.get("kept") or {}).get("path"), "task_key": t["task_key"]})
    od = ctx.out / "evaluation" / stage
    od.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("stage", "policy", "case", "root"), k))
    with open(od / f"EVALUATION_{stage}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    log(f"evaluation {stage} written: {od / f'EVALUATION_{stage}.csv'}")
    return 0


def cmd_score_runs(args):
    """Score stored run folders: CSV columns label, kind (normal|no_evcar|candidate), case, root, run_dir."""
    params = C.load_parameters(args.params)
    sys.path.insert(0, str(Path(args.engine).resolve() / "src")) if args.engine else None
    import evcar_nsga_extract as X
    rows = list(csv.DictReader(open(args.runs_csv)))
    normal, noev, out = {}, {}, []
    for r in rows:
        if r["kind"] == "normal":
            normal[int(r["root"])] = X.extract_normal(Path(r["run_dir"]), {c: C.case_timing(c) for c in C.CASES})
        elif r["kind"] == "no_evcar":
            noev[(r["case"], int(r["root"]))] = X.extract_case(Path(r["run_dir"]), C.case_timing(r["case"]),
                                                                 kind="NO_EVCAR")
    for r in rows:
        if r["kind"] != "candidate":
            continue
        m = X.extract_case(Path(r["run_dir"]), C.case_timing(r["case"]), kind="NSGA")
        root = int(r["root"])
        s = O.score_case(m, normal[root]["cases"][r["case"]], noev[(r["case"], root)], params)
        out.append({"label": r["label"], "case": r["case"], "root": root, "service": s["service"],
                    "recovery_h": s["recovery_h"], "recovery_censored": s["recovery_censored"],
                    **{k: s["terms"][k] for k in O.TERM_KEYS}, "violation": s["constraints"]["violation"],
                    "failed_constraints": ";".join(s["constraints"]["failed"]), "run_dir": r["run_dir"]})
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} runs scored -> {args.out}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--machine", required=True, choices=["host_a", "host_b", "host_c", "single_machine"])
        p.add_argument("--engine", required=True, help="engine folder (V19D for development, V19E for the calibration)")
        p.add_argument("--expect-engine-sha256", default=None)
        p.add_argument("--output-root", required=True)
        p.add_argument("--work-dir", default=None, help="raw run folders while a run is alive (default OUT/work)")
        p.add_argument("--lines", default=None, help="final normal lines file (production block A9)")
        p.add_argument("--lines-sha256", default=None)
        p.add_argument("--thresholds", default=str(C.THRESHOLDS_DEFAULT))
        p.add_argument("--params", default=None, help="parameter file (default configs/calibration_parameters_default.json)")
        p.add_argument("--parallel", type=int, default=None)
        p.add_argument("--python", default=None)
        p.add_argument("--min-free-gib", type=float, default=None)

    pc = sub.add_parser("check")
    common(pc)
    pc.set_defaults(func=cmd_check)
    pr = sub.add_parser("run")
    common(pr)
    pr.add_argument("--plan", default=None)
    pr.add_argument("--smoke", action="store_true", help="TEST ONLY: population 4, one generation, one case")
    pr.add_argument("--smoke-case", default="D3_H024")
    pr.add_argument("--smoke-stress-measure", default="envelope", choices=["envelope", "relative"],
                    help="envelope on V19D (no V19E wiring), relative on V19E with both hook patches")
    pr.set_defaults(func=cmd_run)
    ps = sub.add_parser("status")
    ps.add_argument("--output-root", required=True)
    ps.set_defaults(func=cmd_status)
    pe = sub.add_parser("evaluate")
    common(pe)
    pe.add_argument("--policy", action="append", required=True, help="policy file(s), e.g. COMBINED/KNEE_POLICY.json")
    pe.add_argument("--stage", required=True, choices=["validation", "holdout", "final", "training"])
    pe.add_argument("--cases", default=None)
    pe.add_argument("--roots", default=None)
    pe.set_defaults(func=cmd_evaluate)
    pq = sub.add_parser("score-runs")
    pq.add_argument("--runs-csv", required=True)
    pq.add_argument("--out", required=True)
    pq.add_argument("--params", default=None)
    pq.add_argument("--engine", default=None, help="engine folder (for the request accounting import)")
    pq.set_defaults(func=cmd_score_runs)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
