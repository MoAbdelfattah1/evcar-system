#!/usr/bin/env python3
"""The EVCAR study NSGA-II, v3 delivery (folder 117, 22 Oct 2026): dry run of a 'evcar_nsga_calibrate.py run' command.
NO SIMULATION: nothing is launched; the engine is called only with --validate-only.

Takes the same options as the real 'run' command and checks, in a SEPARATE dry run folder:
  * the engine tree hash (against --expect-engine-sha256), the lines SHA-256, the parameter file SHA-256 (against
    --expect-params-sha256), the NSGA engine hook (functional test, no simulation);
  * the machine plan: which NSGA and random seeds this command would run, and that they are in the parameter file;
  * generation 0 / batch 0 of every search of the plan, built twice from its seed (identical genes = the resume
    property), and the task keys of the references and of the first batch;
  * the run configurations of the 3 references and of 2 candidates x the training cases of every search, written to
    the dry run folder and passed through the engine's --validate-only; each must carry the parameter file's
    evcar_v19 extra switches (layer 1 tail included);
  * free space against the guard.
Prints DRY RUN PASS or DRY RUN FAIL. The dry run folder must be new or a previous dry run folder.

Usage:
  python3 -B evcar_nsga_dryrun.py --machine computer B --engine E --expect-engine-sha256 H --lines L --lines-sha256 S \
      --params P --expect-params-sha256 Q --plan PLAN --dry-root DRY [--min-free-gib 25] [--python PY] [--parallel 20]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent / "code"
sys.path.insert(0, str(CODE))
import evcar_nsga_calibrate as R  # noqa: E402
import evcar_nsga_common as C  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True, choices=["host_a", "host_b", "host_c", "single_machine"])
    ap.add_argument("--engine", required=True)
    ap.add_argument("--expect-engine-sha256", required=True)
    ap.add_argument("--lines", required=True)
    ap.add_argument("--lines-sha256", required=True)
    ap.add_argument("--thresholds", default=str(C.THRESHOLDS_DEFAULT))
    ap.add_argument("--params", required=True)
    ap.add_argument("--expect-params-sha256", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--dry-root", required=True)
    ap.add_argument("--parallel", type=int, default=None)
    ap.add_argument("--python", default=None)
    ap.add_argument("--min-free-gib", type=float, default=None)
    ap.add_argument("--real-output-root", default=None, help="the output folder the real command would use (only "
                    "reported: its free space and whether it already holds results; nothing is written there)")
    a = ap.parse_args(argv)
    dry = Path(a.dry_root).resolve()
    if dry.exists() and any(dry.iterdir()) and not (dry / "DRY_RUN_FOLDER").is_file():
        raise SystemExit(f"{dry} exists and is not a dry run folder; use a new folder")
    dry.mkdir(parents=True, exist_ok=True)
    (dry / "DRY_RUN_FOLDER").write_text("dry run only; no simulation was started from this folder\n")
    args = argparse.Namespace(engine=a.engine, output_root=str(dry), work_dir=None, python=a.python,
                              machine=a.machine, thresholds=a.thresholds, lines=a.lines, lines_sha256=a.lines_sha256,
                              expect_engine_sha256=a.expect_engine_sha256, params=a.params,
                              min_free_gib=a.min_free_gib)
    ctx = R.common_ctx(args)   # raises on a wrong engine hash or lines hash
    P = ctx.params
    res = {"machine": a.machine, "engine": str(ctx.engine), "engine_tree_sha256": ctx.engine_sha,
           "lines_sha256": ctx.lines_sha, "params": P["_path"], "params_sha256": P["_sha256"],
           "plan": str(Path(a.plan).resolve()), "simulations_started": 0, "checks": {}}
    res["checks"]["params_sha256_expected"] = P["_sha256"] == a.expect_params_sha256
    hook = R.hook_check(ctx)
    res["checks"]["engine_hook"] = bool(hook["ok"])
    plan = C.read_json(a.plan)
    mp = plan[a.machine]
    res["plan_for_machine"] = mp
    res["checks"]["plan_seeds_in_params"] = (all(s in P["nsga_optimizer_seeds"] for s in mp["nsga_seeds"])
                                             and all(s in P["random_search_seeds"] for s in mp["random_seeds"]))
    parallel = int(a.parallel or P["execution"]["parallel"].get(a.machine, 10))
    guard = float(a.min_free_gib or P["execution"]["min_free_gib"])
    res["parallel"] = parallel
    res["min_free_gib_guard"] = guard
    res["free_gib_dry_root"] = round(R.free_gib(dry), 1)
    if a.real_output_root:
        ro = Path(a.real_output_root)
        res["real_output_root"] = str(ro)
        res["free_gib_real_output_disk"] = round(R.free_gib(ro), 1)
        res["checks"]["free_space_at_least_guard"] = R.free_gib(ro) >= guard
        res["real_output_root_existing_results"] = (len(list((ro / "results" / "evals").glob("*.json")))
                                                    if (ro / "results" / "evals").is_dir() else 0)
    log = lambda m: print(m, flush=True)  # noqa: E731
    searches = [R.NSGASearch(ctx, s, P["training_cases"], P["training_root"], P["population"], log)
                for s in mp["nsga_seeds"]]
    searches += [R.RandomSearch(ctx, s, P["training_cases"], P["training_root"], P["population"], log,
                                budget=P["random_budget_evaluations_per_seed"]) for s in mp["random_seeds"]]
    res["searches"] = []
    to_validate = []
    refs = R.reference_tasks(ctx, P["training_cases"], [P["training_root"]], P["execution"]["keep_raw"]["references"])
    res["reference_task_keys"] = [t["task_key"] for t in refs]
    to_validate += [(t, None) for t in refs]
    same = True
    for s in searches:
        g1 = s.make_batch_genes(0)
        g2 = s.make_batch_genes(0)
        same &= (g1 == g2)
        cands = s.batch(0)   # writes batch_000.json in the DRY folder only
        info = {"search": s.name, "kind": s.kind, "seed": s.seed, "population": s.N,
                "batch0_candidates": len(cands), "batch0_unique_phenotypes": len({c["phenotype"] for c in cands}),
                "first_candidate": cands[0]["decoded"], "hv_bounds": [s.lower, s.upper],
                "first_task_keys": [ctx.nsga_task(case, s.root, cands[0]["policy"], "delete")["task_key"]
                                    for case in s.cases]}
        if s.kind == "random":
            info["budget_evaluations"] = s.budget
        else:
            info["generations"] = [P["min_generations"], P["max_generations"]]
        res["searches"].append(info)
        for c in cands[:2]:
            pp = dry / "policies" / f"{c['candidate_id']}.json"
            C.write_json(pp, c["policy"])
            for case in s.cases:
                to_validate.append((ctx.nsga_task(case, s.root, c["policy"], "delete"), pp))
    res["checks"]["batch0_rebuilt_identically_from_seed"] = bool(same)
    env = dict(os.environ, PYTHONPATH=str(ctx.engine / "src"), PYTHONDONTWRITEBYTECODE="1")
    want = P.get("evcar_v19_extra_switches") or {}
    vals = []
    for t, pp in to_validate:
        cfg = C.materialise(kind=t["kind"], case=t["case"], root=t["root"], run_name="DRYRUN_" + t["task_key"],
                            results_dir=dry / "never_written", lines=ctx.lines, thresholds=ctx.thresholds,
                            policy_path=pp, extra_evcar_v19=want, provenance={"purpose": "dry run"})
        cp = dry / "configs" / f"{t['task_key']}.json"
        C.write_json(cp, cfg)
        r = subprocess.run([ctx.python, "-m", "evcn.cli", str(cp), "--validate-only"], cwd=str(ctx.engine), env=env,
                           capture_output=True, text=True)
        valid = r.returncode == 0 and '"status": "valid"' in r.stdout
        sw_ok = all(cfg["evcar_v19"].get(k) == v for k, v in want.items() if not str(k).startswith("_"))
        vals.append({"task_key": t["task_key"], "kind": t["kind"], "case": t["case"], "valid": valid,
                     "extra_switches_present": sw_ok, "v19e": cfg["evcar_v19"].get("v19e")})
        print(f"--validate-only {t['task_key']}: {'valid' if valid else 'NOT VALID'}; switches "
              f"{'as the parameter file' if sw_ok else 'DIFFER'} {json.dumps(cfg['evcar_v19'].get('v19e'))}", flush=True)
    res["validate_only"] = vals
    res["checks"]["validate_only_all_valid"] = all(v["valid"] for v in vals)
    res["checks"]["extra_switches_in_every_config"] = all(v["extra_switches_present"] for v in vals)
    res["PASS"] = all(res["checks"].values())
    C.write_json(dry / "DRY_RUN_RESULT.json", res)
    for s in res["searches"]:
        print(f"search {s['search']}: batch 0 has {s['batch0_candidates']} candidates "
              f"({s['batch0_unique_phenotypes']} unique)")
    for k, v in res["checks"].items():
        print(f"{'ok  ' if v else 'FAIL'} {k}")
    print(f"plan {mp}; parallel {parallel}; guard {guard} GiB; references {res['reference_task_keys']}")
    print("DRY RUN", "PASS" if res["PASS"] else "FAIL", "(no simulation started)")
    return 0 if res["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
