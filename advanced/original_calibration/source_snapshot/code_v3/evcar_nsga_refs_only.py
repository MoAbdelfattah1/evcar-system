#!/usr/bin/env python3
"""The EVCAR study NSGA-II, v3 delivery (folder 117, 22 Oct 2026): the references step on its own.

Runs ONLY the reference tasks of the calibration searches: the 9 day normal run and the no EVCAR runs of the training
cases (D3 24 h and D5 24 h) at the training root (42), with exactly the task keys, configs and result files that
'evcar_nsga_calibrate.py run' builds for them (same Ctx, Scheduler and reference_tasks of folder 113, unchanged). A later
'run' in the same output folder finds them done and does not repeat them. Resumable in the same way.

It exists so that each machine can run and check its normal and no EVCAR references on V19F (with the parameter
file's switches, layer 1 tail included) before the searches start. It starts simulations only when typed.

Usage (same options as 'evcar_nsga_calibrate.py run'):
  python3 -B evcar_nsga_refs_only.py --machine computer A --engine ENGINE --expect-engine-sha256 H --output-root OUT \
      --lines LINES --lines-sha256 L --params PARAMS --parallel 3 [--min-free-gib 10] [--python PY]
Exit codes as 'run': 0 done, 2 stopped, 3 low disk, 4 failures or engine changed.
"""
from __future__ import annotations

import argparse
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
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--lines", required=True)
    ap.add_argument("--lines-sha256", required=True)
    ap.add_argument("--thresholds", default=str(C.THRESHOLDS_DEFAULT))
    ap.add_argument("--params", required=True)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--python", default=None)
    ap.add_argument("--min-free-gib", type=float, default=None)
    args = ap.parse_args(argv)
    ctx = R.common_ctx(args)
    P = ctx.params
    hook = R.hook_check(ctx)
    if not hook["ok"]:
        raise SystemExit("the engine lacks the NSGA hook (evcar_nsga_hook_v1): " + hook["detail"])
    for where in (ctx.out, ctx.work):
        lim = float(args.min_free_gib or P["execution"]["min_free_gib"])
        if R.free_gib(where) < lim:
            raise SystemExit(f"only {R.free_gib(where):.1f} GiB free on {where} (guard {lim} GiB)")
    R.write_manifest(ctx, {"refs_only": True, "hook": hook})
    log = R.make_logger(ctx, f"{ctx.machine}_refs")
    keep = P["execution"]["keep_raw"]["references"]
    tasks = R.reference_tasks(ctx, P["training_cases"], [P["training_root"]], keep)
    log(f"REFS ONLY: engine {ctx.engine_sha}; lines {ctx.lines_sha[:12]}; params {P['_sha256'][:12]}; "
        f"switches {ctx.identity['switches']['extra']}; tasks {[t['task_key'] for t in tasks]}")
    sched = R.Scheduler(ctx, int(args.parallel), log)

    def stepper():
        states = [sched.need(t) for t in tasks]
        if any(st == "FAILED" for st in states):
            sched.stop_reason = sched.stop_reason or "TOO_MANY_FAILURES (a reference task failed twice)"
        return any(st == "PENDING" for st in states)

    rc = R.drive(ctx, sched, [stepper], lambda: None)
    if rc == 0:
        for t in tasks:
            r = ctx.result(t)
            rec = None
            if r and t["kind"] == "NO_EVCAR":
                import evcar_nsga_objectives as O
                rec = O.recovery_value(r["metrics"])
            log(f"REFERENCE DONE {t['task_key']} ({t['kind']} {t['case'] or ''} root {t['root']})"
                + (f" recovery after power back {rec}" if rec else ""))
    log(f"refs step finished with exit code {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
