#!/usr/bin/env python3
"""The EVCAR study NSGA-II calibration (folder 113): combine the machines' output folders into the paper's outputs.
Calculation only; nothing is simulated.

Usage: python3 -B evcar_nsga_combine.py --inputs OUT_HOST_A OUT_HOST_B [...] --out COMBINED [--params FILE]

Checks: every input carries the same engine tree hash, normal lines, thresholds, templates, parameter file and
test flag (MANIFEST.json); references computed on more than one machine must be identical (determinism check).
All objectives are recomputed from the compact evaluation results with ONE canonical reference set (the first input
that holds it), so the searches of different machines lie on exactly the same scale.

Outputs (COMBINED/)
  archive_by_generation.csv      every evaluated candidate (search, generation, genes, decoded policy, per case terms,
                                 objectives, constraints, feasibility)
  hypervolume_by_generation.csv  hypervolume of each search's cumulative feasible archive per generation (fixed bounds),
                                 and of the pooled random search per batch of the same size
  equal_budget_comparison.csv    every NSGA search against the pooled random search at the same number of evaluations
  random_search_evaluations.csv  the random search rows of the archive
  final_front.csv                non dominated feasible policies of all NSGA searches together (knee marked)
  KNEE_POLICY.json               the knee policy file (nsga2_offline_v3 with the evcar_nsga hook)
  weight_sensitivity.csv         the front member chosen by a weighted sum for each objective weight, and the knee
                                 after reweighting the three service terms
  references_summary.csv         no EVCAR and matched normal values per training case (the scaling anchors)
  objective_correlation.csv      rank correlation of the objectives over all feasible evaluations (is the conflict real?)
  COMBINE_SUMMARY.json           counts, stop reasons, checks, knee
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evcar_nsga_common as C  # noqa: E402
import evcar_nsga_core as K  # noqa: E402
import evcar_nsga_objectives as O  # noqa: E402

SAME = ("engine_tree_sha256", "lines_sha256", "thresholds_sha256", "templates_sha256", "params_sha256", "test_only")


def load_inputs(paths):
    ins = []
    for p in paths:
        p = Path(p).resolve()
        m = C.read_json(p / "MANIFEST.json")
        ins.append({"path": p, "manifest": m})
    base = ins[0]["manifest"]
    problems = []
    for x in ins[1:]:
        for k in SAME:
            if x["manifest"].get(k) != base.get(k):
                problems.append(f"{x['path']}: {k} = {x['manifest'].get(k)} differs from {base.get(k)} ({ins[0]['path']})")
    if problems:
        raise SystemExit("inputs are not combinable:\n  " + "\n  ".join(problems))
    return ins


def reference_sets(ins):
    """Canonical reference metrics by task key (first input holding it) and the cross machine identity check."""
    canon, check = {}, []
    for x in ins:
        for f in sorted((x["path"] / "results" / "references").glob("*.json")):
            if f.name.endswith((".failed.json", ".final_failed.json")):
                continue
            r = C.read_json(f)
            key = r["task_key"]
            if key not in canon:
                canon[key] = r
            else:
                same = C.sha256_json(r["metrics"]) == C.sha256_json(canon[key]["metrics"])
                check.append({"task_key": key, "identical_metrics": same, "machines": [str(canon[key]["host"]),
                                                                                        str(r["host"])]})
    return canon, check


def ref_key(prefix, payload, identity):
    return f"{prefix}_{C.sha256_json({**identity, **payload})[:16]}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default=None)
    a = ap.parse_args(argv)
    ins = load_inputs(a.inputs)
    params = C.load_parameters(a.params)
    if params["_sha256"] != ins[0]["manifest"]["params_sha256"] and not ins[0]["manifest"].get("test_only"):
        raise SystemExit("the parameter file differs from the one the searches used (MANIFEST params_sha256)")
    if ins[0]["manifest"].get("test_only"):
        params = json.loads(json.dumps(params))
        print("TEST ONLY inputs (smoke test): parameter hash check skipped", flush=True)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    refs, ref_check = reference_sets(ins)
    refs_by = {}
    for r in refs.values():
        t = r["task"]
        refs_by[(t["kind"], t.get("case"), int(t["root"]))] = r["metrics"]
    names = O.objective_names(params)

    # ------------------------------------------------------------------------------------------ every evaluation
    rows, searches = [], {}
    for x in ins:
        for sdir in sorted((x["path"] / "searches").glob("*_s*")):
            gens = sorted(sdir.glob("generation_*.json"))
            if not gens:
                continue
            first = C.read_json(gens[0])
            name = first["search"]
            if name in searches:
                raise SystemExit(f"search {name} appears in two inputs")
            fin = C.read_json(sdir / "FINISHED.json") if (sdir / "FINISHED.json").is_file() else None
            searches[name] = {"kind": first["kind"], "seed": first["seed"], "input": str(x["path"]),
                              "generations": len(gens), "finished": fin, "rows": []}
            for gpath in gens:
                g = C.read_json(gpath)
                selected = {p["candidate_id"]: p for p in g["selected_population"]}
                for rec in g["evaluated_batch"]:
                    per_case = {}
                    failed = rec.get("failed_run", False)
                    if not failed:
                        for case, key in rec["task_keys"].items():
                            rp = x["path"] / "results" / "evals" / f"{key}.json"
                            ev = C.read_json(rp)["metrics"]
                            nrm = refs_by[("NORMAL", None, int(g["root"]))]["cases"][case]
                            nox = refs_by[("NO_EVCAR", case, int(g["root"]))]
                            per_case[case] = O.score_case(ev, nrm, nox, params)
                        comb = O.combine_cases(per_case, params)
                        if not comb["objectives_finite"]:
                            comb = {**comb, **O.failed_record(params)}
                    else:
                        comb = O.failed_record(params)
                    row = {"search": name, "kind": g["kind"], "seed": g["seed"], "generation": g["generation"],
                           "candidate_id": rec["candidate_id"], "phenotype": rec["phenotype"],
                           "feasible": comb["feasible"], "violation": comb["violation"],
                           **{n: v for n, v in zip(names, comb["objectives"])},
                           "selected_into_population": rec["candidate_id"] in selected,
                           "rank_in_population": (selected.get(rec["candidate_id"]) or {}).get("rank"),
                           "failed_run": failed,
                           "machine_objectives_differ": bool(
                               not failed and any(abs(p - q) > 1e-12 for p, q in zip(comb["objectives"],
                                                                                        rec["objectives"]))),
                           "_decoded": rec["decoded"], "_genes": rec["genes"], "_per_case": per_case}
                    for i, gv in enumerate(rec["genes"]):
                        row[f"gene_{i:02d}_{C.GENES[i][0]}"] = gv
                    d = rec["decoded"]
                    for i, c in enumerate(C.SOC_CLASSES):
                        row[f"alpha_near_normal_{c}"] = d["alpha_near_normal"][i]
                        row[f"alpha_stressed_{c}"] = d["alpha_stressed"][i]
                    for lv in C.LEVELS:
                        row[f"opening_{lv}"] = d["openings_by_stress_level"][lv]
                    row["b1"], row["b2"] = d["stress_boundaries"]
                    for case, pc in per_case.items():
                        for k in O.TERM_KEYS:
                            row[f"{case}_{k}"] = pc["terms"][k]
                        row[f"{case}_service"] = pc["service"]
                        row[f"{case}_recovery_h"] = pc["recovery_h"]
                        row[f"{case}_recovery_censored"] = pc["recovery_censored"]
                        row[f"{case}_violation"] = pc["constraints"]["violation"]
                        row[f"{case}_failed_constraints"] = ";".join(pc["constraints"]["failed"])
                    rows.append(row)
                    searches[name]["rows"].append(row)

    def write(path, rws):
        cols = []
        for r in rws:
            for k in r:
                if not k.startswith("_") and k not in cols:
                    cols.append(k)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rws)

    write(out / "archive_by_generation.csv", rows)
    write(out / "random_search_evaluations.csv", [r for r in rows if r["kind"] == "random"])

    # ------------------------------------------------------------------------------------------ hypervolume
    cases = params["training_cases"]
    b = params["hypervolume"]["bounds"]
    rec_hi = b["recovery_h"][1] if b["recovery_h"][1] is not None else max(
        C.case_timing(c)["censored_recovery_h"] for c in cases)
    lower, upper = [b["service"][0], b["recovery_h"][0]], [b["service"][1], rec_hi]
    if params["objectives"].get("grid_objective"):
        lower.append(b["grid"][0])
        upper.append(b["grid"][1])
    refp = float(params["hypervolume"]["reference_point"])

    def hv_curve(seq_batches):
        seen, curve, n_eval = {}, [], 0
        for batch in seq_batches:
            for r in batch:
                n_eval += 1
                if r["feasible"] and r["phenotype"] not in seen:
                    seen[r["phenotype"]] = tuple(r[n] for n in names)
            hv, npar = K.archive_hypervolume(list(seen.values()), lower, upper, refp)
            curve.append((n_eval, hv, npar, len(seen)))
        return curve

    hv_rows = []
    win = int(params["hv_stop"]["window_generations"])
    for name, s in searches.items():
        batches = [[r for r in s["rows"] if r["generation"] == g] for g in range(s["generations"])]
        curve = hv_curve(batches)
        for g, (ne, hv, npar, nf) in enumerate(curve):
            growth = K.hv_growth(hv, curve[g - win][1]) if g - win >= 0 else None
            hv_rows.append({"search": name, "kind": s["kind"], "seed": s["seed"], "generation": g, "evaluations": ne,
                            "hypervolume": hv, "pareto_count": npar, "feasible_unique": nf,
                            "growth_over_window": growth,
                            "feasible_share_in_batch": float(np.mean([r["feasible"] for r in batches[g]]))})
    rnd = [n for n, s in searches.items() if s["kind"] == "random"]
    pooled_curve = []
    if rnd:
        nb = max(searches[n]["generations"] for n in rnd)
        seq = []
        for g in range(nb):
            for n in sorted(rnd):
                bt = [r for r in searches[n]["rows"] if r["generation"] == g]
                if bt:
                    seq.append(bt)
        pooled_curve = hv_curve(seq)
        for i, (ne, hv, npar, nf) in enumerate(pooled_curve):
            hv_rows.append({"search": "random_pooled", "kind": "random_pooled", "seed": "+".join(
                str(searches[n]["seed"]) for n in sorted(rnd)), "generation": i, "evaluations": ne,
                "hypervolume": hv, "pareto_count": npar, "feasible_unique": nf, "growth_over_window": None,
                "feasible_share_in_batch": None})
    write(out / "hypervolume_by_generation.csv", hv_rows)
    eq = []
    for name, s in searches.items():
        if s["kind"] != "nsga":
            continue
        last = [r for r in hv_rows if r["search"] == name][-1]
        rv = [c for c in pooled_curve if c[0] <= last["evaluations"]]
        eq.append({"nsga_search": name, "evaluations": last["evaluations"], "nsga_hypervolume": last["hypervolume"],
                   "random_evaluations": rv[-1][0] if rv else 0, "random_hypervolume": rv[-1][1] if rv else None,
                   "random_reaches_same_budget": bool(rv and rv[-1][0] == last["evaluations"])})
    write(out / "equal_budget_comparison.csv", eq) if eq else None

    # ------------------------------------------------------------------------------------------ front and knee
    feas = {}
    for r in rows:
        if r["kind"] == "nsga" and r["feasible"] and r["phenotype"] not in feas:
            feas[r["phenotype"]] = r
    summary = {"inputs": [str(x["path"]) for x in ins], "engine_tree_sha256": ins[0]["manifest"]["engine_tree_sha256"],
               "params_sha256": ins[0]["manifest"]["params_sha256"], "test_only": ins[0]["manifest"].get("test_only"),
               "reference_identity_check": ref_check,
               "machine_vs_canonical_objective_differences": int(sum(r["machine_objectives_differ"] for r in rows)),
               "searches": {n: {"kind": s["kind"], "seed": s["seed"], "generations": s["generations"],
                                "evaluations": len(s["rows"]), "finished": s["finished"], "input": s["input"]}
                            for n, s in searches.items()},
               "evaluations_total": len(rows), "feasible_unique_nsga": len(feas)}
    if feas:
        cand = list(feas.values())
        pts = [tuple(r[n] for n in names) for r in cand]
        nd = set(K.nondominated(pts))
        front = [r for r, p in zip(cand, pts) if p in nd]
        front.sort(key=lambda r: tuple(r[n] for n in names))
        k, info = K.knee_index([[r[n] for n in names] for r in front])
        for i, r in enumerate(front):
            r["is_knee"] = i == k
            r["knee_distance"] = (info.get("distance") or [None] * len(front))[i]
        write(out / "final_front.csv", front)
        knee = front[k]
        pol = C.policy_file(knee["_decoded"], policy_id=f"EVCAR_NSGA_KNEE_{knee['phenotype'][:12]}",
                            provenance={"rule": info["rule"], "candidate_id": knee["candidate_id"],
                                        "search": knee["search"], "generation": knee["generation"],
                                        "genes": knee["_genes"], "objectives": {n: knee[n] for n in names},
                                        "engine_tree_sha256": summary["engine_tree_sha256"],
                                        "params_sha256": summary["params_sha256"], "front_size": len(front),
                                        "combined_from": summary["inputs"], "test_only": summary["test_only"]})
        pol["acceptance_status"] = "calibration_knee_unvalidated"
        C.write_json(out / "KNEE_POLICY.json", pol)
        summary["front_size"] = len(front)
        summary["knee"] = {"candidate_id": knee["candidate_id"], "objectives": {n: knee[n] for n in names},
                           "decoded": knee["_decoded"], "rule": info["rule"]}
        # boundary genes: a decoded value at the edge of its range in the knee (reference review item 11)
        d = knee["_decoded"]
        summary["knee_at_bounds"] = {
            "allowances_at_floor": [c for i, c in enumerate(C.SOC_CLASSES)
                                    if d["alpha_stressed"][i] == params["decode"]["allowance_floors"][c]],
            "openings_at_0_or_1": [lv for lv in C.LEVELS if d["openings_by_stress_level"][lv] in (0.0, 1.0)],
            "boundaries_at_max": [i for i, v in enumerate(d["stress_boundaries"])
                                  if v >= params["decode"]["stress_boundary_max"]]}
        # weight sensitivity
        ws = []
        for w in params["selection"]["weight_sensitivity_objective_weights"]:
            wv = [w, 1 - w] + ([0.0] if len(names) == 3 else [])
            j = K.weighted_choice([[r[n] for n in names] for r in front], wv)
            ws.append({"analysis": "objective_weights", "weights": json.dumps(wv), "chosen": front[j]["candidate_id"],
                       "chosen_is_knee": j == k, **{n: front[j][n] for n in names}})
        for tw in params["selection"]["weight_sensitivity_service_term_weights"]:
            alt = []
            for r in cand:
                vals = [O.service_value(pc["terms"], tw) for pc in r["_per_case"].values()]
                if any(v is None for v in vals):
                    continue
                alt.append((r, [float(np.mean(vals))] + [r[n] for n in names[1:]]))
            altnd = set(K.nondominated([tuple(v) for _, v in alt]))
            af = [(r, v) for r, v in alt if tuple(v) in altnd]
            if not af:
                continue
            kk, _ = K.knee_index([v for _, v in af])
            ws.append({"analysis": "service_term_weights", "weights": json.dumps(tw),
                       "chosen": af[kk][0]["candidate_id"], "chosen_is_knee": af[kk][0]["phenotype"] == knee["phenotype"],
                       **{n: v for n, v in zip(names, af[kk][1])}, "front_size": len(af)})
        write(out / "weight_sensitivity.csv", ws)
        summary["weight_sensitivity_knee_kept"] = f"{sum(x['chosen_is_knee'] for x in ws)} of {len(ws)}"
        # objective conflict over all feasible evaluations
        allf = [r for r in rows if r["feasible"]]
        if len(allf) >= 3:
            M = np.array([[r[n] for n in names] for r in allf], float)
            R = np.argsort(np.argsort(M, axis=0), axis=0)
            cor = np.corrcoef(R.T)
            write(out / "objective_correlation.csv",
                  [{"objective": names[i], **{names[j]: float(cor[i, j]) for j in range(len(names))}}
                   for i in range(len(names))])
            summary["spearman_service_recovery"] = float(cor[0, 1])
    # references summary
    rs = []
    root = params["training_root"]
    for case in cases:
        nrm = refs_by.get(("NORMAL", None, root), {}).get("cases", {}).get(case)
        nox = refs_by.get(("NO_EVCAR", case, root))
        if not (nrm and nox):
            continue
        rec, cens = O.recovery_value(nox)
        rs.append({"case": case, "root": root, **{f"normal_{k}": nrm["outage"][k] for k in
                                                   ("uf_p95", "reliability_on_arrival", "attempt_wait_p95_min")},
                   **{f"no_evcar_{k}": nox["outage"][k] for k in
                      ("uf_p95", "reliability_on_arrival", "attempt_wait_p95_min", "long_waits_over_30min")},
                   "no_evcar_service": 1.0, "no_evcar_recovery_h": rec, "no_evcar_recovery_censored": cens})
    if rs:
        write(out / "references_summary.csv", rs)
        summary["no_evcar_point"] = {"service": 1.0, "recovery_h": float(np.mean([r["no_evcar_recovery_h"] for r in rs]))}
    C.write_json(out / "COMBINE_SUMMARY.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("reference_identity_check",)}, indent=1,
                     default=str)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
