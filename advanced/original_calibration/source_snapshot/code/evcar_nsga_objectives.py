"""The EVCAR study NSGA-II calibration (folder 113): objectives and constraints of a candidate, from the compact run metrics.

Both objectives are minimised and both are relative to the SAME root's matched normal run (sections
141, 144 and 151 to 155):

(1) service level during the outage = the mean of three scaled terms over the outage period [onset, restoration):
      UF P95 increase                 (UF95(c) - UF95(n)) / max(UF95(x) - UF95(n), floor)
      on arrival reliability drop      (ROA(n) - ROA(c))   / max(ROA(n) - ROA(x), floor)
      attempt wait P95 increase       (W95(c) - W95(n))   / max(W95(x) - W95(n), floor)
    (parameter clip_below_normal, per term: a clipped term below the normal counts as 0; default: UF clipped, the
    reliability and wait terms signed, so better than normal service still ranks)
    c = candidate, n = matched normal run (same root, same absolute hours), x = no EVCAR run (same case and root).
    0 = normal, 1 = no EVCAR. (Weights equal; the weight sensitivity report varies them.)
(2) recovery time = the engine's system recovery (stays back to normal, hours after power back,
    evcar_v19_recovery.stays_recovered); a run that is not recovered or not confirmed within the run counts as
    run end + 24 h (156 h for a 9 day run with power back at 84 h).
(3) option, OFF by default: grid = mean of the scaled mean TLR increase and the scaled mean NVD increase over the outage.
The candidate's objective values are the means over the training cases.

Constraints (Deb constraint domination; violation = sum of normalised violations over constraints and cases):
  TLR <= 1.0 and NVD delta <= 0.057 in every half hour from the onset to the run end;
  no load shedding or relay trip after the onset that the no EVCAR run of the same case and root does not have;
  served public intentions (formed after the onset) >= 0.8 x no EVCAR;
  the engine's request accounting gate passed.
"""
from __future__ import annotations

import math
from collections import Counter

TERM_KEYS = ("uf_p95_increase", "reliability_on_arrival_drop", "attempt_wait_p95_increase")


def _term(c, n, x, floor, *, higher_is_worse=True, clip=True):
    if c is None or n is None or x is None:
        return None, None
    num = (c - n) if higher_is_worse else (n - c)
    den = (x - n) if higher_is_worse else (n - x)
    if clip:
        num = max(0.0, num)
    return num / max(den, floor), den


def service_terms(cand: dict, normal: dict, noevcar: dict, params: dict) -> dict:
    o = params["objectives"]
    fl = o["scale_floor"]
    cb = o["clip_below_normal"]
    clip = (lambda k: bool(cb)) if isinstance(cb, bool) else (lambda k: bool(cb[k]))
    c, n, x = cand["outage"], normal["outage"], noevcar["outage"]
    uf, uf_den = _term(c["uf_p95"], n["uf_p95"], x["uf_p95"], fl["uf_p95"], clip=clip("uf_p95"))
    ro, ro_den = _term(c["reliability_on_arrival"], n["reliability_on_arrival"], x["reliability_on_arrival"],
                       fl["reliability_on_arrival"], higher_is_worse=False, clip=clip("reliability_on_arrival"))
    wa, wa_den = _term(c["attempt_wait_p95_min"], n["attempt_wait_p95_min"], x["attempt_wait_p95_min"],
                       fl["attempt_wait_p95_min"], clip=clip("attempt_wait_p95_min"))
    out = {"uf_p95_increase": uf, "reliability_on_arrival_drop": ro, "attempt_wait_p95_increase": wa,
           "scale_no_evcar_minus_normal": {"uf_p95": uf_den, "reliability_on_arrival": ro_den,
                                           "attempt_wait_p95_min": wa_den}}
    if o.get("grid_objective"):
        tl, tl_den = _term(c["tlr_mean"], n["tlr_mean"], x["tlr_mean"], fl["tlr_mean"], clip=clip("tlr_mean"))
        nv, nv_den = _term(c["nvd_mean"], n["nvd_mean"], x["nvd_mean"], fl["nvd_mean"], clip=clip("nvd_mean"))
        out.update({"tlr_mean_increase": tl, "nvd_mean_increase": nv})
        out["scale_no_evcar_minus_normal"].update({"tlr_mean": tl_den, "nvd_mean": nv_den})
    return out


def service_value(terms: dict, weights=None) -> float | None:
    w = list(weights or (1.0, 1.0, 1.0))
    vals = [terms[k] for k in TERM_KEYS]
    if any(v is None for v in vals) or sum(w) <= 0:
        return None
    return sum(a * b for a, b in zip(w, vals)) / sum(w)


def recovery_value(cand: dict) -> tuple[float, bool]:
    """(hours after power back, censored?)"""
    sr = (cand.get("recovery") or {}).get("stays_recovered") or {}
    if sr.get("status") == "recovered" and not sr.get("censored") and sr.get("stays_recovered_after_restoration_h") is not None:
        return float(sr["stays_recovered_after_restoration_h"]), False
    return float(cand["timing"]["censored_recovery_h"]), True


def constraint_check(cand: dict, noevcar: dict, params: dict) -> dict:
    k = params["constraints"]
    g = cand["after_onset_grid"]
    v = {}
    v["tlr"] = max(0.0, (g["tlr_max"] - k["tlr_max"]) / k["tlr_max"])
    v["nvd"] = max(0.0, (g["nvd_delta_max"] - k["nvd_delta_max"]) / k["nvd_delta_max"])
    ce, xe = cand["grid_events_after_onset"], noevcar["grid_events_after_onset"]
    extra = {}
    for kind in ("load_shedding", "relay_trips"):
        if k["grid_events"] == "count":
            extra[kind] = max(0, len(ce[kind]) - len(xe[kind]))
        else:
            diff = Counter(map(tuple, ce[kind])) - Counter(map(tuple, xe[kind]))
            extra[kind] = int(sum(diff.values()))
    v["grid_events"] = float(extra["load_shedding"] + extra["relay_trips"])
    need = k["served_intentions_min_share_of_no_evcar"] * noevcar["intentions"]["served_intentions"]
    got = cand["intentions"]["served_intentions"]
    v["served_intentions"] = max(0.0, (need - got) / need) if need > 0 else 0.0
    acc = cand.get("request_accounting")
    v["request_accounting"] = 0.0 if (not k["request_accounting"] or (acc and acc.get("request_accounting_passed"))) else 1.0
    return {"violations": v, "violation": float(sum(v.values())),
            "failed": sorted(n for n, x in v.items() if x > 0), "extra_grid_events": extra,
            "values": {"tlr_max": g["tlr_max"], "nvd_delta_max": g["nvd_delta_max"], "served_intentions": got,
                       "served_intentions_needed": need}}


def score_case(cand: dict, normal_case: dict, noevcar: dict, params: dict) -> dict:
    """One case of one candidate: scaled terms, objectives and constraints."""
    terms = service_terms(cand, normal_case, noevcar, params)
    service = service_value(terms, params["objectives"].get("service_term_weights"))
    rec, censored = recovery_value(cand)
    out = {"terms": terms, "service": service, "recovery_h": rec, "recovery_censored": censored,
           "constraints": constraint_check(cand, noevcar, params)}
    if params["objectives"].get("grid_objective"):
        t = [terms.get("tlr_mean_increase"), terms.get("nvd_mean_increase")]
        out["grid"] = None if any(x is None for x in t) else sum(t) / 2.0
    return out


def objective_names(params: dict) -> list[str]:
    return ["service", "recovery_h"] + (["grid"] if params["objectives"].get("grid_objective") else [])


def combine_cases(per_case: dict, params: dict) -> dict:
    """Mean objectives over the cases; summed violation."""
    names = objective_names(params)
    objs = []
    for n in names:
        vals = [pc[n] for pc in per_case.values()]
        objs.append(None if any(v is None for v in vals) else sum(vals) / len(vals))
    violation = sum(pc["constraints"]["violation"] for pc in per_case.values())
    finite = all(o is not None and math.isfinite(o) for o in objs)
    return {"objective_names": names, "objectives": objs, "violation": float(violation),
            "feasible": bool(finite and violation == 0.0), "objectives_finite": finite}


def failed_record(params: dict) -> dict:
    names = objective_names(params)
    return {"objective_names": names, "objectives": [1e6] * len(names),
            "violation": float(params["constraints"]["failed_run_violation"]), "feasible": False,
            "objectives_finite": False}
