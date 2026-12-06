"""The EVCAR study NSGA-II calibration (folder 113): the compact metrics of one finished run, read from its output files.
Calculation only; nothing is simulated.

The service measures copy the definitions of the folder 110 analysis (analysis_code/a4_effect.py, the V19
monitor's pooled window values) and are checked against that analysis by tests/test_extract_against_folder110.py:
  uf_p95                  P95 over the half hours of the window of the citywide UF (charger weighted mean of the
                          district UF, aggregated_metrics.csv)
  reliability_on_arrival  share of public arrivals (charging_requests.csv, request time in the window) that plugged
                          in without waiting and did not time out (V19C item 4)
  attempt_wait_p95_min    P95 of the attempt waits of the public requests made in the window (the V19 monitor's
                          attempt wait: to service start, or to the next attempt of the same intention, or the window end)
  long_waits_over_30min   attempts waiting over 30 min including the drive on
Grid: system_time_series.csv peak_line_tlr and max_nvd_delta per half hour; load_shed_events.csv; relay_trips.csv.
Recovery: the engine's own recovery report (recovery_activation_manifest.json, evcar_v19_recovery.stays_recovered).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

EPS = 1e-9


def _truthy(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def pct(values, q):
    v = np.sort(np.asarray(values, float))
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return None
    return float(np.interp((len(v) - 1) * q, np.arange(len(v)), v))


def _t(df):
    return (df.day - 1) * 24.0 + df.time_bin * 0.5


class RunFiles:
    def __init__(self, run: Path):
        self.run = Path(run)
        q = pd.read_csv(self.run / "charging_requests.csv", low_memory=False)
        q = q[q.location_kind == "public"].copy()
        q["token"] = q.request_id.astype(str).str.replace("request_", "").astype(int)
        q["free_on_arrival"] = ~(((q.actual_service_start_h - q.absolute_request_h) > 1e-6)
                                 | (q.outcome == "queue_timeout"))
        self.q = q
        self.it = pd.read_csv(self.run / "recovery_public_intentions.csv", low_memory=False)
        am = pd.read_csv(self.run / "aggregated_metrics.csv", low_memory=False,
                         usecols=["day", "time_bin", "district_id", "uf", "num_chargers"])
        am["t"] = _t(am)
        self.am = am
        sy = pd.read_csv(self.run / "system_time_series.csv")
        sy["t"] = _t(sy)
        self.sys = sy
        # token chains of the public intentions (the V19 monitor: next attempt of the same intention, and its owner)
        self.nxt, self.owner = {}, {}
        for toks_raw, term in zip(self.it.physical_request_tokens.astype(str), self.it.terminal_h):
            toks = [int(x) for x in toks_raw.split(";") if x not in ("", "nan")]
            for j, tk in enumerate(toks):
                self.nxt[tk] = toks[j + 1] if j + 1 < len(toks) else None
                self.owner[tk] = term
        self.req_h = dict(zip(self.q.token, self.q.absolute_request_h))

    # -------------------------------------------------------------------------------------------- service
    def window_waits(self, s: float, e: float) -> dict:
        """Copy of folder 110 a4_effect.window_values (pooled over the city)."""
        q = self.q
        w = q[(q.absolute_request_h >= s - EPS) & (q.absolute_request_h < e - EPS)]
        waits, longw = [], 0
        for tk, req, ss, ae in zip(w.token, w.absolute_request_h, w.actual_service_start_h, w.actual_end_h):
            req = float(req)
            if pd.notna(ss) and float(ss) <= e + EPS:
                a_ = b_ = float(ss)
            else:
                a_ = float(ae) if (pd.notna(ae) and float(ae) <= e + EPS) else e
                b_ = a_
                tk = int(tk)
                if tk in self.nxt:
                    n = self.nxt[tk]
                    if n is not None and n in self.req_h:
                        b_ = min(e, float(self.req_h[n]))
                    elif pd.notna(ae) and float(ae) <= e + EPS and (pd.isna(self.owner[tk])
                                                                    or float(self.owner[tk]) > e + EPS):
                        b_ = e
            waits.append(max(0.0, a_ - req))
            if 60.0 * max(0.0, b_ - req) > 30.0 + 5e-7:
                longw += 1
        p95 = pct(waits, 0.95)
        return {"attempts": len(waits), "attempt_wait_p95_min": None if p95 is None else 60.0 * p95,
                "attempt_wait_mean_min": (60.0 * float(np.mean(waits)) if waits else None),
                "long_waits_over_30min": int(longw)}

    def window_service(self, s: float, e: float) -> dict:
        q = self.q
        qq = q[(q.absolute_request_h >= s - EPS) & (q.absolute_request_h < e - EPS)]
        aw = self.am[(self.am.t >= s) & (self.am.t < e)]
        uf = []
        for _, x in aw.groupby("t"):
            n = x.num_chargers.sum()
            uf.append(float(np.average(x.uf, weights=x.num_chargers)) if n > 0 else np.nan)
        out = {"window_h": [s, e], "arrivals": int(len(qq)),
               "reliability_on_arrival": (float(qq.free_on_arrival.mean()) if len(qq) else None),
               "uf_p95": pct(uf, 0.95), "uf_mean": (float(np.nanmean(uf)) if len(uf) else None)}
        out.update(self.window_waits(s, e))
        sy = self.sys[(self.sys.t >= s) & (self.sys.t < e)]
        out.update({"tlr_max": float(sy.peak_line_tlr.max()), "tlr_mean": float(sy.peak_line_tlr.mean()),
                    "nvd_delta_max": float(sy.max_nvd_delta.max()), "nvd_mean": float(sy.max_nvd_delta.mean()),
                    "power_flow_modes": {str(k): int(v) for k, v in sy.power_flow_mode.value_counts().items()}})
        return out

    def intentions_after(self, onset: float) -> dict:
        it = self.it
        th = pd.to_numeric(it.absolute_intention_h, errors="coerce")
        sel = it[th >= onset - EPS]
        if sel.event_id.duplicated().any():
            raise ValueError("recovery_public_intentions.event_id not unique")
        served = _truthy(sel.served)
        out = {"post_onset_intentions": int(len(sel)), "served_intentions": int(served.sum()),
               "terminal_outcomes": {str(k): int(v) for k, v in sel.terminal_outcome.astype(str).value_counts().items()}}
        return out


def grid_events(run: Path, onset: float, end: float) -> dict:
    out = {"load_shedding": [], "relay_trips": []}
    p = run / "load_shed_events.csv"
    if p.is_file() and p.stat().st_size > 0:
        d = pd.read_csv(p)
        if len(d):
            t = pd.to_numeric(d.absolute_start_h, errors="coerce")
            d = d[(t >= onset - EPS) & (t < end)]
            out["load_shedding"] = [[round(float(a), 4), int(b)] for a, b in zip(d.absolute_start_h, d.shed_district)]
    p = run / "relay_trips.csv"
    if p.is_file() and p.stat().st_size > 0:
        d = pd.read_csv(p)
        if len(d):
            t = pd.to_numeric(d.absolute_time_h, errors="coerce")
            d = d[(t >= onset - EPS) & (t < end)]
            out["relay_trips"] = [[round(float(a), 4), str(b)] for a, b in zip(d.absolute_time_h, d.line_id)]
    return out


def openings_evidence(run: Path, onset: float, end: float) -> dict | None:
    """How the policy's openings acted (evcar_v19d_openings.csv, one row per district and half hour bin with a managed
    decision): lit district bins per stress level and per opening value, from the onset to the run end. The NSGA hook
    writes 'level' and 'measure' into the detail; other methods have no level."""
    p = run / "evcar_v19d_openings.csv"
    if not p.is_file():
        return None
    d = pd.read_csv(p)
    d = d[(pd.to_numeric(d.bin_start_h, errors="coerce") >= onset - EPS) & (pd.to_numeric(d.bin_start_h) < end)]
    lit = d[~_truthy(d.dark)]
    det = lit.detail.map(lambda x: json.loads(x) if isinstance(x, str) and x.startswith("{") else {})
    levels = det.map(lambda x: x.get("level", "none")).value_counts().to_dict()
    measures = det.map(lambda x: x.get("measure", "none")).value_counts().to_dict()
    stress = det.map(lambda x: x.get("stress")).dropna().astype(float)
    return {"lit_bins": int(len(lit)), "levels": {str(k): int(v) for k, v in levels.items()},
            "measures": {str(k): int(v) for k, v in measures.items()},
            "openings": {f"{float(k):.1f}": int(v) for k, v in lit.opening.value_counts().items()},
            "stress_quantiles": ({q: float(stress.quantile(q)) for q in (0.1, 0.5, 0.9, 0.99)} if len(stress) else None)}


def recovery_report(run: Path) -> dict:
    m = json.loads((run / "recovery_activation_manifest.json").read_text())
    r = m.get("evcar_v19_recovery") or {}
    rel = ((m.get("evcar_v19c") or {}).get("gradual_release") or {})
    return {"restoration_h": r.get("restoration_h"), "windows_evaluated": r.get("windows_evaluated"),
            "stays_recovered": r.get("stays_recovered"), "confirmed_recovery": r.get("confirmed_recovery"),
            "normal_lines_path": (r.get("rule") or {}).get("normal_lines_path"),
            "release_running_at_run_end": rel.get("release_running_at_run_end")}


def request_accounting(run: Path) -> dict | None:
    """The engine's own request accounting gate (evcn.recovery.request_accounting.audit_request_actions); the engine
    src must be importable (the task runner puts it first on sys.path)."""
    if not (run / "recovery_actions.csv").is_file():
        return None
    from evcn.recovery.request_accounting import audit_request_actions
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return audit_request_actions(run / "recovery_actions.csv", run / "charging_events.csv")


def extract(run: Path, timing: dict | None, *, kind: str) -> dict:
    """All metrics of one run. timing None (normal run): the windows are taken from 'windows' given by the caller."""
    run = Path(run)
    f = RunFiles(run)
    out = {"schema": "evcar_nsga_run_metrics_v1", "kind": kind}
    counters = run / "evcar_v19_counters.json"
    out["evcar_v19_counters"] = json.loads(counters.read_text()) if counters.is_file() else None
    meta = run / "run_metadata.json"
    if meta.is_file():
        m = json.loads(meta.read_text())
        out["engine_source_sha256_run_metadata"] = m.get("engine_source_sha256")
        out["engine_version"] = m.get("engine_version")
    return f, out


def extract_case(run: Path, timing: dict, *, kind: str) -> dict:
    """Metrics of an outage case run (no EVCAR or NSGA candidate)."""
    f, out = extract(run, timing, kind=kind)
    on, rs, end = timing["onset_h"], timing["restoration_h"], timing["run_end_h"]
    out["timing"] = timing
    out["outage"] = f.window_service(on, rs)
    out["next_24h"] = f.window_service(rs, min(end, rs + 24.0))
    out["after_onset_grid"] = {k: v for k, v in f.window_service(on, end).items()
                               if k in ("tlr_max", "tlr_mean", "nvd_delta_max", "nvd_mean", "power_flow_modes")}
    out["intentions"] = f.intentions_after(on)
    out["grid_events_after_onset"] = grid_events(run, on, end)
    out["recovery"] = recovery_report(run)
    out["request_accounting"] = request_accounting(run) if kind == "NSGA" else None
    out["openings_after_onset"] = openings_evidence(run, on, end) if kind == "NSGA" else None
    return out


def extract_normal(run: Path, windows: dict) -> dict:
    """Metrics of the normal run for every requested case window: {case: timing}."""
    f, out = extract(run, None, kind="NORMAL")
    out["cases"] = {}
    for case, timing in windows.items():
        on, rs, end = timing["onset_h"], timing["restoration_h"], timing["run_end_h"]
        out["cases"][case] = {"timing": timing, "outage": f.window_service(on, rs),
                              "next_24h": f.window_service(rs, min(end, rs + 24.0))}
    return out
