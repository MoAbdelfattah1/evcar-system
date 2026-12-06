"""Original recorded-result rules with portable input bindings.

Mathematical operations are retained from the identified original functions;
source hashes and permitted binding changes are recorded in provenance.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

from . import _reported_comparison_rules as C
DATA=None
TAG="C06I_185"
M=list(C.MEAS)

def fmt(x, nd, sign=True):
    if not np.isfinite(x):
        return "-"
    x = C.half_up(x, nd)
    s = f"{abs(x):,.{nd}f}"
    if x == 0:
        return s
    return ("-" + s) if x < 0 else (("+" + s) if sign else s)

def imp(v, m):
    return -C.MEAS[m][4] * C.half_up(v, C.MEAS[m][2]) if np.isfinite(v) else -np.inf

def calculate():
    outs = {k: DATA / f"{k}_{TAG}.csv" for k in ("EVCAR_TABLES_PER_RUN", "EVCAR_TABLE1_CELLS", "EVCAR_TABLE2_CELLS")}
    outs = {"run": DATA / f"EVCAR_TABLES_PER_RUN_C06I_185.csv",
            "t1": DATA / f"EVCAR_TABLE1_CELLS_C06I_185.csv",
            "t2": DATA / f"EVCAR_TABLE2_CELLS_C06I_185.csv"}
    for p in outs.values():
        if p.exists():
            raise SystemExit(f"{p} exists; never overwrite")
    D = C.load()
    G = C.Grid(D)

    # ---- per run
    R = D.copy()
    for m in M:
        R[f"chg_{m}"] = [np.nan if r.ctrl == "No EVCAR" else
                         (getattr(r, m) - C.val(G.no(r.loc, int(r.dur)), m)) for r in D.itertuples()]
    R.to_csv(outs["run"], index=False)

    # ---- Table 1 (Full) and Table 2 (Full / RA only / DA only)
    def cells(arms):
        rows = []
        for m in M:
            nd = C.MEAS[m][2]
            for a in arms:
                for d in C.DURS:
                    n, nn = C.no_mean(G, d, m)
                    f, lo, hi, k, per = C.fixed_value(G, a, d, m)
                    have = any(G.get(c, a, l, d) is not None for c in C.FIXED for l in C.LOCS)
                    s, reach, ns = C.ctrl_value(G, C.NSGA, a, d, m)
                    row = dict(measure=m, block=C.MEAS[m][0].replace("\\textbf{", "").replace("}", "")
                               .replace("$\\Delta$ ", "Δ ").replace("\\%", "%"), option=C.MEAS[m][1], arm=a,
                               duration_h=d, runs_available=have, no_recovery_system=n, no_n_locations=nn,
                               fixed_mean=f, fixed_lowest=lo, fixed_highest=hi, fixed_n_controllers=k)
                    for c in C.FIXED:
                        row[f"fixed_{c}"] = per[c]
                        row[f"reach_{c}"] = C.ctrl_value(G, c, a, d, m)[1]
                    row.update(nsga=s, nsga_n_locations_entering=reach, nsga_n_locations=ns)
                    row["txt_no_recovery_system"] = fmt(n, nd, not C.MEAS[m][5])
                    row["txt_fixed_mean_range"] = ("-" if not np.isfinite(f) else
                                                   f"{fmt(f, nd)} [{fmt(lo, nd)}, {fmt(hi, nd)}]") if have else "n/a"
                    row["txt_fixed_range_only"] = ("-" if not np.isfinite(f) else
                                                   (fmt(lo, nd) if C.half_up(lo, nd) == C.half_up(hi, nd)
                                                    else f"{fmt(lo, nd)} to {fmt(hi, nd)}")) if have else "n/a"
                    row["txt_nsga"] = fmt(s, nd) if ns else "n/a"
                    fi, si = imp(f, m), imp(s, m)
                    best = max(fi, si)
                    row["bold_fixed_vs_nsga"] = ("" if not (np.isfinite(best) and best > 0) else
                                                 "+".join(x for x, v in (("fixed", fi), ("nsga", si)) if v == best))
                    rows.append(row)
        return pd.DataFrame(rows)

    T1 = cells(["Full"])
    T1.to_csv(outs["t1"], index=False)
    T2 = cells(C.ARMS)
    # Table 2 bold: largest improvement of the fixed mean among the three agent settings at each duration
    T2["bold_best_agent_setting"] = False
    for (m, d), g in T2.groupby(["measure", "duration_h"]):
        v = {i: imp(x, m) for i, x in zip(g.index, g.fixed_mean)}
        b = max(v.values())
        if np.isfinite(b) and b > 0:
            for i, x in v.items():
                if x == b:
                    T2.loc[i, "bold_best_agent_setting"] = True
    T2.to_csv(outs["t2"], index=False)
