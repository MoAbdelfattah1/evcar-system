"""Original final system-recovery test and confirmation rule."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
R=None
MARGIN=dict(rel=0.03,wait=3.0,uf=0.02,long=1.0)
CONFIRM=48

def bind_rules(rules):
    global R
    R=rules

def r2(x):                                                # two decimals, half up
    return np.floor(np.asarray(x, float) * 100 + 0.5) / 100


def r0(x):                                                # whole minutes, half up
    return np.floor(np.asarray(x, float) + 0.5)


def window_fails(W, recovery_system):
    """True where a district fails a 24 h window."""
    req = ~W.no_requests
    key = W.district.astype(str) + "_" + W.day_type
    L = pd.DataFrame([R.ENV4[k] for k in key], index=W.index)
    T = R.TOL4.reindex(pd.MultiIndex.from_arrays([W.district, W.day_type]))
    T.index = W.index
    uf_lim, rel_lim = L.uf + T.uf, L.rel - T.rel
    wait_lim, long_lim = L.wait + T.wait, L.long + T.long
    grid = W[["f_unpowered", "f_pf_invalid", "f_tlr", "f_nvd"]].any(axis=1) | W.f_uf_halfhour_at_1
    if recovery_system:
        uf = r2(W.uf_p95) > r2(uf_lim) + MARGIN["uf"] + 1e-9
        rel = r2(W.rel_oa.fillna(-1)) < r2(rel_lim) - MARGIN["rel"] - 1e-9
        wait = r0(W.wait_p95) > r0(wait_lim) + MARGIN["wait"] + 1e-9
        long = W.long_waits > long_lim + MARGIN["long"] + 1e-9
    else:
        uf = W.uf_p95 > uf_lim + 1e-12
        rel = W.rel_oa.fillna(-1) < rel_lim - 1e-12
        wait = R.rnd(W.wait_p95) > R.rnd(wait_lim) + 1e-9
        long = W.long_waits > long_lim + 1e-9
    return (grid | (req & uf) | (req & (W.arrivals > 0) & rel) | (req & W.wait_p95.notna() & wait)
            | (req & long))


def recovery_time(W, rs, recovery_system):
    W = W[W.window_start >= rs].reset_index(drop=True)
    starts = np.sort(W.window_start.unique())
    passes = ~window_fails(W, recovery_system).groupby(W.window_start).any().reindex(starts).to_numpy()
    if not passes[-1]:
        return float(starts[-1] - rs), False                 # never recovered: counted at the run end
    fails = np.where(~passes)[0]
    first_ok = fails.max() + 1 if len(fails) else 0
    if len(passes) - first_ok < CONFIRM:
        return float(starts[-1] - rs), False                 # not confirmed before the run ends
    return float(starts[first_ok] - rs), True
