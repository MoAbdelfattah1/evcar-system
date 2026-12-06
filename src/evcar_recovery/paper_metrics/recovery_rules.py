"""Original normal-envelope and variability calculations for system recovery."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

F137=Path(__file__).resolve().parent/"reference_data"
NORMAL_FILES={'000042': ['normal_seed42_14days', 'normal_seed42_21days'], '100042': ['normal_seed100042_14days'], '200042': ['normal_seed200042_14days'], '300042': ['normal_seed300042_14days'], '400042': ['normal_seed400042_14days']}

def rnd(x, r=0.1):
    return (np.asarray(x, float) / r).round() * r


def normal_windows() -> pd.DataFrame:
    N = []
    for root, files in NORMAL_FILES.items():
        for f in files:
            w = pd.read_parquet(F137 / "windows" / f"{f}.parquet")
            w["root"], w["src"] = root, f
            N.append(w)
    return pd.concat(N, ignore_index=True)


def _env(x):
    g = x.groupby(["district", "day_type"])
    return pd.DataFrame(dict(uf=g.uf_p95.max(), rel=g.rel_oa.min(), wait=g.wait_p95.max(), long=g.long_waits.max()))


def _limits_from_env(e):
    """formulas (section 53) on a line set"""
    return pd.DataFrame(dict(uf=1.2 * e.uf, rel=np.minimum(0.9, e.rel), wait=np.maximum(15.0, e.wait),
                             long=np.maximum(1.4 * e.long, e.long + 2.0)), index=e.index)


def o4_tolerance(N: pd.DataFrame | None = None) -> pd.DataFrame:
    """leave one root out: how far each undisturbed root falls outside the limits built from the other roots"""
    N = normal_windows() if N is None else N
    rows = []
    for r in NORMAL_FILES:
        lim = _limits_from_env(_env(N[N.root != r]))
        x = N[N.root == r].join(lim, on=["district", "day_type"], rsuffix="_lim")
        req = ~x.no_requests
        rows.append(pd.DataFrame(dict(
            district=x.district, day_type=x.day_type, root=r,
            uf=np.where(req, x.uf_p95 - x.uf_lim, np.nan),
            rel=np.where(req & (x.arrivals > 0), x.rel_lim - x.rel_oa, np.nan),
            wait=np.where(req & x.wait_p95.notna(), rnd(x.wait_p95) - rnd(x.wait_lim), np.nan),
            long=np.where(req, x.long_waits - x.long_lim, np.nan))))
    X = pd.concat(rows, ignore_index=True)
    return X.groupby(["district", "day_type"])[["uf", "rel", "wait", "long"]].max().clip(lower=0).fillna(0)

def reference_rules():
    """Read the fixed original analysis references; perform no import-time I/O."""
    from types import SimpleNamespace
    _LC=pd.read_csv(F137/"lines_check.csv")
    ENV4={f"{r.district}_{r.day_type}":dict(
        uf=1.2*max(r.engine_uf,r.all_uf),rel=min(0.9,min(r.engine_rel,r.all_rel)),
        wait=max(15.0,max(r.engine_wait,r.all_wait)),
        long=max(1.4*max(r.engine_long,r.all_long),max(r.engine_long,r.all_long)+2.0)) for r in _LC.itertuples()}
    TOL4=o4_tolerance()
    ENV4["5_weekday"]=dict(ENV4["5_weekend"])
    TOL4.loc[(5,"weekday")]=TOL4.loc[(5,"weekend")]
    return SimpleNamespace(ENV4=ENV4,TOL4=TOL4,rnd=rnd)
