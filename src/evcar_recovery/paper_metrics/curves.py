"""Original public-queue curves and reliability display smoothing."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from . import p12 as M
from . import events as OE_
_META=None
_Q=None
_BASE=None
REL_SMOOTH_H=3.0

def bind(meta,queue,base_curves):
    global _META,_Q,_BASE
    _META,_Q,_BASE=meta,queue,base_curves

def _load_curves():
    if _META is None or _Q is None:
        raise ValueError("Bind explicit curve inputs before calculation.")

def _curve(arm,measure):
    return _BASE[measure]

def rel_curve(run: Path, name: str) -> pd.DataFrame:      # verbatim copy of folder 181 prep181.rel_curve
    cfg = M.outage_cfg(run)
    onset = (cfg["inj"] - 1) * 24.0 + cfg["start"]
    R1 = [d for d in range(2, 7) if d not in set(cfg["districts"])]
    base = M.Normal(OE_.normal_for(cfg["days"]), recv="p1").rconn
    a = pd.read_csv(run / "aggregated_metrics.csv", usecols=["day", "time_bin", "district_id", "r_conn_erlang_b"])
    a["t"] = OE_.tabs(a)
    a = a[(a.day >= M.DAY_MIN) & a.district_id.isin(R1)]
    g = a.groupby("t").r_conn_erlang_b.min().sort_index()
    rel = g - base
    win = (g.index >= onset) & (g.index < onset + cfg["duration"])
    print(f"   {name}: outage minimum reliability change {float(rel[win].min()):.4f}")
    return pd.DataFrame(dict(run=name, rel_h=g.index.to_numpy() - onset, rel=rel.to_numpy()))

def wait_curve(run, districts, window=4.0, step=0.5, t0=-6.0, t1=132.0, normal=False):
    """W6 waiting time as a curve: P95 of the queue minutes (drive excluded) of public charging events in the given
    districts, events whose 30 min start bin lies in a moving window of `window` hours, hours since onset; normal=True
    gives the matched normal run at the same absolute hours."""
    _load_curves()
    m = _META.loc[run]
    src = m.normal if normal else run
    q = _Q[(_Q.run == src) & _Q.district.isin(districts)]
    rel = q.tbin.to_numpy() - m.onset
    v = q.q.to_numpy()
    ts = np.arange(t0, t1 + 1e-9, step)
    out = np.full(len(ts), np.nan)
    for i, t in enumerate(ts):
        s = v[(rel >= t - window / 2) & (rel < t + window / 2)]
        if len(s):
            out[i] = float(np.percentile(s, 95))
    return ts, out

def curve_smoothed(arm, m):
    t, y = _curve(arm, m)
    if m == "rel":
        step = float(np.median(np.diff(t)))
        w = max(1, int(round(REL_SMOOTH_H / step)))
        y = pd.Series(y).rolling(w, center=True, min_periods=1).mean().to_numpy()
    return t, y
