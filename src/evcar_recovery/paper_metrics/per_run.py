"""Original selected per-run indicators and charging-event curve preparation."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from . import p12 as M
from . import events as OE

def lean_core(run: Path) -> dict:
    """UF peak (curves147.one code) and the outage minimum of the reliability change (rel_curve code) from
    aggregated_metrics.csv only; sheds and trips as options_engine."""
    cfg = M.outage_cfg(run)
    out_d = set(cfg["districts"])
    npath = OE.normal_for(cfg["days"])
    N = M.Normal(npath, recv="p1")
    a = M.read_agg(run)
    recv = a[(a.day >= M.DAY_MIN) & (~a.district_id.isin({1} | out_d))].copy()
    w = M.uf_curve(recv, cfg, N.profile)
    sm = M.smooth(w.inc.to_numpy(float))
    onset = (cfg["inj"] - 1) * 24.0 + cfg["start"]
    rs = onset + cfg["duration"]
    R1 = [d for d in range(2, 7) if d not in out_d]
    g = pd.read_csv(run / "aggregated_metrics.csv", usecols=["day", "time_bin", "district_id", "r_conn_erlang_b", "tlr"])
    g["t"] = OE.tabs(g)
    tl = float(g[g.t >= onset].tlr.max())
    g = g[(g.day >= M.DAY_MIN) & g.district_id.isin(R1)]
    gm = g.groupby("t").r_conn_erlang_b.min().sort_index()
    rel = gm - N.rconn
    r = dict(normal=npath.name, days=cfg["days"], onset_abs=onset, rs=rs, end=cfg["days"] * 24.0,
             BV1_uf_peak_pct=float(np.nanmax(sm)), REL_erlb_min_outagewin_R1=float(rel[(gm.index >= onset) & (gm.index < rs)].min()),
             tlr_district_max_after_onset=tl)
    for fn, col in (("load_shed_events.csv", "absolute_start_h"), ("relay_trips.csv", "absolute_time_h")):
        p = run / fn
        k = 0
        if p.is_file() and p.stat().st_size > 5:
            d = pd.read_csv(p)
            if len(d) and col in d:
                k = int((pd.to_numeric(d[col], errors="coerce") >= onset).sum())
        r["sheds" if fn.startswith("load") else "trips"] = k
    return r


def lean_w6(run: Path) -> dict:
    """W6 (P95 and mean of the queue wait of public events starting in the outage window, receiving districts R1,
    minus the matched normal run) exactly as options_engine.one, for lean runs that kept charging_events.csv."""
    cfg = M.outage_cfg(run)
    out_d = set(cfg["districts"])
    onset = (cfg["inj"] - 1) * 24.0 + cfg["start"]
    rs = onset + cfg["duration"]
    R1 = [d for d in range(2, 7) if d not in out_d]
    N = OE.normal_pack(OE.normal_for(cfg["days"]))
    ce = OE.read_events(run)
    nce = N["ce"]

    def ev_window(c, s, e, ds):
        return c[c.district_id.isin(ds) & c.pub & (c.tbin >= s) & (c.tbin < e)]
    o, on_ = ev_window(ce, onset, rs, R1), ev_window(nce, onset, rs, R1)
    return dict(WT_R1_pub_q_p95=OE.p95(o.q) - OE.p95(on_.q), WT_R1_pub_q_mean=float(o.q.mean()) - float(on_.q.mean()))

def one(row):
    run = Path(row["path"])
    cfg = M.outage_cfg(run)
    out_d = set(cfg["districts"])
    npath = OE.normal_for(cfg["days"])
    N = M.Normal(npath, recv="p1")
    a = M.read_agg(run)
    recv = a[(a.day >= M.DAY_MIN) & (~a.district_id.isin({1} | out_d))].copy()
    w = M.uf_curve(recv, cfg, N.profile)
    s = M.smooth(w.inc.to_numpy(float))
    uf = pd.DataFrame(dict(run=row["run"], rel_h=w.rel_h.to_numpy(float), uf_inc=s,
                           district=w.district_id.to_numpy(int)))
    onset = (cfg["inj"] - 1) * 24.0 + cfg["start"]
    rs = onset + cfg["duration"]
    ce = OE.read_events(run)
    ce = ce[ce.pub]
    q = pd.DataFrame(dict(run=row["run"], tbin=ce.tbin.to_numpy(float), district=ce.district_id.to_numpy(int),
                          q=ce.q.to_numpy(float)))
    return dict(run=row["run"], uf=uf, q=q, onset=onset, rs=rs, normal=npath.name, days=cfg["days"],
                peak=float(np.nanmax(s)), out=sorted(out_d))
