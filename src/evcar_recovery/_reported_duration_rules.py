"""Original recorded-result rules with portable input bindings.

Mathematical operations are retained from the identified original functions;
source hashes and permitted binding changes are recorded in provenance.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

from types import SimpleNamespace
from . import _reported_table_format as TF
MAP={"ufi":"uf","rconn":"rel_win","wt":"w6","ufr":"rec_sys"}
ORDER=["ufi","rconn","wt","ufr"]
DURS=[3,6,12,18,24,36,48,60,72,96,120]
LOCS=["D3","D4","D5","D6","D4+D6","D3+D4+D5"]
THR={"ufi":10.,"rconn":.01,"wt":2.,"ufr":2.}
ND={"ufi":0,"rconn":2,"wt":0,"ufr":1}
DASH="--"
OVR_MK,OVR_D="ufr",3
IX={}
NSGA=None
RULE_B=None
P=None
B=SimpleNamespace(half_up=TF.half_up,f=lambda mk,v:TF.fnum(v,ND[mk]))

def bind(frame,method):
    global IX,NSGA,RULE_B,P
    D=frame[frame.arm.isin(["Full","No EVCAR"])]
    if D.duplicated(["ctrl","loc","dur"]).any():raise ValueError("Duplicate original duration condition.")
    IX={(r.ctrl,r.loc,int(r.dur)):r for r in D.itertuples()}
    NSGA=method
    RULE_B=rule_b
    P=SimpleNamespace(vals=vals,no_mean=no_mean,kseries=kseries,DURS=DURS,NSGA=NSGA)

def rule_b(mk, e):
    """final80.val on an array of changes: None = dash."""
    ch = np.abs(e) > THR[mk] + 1e-12
    if not ch.any():
        return None
    mm = float(e[ch].mean())
    return None if abs(B.half_up(mm, ND[mk])) <= THR[mk] + 1e-12 else mm

def is_dash(mk, v):
    return v is None or (isinstance(v, float) and not np.isfinite(v)) or abs(B.half_up(v, ND[mk])) <= THR[mk] + 1e-12

def fv(mk, v):
    return DASH if is_dash(mk, v) else B.f(mk, v)

def vals(ctrl, mk, d):
    return np.array([float(getattr(IX[(ctrl, l, d)], MAP[mk])) for l in LOCS], float)

def no_mean(mk, d):
    return float(vals("No EVCAR", mk, d).mean())

def kseries(mk, c):
    """The operational response study kseries with controller c in place of the seed: rule_b over the six locations, dash -> 0."""
    out = []
    for d in DURS:
        v = RULE_B(mk, vals(c, mk, d) - vals("No EVCAR", mk, d))
        out.append(0.0 if v is None else float(v))
    return np.array(out)

def all_six_change(mk, d):
    """mean over the six locations of (system - No EVCAR), no threshold."""
    return float((P.vals(P.NSGA, mk, d) - P.vals("No EVCAR", mk, d)).mean())

def kseries_v9(mk, c):
    """P.kseries (the operational response study mean rule) with ONLY the cell recovery time, 3 h replaced by the all six mean."""
    s = P.kseries(mk, c).copy()
    if mk == OVR_MK:
        j = P.DURS.index(OVR_D)
        v = all_six_change(mk, OVR_D)
        s[j] = v
    return s
