"""Original event timing and public-queue observations, with explicit normal input."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from . import p12 as M
_NORMAL=None

def bind_normal(path):
    global _NORMAL
    _NORMAL=Path(path)

def normal_for(days):
    if _NORMAL is None:
        raise ValueError("Supply the matching normal run before calculation.")
    return _NORMAL

def normal_pack(path):
    return {"ce":read_events(Path(path))}

def tabs(df):
    return (df.day - 1) * 24.0 + df.time_bin * 0.5


def p95(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 95)) if len(v) else np.nan


def read_events(run: Path) -> pd.DataFrame:
    ce = pd.read_csv(run / "charging_events.csv", low_memory=False,
                     usecols=lambda c: c in M.CE + ["location_kind", "evcar_request_id", "absolute_start_h"])
    for c in ("queue_wait_h", "reroute_travel_time_h", "start_time_h", "day", "district_id"):
        ce[c] = pd.to_numeric(ce[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    ce[["queue_wait_h", "reroute_travel_time_h", "start_time_h"]] = ce[
        ["queue_wait_h", "reroute_travel_time_h", "start_time_h"]].fillna(0.0)
    ce = ce[ce.day >= M.DAY_MIN].copy()
    ce["t30"] = ((ce.day - M.DAY_MIN) * 48 + np.floor(ce.start_time_h * 2)).astype(int)
    ce["tbin"] = (M.DAY_MIN - 1) * 24.0 + ce.t30 / 2.0          # absolute start of the 30 min service start bin
    ce["q"] = ce.queue_wait_h * 60.0
    ce["dr"] = ce.reroute_travel_time_h * 60.0
    ce["wt"] = ce.q + ce.dr
    ce["pub"] = ce.location_kind.eq("public")
    return ce
