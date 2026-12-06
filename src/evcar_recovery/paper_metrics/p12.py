"""Original utilisation and normal-reference calculations used in the paper."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

DAY_MIN=3
UF_FLOOR=0.05
SMOOTH=12
AGG=["day","day_type","time_bin","district_id","hour_of_day","uf","r_conn_erlang_b","nvd_delta","tlr"]
CE=["day","district_id","start_time_h","queue_wait_h","reroute_travel_time_h"]

def smooth(v, w=SMOOTH):
    return pd.Series(np.asarray(v, float)).rolling(w, center=True, min_periods=1).median().clip(lower=0.0).to_numpy()


def read_agg(run: Path) -> pd.DataFrame:
    a = pd.read_csv(run / "aggregated_metrics.csv", usecols=lambda c: c in AGG + ["r_conn_evt", "charging_attempts_evt"])
    return a


def read_ce(run: Path) -> pd.DataFrame:
    p = run / "charging_events.csv"
    if not p.exists():
        p = run / "charging_events.csv.gz"
    ce = pd.read_csv(p, usecols=lambda c: c in CE)
    for c in ("queue_wait_h", "reroute_travel_time_h", "start_time_h", "day", "district_id"):
        ce[c] = pd.to_numeric(ce[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    ce[["queue_wait_h", "reroute_travel_time_h", "start_time_h"]] = ce[
        ["queue_wait_h", "reroute_travel_time_h", "start_time_h"]].fillna(0.0)
    ce = ce[(ce.day >= DAY_MIN)].copy()
    ce["t30"] = ((ce.day - DAY_MIN) * 48 + np.floor(ce.start_time_h * 2)).astype(int)
    ce["wt"] = (ce.queue_wait_h + ce.reroute_travel_time_h) * 60.0
    return ce


def outage_cfg(run: Path) -> dict:
    c = json.load(open(run / "config_snapshot.json"))
    o = c.get("outage", {}) or {}
    g = c.get("grid_reactive", {}) or {}
    ev = c.get("evcar", {}) or {}
    return dict(enabled=bool(o.get("enabled", False)),
                districts=sorted(int(x) for x in (o.get("outage_districts") or [])) if o.get("enabled") else [],
                duration=float(o.get("outage_duration_h", 0.0) or 0.0),
                inj=int(o.get("injection_day", DAY_MIN) or DAY_MIN),
                start=float(o.get("outage_start_hour", 0.0) or 0.0),
                days=int((c.get("simulation", {}) or {}).get("num_days", 0)),
                relay=bool(g.get("relay_trip_enabled", False)), shed=bool(g.get("load_shedding_enabled", False)),
                evcar=bool(ev.get("enabled", False)), seed=c.get("seed"),
                pop=c.get("population_sample_size"), scale=c.get("surrogate_scale_factor"))


class Normal:
    """Normal yardstick built the tipping point study way from one normal run."""

    def __init__(self, run: Path, last_day: int | None = None, recv: str = "p1"):
        a = read_agg(run)
        a = a[a.day >= DAY_MIN]
        if last_day is not None:
            a = a[a.day <= last_day]
        a_uf = a if recv == "incl1" else a[a.district_id != 1]
        self.profile = a_uf.groupby(["day_type", "time_bin", "district_id"], as_index=False).uf.mean() \
            .rename(columns={"uf": "base_uf"})
        a_fx = a[a.district_id != 1] if recv == "p1" else a
        nv = a_fx.nvd_delta.where(a_fx.nvd_delta < 0.99)
        self.rconn = float(a_fx.r_conn_erlang_b.median())
        self.nvd = float(nv.median())
        self.tlr = float(a_fx.tlr.median())
        ce = read_ce(run)
        if last_day is not None:
            ce = ce[ce.day <= last_day]
        ce = ce[ce.district_id != 1] if recv == "p1" else ce
        self.wt = float(ce.groupby(["district_id", "t30"]).wt.mean().median())
        self.recv = recv
        self.run = str(run)


def uf_curve(a: pd.DataFrame, cfg: dict, prof: pd.DataFrame):
    m = a.merge(prof, on=["day_type", "time_bin", "district_id"], how="left", validate="many_to_one")
    if m.base_uf.isna().any():
        raise AssertionError("matched normal keys missing")
    if cfg["enabled"]:
        m["rel_h"] = (m.day - cfg["inj"]) * 24.0 + m.hour_of_day - cfg["start"]
        m = m[m.rel_h >= 0.0].copy()
    else:
        m["rel_h"] = (m.day - DAY_MIN) * 24.0 + m.hour_of_day
    m["inc"] = ((m.uf - m.base_uf) / m.base_uf.clip(lower=UF_FLOOR) * 100.0).clip(lower=0.0)
    w = m.loc[m.groupby("rel_h").inc.idxmax()].sort_values("rel_h")
    return w
