"""Original action filters, intention flows and allowance aggregation."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from types import SimpleNamespace as RunFiles
EPS=1e-9
SOC=["critical","low","medium","high"]
SOC3=["critical","low","medium"]
FAILED={"D4":[4]}
C=J=FL=AL=None
R=None

def bind_inputs(run,label,ex,onset,restoration):
    global C,J
    C=RunFiles(pick=lambda *args:RunFiles(key=label,onset=onset,restoration=restoration),ex_json=lambda key:ex)
    J=pd.DataFrame([{"key":label,"path":str(run)}]).set_index("key")

def bind_summaries(flows,allowances):
    global FL,AL
    FL,AL=flows,allowances

def agent_summary(run: Path, on: float, rs: float) -> dict | None:
    p = run / "recovery_actions.csv"
    if not p.is_file():
        return None
    cols = ["evcar_v19_decision_time_h", "evcar_v19_soc_class", "evcar_v19_group", "evcar_v19_da_alpha", "evcar_v19_da_district",
            "evcar_v19_managed", "evcar_v19_ra_sent", "origin_district", "evcar_v19_chosen_district", "evcar_v19_reason_managed",
            "evcar_v19_empty_list", "evcar_v19_offline", "evcar_v19_extra_drive_h", "evcar_v19_must_charge"]
    try:
        a = pd.read_csv(p, usecols=lambda c: c in cols, low_memory=False)
    except Exception:
        return None
    if "evcar_v19_decision_time_h" not in a.columns:
        return None
    t = pd.to_numeric(a.evcar_v19_decision_time_h, errors="coerce")
    out = {}
    for name, (s, e) in {"outage": (on, rs), "next24": (rs, rs + 24.0)}.items():
        x = a[(t >= s - EPS) & (t < e - EPS)]
        da = x[pd.to_numeric(x.evcar_v19_da_alpha, errors="coerce").notna()].copy()
        da["alpha"] = pd.to_numeric(da.evcar_v19_da_alpha)
        soc = da.groupby("evcar_v19_soc_class").alpha.agg(["mean", "size"])
        grp = da.groupby("evcar_v19_group").alpha.agg(["mean", "size"])
        dis = da.groupby(pd.to_numeric(da.evcar_v19_da_district, errors="coerce")).alpha.agg(["mean", "size"])
        man = x[x.evcar_v19_managed.astype(str).str.lower().isin(["true", "1", "1.0"])]
        sent = man[man.evcar_v19_ra_sent.astype(str).str.lower().isin(["true", "1", "1.0"])]
        flows = sent.groupby([pd.to_numeric(sent.origin_district, errors="coerce"),
                              pd.to_numeric(sent.evcar_v19_chosen_district, errors="coerce")]).size()
        out[name] = {
            "decisions": int(len(x)),
            "da_n": int(len(da)), "da_mean": float(da.alpha.mean()) if len(da) else None,
            "da_zero_share": float((da.alpha <= 1e-9).mean()) if len(da) else None,
            "da_by_soc": {str(k): [float(v["mean"]), int(v["size"])] for k, v in soc.iterrows()},
            "da_by_group": {str(k): [float(v["mean"]), int(v["size"])] for k, v in grp.iterrows()},
            "da_by_district": {str(int(k)): [float(v["mean"]), int(v["size"])] for k, v in dis.iterrows() if np.isfinite(k)},
            "managed": int(len(man)), "ra_sent": int(len(sent)),
            "managed_reason": {str(k): int(v) for k, v in man.evcar_v19_reason_managed.astype(str).value_counts().items()},
            "empty_lists": int(man.evcar_v19_empty_list.astype(str).str.lower().isin(["true", "1", "1.0"]).sum()),
            "extra_drive_h_sum": float(pd.to_numeric(sent.evcar_v19_extra_drive_h, errors="coerce").fillna(0).sum()),
            "ra_flows": [[int(a_), int(b_), int(n)] for (a_, b_), n in flows.items() if np.isfinite(a_) and np.isfinite(b_)],
        }
    return out


def intention_flows(f: RunFiles, on: float, rs: float) -> list:
    it = f.it
    th = pd.to_numeric(it.absolute_intention_h, errors="coerce")
    x = it[(th >= on - EPS) & (th < rs - EPS)]
    o = pd.to_numeric(x.origin_district, errors="coerce")
    d = pd.to_numeric(x.final_district, errors="coerce")
    g = pd.DataFrame({"o": o, "d": d}).dropna().groupby(["o", "d"]).size()
    return [[int(a), int(b), int(n)] for (a, b), n in g.items()]

def flows(case):
    r = C.pick(R, "nsga_on", case, "FULL")
    p = Path(J.loc[r.key, "path"]) / "recovery_public_intentions.csv"
    it = pd.read_csv(p, usecols=["absolute_intention_h", "origin_district", "final_district", "soc_class"],
                     low_memory=False)
    th = pd.to_numeric(it.absolute_intention_h, errors="coerce")
    x = it[(th >= r.onset - 1e-9) & (th < r.restoration - 1e-9)].copy()
    x["o"] = pd.to_numeric(x.origin_district, errors="coerce")
    x["d"] = pd.to_numeric(x.final_district, errors="coerce")
    g = x.dropna(subset=["o", "d"]).groupby(["o", "d", "soc_class"]).size().reset_index(name="n")
    e = pd.DataFrame(C.ex_json(r.key)["int_flows_outage"], columns=["o", "d", "n"])
    chk = g.groupby(["o", "d"]).n.sum().reset_index().merge(e, on=["o", "d"], how="outer").fillna(0)
    assert (chk.n_x == chk.n_y).all(), case
    g["case"], g["key"], g["run_folder"] = case, r.key, J.loc[r.key, "path"]
    return g


def allowance(case):
    r = C.pick(R, "nsga_on", case, "FULL")
    d = C.ex_json(r.key)
    rows = []
    a = ((d.get("agents") or {}).get("outage") or {}).get("da_by_district") or {}
    for k in range(1, 7):
        v = a.get(str(k))
        rows.append(dict(case=case, key=r.key, kind="district", phase="outage", item=f"D{k}",
                         allowance=v[0] if v else np.nan, decisions=v[1] if v else 0))
    for ph in ("outage", "next24"):
        s = ((d.get("agents") or {}).get(ph) or {}).get("da_by_soc") or {}
        for c in SOC:
            v = s.get(c)
            rows.append(dict(case=case, key=r.key, kind="soc", phase=ph, item=c,
                             allowance=v[0] if v else np.nan, decisions=v[1] if v else 0))
    return rows

def loc_of(case):
    return case.split("_H")[0]


def flow_summary(case):
    failed = FAILED[loc_of(case)]
    g = FL[FL.case == case]
    tot_all = g.n.sum()
    m = g[(g.o != g.d) & ~g.d.isin(failed)]                  # moved and ended in a district with power
    moved = m.n.sum()
    dark, oth = m[m.o.isin(failed)], m[~m.o.isin(failed)]
    so = {s: 100 * m[m.soc_class == s].n.sum() / moved for s in SOC3 + ["high"]}
    return m, moved, dark, oth, dict(moved_pct=100 * moved / tot_all, dark_pct=100 * dark.n.sum() / moved,
                                     other_pct=100 * oth.n.sum() / moved, **so)


def adist(case):
    x = AL[(AL.case == case) & (AL.kind == "district")]
    return {int(r.item[1]): r.allowance for r in x.itertuples()}


def asoc(case, ph):
    x = AL[(AL.case == case) & (AL.kind == "soc") & (AL.phase == ph)]
    return {r.item: (r.allowance, r.decisions) for r in x.itertuples()}
