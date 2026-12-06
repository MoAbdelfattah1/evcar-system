"""Original recorded-result rules with portable input bindings.

Mathematical operations are retained from the identified original functions;
source hashes and permitted binding changes are recorded in provenance.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

LOCS = ["D3", "D4", "D5", "D6", "D4+D6", "D3+D4+D5"]
DURS = [3, 6, 12, 18, 24, 36, 48, 60, 72, 96, 120]
DURS_SEL = [3, 12, 24, 48, 72, 120]
FIXED = ["Adaptive Fuzzy", "Expert System", "Rolling Horizon", "Distributed MPC", "Auction"]
ARMS = ["Full", "RA only", "DA only"]
MEAS = {
    "uf": ("Utilisation factor increase (\\%)", "", 0, 10.0, +1, False),
    "rel_win": ("$\\Delta$ \\textbf{Connection reliability drop}", "", 2, 0.01, -1, False),
    "w6m": ("$\\Delta$ \\textbf{Waiting time rise (min)}", "variant A: mean", 0, 2.0, +1, False),
    "w6": ("$\\Delta$ \\textbf{Waiting time rise (min)}", "variant B: P95", 0, 2.0, +1, False),
    "rec_p2": ("Recovery time (h)", "variant a: utilisation recovery", 1, 2.0, +1, True),
    "rec_sys": ("Recovery time (h)", "variant b: system recovery", 1, 2.0, +1, True),
}

ROOT=None
SYSREC=None
NSGA=None

def bind(root):
    global ROOT,SYSREC,NSGA
    ROOT=Path(root)
    SYSREC=ROOT/"recovery_measures.csv"
    NSGA=json.loads((ROOT/"selection.json").read_text())["method"]

def load() -> pd.DataFrame:
    o = pd.read_csv(ROOT / "per_condition_measures.csv", low_memory=False)
    s = pd.read_csv(SYSREC)[["run", "sysrec_h", "sysrec_recovered"]]
    o["duration_h"] = o.duration_h.astype(int)
    o = o[~((o.group == "114/123") & (o.duration_h == 48))]
    o = o[(o.arm != "Openings off") & (o.method != "NSGA c06 tail off")]
    o = o.merge(s, on="run", how="left")
    D = pd.DataFrame(dict(run=o.run, loc=o.configuration, dur=o.duration_h, ctrl=o.method, arm=o.arm, days=o.days,
                          group=o.group))
    D["uf"] = o.BV1_uf_peak_pct.values                 # The tipping point study/2 exact (log 268, 273)
    D["rel_win"] = o.REL_erlb_min_outagewin_R1.values  # worst moment during the outage (log 273)
    D["w6m"] = o.WT_R1_pub_q_mean.values               # W6 mean (log 273, 292)
    D["w6"] = o.WT_R1_pub_q_p95.values                 # W6 P95
    # utilisation recovery, the operational response study rule; a censored run is counted at its run horizon (common141.val)
    cens = o.BV1_rec_p2_censored.astype(str).str.lower().eq("true").values
    hor = (o.end - o.rs).values if "end" in o and "rs" in o else np.full(len(o), np.nan)
    D["rec_p2"] = np.where(cens, hor, o.BV1_rec_p2_h.values)
    D["rec_p2_cens"] = cens
    # system recovery (folder 145 recovery_final). A run that has not recovered is counted at the run end
    # (run horizon = end - rs), as in the table (POINT3_RECOVERY_RULE_20261023.md); recovery_time() itself
    # returns the last 24 h window start (run end - 24 h) for such a run, and the table used the run end.
    rcens = ~o.sysrec_recovered.astype(bool).values
    D["rec_sys"] = np.where(rcens, hor, o.sysrec_h.values)
    D["rec_sys_cens"] = rcens
    return D.reset_index(drop=True)

class Grid:
    def __init__(self, D):
        self.ix = {(r.ctrl, r.arm, r.loc, int(r.dur)): r for r in D.itertuples()}

    def no(self, loc, d):
        return self.ix.get(("No EVCAR", "No EVCAR", loc, d))

    def get(self, ctrl, arm, loc, d):
        return self.ix.get((ctrl, arm, loc, d))

def val(r, m):
    if r is None:
        return np.nan
    v = getattr(r, m)
    return float(v) if pd.notna(v) else np.nan

def half_up(x, nd):
    return float(np.sign(x) * np.floor(abs(x) * 10 ** nd + 0.5) / 10 ** nd)

def is_small(x, m):
    nd, thr = MEAS[m][2], MEAS[m][3]
    return np.isfinite(x) and abs(half_up(x, nd)) <= thr + 1e-12

def no_mean(G, d, m):
    v = [val(G.no(l, d), m) for l in LOCS]
    v = [x for x in v if np.isfinite(x)]
    return (float(np.mean(v)) if v else np.nan), len(v)

def changes(G, ctrl, arm, d, m):
    out = []
    for l in LOCS:
        e, n = val(G.get(ctrl, arm, l, d), m), val(G.no(l, d), m)
        if np.isfinite(e) and np.isfinite(n):
            out.append(e - n)
    return out

def b2h(ch, m):
    """The operational response study mean rule: mean over the locations whose change exceeds the practical threshold; nan = dash."""
    big = [c for c in ch if not is_small(c, m)]
    return (float(np.mean(big)) if big else np.nan), len(big)

def ctrl_value(G, ctrl, arm, d, m):
    ch = changes(G, ctrl, arm, d, m)
    if not ch:
        return np.nan, 0, 0
    v, reach = b2h(ch, m)
    return v, reach, len(ch)

def fixed_value(G, arm, d, m):
    """mean of the five fixed controllers' The operational response study values [lowest, highest]; controllers with a dash do not enter.
    returns (mean, lowest, highest, number of controllers entering, per controller dict)."""
    per = {c: ctrl_value(G, c, arm, d, m)[0] for c in FIXED}
    v = [x for x in per.values() if np.isfinite(x)]
    if not v:
        return np.nan, np.nan, np.nan, 0, per
    return float(np.mean(v)), float(min(v)), float(max(v)), len(v), per
