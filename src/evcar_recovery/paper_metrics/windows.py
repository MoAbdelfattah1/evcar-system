"""Original closed-bin recovery-window reconstruction, with portable input/output paths."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import math
DATA=None
LINES=Path(__file__).resolve().parent/"reference_data/engine_normal_lines.json"
CRIT=["unpowered","pf_invalid","tlr","nvd","uf_halfhour_at_1","uf_p95","rel_on_arrival","wait","long"]

def weekday_index(day, warmup_days, production_start_weekday):
    day = int(day)
    if day <= int(warmup_days):
        return (day - 1) % 7
    return (int(production_start_weekday) + day - int(warmup_days) - 1) % 7


def window_day_type(start, cal, window_h=24.0, bin_h=0.5):
    first = int(math.floor((start + 1e-9) / 24.0)) + 1
    last = int(math.floor((start + window_h - bin_h + 1e-9) / 24.0)) + 1
    return "weekend" if any(weekday_index(d, **cal) >= 5 for d in range(first, last + 1)) else "weekday"


def limits_of(lines, d, dt, rule):
    row = lines["recovery_lines"][str(d)][dt]
    lm = float(row["long_waits_max"])
    return dict(uf_ref=float(row["uf_p95_max"]), uf_lim=float(rule["uf_factor"]) * float(row["uf_p95_max"]),
                rel_lim=min(float(rule["reliability_floor"]), float(row["reliability_on_arrival_min"])),
                wait_lim=max(float(rule["wait_floor_min"]), float(row["wait_a_p95_max_min"])),
                long_lim=max(float(rule["long_wait_multiplier"]) * lm, lm + float(rule["long_wait_additive"])),
                wait_normal=float(row["wait_a_p95_max_min"]), long_normal=lm,
                rel_normal=float(row["reliability_on_arrival_min"]))


def pct(v, q=0.95):
    o = sorted(float(x) for x in v)
    if not o:
        return float("nan")
    if len(o) == 1:
        return o[0]
    p = (len(o) - 1) * q
    lo, hi = int(math.floor(p)), int(math.ceil(p))
    return o[lo] if lo == hi else o[lo] * (1 - (p - lo)) + o[hi] * (p - lo)


def rnd(v, r=0.1):
    return round(float(v) / r) * r


def stays(starts, passes, rs, conf=48):
    """engine stays_recovered on a list of (start, pass) -> (status, rec_after_rs, first_pass_after_rs)"""
    if not len(starts):
        return "none", np.nan, np.nan
    passes = np.asarray(passes, bool)
    fp = np.where(passes)[0]
    first = float(starts[fp[0]] - rs) if len(fp) else np.nan
    if not passes[-1]:
        return "not recovered within run", np.nan, first
    fails = np.where(~passes)[0]
    last = fails.max() if len(fails) else -1
    streak = len(passes) - (last + 1)
    if streak < conf:
        return "not confirmed recovered within the run", np.nan, first
    return "recovered", float(starts[last + 1] - rs), first


def run_meta(run: Path):
    c = json.loads((run / "input_config_at_start.json").read_text())
    o = c.get("outage") or {}
    cal = dict(warmup_days=int((c.get("simulation") or {}).get("warmup_days", 0)),
               production_start_weekday=int((c.get("day_type_calendar") or {}).get("production_start_weekday", 0)))
    days = int((c.get("simulation") or {}).get("num_days"))
    if o.get("enabled"):
        on = (int(o["injection_day"]) - 1) * 24.0 + float(o["outage_start_hour"])
        rs = on + float(o["outage_duration_h"])
        dist = list(o.get("outage_districts") or [])
    else:
        on = rs = np.nan
        dist = []
    return dict(cal=cal, days=days, end=days * 24.0, onset=on, rs=rs, out_districts=dist)


def evaluate(run: Path, rs_eval: float | None = None, write=True, tag=None, normal_lines=None):
    meta = run_meta(run)
    name = tag or run.name
    rs = meta["rs"] if rs_eval is None else rs_eval
    man_p = run / "recovery_activation_manifest.json"
    eng = {}
    lines_path, rule = LINES, None
    if man_p.is_file() and meta["out_districts"]:
        man = json.loads(man_p.read_text())
        rec = man.get("evcar_v19_recovery") or {}
        rule = rec.get("rule")
        lines_path = Path(normal_lines) if normal_lines is not None else Path(rule["normal_lines_path"])
        sr = rec.get("stays_recovered") or {}
        cf = rec.get("confirmed_recovery") or {}
        sm = man.get("state_machine") or {}
        eng = dict(eng_status=sr.get("status"), eng_rec=sr.get("stays_recovered_after_restoration_h"),
                   eng_first_pass=sr.get("first_pass_after_restoration_h"),
                   eng_unconf=sr.get("unconfirmed_streak_start_after_restoration_h"),
                   eng_switch_off=cf.get("switch_off_after_restoration_h"),
                   eng_relapse_windows=sm.get("persistence_violation_windows"),
                   eng_persist_windows=sm.get("persistence_windows_evaluated"),
                   eng_first_deact=sm.get("first_deactivation_h"))
        on_arr = bool(((man.get("evcar_v19c") or {}).get("reliability_on_arrival") or {}).get("enabled"))
    else:
        on_arr = True
    if rule is None:
        rule = dict(confirmation_streak_h=24.0, long_wait_additive=2.0, long_wait_multiplier=1.4,
                    long_wait_threshold_min=30.0, nvd_delta_max=0.057, reliability_floor=0.9, tlr_max=1.0,
                    uf_absolute_max=1.0, uf_factor=1.2, wait_floor_min=15.0, wait_resolution_min=0.1, window_h=24.0)
    lines = json.loads(Path(lines_path).read_text())
    cb = pd.read_csv(run / "recovery_activation_closed_bins.csv", low_memory=False)
    cb = cb.sort_values(["bin_start_h", "district_id"])
    end = meta["end"]
    rows = []
    ends = np.arange(rs + 24.0, end + 1e-9, 0.5)
    piv = {k: cb.pivot(index="bin_start_h", columns="district_id", values=k) for k in
           ("uf", "tlr", "nvd_delta", "powered", "power_flow_valid")}
    pooled = cb.set_index(["bin_end_h", "district_id"])
    for e in ends:
        s = e - 24.0
        dt = window_day_type(s, meta["cal"])
        sel = (piv["uf"].index >= s - 1e-9) & (piv["uf"].index < e - 1e-9)
        for d in range(1, 7):
            u = piv["uf"].loc[sel, d].to_numpy(float)
            tl = piv["tlr"].loc[sel, d].to_numpy(float)
            nv = piv["nvd_delta"].loc[sel, d].to_numpy(float)
            pw = piv["powered"].loc[sel, d].astype(str).str.lower().isin(["true", "1"]).all()
            pf = piv["power_flow_valid"].loc[sel, d].astype(str).str.lower().isin(["true", "1"]).all()
            p = pooled.loc[(e, d)]
            L = limits_of(lines, d, dt, rule)
            att = int(p.evcar_v19_window_attempts) if pd.notna(p.evcar_v19_window_attempts) else 0
            ter = int(p.evcar_v19_window_terminal_intentions) if pd.notna(p.evcar_v19_window_terminal_intentions) else 0
            arr = int(p.evcar_v19_window_arrivals) if pd.notna(p.evcar_v19_window_arrivals) else 0
            roa = float(p.evcar_v19_window_reliability_on_arrival) if pd.notna(p.evcar_v19_window_reliability_on_arrival) else np.nan
            w = float(p.evcar_v19_window_wait_a_p95_min) if pd.notna(p.evcar_v19_window_wait_a_p95_min) else np.nan
            lw = float(p.evcar_v19_window_long_waits) if pd.notna(p.evcar_v19_window_long_waits) else 0.0
            up95 = pct(u) if len(u) else np.nan
            f = dict.fromkeys(CRIT, False)
            f["unpowered"] = not pw
            f["pf_invalid"] = not pf
            f["tlr"] = not (np.isfinite(np.max(tl)) and np.max(tl) <= rule["tlr_max"] + 1e-12)
            f["nvd"] = not (np.isfinite(np.max(nv)) and np.max(nv) <= rule["nvd_delta_max"] + 1e-12)
            noreq = att == 0 and ter == 0
            if not noreq:
                f["uf_halfhour_at_1"] = bool(np.any(u >= rule["uf_absolute_max"] - 1e-12))
                f["uf_p95"] = bool(up95 > L["uf_lim"] + 1e-12)
                if on_arr and arr > 0:
                    f["rel_on_arrival"] = bool((not np.isfinite(roa)) or roa < L["rel_lim"] - 1e-12)
                if np.isfinite(w):
                    f["wait"] = rnd(w, rule["wait_resolution_min"]) > rnd(L["wait_lim"], rule["wait_resolution_min"]) + 1e-9
                f["long"] = lw > L["long_lim"] + 1e-9
            rows.append(dict(run=name, window_start=s, district=d, day_type=dt, no_requests=noreq, attempts=att,
                             arrivals=arr, uf_p95=up95, uf_max=float(np.max(u)) if len(u) else np.nan,
                             uf_n_at_1=int(np.sum(u >= 1 - 1e-12)), rel_oa=roa, wait_p95=w, long_waits=lw,
                             tlr_max=float(np.max(tl)), nvd_max=float(np.max(nv)), **L,
                             **{f"f_{k}": v for k, v in f.items()}))
    W = pd.DataFrame(rows)
    W["fail"] = W[[f"f_{k}" for k in CRIT]].any(axis=1)
    win = W.groupby("window_start").fail.any()
    status, rec, first = stays(win.index.to_numpy(), (~win).to_numpy(), rs)
    out = dict(run=name, path=str(run), days=meta["days"], onset=meta["onset"], rs=rs, end=end,
               n_windows=len(win), re_status=status, re_rec=rec, re_first_pass=first, **eng)
    # engine trace match
    tp = run / "evcar_v19_recovery_windows.csv"
    if tp.is_file() and rs_eval is None:
        t = pd.read_csv(tp)
        m = t.set_index("window_start_h").passes.astype(str).str.lower().eq("true")
        mine = ~win
        common = m.index.intersection(mine.index)
        out["trace_windows"] = len(m)
        out["trace_mismatch"] = int((m.loc[common] != mine.loc[common]).sum()) + abs(len(m) - len(mine))
    if write:
        (DATA / "windows").mkdir(exist_ok=True)
        W.to_parquet(DATA / "windows" / f"{name}.parquet", index=False)
        a = pd.read_csv(run / "aggregated_metrics.csv", usecols=["day", "time_bin", "district_id", "uf", "num_chargers"])
        a["t"] = (a.day - 1) * 24.0 + a.time_bin * 0.5
        (DATA / "per_bin").mkdir(exist_ok=True)
        a[["t", "district_id", "uf", "num_chargers"]].to_parquet(DATA / "per_bin" / f"{name}.parquet", index=False)
    return out
