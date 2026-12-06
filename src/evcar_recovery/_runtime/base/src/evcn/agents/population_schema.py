"""gridfix8 (check S31): the one canonical population schema of the engine.

Used by the core loader (``master._load_population_frame``, mandatory on every run) and by the dashboard validator
(``evcn.viz.population_validator``), so a file the dashboard calls valid is a file the engine simulates as written.

Rules
-----
* Required columns: ``REQUIRED_COLUMNS``; optional ``OPTIONAL_COLUMNS``.
* Occupation: the trip chain tables (config/trip_chain.yaml) know exactly ``full-time``, ``part-time`` and
  ``unemployed``. The documented aliases ``full_time`` and ``part_time`` (the dashboard example used them) are mapped to
  the canonical labels before validation (``OCCUPATION_ALIASES``; leading/trailing blanks are stripped, letter case is
  kept). Every other label is an error: dev44 to gridfix7 raised a KeyError deep in the trip chain sampler for it.
* Booleans (``has_home_charging``, ``has_work_charging``, ``has_job``): a finite mapping. Python / numpy booleans; the
  numbers 0 and 1; the strings ``true``/``false``/``1``/``0`` (any letter case, surrounding blanks stripped). Everything
  else (``"yes"``, ``""``, NaN, 2, ...) is an error. dev44 to gridfix7 used Python truthiness, so the string ``"False"``
  became True.
* Ranges: initial_soc in [0, 100]; battery_capacity_kwh in (0, 250]; energy_consumption_kwh_100km in (0, 60];
  max_charge_power_dc_kw in [0, 400]; max_charge_power_ac_kw in (0, 50] (S33: every car charges AC at home, work or
  public AC chargers, so a non-positive AC limit is refused); home_charging_trigger_soc_percent (optional) in [0, 100].
* Identifiers: agent_id whole and unique; home_node, home_district, shop_node, shop_district whole; work_node and
  work_district whole or empty; districts in the active network when the caller passes them.
* vehicle_class in {small, medium, large}.

The production populations (population_35k_seed42.csv, berlin_today_mixed_65719_corrected_vswap_v1.csv) pass unchanged
and load to exactly the agents dev44 to gridfix7 built (FIX_gridfix8/REPORT.md, S31).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "agent_id", "occupation", "has_job", "vehicle_class", "vehicle_model", "soc_floor_percent", "battery_capacity_kwh",
    "energy_consumption_kwh_100km", "max_charge_power_dc_kw", "max_charge_power_ac_kw", "home_node", "home_district",
    "work_node", "work_district", "shop_node", "shop_district", "has_home_charging", "has_work_charging", "initial_soc",
]
OPTIONAL_COLUMNS: list[str] = ["home_charging_trigger_soc_percent", "home_x", "home_y", "work_x", "work_y", "shop_x",
                               "shop_y", "daily_plan_json", "home_site_id", "home_site_ports", "work_site_id",
                               "work_site_ports", "home_site_power_kw", "connector_ac", "connector_dc",
                               "charging_memberships"]
CANONICAL_OCCUPATIONS: tuple[str, ...] = ("full-time", "part-time", "unemployed")
OCCUPATION_ALIASES: dict[str, str] = {"full_time": "full-time", "part_time": "part-time"}
ALLOWED_VEHICLE_CLASSES: tuple[str, ...] = ("small", "medium", "large")
BOOL_COLUMNS: tuple[str, ...] = ("has_home_charging", "has_work_charging", "has_job")
_TRUE = {"true", "1"}
_FALSE = {"false", "0"}


def parse_bool(value) -> bool:
    """Strict boolean (S31): bool / numpy bool, the numbers 0 and 1, or the strings true/false/1/0 (any case, stripped).
    Raises ValueError for anything else."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        if int(value) in (0, 1):
            return bool(int(value))
        raise ValueError(f"not a boolean: {value!r}")
    if isinstance(value, (float, np.floating)):
        if math.isfinite(float(value)) and float(value) in (0.0, 1.0):
            return bool(float(value))
        raise ValueError(f"not a boolean: {value!r}")
    if isinstance(value, str):
        token = value.strip().lower()
        if token in _TRUE:
            return True
        if token in _FALSE:
            return False
    raise ValueError(f"not a boolean: {value!r}")


def canonical_occupation(label) -> str:
    """S31: canonical occupation label (alias mapping, blanks stripped); ValueError for an unknown label."""
    text = str(label).strip()
    text = OCCUPATION_ALIASES.get(text, text)
    if text not in CANONICAL_OCCUPATIONS:
        raise ValueError(f"unknown occupation {label!r}; allowed {list(CANONICAL_OCCUPATIONS)} "
                         f"(aliases {OCCUPATION_ALIASES})")
    return text


@dataclass
class ValidationResult:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "summary": self.summary}

    def error(self, msg: str) -> None:
        self.errors.append(msg); self.ok = False


def _whole(series: pd.Series, *, allow_missing: bool) -> tuple[bool, pd.Series]:
    """gridfix17 (check S70): ids through the typed field schema (gridfix17.audit_series): booleans (a boolean column or
    cell), text, non-finite, negative and fractional values fail as a normal validation result, never an exception;
    the numeric series is returned only when every value is valid (else all NaN)."""
    from evcn.simulation import gridfix17 as _g17
    probs = _g17.audit_series(series, _g17.Field("id", required=not allow_missing))
    if probs:
        return False, pd.Series(float("nan"), index=series.index)
    return True, pd.to_numeric(series, errors="coerce")


def normalise_and_validate(df: pd.DataFrame, *, allowed_districts: Optional[Iterable[int]] = None,
                           min_rows_warning: int | None = None,
                           node_districts=None) -> tuple[pd.DataFrame, ValidationResult]:
    """Return (normalised copy, result). The copy has canonical occupation labels and strict booleans (dtype bool);
    row order, index and every other value are unchanged. result.ok is False when any rule is broken (errors listed)."""
    res = ValidationResult()
    res.summary["n_rows"] = int(len(df))
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        res.error(f"missing required columns: {missing}")
        return df, res
    if len(df) == 0:
        res.error("population is empty (0 rows)")
        return df, res
    if min_rows_warning is not None and len(df) < int(min_rows_warning):
        res.warnings.append(f"only {len(df)} rows (below {int(min_rows_warning)})")
    out = df.copy()
    # identifiers
    ok, aid = _whole(out["agent_id"], allow_missing=False)
    if not ok:
        res.error("agent_id must hold whole numbers in every row")
    elif aid.duplicated().any():
        res.error(f"agent_id has {int(aid.duplicated().sum())} duplicate value(s); must be unique")
    for col, allow in (("home_node", False), ("home_district", False), ("shop_node", False), ("shop_district", False),
                       ("work_node", True), ("work_district", True)):
        ok, _ = _whole(out[col], allow_missing=allow)
        if not ok:
            res.error(f"{col} must hold whole numbers" + (" or be empty" if allow else " in every row"))
    if out["work_node"].isna().ne(out["work_district"].isna()).any():
        res.error("work_node and work_district must be both given or both empty")
    # occupation (S31): alias normalisation, then the canonical set
    occ = out["occupation"].astype(str).str.strip()
    aliased = occ.isin(list(OCCUPATION_ALIASES))
    res.summary["occupation_aliases_mapped"] = {k: int((occ == k).sum()) for k in OCCUPATION_ALIASES if (occ == k).any()}
    occ = occ.replace(OCCUPATION_ALIASES)
    bad_occ = sorted(set(occ.unique()) - set(CANONICAL_OCCUPATIONS))
    if bad_occ:
        res.error(f"occupation has labels {bad_occ} the trip chain tables do not know; allowed "
                  f"{list(CANONICAL_OCCUPATIONS)} (aliases {OCCUPATION_ALIASES})")
    if aliased.any() or (out["occupation"].astype(str) != occ).any():
        out["occupation"] = occ
    # vehicle class
    bad_vc = sorted(set(out["vehicle_class"].astype(str).unique()) - set(ALLOWED_VEHICLE_CLASSES))
    if bad_vc:
        res.error(f"vehicle_class has labels {bad_vc}; allowed {list(ALLOWED_VEHICLE_CLASSES)}")
    # booleans (S31): strict finite mapping
    for col in BOOL_COLUMNS:
        if out[col].dtype == bool:
            continue
        parsed, bad = [], []
        for i, v in enumerate(out[col].tolist()):
            try:
                parsed.append(parse_bool(v))
            except ValueError:
                bad.append(v); parsed.append(False)
        if bad:
            res.error(f"{col}: {len(bad)} value(s) are not booleans (allowed true/false/1/0), e.g. {bad[:3]!r}")
        else:
            out[col] = pd.Series(parsed, index=out.index, dtype=bool)
    # ranges
    from evcn.simulation import gridfix17 as _g17  # gridfix17 (S70): the typed field schema, booleans refused first

    def _rng(col, lo, hi, lo_open=False, hi_open=False, label=None):
        probs = _g17.audit_series(out[col], _g17.Field("number", lo=lo, hi=hi, positive=lo_open and lo == 0.0))
        if probs:
            res.error(f"{col} must be in {'(' if lo_open else '['}{lo}, {hi}{')' if hi_open else ']'}"
                      f"{' ' + label if label else ''} ({sum(probs.values())} rows: {probs})")
    _rng("initial_soc", 0.0, 100.0, label="percent")
    _rng("battery_capacity_kwh", 0.0, 250.0, lo_open=True, label="kWh")
    _rng("energy_consumption_kwh_100km", 0.0, 60.0, lo_open=True, label="kWh/100 km")
    _rng("max_charge_power_dc_kw", 0.0, 400.0, label="kW")
    _rng("max_charge_power_ac_kw", 0.0, 50.0, lo_open=True, label="kW (S33: every car needs a positive AC limit)")
    _rng("soc_floor_percent", 0.0, 100.0, label="percent")
    if "home_charging_trigger_soc_percent" in out.columns:
        probs = _g17.audit_series(out["home_charging_trigger_soc_percent"], _g17.Field("soc", required=False))
        if probs:
            res.error(f"home_charging_trigger_soc_percent must be empty or in [0, 100] ({probs})")
    # gridfix28: shared private charging is data-driven.  A site identifier
    # and its positive whole port count must be supplied together, only for a
    # vehicle that actually has access.  All rows naming one site must agree
    # on the capacity; otherwise the queue model would depend on row order.
    for kind in ("home", "work"):
        id_col, ports_col = f"{kind}_site_id", f"{kind}_site_ports"
        if id_col not in out.columns and ports_col not in out.columns:
            continue
        if id_col not in out.columns or ports_col not in out.columns:
            res.error(f"{id_col} and {ports_col} must be supplied together")
            continue
        ids = out[id_col].where(~out[id_col].isna(), None)
        has_id = out[id_col].notna() & out[id_col].astype(str).str.strip().ne("")
        has_ports = out[ports_col].notna()
        if has_id.ne(has_ports).any():
            res.error(f"{id_col} and {ports_col} must both be present or both empty in every row")
        if has_ports.any():
            ok_ports, numeric_ports = _whole(out.loc[has_ports, ports_col], allow_missing=False)
            if not ok_ports or (numeric_ports <= 0).any():
                res.error(f"{ports_col} must hold positive whole numbers when a site is named")
            access = out[f"has_{kind}_charging"]
            if (has_id & ~access.astype(bool)).any():
                res.error(f"{id_col} is set for a vehicle without {kind} charging access")
            if ok_ports:
                grouped = pd.DataFrame({"site": out.loc[has_id, id_col].astype(str).str.strip(),
                                        "ports": pd.to_numeric(out.loc[has_id, ports_col])})
                inconsistent = grouped.groupby("site")["ports"].nunique()
                bad_sites = inconsistent[inconsistent > 1].index.tolist()
                if bad_sites:
                    res.error(f"{ports_col} is inconsistent within site(s) {bad_sites[:5]}")
                res.summary[f"{kind}_shared_sites"] = int(grouped["site"].nunique())
    # H2: an aggregate residential site-power budget is optional.  When it is
    # supplied, that site uses managed shared power; a named site without this
    # field uses ordinary finite connectors.  This distinction allows one
    # population to represent both multi-unit archetypes without inventing a
    # global mode switch.
    if "home_site_power_kw" in out.columns:
        power = pd.to_numeric(out["home_site_power_kw"], errors="coerce")
        named = (out.get("home_site_id", pd.Series(index=out.index, dtype=object)).notna()
                 & out.get("home_site_id", pd.Series(index=out.index, dtype=object)).astype(str).str.strip().ne(""))
        supplied = out["home_site_power_kw"].notna()
        if (supplied & ~named).any():
            res.error("home_site_power_kw requires home_site_id on the same row")
        if supplied.any() and ((~np.isfinite(power[supplied])) | (power[supplied] <= 0.0)).any():
            res.error("home_site_power_kw must hold finite positive numbers")
        if supplied.any():
            grouped = pd.DataFrame({"site": out.loc[supplied, "home_site_id"].astype(str).str.strip(),
                                    "power_kw": power.loc[supplied]})
            inconsistent = grouped.groupby("site")["power_kw"].nunique()
            bad_sites = inconsistent[inconsistent > 1].index.tolist()
            if bad_sites:
                res.error(f"home_site_power_kw is inconsistent within site(s) {bad_sites[:5]}")
            res.summary["home_shared_power_sites"] = int(grouped["site"].nunique())
    # gridfix13 (S64 audit): say whether the district membership was checked (the run passes the active network's
    # districts; a caller without them gets district_membership_checked False instead of a silent pass)
    ids_ok = all(not _g17.audit_series(out[c], _g17.Field("id", required=False))
                 for c in ("home_node", "home_district", "shop_node", "shop_district", "work_node", "work_district"))
    res.summary["district_membership_checked"] = allowed_districts is not None and ids_ok
    if allowed_districts is not None and ids_ok:  # gridfix17: membership only on valid ids (their errors are above)
        allowed = {int(d) for d in allowed_districts}
        for col in ("home_district", "shop_district", "work_district"):
            vals = pd.to_numeric(out[col], errors="coerce").dropna()
            extra = sorted({int(x) for x in vals} - allowed)
            if extra:
                res.error(f"{col} holds district id(s) {extra} that are not in the active network {sorted(allowed)}")
    # gridfix14 (final checker pass): every home / shop / work node must be a node of the active network and lie in the
    # row's district ({node: {district ids}} of the network, passed by the run); without the map the result says so
    res.summary["node_district_checked"] = node_districts is not None and ids_ok
    if node_districts is not None and ids_ok:
        nd = {int(k): {int(x) for x in v} for k, v in node_districts.items()}
        for ncol, dcol in (("home_node", "home_district"), ("shop_node", "shop_district"), ("work_node", "work_district")):
            q = out[[ncol, dcol]].dropna()
            nodes = pd.to_numeric(q[ncol], errors="coerce"); dists = pd.to_numeric(q[dcol], errors="coerce")
            unknown = int((~nodes.isin(list(nd))).sum())
            wrong = int(sum(1 for n, d in zip(nodes, dists) if n in nd and int(d) not in nd[int(n)]))
            if unknown:
                res.error(f"{ncol}: {unknown} row(s) name a node that is not in the active network")
            if wrong:
                res.error(f"{ncol} / {dcol}: {wrong} row(s) give a district the node does not belong to")
        res.summary["node_district_rows_checked"] = int(len(out))
    if res.ok:
        res.summary.update({
            "occupation_mix": out["occupation"].value_counts().to_dict(),
            "vehicle_mix": out["vehicle_class"].astype(str).value_counts().to_dict(),
            "home_charging": int(out["has_home_charging"].sum()), "work_charging": int(out["has_work_charging"].sum()),
        })
    return out, res


def load_population(path, *, allowed_districts: Optional[Iterable[int]] = None,
                    node_districts=None) -> tuple[pd.DataFrame, ValidationResult]:
    """Core loader (S31): read, normalise and validate; ValueError listing every broken rule."""
    df = pd.read_csv(path)
    out, res = normalise_and_validate(df, allowed_districts=allowed_districts, node_districts=node_districts)
    if not res.ok:
        raise ValueError(f"population file {path} does not satisfy the engine's population schema "
                         f"(evcn.agents.population_schema): " + "; ".join(res.errors))
    return out, res
