"""Immutable request-accounting gates for EVCAR simulation outputs."""
from __future__ import annotations

import math
from pathlib import Path
import re

import pandas as pd


_TERMINAL_PATTERN = re.compile(
    r"^(served|deferred_by_district_agent|deferred:[^:]+|stranded:[^:]+|skipped|sent_to_home_or_work)$"
)  # V19 (point 8, section 99): sent_to_home_or_work = an empty RA list followed by the driver's private rule
_AUDIT_TERMINAL_PATTERN = re.compile(
    r"^(served|deferred_by_district_agent|deferred:[^:]+|stranded:[^:]+|"
    r"skipped|other_failed:[^:]+|sent_to_home_or_work)$"
)


def _read_frame(source: str | Path | pd.DataFrame | None) -> pd.DataFrame:
    if source is None:
        return pd.DataFrame()
    return pd.read_csv(source) if not isinstance(source, pd.DataFrame) else source.copy()


def audit_request_actions(
    source: str | Path | pd.DataFrame,
    charging_source: str | Path | pd.DataFrame | None = None,
) -> dict:
    frame = pd.read_csv(source) if not isinstance(source, pd.DataFrame) else source.copy()
    required = {
        "request_id", "terminal_outcome", "final_service_allowance",
        "will_charge_before", "will_charge_after",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        return {
            "request_accounting_passed": False,
            "request_accounting_error": f"missing columns: {missing}",
            "request_intentions": 0,
        }
    request_ids = frame["request_id"].fillna("").astype(str).str.strip()
    missing_ids = int(request_ids.eq("").sum())
    duplicate_ids = int(request_ids[request_ids.ne("")].duplicated(keep=False).sum())
    intended_mask = frame["will_charge_before"].astype(str).str.lower().isin({"true", "1"})
    intended = frame[intended_mask].copy()
    terminal = intended["terminal_outcome"].fillna("").astype(str)
    incomplete = int(terminal.isin({"", "not_requested"}).sum())
    unknown = int((~terminal.map(lambda value: bool(_TERMINAL_PATTERN.fullmatch(value)))).sum())
    allowance = pd.to_numeric(intended["final_service_allowance"], errors="coerce")
    invalid_allowance = int((~allowance.map(math.isfinite) | allowance.lt(0) | allowance.gt(1)).sum())
    after = intended["will_charge_after"].astype(str).str.lower().isin({"true", "1"})
    served = int(terminal.eq("served").sum())
    deferred = int(terminal.str.startswith("deferred").sum())
    failed = int(len(intended) - served - deferred - incomplete)

    charging = _read_frame(charging_source)
    ledger_missing = bool(charging_source is None)
    session_count: dict[str, int] = {}
    delivered_energy: dict[str, float] = {}
    if not ledger_missing:
        needed = {"evcar_request_id", "energy_kwh"}
        ledger_missing = not needed.issubset(charging.columns)
        if not ledger_missing:
            linked = charging.copy()
            linked["evcar_request_id"] = linked["evcar_request_id"].fillna("").astype(str).str.strip()
            linked = linked[linked["evcar_request_id"].ne("")]
            energy = pd.to_numeric(linked["energy_kwh"], errors="coerce").fillna(0.0)
            linked = linked.assign(_energy_kwh=energy)
            session_count = linked.groupby("evcar_request_id").size().astype(int).to_dict()
            delivered_energy = linked.groupby("evcar_request_id")["_energy_kwh"].sum().to_dict()

    contradictory = 0
    for index, row in intended.iterrows():
        request_id = str(row["request_id"]).strip()
        outcome = str(row["terminal_outcome"])
        row_allowance = float(allowance.loc[index]) if math.isfinite(allowance.loc[index]) else float("nan")
        row_after = bool(after.loc[index])
        sessions = int(session_count.get(request_id, 0))
        energy_kwh = float(delivered_energy.get(request_id, 0.0))
        if outcome == "served":
            contradictory += int(
                not row_after
                or not math.isfinite(row_allowance)
                or row_allowance <= 0.0
                or ledger_missing
                or sessions != 1
                or energy_kwh <= 0.0
            )
        elif outcome == "deferred_by_district_agent":
            contradictory += int(
                row_after
                or not math.isfinite(row_allowance)
                or row_allowance != 0.0
                or (not ledger_missing and (sessions != 0 or energy_kwh != 0.0))
            )
        else:
            contradictory += int(
                row_after or (not ledger_missing and (sessions != 0 or energy_kwh != 0.0))
            )

    nonintended = frame[~intended_mask]
    nonintended_terminal = nonintended["terminal_outcome"].fillna("").astype(str)
    nonintended_after = nonintended["will_charge_after"].astype(str).str.lower().isin({"true", "1"})
    nonintended_contradictions = int(
        (~nonintended_terminal.eq("not_requested") | nonintended_after).sum()
    )
    return {
        "request_accounting_passed": bool(
            len(intended) > 0
            and missing_ids == 0
            and duplicate_ids == 0
            and incomplete == 0
            and unknown == 0
            and invalid_allowance == 0
            and contradictory == 0
            and nonintended_contradictions == 0
        ),
        "request_accounting_error": "",
        "request_intentions": int(len(intended)),
        "request_served": served,
        "request_deferred": deferred,
        "request_other_failed": failed,
        "request_duplicate_rows": duplicate_ids,
        "request_missing_ids": missing_ids,
        "request_incomplete": incomplete,
        "request_unknown_terminal": unknown,
        "request_invalid_allowance": invalid_allowance,
        "request_session_ledger_missing": ledger_missing,
        "request_terminal_contradictions": contradictory,
        "request_nonintended_contradictions": nonintended_contradictions,
        "intent_service_reliability": None if not len(intended) else served / len(intended),
    }


def audit_request_terminal_ledger(source: str | Path | pd.DataFrame) -> dict:
    frame = _read_frame(source)
    required = {
        "request_id", "arm", "final_terminal_outcome", "final_service_allowance",
        "delivered_energy_kwh", "session_id", "session_count", "will_charge_after",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        return {
            "request_accounting_passed": False,
            "request_accounting_error": f"missing columns: {missing}",
            "request_intentions": 0,
        }
    request_ids = frame["request_id"].fillna("").astype(str).str.strip()
    missing_ids = int(request_ids.eq("").sum())
    duplicate_ids = int(request_ids[request_ids.ne("")].duplicated(keep=False).sum())
    terminal = frame["final_terminal_outcome"].fillna("").astype(str)
    unknown = int((~terminal.map(lambda value: bool(_AUDIT_TERMINAL_PATTERN.fullmatch(value)))).sum())
    allowance = pd.to_numeric(frame["final_service_allowance"], errors="coerce")
    energy = pd.to_numeric(frame["delivered_energy_kwh"], errors="coerce")
    sessions = pd.to_numeric(frame["session_count"], errors="coerce")
    after = frame["will_charge_after"].astype(str).str.lower().isin({"true", "1"})
    session_id = frame["session_id"].fillna("").astype(str).str.strip()
    invalid_allowance = int((~allowance.map(math.isfinite) | allowance.lt(0) | allowance.gt(1)).sum())
    invalid_energy = int((~energy.map(math.isfinite) | energy.lt(0)).sum())
    served_mask = terminal.eq("served")
    deferred_mask = terminal.eq("deferred_by_district_agent")
    contradiction = int((
        (served_mask & (~after | allowance.le(0) | energy.le(0) | sessions.ne(1) | session_id.eq("")))
        | (~served_mask & (after | energy.ne(0) | sessions.ne(0) | session_id.ne("")))
        | (deferred_mask & allowance.ne(0))
    ).sum())
    served = int(served_mask.sum())
    deferred = int(terminal.str.startswith("deferred").sum())
    other_failed = int(len(frame) - served - deferred)
    return {
        "request_accounting_passed": bool(
            len(frame) > 0 and missing_ids == 0 and duplicate_ids == 0
            and unknown == 0 and invalid_allowance == 0 and invalid_energy == 0
            and contradiction == 0 and served + deferred + other_failed == len(frame)
        ),
        "request_accounting_error": "",
        "request_intentions": int(len(frame)),
        "request_served": served,
        "request_deferred": deferred,
        "request_other_failed": other_failed,
        "request_duplicate_rows": duplicate_ids,
        "request_missing_ids": missing_ids,
        "request_unknown_terminal": unknown,
        "request_invalid_allowance": invalid_allowance,
        "request_invalid_energy": invalid_energy,
        "request_terminal_contradictions": contradiction,
        "intent_service_reliability": served / len(frame) if len(frame) else None,
    }
