"""gridfix11: the battery ledger order check (check S61). FIX_gridfix11 documents the change.

A car's battery changes in exactly four ledgers of a chronological run: movement_events.csv (driving and tows,
soc_start_percent -> soc_end_percent over absolute_start_h..absolute_end_h), charging_service_segments.csv (runtime charge
credits, soc_before_charge_percent -> soc_after_charge_percent), battery_adjustments.csv (idle pieces
'idle_depletion_interval' and mobile recovery charges over absolute_start_h..absolute_end_h, instantaneous rows at
absolute_time_h). check_battery_ledger merges them per agent in time order and requires one continuous battery state:
every row starts from the SOC the previous row (in time) left, and no row starts before the previous one ended. A charge
credited (or a drive started) before the car's idle loss up to that time was debited breaks the chain: the idle piece of
the earlier interval then starts from the post-charge SOC (gridfix10: a 1 h queue wait debited after the charge, 
probe queue_idle). With a positive idle rate it also reports the time not covered by any ledger row (idle time that was
never accrued). gridfix12 (check S63): check_request_revisions recomputes each admitted request's revision (energy to
the target, CV-tail power, planned and actual duration) besides the SOC continuity. gridfix13 (check S64): both checks
certify only what they checked: missing evidence (a credit, a field, any ledger row at all) and every counted
inconsistency are failures. gridfix14 (check S65): check_battery_ledger certifies an expected population given from
outside the ledgers (initial_soc), visits every expected agent, and fails agents that appear only in the ledgers.
"""
from __future__ import annotations

import math
from collections import defaultdict


from dataclasses import replace as _dc_replace  # noqa: E402

from evcn.simulation.gridfix16 import check_value as _check  # noqa: E402  gridfix16 (S68)
from evcn.simulation import gridfix17 as _g17  # noqa: E402  gridfix17 (S70, S71): the one typed field schema

_NUM, _IDF, _SOCF = _g17.Field("number", required=False), _g17.Field("id", required=False), _g17.Field("soc", required=False)


def _f(x):
    """gridfix17: a number through the typed schema (strict: booleans, strings, NaN, +-inf -> None)."""
    return _g17.parse(x, _NUM)[0]


def _id(x):
    """gridfix17: a whole number >= 0 through the typed schema, else None."""
    return _g17.parse(x, _IDF)[0]


def _soc(x):
    """gridfix17: a SOC in [0, 100] through the typed schema, else None."""
    return _g17.parse(x, _SOCF)[0]


def _has_inf(row):
    """gridfix16 (S68): an infinite value anywhere in a row (kept for callers; the checkers validate the fields they read
    through the typed schema, gridfix17)."""
    return any(isinstance(v, float) and math.isinf(v) for v in (row.values() if hasattr(row, "values") else row))


def _fields(table, spec):
    """[(column, Field)] for a checker's declared reads: a column name takes SCHEMA[table]'s Field, (column, required)
    overrides only whether the column is required."""
    out = []
    for c in spec:
        col, req = (c, None) if isinstance(c, str) else c
        f = _g17.SCHEMA[table][col]
        out.append((col, f if req is None else _dc_replace(f, required=req)))
    return out


def _row_invalid(row, fields, horizon=None, days=None):
    """[(column, problem)] of one record for the given fields; a present value must parse to its kind (S71: only None,
    NaN or empty is missing) and a required one must be present. Never raises."""
    out = []
    for col, f in fields:
        _v, p = _g17.parse(row.get(col) if hasattr(row, "get") else None, f, horizon=horizon, days=days)
        if p:
            out.append((col, p))
    return out


# gridfix17: the fields each checker reads (its typed contract; the mutation suite applies the type family to each)
READS = {
    "check_battery_ledger": {
        "movement_events.csv": _fields("movement_events.csv", ["agent_id", "absolute_start_h", "absolute_end_h",
                                                               "soc_start_percent", "soc_end_percent", ("reason", False)]),
        "charging_service_segments.csv": _fields("charging_service_segments.csv", [
            "agent_id", "absolute_start_h", "absolute_end_h", "soc_before_charge_percent", "soc_after_charge_percent",
            ("location_kind", False)]),
        "battery_adjustments.csv": _fields("battery_adjustments.csv", ["agent_id", ("absolute_time_h", False), "absolute_start_h",
                                                                       "absolute_end_h", "soc_before_percent", "soc_after_percent",
                                                                       ("reason", False)]),
    },
    "check_request_revisions": {
        "charging_requests.csv": _fields("charging_requests.csv", [
            "request_id", "delivered_energy_kwh", "soc_at_service_start_percent", "request_revised", "target_soc_percent",
            "battery_capacity_kwh", "soc_at_request_percent", "requested_energy_kwh", "service_energy_needed_kwh",
            "idle_loss_before_service_pp", "service_power_kw", "grid_power_kw", "efficiency", "service_planned_duration_h",
            "actual_service_start_h", "actual_end_h", ("outcome", False), "parking_deadline_h", "vehicle_model", "dc_power_cap_kw",
            "curve_planned_duration_h"]),  # gridfix24 (vehicles): the DC curve inputs replace cv_tail_nominal_power_kw / cv_tail_power_frac
        "charging_service_segments.csv": _fields("charging_service_segments.csv", [
            ("request_id", False), "absolute_start_h", "absolute_end_h", "soc_before_charge_percent", "energy_kwh"]),
    },
    "check_served_population": {
        "charging_events.csv": _fields("charging_events.csv", [
            "agent_id", "day", "energy_kwh", "location_kind", ("layer", False), "start_time_h", "request_id",
            ("service_start_time_h", False), ("end_time_h", False)]),
        "charging_requests.csv": _fields("charging_requests.csv", [
            "request_id", "agent_id", "delivered_energy_kwh", "actual_service_start_h", ("actual_end_h", False), ("layer", False)]),
        "battery_adjustments.csv": _fields("battery_adjustments.csv", ["agent_id", "reason", "energy_removed_kwh"]),
    },
    "check_request_population": {
        "charging_requests.csv": _fields("charging_requests.csv", ["agent_id", "absolute_request_h", "station_id", "actual_end_h",
                                                                   "delivered_energy_kwh", "outcome"]),
        "driver_decision_timeline.csv": _fields("driver_decision_timeline.csv", ["kind", "agent_id", "time_h", "station_id"]),
        "driver_decision_timeline.csv:finish": _fields("driver_decision_timeline.csv", [("delivered_energy_kwh", True),
                                                                                        ("reason", True)]),
    },
}


def ledger_rows(movements, service_segments, adjustments, missing=None, horizon=None):
    """Per agent: list of (start_h, end_h, soc_before, soc_after, kind, source_row) in absolute hours. gridfix13 (S64
    audit): a row without its times or SOC values is not dropped silently; it is appended to `missing` (when given).
    gridfix17 (S70, S71): every field the ledger reads is validated through the typed schema first (READS); an invalid
    present value or a missing required one makes the row unusable (appended to `missing` with its problems)."""
    out = defaultdict(list)
    R = READS["check_battery_ledger"]

    def put(aid, a, b, s0, s1, kind, row, problems):
        # a row whose start or end lies after the horizon stays in the ledger: it is counted as rows_beyond_horizon there
        problems = [p for p in problems if not (p[0] in ("absolute_start_h", "absolute_end_h") and p[1] == "above")]
        if a is not None and b is not None and b < a:
            problems = problems + [("absolute_end_h", "before_start")]
        if problems or None in (aid, a, b, s0, s1):
            if missing is not None:
                missing.append({"agent_id": row.get("agent_id") if hasattr(row, "get") else None, "kind": kind,
                                "problems": problems})
            return
        out[aid].append((a, b, s0, s1, kind, row))

    for m in movements:
        put(_id(m.get("agent_id")), _f(m.get("absolute_start_h")), _f(m.get("absolute_end_h")), _f(m.get("soc_start_percent")),
            _f(m.get("soc_end_percent")), "movement:" + str(m.get("reason")), m, _row_invalid(m, R["movement_events.csv"], horizon))
    for s in service_segments:
        put(_id(s.get("agent_id")), _f(s.get("absolute_start_h")), _f(s.get("absolute_end_h")), _f(s.get("soc_before_charge_percent")),
            _f(s.get("soc_after_charge_percent")), "charge:" + str(s.get("location_kind")), s,
            _row_invalid(s, R["charging_service_segments.csv"], horizon))
    for r in adjustments:
        probs = _row_invalid(r, R["battery_adjustments.csv"], horizon)
        a, b = _f(r.get("absolute_start_h")), _f(r.get("absolute_end_h"))
        if a is None or b is None:
            a = b = _f(r.get("absolute_time_h"))
            if a is None and not probs:
                probs = [("absolute_time_h", "missing")]
        put(_id(r.get("agent_id")), a, b, _f(r.get("soc_before_percent")), _f(r.get("soc_after_percent")),
            "adjust:" + str(r.get("reason")), r, probs)
    for rows in out.values():
        rows.sort(key=lambda x: (x[0], x[1]))
    return out


def _soc_at(seq, t, soc0, tol_h):
    """Ledger SOC of one agent at absolute time t: rows ending at or before t applied, a row containing t interpolated."""
    soc = soc0
    for a, b, s0, s1, _k, _src in seq:
        if b <= t + tol_h:
            soc = s1
        elif a < t - tol_h:
            return s0 + (s1 - s0) * (t - a) / (b - a) if b > a else s1
        else:
            break
    return soc


def check_battery_ledger(movements, service_segments, adjustments, *, initial_soc=None, horizon_h=None,
                         idle_rate_positive=False, final_soc=None, checkpoints=None, tol_soc=1e-6, tol_h=1e-7,
                         checkpoint_time_tol_h=0.0, checkpoint_soc_tol=1e-6, expected_checkpoints_per_agent=None,
                         max_examples=20):
    """S61 check: one continuous, time-ordered battery state per agent across the four ledgers (see the module text).

    Population (gridfix14, check S65): the expected agents are the keys of initial_soc, a population the caller takes
    from outside the ledgers (the day-1 trace rows); without it nothing is certified (expected_population_missing). The
    checker visits the union of the expected agents and the agents with ledger rows:
      * ledger_only_agents: rows of an agent that is not expected (failure);
      * agents_missing_all_rows: an expected agent without any row (failure when idle loss is on: its whole horizon is
        unaccrued; with idle rate 0 it is certified by final_soc / checkpoints, i.e. its SOC must not have changed);
      * per agent: SOC jumps (the first row starts from initial_soc), overlaps, rows beyond horizon_h, and with
        idle_rate_positive the time 0..horizon_h covered by no row (horizon_h required);
      * final_soc (optional mapping, e.g. the last trace row's end SOC): every expected agent's ledger end SOC must equal
        it (a missing value is a failure);
      * checkpoints (optional list of (agent_id, absolute_h, soc), e.g. every trace row's start and end): the ledger SOC
        at that instant must equal it (a checkpoint of an agent outside the expected population is a failure); for
        checkpoints read from a rounded file, checkpoint_time_tol_h / checkpoint_soc_tol give the rounding (the value
        must lie within the ledger SOC range over [t - time tol, t + time tol], widened by the SOC tolerance).
    Rows without times or SOC values are failures (gridfix13). ok requires at least one expected agent.
    gridfix15 (check S66): a rowless expected agent at zero idle rate is certified only by its own evidence: its own
    final_soc, or its own checkpoint at the horizon (horizon_h required); another agent's checkpoint has no effect.
    expected_checkpoints_per_agent (optional mapping agent -> count, e.g. 2 x simulated days from the manifest): every
    expected agent must have exactly that many checkpoints checked (checkpoint_count_mismatch)."""
    if idle_rate_positive and horizon_h is None:
        raise ValueError("check_battery_ledger: idle_rate_positive needs horizon_h (the coverage check runs to the horizon)")
    if horizon_h is not None:
        horizon_h = _f(horizon_h)
        if horizon_h is None or horizon_h <= 0:
            raise ValueError("check_battery_ledger: horizon_h must be a finite number > 0")
    missing = []
    rows = ledger_rows(movements, service_segments, adjustments, missing, horizon=horizon_h)
    rows.pop(None, None)  # rows without a usable agent id are counted in `missing`
    # gridfix16 (S68): the expected SOCs are finite and in [0, 100]; an invalid one fails (initial_soc_invalid)
    expected, init_invalid = None, 0
    if initial_soc is not None:
        expected = {}
        for k, v in initial_soc.items():
            a, sv = _id(k), _soc(v)
            if a is None or sv is None:
                init_invalid += 1
            if a is not None:
                expected[a] = sv
    soc_jumps = overlaps = beyond = 0
    uncovered, examples = [], []
    ledger_only = sorted(set(rows) - set(expected or ()))
    no_rows = sorted(set(expected or ()) - set(rows))
    final_mismatch = final_missing = final_invalid = 0
    n_rows = 0

    def ex(d):
        if len(examples) < max_examples:
            examples.append(d)

    for aid in ledger_only:
        ex({"agent_id": aid, "type": "ledger_only_agent (not in the expected population)"})
    end_soc = {}
    for aid in sorted(set(rows) | set(expected or ())):
        seq = rows.get(aid, [])
        n_rows += len(seq)
        soc = None if expected is None else expected.get(aid)
        if expected is not None and aid in expected and soc is None:
            soc = float("nan")  # an invalid initial SOC: the first row is not checked against it (init_invalid fails)
        cursor = 0.0
        gap_h = 0.0
        for a, b, s0, s1, kind, src in seq:
            if a < cursor - tol_h:
                overlaps += 1
                ex({"agent_id": aid, "type": "overlap", "kind": kind, "start_h": a, "previous_end_h": cursor})
            elif a > cursor + tol_h:
                gap_h += a - cursor
            if horizon_h is not None and b > float(horizon_h) + tol_h:
                beyond += 1
                ex({"agent_id": aid, "type": "row_beyond_horizon", "kind": kind, "end_h": b})
            if soc is not None and soc == soc and abs(s0 - soc) > tol_soc:
                soc_jumps += 1
                ex({"agent_id": aid, "type": "soc_jump", "kind": kind, "start_h": a, "end_h": b, "soc_before": s0,
                    "ledger_soc": soc})
            soc = s1
            cursor = max(cursor, b)
        end_soc[aid] = soc
        if horizon_h is not None and cursor < float(horizon_h) - tol_h:
            gap_h += float(horizon_h) - cursor
        if gap_h > tol_h:
            uncovered.append((aid, gap_h))
        if not seq and idle_rate_positive:
            ex({"agent_id": aid, "type": "agent_missing_all_rows"})
    if final_soc is not None and expected is not None:
        fs = {_id(k): v for k, v in final_soc.items()}
        for aid in expected:
            if aid not in fs or fs[aid] is None:
                final_missing += 1
                ex({"agent_id": aid, "type": "final_soc_missing"})
            elif _soc(fs[aid]) is None:  # gridfix16 (S68): non-finite or outside [0, 100]
                final_invalid += 1
                ex({"agent_id": aid, "type": "final_soc_invalid", "value": repr(fs[aid])})
            elif end_soc[aid] is None or end_soc[aid] != end_soc[aid] or abs(_soc(fs[aid]) - float(end_soc[aid])) > tol_soc:
                final_mismatch += 1
                ex({"agent_id": aid, "type": "final_soc_mismatch", "ledger": end_soc[aid], "expected": fs[aid]})
    cp_checked = cp_mismatch = cp_outside = 0
    cp_by_agent = defaultdict(int)
    cp_at_horizon = set()
    cp_invalid = 0
    for aid, t, val in (checkpoints or ()):
        aid, t, val = _id(aid), _f(t), _soc(val)
        if aid is not None and (expected is None or aid not in expected):
            cp_outside += 1
            continue
        # gridfix16 (S68): a checkpoint needs a whole agent id, a finite time in [0, horizon], a SOC in [0, 100] and a valid
        # initial SOC of its agent; otherwise it fails (checkpoint_invalid) and is not counted as checked
        if (aid is None or t is None or val is None or t < 0 or (horizon_h is not None and t > horizon_h + tol_h)
                or expected.get(aid) is None):
            cp_invalid += 1
            ex({"agent_id": aid, "type": "checkpoint_invalid"})
            continue
        cp_checked += 1
        cp_by_agent[aid] += 1
        if horizon_h is not None and float(t) >= float(horizon_h) - max(tol_h, checkpoint_time_tol_h):
            cp_at_horizon.add(aid)
        seq = rows.get(aid, [])
        g0 = _soc_at(seq, float(t) - checkpoint_time_tol_h, expected[aid], tol_h)
        g1 = _soc_at(seq, float(t) + checkpoint_time_tol_h, expected[aid], tol_h)
        got = _soc_at(seq, float(t), expected[aid], tol_h)
        vals = [g0, g1, got]
        if checkpoint_time_tol_h > 0.0:  # the SOC at every row boundary inside the window (a peak between two rows)
            lo_t, hi_t = float(t) - checkpoint_time_tol_h - tol_h, float(t) + checkpoint_time_tol_h + tol_h
            vals += [r[3] for r in seq if lo_t <= r[1] <= hi_t] + [r[2] for r in seq if lo_t <= r[0] <= hi_t]
        if not (min(vals) - checkpoint_soc_tol <= float(val) <= max(vals) + checkpoint_soc_tol):
            cp_mismatch += 1
            ex({"agent_id": aid, "type": "checkpoint_mismatch", "time_h": float(t), "ledger": got, "expected": float(val)})
    coverage_failures = len(uncovered) if idle_rate_positive else 0
    # an agent without rows: unaccrued idle loss when idle loss is on; with idle rate 0 its SOC must be shown unchanged
    # by its OWN final SOC or its OWN checkpoint at the horizon (gridfix15, S66: was any final_soc / any checkpoint)
    _fs = {} if final_soc is None else {_id(k): v for k, v in final_soc.items() if _soc(v) is not None}
    uncertified = [a for a in no_rows if idle_rate_positive or not (a in _fs or a in cp_at_horizon)]
    for a in uncertified:
        ex({"agent_id": a, "type": "rowless_agent_uncertified"})
    missing_rows_fail = len(uncertified)
    cp_count_bad = 0
    if expected_checkpoints_per_agent is not None:
        want = {_id(k): _id(v) for k, v in expected_checkpoints_per_agent.items()}
        for a in set(want) | set(expected or ()):
            if want.get(a) is None or cp_by_agent.get(a, 0) != want[a] or (expected is not None and a not in expected):
                cp_count_bad += 1
                ex({"agent_id": a, "type": "checkpoint_count_mismatch", "checked": cp_by_agent.get(a, 0), "expected": want.get(a)})
    expected_missing = expected is None
    nothing_checked = not expected
    failures = {"soc_jumps": soc_jumps, "overlaps": overlaps, "rows_missing_fields": len(missing),
                "ledger_only_agents": len(ledger_only), "agents_missing_all_rows": missing_rows_fail,
                "agents_with_uncovered_time": coverage_failures, "rows_beyond_horizon": beyond,
                "final_soc_missing": final_missing, "final_soc_mismatch": final_mismatch,
                "checkpoint_mismatch": cp_mismatch, "checkpoints_outside_population": cp_outside,
                "checkpoint_count_mismatch": cp_count_bad, "initial_soc_invalid": init_invalid,
                "final_soc_invalid": final_invalid, "checkpoint_invalid": cp_invalid}
    ok = sum(failures.values()) == 0 and not expected_missing and not nothing_checked
    return {"ok": ok, "expected_population_missing": expected_missing, "nothing_checked": nothing_checked,
            "expected_agents": 0 if expected is None else len(expected), "agents_with_rows": len(rows),
            "agents_checked": len(set(rows) | set(expected or ())), "agents_without_rows": len(no_rows),
            "rows": n_rows, "final_soc_checked": final_soc is not None and expected is not None,
            "checkpoints_checked": cp_checked, "coverage_checked": bool(idle_rate_positive),
            "uncovered_time_h_total": float(sum(g for _, g in uncovered)), "failures": failures,
            # gridfix13 keys kept for the report scripts
            "soc_jumps": soc_jumps, "overlaps": overlaps, "rows_missing_fields": len(missing),
            "agents_first_row_unchecked": len(ledger_only), "agents_with_uncovered_time": len(uncovered),
            "examples": examples}


import numpy as _np  # noqa: E402
_np_true = _np.True_


def _truthy_flag(x):
    return x is True or str(x).strip().lower() in ("true", "1", "1.0")


def check_request_revisions(requests, service_segments, tol_soc=1e-6, tol_kwh=1e-6, tol_kw=1e-6, tol_h=1e-6,
                            requests_complete=True, horizon_h=None):
    """S61 / S62 / S63 / S64 check of the charging requests against the runtime's charge credits.

    Every request row is classified. Not admitted (no soc_at_service_start_percent): it must have no credit and no
    delivered energy. Admitted: the revision is recomputed (gridfix12, S63) and its evidence is required (gridfix13, S64):
      * fields: the row must carry everything needed to recompute (target, capacity, SOC at request and at service
        start, requested / service energy, idle loss, submitted and service power, efficiency, planned duration, actual
        start / end, delivered energy, outcome); otherwise unverifiable (a failure);
      * target: requested_energy_kwh = (target_soc_percent - soc_at_request_percent) x capacity / 100 (a failure);
      * idle loss: idle_loss_before_service_pp = soc_at_request_percent - soc_at_service_start_percent (>= 0);
      * energy: a revised request needs min(target - SOC at service start, 100 - SOC at service start) x capacity / 100,
        an unrevised one keeps requested_energy_kwh with zero idle loss;
      * power (S62): the CV-tail rule from the SOC at service start (rule inputs recorded in the row) or the submitted
        power; planned duration = service energy / (service power x efficiency); gridfix24 (vehicles): a request with the
        DC curve inputs (vehicle_model, dc_power_cap_kw) must be revised, and its power is the curve's equivalent power from
        the SOC at service start with the service energy within the remaining window (parking_deadline_h - actual start),
        recomputed with evcn.charging.dc_curves from the engine's curve table; curve_planned_duration_h must equal the
        curve time T(target) - T(SOC at service start);
      * duration: target_reached lasted exactly the planned duration, any other outcome no longer;
      * credits: an admission with service time (actual end > start) must have charge credits: the first starts at the
        service start from soc_at_service_start_percent (continuity), the last ends at the actual end, their energy sums
        to delivered_energy_kwh; a session without room (SOC at service start 100 %) may deliver 0, any other one must
        deliver; an admission without service time must have no credited energy and an outcome other than
        target_reached (unless it needed no energy) - these are counted by outcome.
    With requests_complete (the whole charging_requests table) every credit must belong to a request; a credit row without
    its times, SOC or energy is a failure.
    ok certifies only when no failure was found AND something was checked: at least one admitted request, and the
    continuity was checked for every admission with service time (continuity_checked == admitted_with_service_time).
    gridfix12 counted target inconsistencies without failing and passed an admitted request without any credit (S64)."""
    from evcn.charging.dc_curves import plan_dc_session, UnknownVehicleModelError  # gridfix24 (vehicles)
    segs = defaultdict(list)
    orphans = 0
    bad_credit_rows = []
    R = READS["check_request_revisions"]
    for s in service_segments:
        rid = s.get("request_id")
        if _g17.is_missing(rid):
            orphans += 1
            continue
        row = (_f(s.get("absolute_start_h")), _f(s.get("absolute_end_h")), _soc(s.get("soc_before_charge_percent")),
               _f(s.get("energy_kwh")))
        # gridfix17: every field read is validated through the typed schema (a present invalid value is not missing)
        if _row_invalid(s, R["charging_service_segments.csv"], horizon_h) or None in row or row[1] < row[0]:
            bad_credit_rows.append(rid if isinstance(rid, str) else repr(rid))
            continue
        segs[rid].append(row)
    for v in segs.values():
        v.sort()
    counts = defaultdict(int)
    zero_by_outcome = defaultdict(int)
    examples = []

    def bad(kind, rid, **kw):
        counts[kind] += 1
        if len(examples) < 20:
            examples.append({"request_id": rid, "type": kind, **kw})

    seen = set()
    for r in requests:
        rid = r.get("request_id")
        counts["requests"] += 1
        if _g17.is_missing(rid):
            bad("request_without_id", None)  # gridfix15 (S67)
            continue
        if not isinstance(rid, str):  # gridfix17 (S71): a present request id must be a string
            bad("invalid_field", repr(rid), problems=[("request_id", "not_a_string")])
            continue
        if rid in seen:
            bad("duplicate_request_id", rid)  # gridfix15 (S67): a second row with the same id is not re-checked silently
            continue
        seen.add(rid)
        # gridfix17 (S70, S71): every field this checker reads, through the typed schema, before any use
        probs = _row_invalid(r, R["charging_requests.csv"][1:], horizon_h)
        if probs:
            bad("unverifiable" if all(p == "missing" for _c, p in probs) else "invalid_field", rid, problems=probs)
            continue
        soc_ss = _f(r.get("soc_at_service_start_percent"))
        delivered = _f(r.get("delivered_energy_kwh"))
        if delivered is None:  # gridfix16 (S68): every row's delivered energy is a finite number >= 0
            bad("unverifiable", rid, missing=["delivered_energy_kwh"])
            continue
        if delivered < 0:
            bad("value_out_of_range", rid, fields=["delivered_energy_kwh"])
            continue
        if soc_ss is None:
            counts["not_admitted"] += 1
            if sum(x[3] for x in segs.get(rid, ())) > tol_kwh or (delivered or 0.0) > tol_kwh:
                bad("credit_without_admission", rid)
            continue
        counts["admitted"] += 1
        revised = r.get("request_revised") is True or r.get("request_revised") is _np_true
        counts["revised"] += int(revised)
        tgt, cap, soc_rq = _f(r.get("target_soc_percent")), _f(r.get("battery_capacity_kwh")), _f(r.get("soc_at_request_percent"))
        e_rq, e_sv, loss = _f(r.get("requested_energy_kwh")), _f(r.get("service_energy_needed_kwh")), _f(r.get("idle_loss_before_service_pp"))
        p_sv, p_rq, eff = _f(r.get("service_power_kw")), _f(r.get("grid_power_kw")), _f(r.get("efficiency"))
        dur, a0, a1 = _f(r.get("service_planned_duration_h")), _f(r.get("actual_service_start_h")), _f(r.get("actual_end_h"))
        outcome = r.get("outcome")
        fields = (("target_soc_percent", tgt), ("battery_capacity_kwh", cap), ("soc_at_request_percent", soc_rq),
                  ("requested_energy_kwh", e_rq), ("service_energy_needed_kwh", e_sv), ("idle_loss_before_service_pp", loss),
                  ("service_power_kw", p_sv), ("grid_power_kw", p_rq), ("efficiency", eff), ("service_planned_duration_h", dur),
                  ("actual_service_start_h", a0), ("actual_end_h", a1), ("delivered_energy_kwh", delivered),
                  ("outcome", None if outcome is None or (isinstance(outcome, float) and outcome != outcome) else outcome))
        if any(v is None for _, v in fields):
            bad("unverifiable", rid, missing=[k for k, v in fields if v is None])
            continue
        # gridfix16 (S68): physical ranges of every value the recomputation uses
        rng = [k for k, v, kind in (("target_soc_percent", tgt, "soc"), ("soc_at_request_percent", soc_rq, "soc"),
                                    ("soc_at_service_start_percent", soc_ss, "soc"), ("battery_capacity_kwh", cap, "energy"),
                                    ("requested_energy_kwh", e_rq, "energy"), ("service_energy_needed_kwh", e_sv, "energy"),
                                    ("idle_loss_before_service_pp", loss, "pp"), ("service_power_kw", p_sv, "power"),
                                    ("grid_power_kw", p_rq, "power"), ("efficiency", eff, "efficiency"),
                                    ("service_planned_duration_h", dur, "duration"), ("actual_service_start_h", a0, "time"),
                                    ("actual_end_h", a1, "time")) if _check(v, kind)]
        if rng or cap <= 0 or p_sv <= 0 or p_rq <= 0 or a1 < a0:
            bad("value_out_of_range", rid, fields=rng)
            continue
        outcome = str(outcome)
        if abs(e_rq - max(0.0, (tgt - soc_rq) * cap / 100.0)) > tol_kwh:
            bad("target_inconsistent_with_request", rid, requested=e_rq, from_target=max(0.0, (tgt - soc_rq) * cap / 100.0))
        if abs(loss - max(0.0, soc_rq - soc_ss)) > tol_soc:
            bad("idle_loss_mismatch", rid, idle_loss=loss, expected=soc_rq - soc_ss)
        if revised:
            exp_e = min(max(0.0, (tgt - soc_ss) * cap / 100.0), max(0.0, (100.0 - soc_ss) * cap / 100.0))
        else:
            exp_e = e_rq
            if loss > 1e-12:
                bad("unrevised_with_idle_loss", rid, idle_loss=loss)
        if abs(e_sv - exp_e) > tol_kwh:
            bad("energy_mismatch", rid, service_energy=e_sv, expected=exp_e)
        # gridfix24 (vehicles): the DC curve rule (replaces the gridfix12 CV-tail recompute)
        model, pcap = r.get("vehicle_model"), _f(r.get("dc_power_cap_kw"))
        model = None if _g17.is_missing(model) else model
        exp_p = p_rq
        if model is not None or pcap is not None:
            dl, cpd = _f(r.get("parking_deadline_h")), _f(r.get("curve_planned_duration_h"))
            if not isinstance(model, str) or pcap is None or pcap <= 0 or dl is None or cpd is None or not revised:
                bad("unverifiable", rid, missing=[k for k, v in (("vehicle_model", model), ("dc_power_cap_kw", pcap),
                                                                 ("parking_deadline_h", dl), ("curve_planned_duration_h", cpd))
                                                  if v is None], revised=revised)
                continue
            try:
                plan = plan_dc_session(model, pcap, cap, soc_ss, exp_e, eff, window_h=max(0.0, dl - a0))
            except (UnknownVehicleModelError, ValueError) as exc:
                bad("curve_unknown_model", rid, error=str(exc)[:120])
                continue
            counts["curve_revised"] += 1
            exp_p = plan.grid_power_kw
            if abs(cpd - plan.full_duration_h) > tol_h:
                bad("curve_duration_mismatch", rid, curve_planned=cpd, expected=plan.full_duration_h)
        if abs(p_sv - exp_p) > tol_kw:
            bad("power_mismatch", rid, service_power=p_sv, expected=exp_p)
        exp_d = e_sv / (p_sv * eff) if p_sv > 0 else 0.0
        if abs(dur - exp_d) > tol_h:
            bad("planned_duration_mismatch", rid, planned=dur, expected=exp_d)
        if outcome == "target_reached":
            counts["duration_checked_target_reached"] += 1
            if abs((a1 - a0) - dur) > tol_h:
                bad("actual_duration_mismatch", rid, actual=a1 - a0, planned=dur)
        elif (a1 - a0) > dur + tol_h:
            bad("ran_longer_than_planned", rid, actual=a1 - a0, planned=dur)
        cr = segs.get(rid, [])
        if a1 - a0 > tol_h:  # an admission with service time: its credits are the evidence
            counts["admitted_with_service_time"] += 1
            if not cr:
                bad("missing_first_credit", rid, service_h=a1 - a0, delivered=delivered)
                continue
            counts["continuity_checked"] += 1
            if abs(cr[0][2] - soc_ss) > tol_soc:
                bad("continuity_mismatch", rid, soc_at_service_start=soc_ss, first_segment_soc=cr[0][2])
            if abs(cr[0][0] - a0) > tol_h or abs(max(x[1] for x in cr) - a1) > tol_h:
                bad("credit_span_mismatch", rid, credits=(cr[0][0], max(x[1] for x in cr)), service=(a0, a1))
            if abs(sum(x[3] for x in cr) - delivered) > tol_kwh:
                bad("delivered_mismatch", rid, credits_kwh=sum(x[3] for x in cr), delivered=delivered)
            if delivered <= tol_kwh:
                counts["zero_delivery_with_service_time"] += 1
                if soc_ss < 100.0 - tol_soc:
                    bad("zero_delivery_with_room", rid, soc_at_service_start=soc_ss)
            else:
                counts["served_with_positive_delivery"] += 1
        else:  # admitted and ended at the same instant
            counts["admitted_without_service_time"] += 1
            zero_by_outcome[outcome] += 1
            if delivered > tol_kwh or sum(x[3] for x in cr) > tol_kwh:
                bad("delivery_without_service_time", rid, delivered=delivered)
            if outcome == "target_reached" and e_sv > tol_kwh:
                bad("zero_time_outcome_mismatch", rid, outcome=outcome, service_energy=e_sv)
    for rid in bad_credit_rows:
        bad("credit_rows_missing_fields", rid)
    if requests_complete:
        orphans += sum(1 for rid, v in segs.items() if rid not in seen for _ in v)
        if orphans:
            counts["credits_without_request"] += orphans  # one per credit row
            if len(examples) < 20:
                examples.append({"request_id": None, "type": "credits_without_request", "rows": orphans})
    failure_kinds = ("unverifiable", "target_inconsistent_with_request", "idle_loss_mismatch", "unrevised_with_idle_loss",
                     "energy_mismatch", "power_mismatch", "planned_duration_mismatch", "actual_duration_mismatch",
                     "ran_longer_than_planned", "missing_first_credit", "continuity_mismatch", "credit_span_mismatch",
                     "delivered_mismatch", "zero_delivery_with_room", "delivery_without_service_time",
                     "zero_time_outcome_mismatch", "credit_without_admission", "credits_without_request",
                     "credit_rows_missing_fields", "request_without_id", "duplicate_request_id", "non_finite_value",
                     "value_out_of_range", "invalid_field", "curve_unknown_model", "curve_duration_mismatch")
    failures = {k: counts[k] for k in failure_kinds}
    coverage_complete = counts["continuity_checked"] == counts["admitted_with_service_time"]
    nothing_checked = counts["admitted"] == 0
    return {"ok": sum(failures.values()) == 0 and coverage_complete and not nothing_checked,
            "nothing_checked": nothing_checked, "coverage_complete": coverage_complete,
            "requests": counts["requests"], "not_admitted": counts["not_admitted"], "admitted": counts["admitted"],
            "admitted_with_service_time": counts["admitted_with_service_time"],
            "continuity_checked": counts["continuity_checked"],
            "served_with_positive_delivery": counts["served_with_positive_delivery"],
            "zero_delivery_with_service_time": counts["zero_delivery_with_service_time"],
            "admitted_without_service_time": counts["admitted_without_service_time"],
            "admitted_without_service_time_by_outcome": dict(zero_by_outcome),
            "revised": counts["revised"], "curve_revised": counts["curve_revised"],
            "duration_checked_target_reached": counts["duration_checked_target_reached"],
            "target_inconsistent_with_request": counts["target_inconsistent_with_request"],
            "failures": failures, "mismatches": sum(failures.values()), "examples": examples}


def check_served_population(charging_events, requests, service_segments, *, manifest_service_segments=None,
                            adjustments=None, tol_kwh=1e-6, tol_h=1e-6, horizon_h=None):
    """gridfix14 (final checker pass): the served population seen by the driver (charging_events.csv, written by the
    driver programs) must be the served population of the runtime (charging_requests.csv rows with delivered energy),
    one to one, with the same energy; the credit table must hold the number of rows the runtime counted
    (causal_execution_manifest.json service_segments). Events carry the request_id, except overnight home sessions
    (layer L1_home_overnight), which are matched on agent and service start (absolute hours). Recovery charges (mobile or
    roadside service, no runtime request) must each match one battery_adjustments row (reason recovery_mobile_charge /
    recovery_roadside_charge, same agent and energy); without `adjustments` they are unverified (a failure). Every
    counter in `failures` fails the check; ok also requires at least one served request.
    gridfix15 (check S67): request rows are counted before they are indexed: a row without request_id, a request_id on
    more than one row, and a row without a readable delivered energy fail; the matched count must equal the number of
    positive-delivery request ROWS."""
    served = {}
    pre = defaultdict(int)
    seen_ids = set()
    served_rows = 0
    for r in requests:
        pre["request_rows"] += 1
        rid = r.get("request_id")
        if _g17.is_missing(rid):
            pre["request_without_id"] += 1
            continue
        if not isinstance(rid, str) or rid in seen_ids:  # gridfix17: a present id must be a string; S67 duplicates
            pre["duplicate_request_id" if isinstance(rid, str) else "request_invalid_field"] += 1
            continue
        seen_ids.add(rid)
        # gridfix17 (S70, S71): every field read, through the typed schema
        probs = _row_invalid(r, READS["check_served_population"]["charging_requests.csv"][1:], horizon_h)
        if probs:
            pre["request_without_delivered_energy" if probs == [("delivered_energy_kwh", "missing")] else "request_invalid_field"] += 1
            continue
        d = _f(r.get("delivered_energy_kwh"))
        if d > tol_kwh:
            served_rows += 1
            served[rid] = r
    by_agent_start = defaultdict(list)
    for rid, r in served.items():
        by_agent_start[_id(r.get("agent_id"))].append((_f(r.get("actual_service_start_h")), rid))
    counts = defaultdict(int)
    counts.update(pre)
    examples = []

    def bad(kind, **kw):
        counts[kind] += 1
        if len(examples) < 20:
            examples.append({"type": kind, **kw})

    matched = set()
    rec_rows = defaultdict(list)
    for r in (adjustments or ()):
        if str(r.get("reason")) in ("recovery_mobile_charge", "recovery_roadside_charge"):
            v = _f(r.get("energy_removed_kwh"))
            if v is None or _row_invalid(r, READS["check_served_population"]["battery_adjustments.csv"]):
                counts["recovery_adjustment_without_energy"] += 1
                continue
            rec_rows[_id(r.get("agent_id"))].append(-v)
    for e in charging_events:
        en = _f(e.get("energy_kwh"))
        _ep = _row_invalid(e, READS["check_served_population"]["charging_events.csv"], horizon_h)  # gridfix17 (S70, S71)
        if _ep and _ep != [("energy_kwh", "missing")]:
            bad("event_invalid_value", agent_id=repr(e.get("agent_id")), problems=_ep)
            continue
        if en is None or en <= tol_kwh:
            if str(e.get("location_kind")) not in ("recovery", "recovery_mobile"):
                bad("event_without_energy", agent_id=e.get("agent_id"), layer=e.get("layer"))
            continue
        if str(e.get("location_kind")) in ("recovery", "recovery_mobile"):
            counts["recovery_events_outside_runtime"] += 1  # mobile / roadside service: no runtime request by design
            if adjustments is None:
                bad("recovery_event_unverified", agent_id=e.get("agent_id"))
                continue
            lst = rec_rows.get(_id(e.get("agent_id")), [])
            k = next((i for i, x in enumerate(lst) if abs(x - en) <= tol_kwh), None)
            if k is None:
                bad("recovery_event_without_adjustment", agent_id=e.get("agent_id"), energy=en)
            else:
                lst.pop(k)
            continue
        counts["served_events"] += 1
        rid = e.get("request_id")
        if rid is None or (isinstance(rid, float) and rid != rid):
            if str(e.get("layer")) != "L1_home_overnight":
                bad("event_without_request_id", agent_id=e.get("agent_id"), layer=e.get("layer"))
                continue
            dd, st0 = _id(e.get("day")), _f(e.get("start_time_h"))
            if dd is None or st0 is None:
                bad("event_invalid_value", agent_id=e.get("agent_id")); continue
            t = (dd - 1) * 24.0 + st0
            cands = [x for s, x in by_agent_start.get(_id(e.get("agent_id")), []) if s is not None and abs(s - t) <= tol_h
                     and x not in matched and str(served[x].get("layer")) == "L1_home_overnight"]
            if len(cands) != 1:
                bad("overnight_event_unmatched", agent_id=e.get("agent_id"), start_h=t, candidates=len(cands))
                continue
            rid = cands[0]
        if rid not in served:
            bad("event_without_served_request", request_id=rid)
            continue
        if rid in matched:
            bad("duplicate_event_for_request", request_id=rid)
            continue
        matched.add(rid)
        if abs(en - float(served[rid]["delivered_energy_kwh"])) > tol_kwh:
            bad("event_energy_mismatch", request_id=rid, event=en, delivered=served[rid]["delivered_energy_kwh"])
        # gridfix15: the event's service start and end are the request's (generation-day relative + day offset)
        if _id(e.get("day")) is None:
            bad("event_invalid_value", request_id=rid); continue
        off = (_id(e.get("day")) - 1) * 24.0
        e0 = _f(e.get("service_start_time_h", e.get("start_time_h"))); e1 = _f(e.get("end_time_h"))
        r0 = _f(served[rid].get("actual_service_start_h")); r1 = _f(served[rid].get("actual_end_h"))
        if None in (e0, r0) or abs(off + e0 - r0) > tol_h or (e1 is not None and r1 is not None and abs(off + e1 - r1) > tol_h) \
                or (e1 is None) != (r1 is None):
            bad("event_time_mismatch", request_id=rid)
    for rid in sorted(set(served) - matched):
        bad("served_request_without_event", request_id=rid)
    for aid, lst in rec_rows.items():
        for x in lst:
            if x > tol_kwh:
                bad("recovery_adjustment_without_event", agent_id=aid, energy=x)
    n_seg = len(service_segments)
    if manifest_service_segments is None:
        bad("manifest_segment_count_missing")
    elif _g17.parse(manifest_service_segments, _g17.Field("count"))[1]:  # gridfix17: a whole number (typed schema)
        bad("manifest_segment_count_invalid", manifest=repr(manifest_service_segments))
    elif _id(manifest_service_segments) != n_seg:
        bad("segment_count_mismatch", table=n_seg, manifest=_id(manifest_service_segments))
    failures = {k: counts[k] for k in ("event_without_energy", "event_without_request_id", "overnight_event_unmatched",
                                       "event_without_served_request", "duplicate_event_for_request", "event_energy_mismatch",
                                       "served_request_without_event", "manifest_segment_count_missing",
                                       "segment_count_mismatch", "recovery_event_unverified",
                                       "recovery_event_without_adjustment", "recovery_adjustment_without_event",
                                       "recovery_adjustment_without_energy", "request_without_id", "duplicate_request_id",
                                       "request_without_delivered_energy", "event_time_mismatch", "event_invalid_value",
                                       "manifest_segment_count_invalid", "request_invalid_field")}
    return {"ok": sum(failures.values()) == 0 and len(served) > 0 and len(matched) == served_rows,
            "request_rows": counts["request_rows"], "served_request_rows": served_rows, "served_requests": len(served),
            "served_events": counts["served_events"], "matched": len(matched),
            "recovery_events_outside_runtime": counts["recovery_events_outside_runtime"], "segments": n_seg,
            "failures": failures, "examples": examples}


def check_request_population(requests, decisions, *, tol_h=1e-6, tol_kwh=1e-6, horizon_h=None):
    """gridfix15: the request table against an independent record of the same population, the runtime's decision
    timeline (driver_decision_timeline.csv): every request row has exactly one 'charging_request' decision (same agent,
    absolute request time, station) and exactly one 'charging_finished' decision (same agent, end time, delivered energy,
    outcome), and every such decision has its request row.  The timeline may
    additionally contain ``charging_opportunity`` audit rows for the driver's
    pre-request willingness decision; those are not requests or finishes and
    are deliberately outside this request-population identity check.
    Unmatched request/finish rows or decisions on either side fail; ok also
    requires at least one request."""
    # gridfix17 (S70, S71): every field read is validated through the typed schema first; only None / NaN / empty is
    # missing (an optional station), a present value must parse to its kind (a station id of -1 or 2.5 is unreadable)
    R = READS["check_request_population"]

    def key_req(agent, t, station):
        return (_id(agent), round(_f(t) / tol_h), _id(station))

    def key_fin(agent, t, energy, outcome):
        return (_id(agent), round(_f(t) / tol_h), round(_f(energy) / tol_kwh), str(outcome))

    need_req = defaultdict(int); need_fin = defaultdict(int)
    counts = defaultdict(int)
    for r in requests:
        counts["request_rows"] += 1
        probs = _row_invalid(r, R["charging_requests.csv"], horizon_h)
        if probs:
            counts["request_without_end" if probs == [("actual_end_h", "missing")] else "request_unreadable"] += 1
            continue
        need_req[key_req(r.get("agent_id"), r.get("absolute_request_h"), r.get("station_id"))] += 1
        need_fin[key_fin(r.get("agent_id"), r.get("actual_end_h"), r.get("delivered_energy_kwh"), r.get("outcome"))] += 1
    for d in decisions:
        if d.get("kind") == "charging_opportunity":
            counts["opportunity_decisions"] += 1
            continue
        probs = _row_invalid(d, R["driver_decision_timeline.csv"], horizon_h)
        kind = d.get("kind") if not probs else None
        if kind == "charging_finished":
            probs = _row_invalid(d, R["driver_decision_timeline.csv:finish"])
        if probs:
            counts["decision_unreadable"] += 1
            continue
        if kind == "charging_request":
            counts["request_decisions"] += 1
            need_req[key_req(d.get("agent_id"), d.get("time_h"), d.get("station_id"))] -= 1
        elif kind == "charging_finished":
            counts["finish_decisions"] += 1
            need_fin[key_fin(d.get("agent_id"), d.get("time_h"), d.get("delivered_energy_kwh"), d.get("reason"))] -= 1
        else:
            counts["decision_unreadable"] += 1
    failures = {"request_without_decision": sum(v for v in need_req.values() if v > 0),
                "decision_without_request": -sum(v for v in need_req.values() if v < 0),
                "request_without_finish_decision": sum(v for v in need_fin.values() if v > 0),
                "finish_decision_without_request": -sum(v for v in need_fin.values() if v < 0),
                "request_without_end": counts["request_without_end"], "request_unreadable": counts["request_unreadable"],
                "decision_unreadable": counts["decision_unreadable"]}
    return {"ok": sum(failures.values()) == 0 and counts["request_rows"] > 0, "request_rows": counts["request_rows"],
            "request_decisions": counts["request_decisions"], "finish_decisions": counts["finish_decisions"],
            "failures": failures}
