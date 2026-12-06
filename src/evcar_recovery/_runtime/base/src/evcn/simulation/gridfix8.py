"""gridfix8 helpers (check S31 to S49). Every behaviour change of gridfix8 is the new default; its gridfix5 behaviour is
reachable through the legacy switches registered in gridfix7.LEGACY_SWITCHES (the recipe simulation.legacy_reproduction:
gridfix5 sets all of them). FIX_gridfix8/REPORT.md documents each change.
"""
from __future__ import annotations

import math
from collections import defaultdict

# ------------------------------------------------------------------------------------------------------------- S34
# Relative time fields of chronological event rows (hours from the start of the row's generation day) and the absolute
# field written next to each. The grouping time of a row is the first present of _GROUPING_ORDER (the order the
# per-bin metrics always used: master._build_event_queue_metrics_frame._bin_from_event).
_ABSOLUTE_FIELDS = (
    ("requested_start_time_h", "absolute_request_h"),
    ("station_arrival_time_h", "absolute_station_arrival_h"),
    ("service_start_time_h", "absolute_service_start_h"),
    ("start_time_h", "absolute_start_h"),
    ("end_time_h", "absolute_end_h"),
    ("time_h", "absolute_time_h"),
    ("arrival_time_h", "absolute_arrival_h"),
    ("parking_deadline_h", "absolute_parking_deadline_h"),
)
_GROUPING_ORDER = ("requested_start_time_h", "time_h", "start_time_h", "arrival_time_h", "hour_in_day")


def _finite(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def annotate_calendar(event: dict, generation_day: int) -> tuple[int, float] | None:
    """S34: add the authoritative absolute times and the calendar placement to one chronological event row (in place).

    Added fields: generation_day (the plan day that issued the row; the existing 'day' column keeps that meaning),
    absolute_* for every relative time field present (_ABSOLUTE_FIELDS), calendar_time_field (the field that places the
    row), calendar_day and hour_in_calendar_day (of that field's absolute time; day 1 starts at absolute 0 h).
    Returns (calendar_day, hour_in_calendar_day) or None when the row has no time field."""
    g = int(generation_day)
    off = (g - 1) * 24.0
    event["generation_day"] = g
    for rel, absolute in _ABSOLUTE_FIELDS:
        if rel in event and absolute not in event:
            x = _finite(event.get(rel))
            event[absolute] = None if x is None else off + x
    for key in _GROUPING_ORDER:
        if key not in event:
            continue
        x = _finite(event.get(key))
        if x is None:
            continue
        a = off + x
        d = int(math.floor(a / 24.0 + 1e-12)) + 1
        h = a - (d - 1) * 24.0
        if h < 0.0:
            h = 0.0
        event["calendar_time_field"] = key
        event["calendar_day"] = d
        event["hour_in_calendar_day"] = h
        return d, h
    event["calendar_time_field"] = None
    event["calendar_day"] = None
    event["hour_in_calendar_day"] = None
    return None


def bin_of_hour(hour: float, time_step_minutes: int, bins_per_day: int) -> int:
    """Bin of an hour in [0, 24) of its calendar day (no clamp is needed: hour < 24 by construction)."""
    b = int((float(hour) * 60.0) // float(time_step_minutes))
    if not 0 <= b < bins_per_day:
        raise ValueError(f"hour {hour!r} outside its calendar day")
    return b


def group_events_by_calendar_day(causal_results: dict, num_days: int):
    """S34: annotate every charging, deferred and stranded row of a chronological run and group it by calendar day.
    Returns ({'charging': {day: [rows]}, 'deferred': ..., 'stranded': ...}, beyond_horizon_counts)."""
    out = {k: defaultdict(list) for k in ("charging", "deferred", "stranded")}
    beyond = defaultdict(int)
    for gday, results in sorted(causal_results.items()):
        for result in results:
            for kind, key in (("charging", "charging_events"), ("deferred", "deferred_events"), ("stranded", "stranded_events")):
                for ev in result.get(key, []) or []:
                    place = annotate_calendar(ev, int(gday))
                    if place is None:
                        raise ValueError(f"gridfix8 (S34): {key} row without a time field: {ev!r}")
                    d = place[0]
                    if d > int(num_days):
                        beyond[kind] += 1
                        continue
                    out[kind][d].append(ev)
    return out, dict(beyond)


# ------------------------------------------------------------------------------------------------------------- S46
RECOVERY_METRICS = ("uf", "r_conn", "tlr", "nvd", "wt_h")


def recovery_detector_update(state: dict, merged_day, day: int, time_step_minutes: int, thresholds: dict,
                             outage_end_abs_h: float, bins_per_day: int) -> dict:
    """S46: back-to-normal detector (AND of five indicators for 24 consecutive hours after the outage ends), with valid
    data required.

    Per bin after the outage end: UF (mean over districts), R_conn (mean of the canonical r_conn; a bin without public
    attempts has r_conn 1.0 by the published convention, dev33-G5), TLR (max), |NVD_delta| (max; nvd_abs when the delta
    column is absent) and WT (mean of wt_h). A bin counts only when every one of them is defined (no missing column, no
    NaN) and every district's power flow of that bin is an AC solution (power_flow_mode 'ac' where the column exists).
    An invalid bin breaks the streak and is counted; the detector never treats missing data as healthy (dev44 to
    gridfix7 replaced NaN by healthy defaults). Recovery is the END of the bin that completes 24 h of valid in-range
    bins (dev44 to gridfix7 stored that bin's start, 23.5 h for 48 half-hour bins). Status: 'recovered',
    'not_recovered_by_horizon' (censored: every post-outage bin valid) or 'unknown_invalid_bins' (not recovered and at
    least one post-outage bin invalid)."""
    import pandas as pd  # local: this module is imported by master at start
    state.setdefault("consecutive_in_range_bins", 0)
    state.setdefault("recovery_achieved_at_abs_h", None)
    state.setdefault("invalid_bins_after_outage", 0)
    state.setdefault("valid_bins_after_outage", 0)
    state.setdefault("missing_metrics", [])
    if state["recovery_achieved_at_abs_h"] is not None:
        return state
    step_h = float(time_step_minutes) / 60.0
    nvd_col = "nvd_delta" if "nvd_delta" in merged_day.columns else ("nvd_abs" if "nvd_abs" in merged_day.columns else None)
    cols = {"uf": "uf", "r_conn": "r_conn", "tlr": "tlr", "nvd": nvd_col, "wt_h": "wt_h"}
    missing = sorted(k for k, c in cols.items() if c is None or c not in merged_day.columns)
    if missing:
        state["missing_metrics"] = sorted(set(state["missing_metrics"]) | set(missing))
    for tb in sorted(merged_day["time_bin"].unique()):
        abs_h = (int(day) - 1) * 24.0 + float(tb) * step_h
        if abs_h < outage_end_abs_h:
            state["consecutive_in_range_bins"] = 0
            continue
        rows = merged_day[merged_day["time_bin"] == tb]
        valid = not missing
        vals = {}
        if valid:
            uf = pd.to_numeric(rows["uf"], errors="coerce"); rc = pd.to_numeric(rows["r_conn"], errors="coerce")
            tl = pd.to_numeric(rows["tlr"], errors="coerce"); nv = pd.to_numeric(rows[nvd_col], errors="coerce").abs()
            wt = pd.to_numeric(rows["wt_h"], errors="coerce")
            if any(s.isna().any() for s in (uf, rc, tl, nv, wt)):
                valid = False
            if "power_flow_mode" in rows.columns and not rows["power_flow_mode"].fillna("missing").eq("ac").all():
                valid = False
            if valid:
                vals = {"uf": float(uf.mean()), "r_conn": float(rc.mean()), "tlr": float(tl.max()), "nvd": float(nv.max()),
                        "wt_h": float(wt.mean())}
        if not valid:
            state["invalid_bins_after_outage"] += 1
            state["consecutive_in_range_bins"] = 0
            continue
        state["valid_bins_after_outage"] += 1
        in_range = (vals["uf"] <= thresholds["uf_max"] and vals["r_conn"] >= thresholds["r_conn_evt_min"]
                    and vals["tlr"] <= thresholds["tlr_max"] and vals["nvd"] <= thresholds["nvd_delta_max"]
                    and vals["wt_h"] <= thresholds["wt_max_h"])
        state["last_metrics"] = vals
        if in_range:
            state["consecutive_in_range_bins"] += 1
            if state["consecutive_in_range_bins"] >= int(bins_per_day):
                state["recovery_achieved_at_abs_h"] = float(abs_h + step_h)  # end of the completing bin
                break
        else:
            state["consecutive_in_range_bins"] = 0
    return state


def recovery_status(state: dict) -> str:
    if state.get("recovery_achieved_at_abs_h") is not None:
        return "recovered"
    if state.get("missing_metrics") or int(state.get("invalid_bins_after_outage", 0)) > 0:
        return "unknown_invalid_bins"
    return "not_recovered_by_horizon"


# ------------------------------------------------------------------------------------------------------------- S49
def apply_warmup_snapshot(agents, path, coverage: str = "complete") -> dict:
    """S49: apply a declared warm-up SOC snapshot or fail. Columns agent_id and initial_soc_percent are required; agent ids
    must be whole numbers and unique; every SOC finite in [0, 100]. coverage 'complete' (default): every agent of the run
    needs a row; 'partial' (explicit): agents without a row keep their population SOC, counted. Rows for agents not in
    the run (a snapshot of a larger fleet) are counted as extra. Returns the provenance record (path, sha256, counts)."""
    import hashlib
    from pathlib import Path
    import pandas as pd
    p = Path(path)
    if coverage not in ("complete", "partial"):
        raise ValueError(f"warmup_snapshot.coverage must be 'complete' or 'partial' (got {coverage!r})")
    if not p.is_file():
        raise FileNotFoundError(f"declared warm-up SOC snapshot {p} does not exist")
    data = p.read_bytes()
    snap = pd.read_csv(p)
    missing_cols = [c for c in ("agent_id", "initial_soc_percent") if c not in snap.columns]
    if missing_cols:
        raise ValueError(f"warm-up SOC snapshot {p} lacks columns {missing_cols}")
    ids = pd.to_numeric(snap["agent_id"], errors="coerce")
    if ids.isna().any() or ((ids - ids.round()).abs() > 1e-9).any():
        raise ValueError(f"warm-up SOC snapshot {p}: agent_id must hold whole numbers in every row")
    dup = int(ids.duplicated().sum())
    if dup:
        raise ValueError(f"warm-up SOC snapshot {p}: {dup} duplicate agent_id value(s)")
    soc = pd.to_numeric(snap["initial_soc_percent"], errors="coerce")
    bad = soc.isna() | ~soc.between(0.0, 100.0)
    if bad.any():
        raise ValueError(f"warm-up SOC snapshot {p}: {int(bad.sum())} rows with initial_soc_percent missing or outside [0, 100]")
    by_agent = dict(zip(ids.astype(int).tolist(), soc.astype(float).tolist()))
    run_ids = [int(a.agent_id) for a in agents]
    missing = [i for i in run_ids if i not in by_agent]
    if missing and coverage == "complete":
        raise ValueError(f"warm-up SOC snapshot {p} covers {len(run_ids) - len(missing)} of {len(run_ids)} agents of the run "
                         f"(first missing ids {missing[:5]}); set warmup_snapshot.coverage: partial to keep the population SOC "
                         f"for the others")
    applied = 0
    for a in agents:
        v = by_agent.get(int(a.agent_id))
        if v is not None:
            a.current_soc_percent = float(v); applied += 1
    return {"path": str(p), "sha256": hashlib.sha256(data).hexdigest(), "rows": int(len(snap)), "coverage_policy": coverage,
            "agents_in_run": len(run_ids), "applied": applied, "missing": len(missing), "duplicates": 0,
            "extra_rows_not_in_run": int(len(set(by_agent) - set(run_ids)))}


# ------------------------------------------------------------------------------------------------------------- S45
class RouteDistricts:
    """S45: the district a driving car physically occupies along its executed route.

    A route's segments are walked in time (segment_travel_time_h). A segment between two nodes of the same district is in
    that district; a segment between nodes of two districts is split at its time midpoint (first half origin district,
    second half destination district: the boundary position inside a road link is not part of the network data, the
    midpoint is the documented assumption). RBTS: node districts are the graph's node attributes. Berlin (exact road
    access, road nodes without a district): a road node belongs to the planning area (PGR) whose centre is nearest
    (Voronoi assignment in EPSG:25832, an approximation of the PGR polygons, which the engine does not hold); the two
    access connectors of a route belong to the movement's origin and destination districts. A movement covers its route
    linearly in time from route_fraction_start (0 unless a tow resumes a route) to 1 at planned_arrival_absolute_h (the
    runtime moves a car at constant speed along its route; a cut drive ends at route_fraction_end)."""

    def __init__(self, registry, graph, district_centers=None):
        self.registry = registry
        self.graph = graph
        self._cache: dict = {}
        self.fallback_movements = 0
        self._center_tree = None
        self._center_ids = None
        self._center_nodes = None
        if registry is not None and getattr(registry, "access", None) is not None and district_centers is not None:
            import numpy as np
            from scipy.spatial import cKDTree
            xy = np.array([[float(c["x"]), float(c["y"])] for c in district_centers], dtype=float)
            self._center_tree = cKDTree(xy)
            self._center_ids = [int(c["district_id"]) for c in district_centers]
            self._center_nodes = {int(c["district_id"]): int(c.get("center_node", c["district_id"])) for c in district_centers}

    def _node_district(self, node):
        if node is None:
            return None
        if self._center_tree is not None:
            # gridfix21 (B3): the nearest planning area centre of a road node is memoised per node (the same query on the
            # same fixed tree and coordinates; at most one entry per road node)
            memo = self.__dict__.setdefault("_gf21_node_district", {})
            hit = memo.get(int(node))
            if hit is not None:
                return hit
            xy = self.registry.access.node_xy[int(node)]
            _, i = self._center_tree.query(xy)
            hit = memo[int(node)] = int(self._center_ids[int(i)])
            return hit
        attrs = self.graph.nodes[int(node)]
        return int(attrs.get("district_id", attrs.get("district")))

    def route_pieces(self, route_id, origin_district, destination_district):
        """[(time fraction start, time fraction end, district, node at the piece start)] of a whole route."""
        return list(self._gf21_pieces(route_id, origin_district, destination_district))

    def _gf21_pieces(self, route_id, origin_district, destination_district):
        """gridfix21 (B4): the pieces of route_pieces as kept in the cache: a _GF21Pieces (four compact columns, iterated as
        the same tuples) or, when the values do not fit that form exactly, the list itself."""
        key = (str(route_id), int(origin_district), int(destination_district))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        route = self.registry.routes[str(route_id)]
        times = [float(t) for t in route.get("segment_travel_time_h") or []]
        nodes = list(route.get("node_ids") or [])
        total = sum(times)
        seg_d = route.get("segment_districts")
        if seg_d is not None and total > 0.0 and len(seg_d) == len(times):
            # gridfix9 (check S56): a composite route (recovery tow from the roadside) carries the district and the
            # reference node of every segment, already split at district boundaries: used as executed
            ref = route.get("segment_reference_nodes") or [None] * len(times)
            pieces, c = [], 0.0
            for k, t in enumerate(times):
                pieces.append((c / total, (c + t) / total, int(seg_d[k]), ref[k]))
                c += t
        elif total <= 0.0 or not times or len(nodes) != len(times) + 1:
            pieces = [(0.0, 1.0, int(destination_district), nodes[-1] if nodes else None)]
        else:
            connectors = list(route.get("connector_segments") or [False] * len(times))
            pieces, c = [], 0.0
            for k, t in enumerate(times):
                a, b = c / total, (c + t) / total
                c += t
                if connectors[k] and k == 0:
                    da = db = int(origin_district)
                elif connectors[k] and k == len(times) - 1:
                    da = db = int(destination_district)
                else:
                    da = self._node_district(nodes[k]) if nodes[k] is not None else int(origin_district)
                    db = self._node_district(nodes[k + 1]) if nodes[k + 1] is not None else int(destination_district)
                if da == db:
                    pieces.append((a, b, da, nodes[k]))
                else:
                    m = 0.5 * (a + b)
                    pieces.append((a, m, da, nodes[k])); pieces.append((m, b, db, nodes[k + 1]))
        pieces = _GF21Pieces.build(pieces)  # gridfix21 (B4): compact form of the same values
        self._cache[key] = pieces
        return pieces

    def movement_pieces(self, m):
        """[(absolute start, absolute end, district)] of one executed movement."""
        t0, t1 = float(m["absolute_start_h"]), float(m["absolute_end_h"])
        if t1 <= t0:
            return []
        rid = m.get("route_id")
        if rid is None or (isinstance(rid, float) and rid != rid) or str(rid) not in self.registry.routes:
            self.fallback_movements += 1
            return [(t0, t1, int(m["destination_district"]))]
        f0 = float(m.get("route_fraction_start", 0.0) or 0.0)
        tp = float(m.get("planned_arrival_absolute_h", t1))
        if not tp > t0:
            tp = t1
        # route fraction reached at time t: f0 + (1 - f0) * (t - t0) / (tp - t0)
        def frac(t):
            return f0 + (1.0 - f0) * (t - t0) / (tp - t0)

        def time_at(f):
            return t0 + (f - f0) * (tp - t0) / (1.0 - f0) if f0 < 1.0 else t0

        fa, fb = frac(t0), frac(t1)
        out = []
        for a, b, d, _n in self._gf21_pieces(rid, m["origin_district"], m["destination_district"]):  # gridfix21 (B4)
            lo, hi = max(a, fa), min(b, fb)
            if hi > lo + 1e-15:
                out.append((max(t0, time_at(lo)), min(t1, time_at(hi)), int(d)))
        if not out:
            out = [(t0, t1, int(m["destination_district"]))]
        return out

    # ---------------------------------------------------------------------------------------- gridfix10 (check S58)
    # ONE convention for a position on an executed route (roadside points, positions while driving, tows):
    #   coordinates: the route point at the route time fraction (causal_positions.route_point), authoritative;
    #   district:    the district of the route piece containing that fraction (the S45 rule above);
    #   reference node (RBTS): the route node of that piece, i.e. the last route node passed when the segment stays in
    #                one district, and on a segment that crosses a district boundary the start node before the
    #                segment's time midpoint and the end node after it, so the reference node always lies in the
    #                reported district (asserted);
    #   reference node (Berlin): the centre node of the reported planning area (road nodes carry no district).
    def reference(self, district, piece_node, fallback_node):
        if self._center_tree is not None:
            return int(self._center_nodes.get(int(district), int(district)))
        node = int(piece_node) if piece_node is not None else (None if fallback_node is None else int(fallback_node))
        if node is not None and self.graph is not None and node in self.graph:
            nd = self._node_district(node)
            if nd != int(district):
                raise AssertionError(f"S58 position convention: reference node {node} lies in district {nd}, not {district}")
        return node

    def at_fraction(self, route_id, origin_district, destination_district, f, fallback_node=None):
        """(district, reference node) of the point at route time fraction f (gridfix10 S58 convention)."""
        pieces = self._gf21_pieces(route_id, origin_district, destination_district)  # gridfix21 (B4)
        f = min(1.0, max(0.0, float(f)))
        chosen = pieces[-1]
        for piece in pieces:
            if piece[0] - 1e-12 <= f < piece[1] - 1e-12:
                chosen = piece
                break
        return int(chosen[2]), self.reference(chosen[2], chosen[3], fallback_node)

    def position_at(self, m, t):
        """(district, node, route fraction) of a moving car at absolute time t (S45 timestep export), by the gridfix10
        (S58) convention: district of the piece containing the fraction, its reference node (RBTS) or the planning area
        centre (Berlin)."""
        t0, t1 = float(m["absolute_start_h"]), float(m["absolute_end_h"])
        rid = m.get("route_id")
        if rid is None or (isinstance(rid, float) and rid != rid) or str(rid) not in self.registry.routes:
            return int(m["destination_district"]), int(m["destination_node"]), None
        f0 = float(m.get("route_fraction_start", 0.0) or 0.0)
        tp = float(m.get("planned_arrival_absolute_h", t1))
        if not tp > t0:
            tp = t1
        f = f0 + (1.0 - f0) * (min(max(t, t0), t1) - t0) / (tp - t0)
        d, node = self.at_fraction(rid, m["origin_district"], m["destination_district"], f,
                                   fallback_node=m.get("destination_node"))
        return d, (int(m["destination_node"]) if node is None else node), f


_GF21_NO_NODE = -(2 ** 63)


class _GF21Pieces:
    """gridfix21 (B4): the pieces of one route (RouteDistricts.route_pieces) as four compact columns instead of a list of
    4-tuples: time fraction start and end (array 'd', the same float64 values), district (array 'q') and the node at the
    piece start (array 'q', None stored as -2**63). Iteration and [i] give back the same (float, float, int, int or None)
    tuples. build() keeps the list itself when a value would not round-trip exactly (a non-float fraction, a non-int
    district, a node that is not an int or None, or an int node outside the 64-bit range)."""
    __slots__ = ("a", "b", "d", "n")

    @classmethod
    def build(cls, pieces):
        from array import array
        for p in pieces:
            if not (type(p[0]) is float and type(p[1]) is float and type(p[2]) is int
                    and (p[3] is None or (type(p[3]) is int and _GF21_NO_NODE < p[3] < 2 ** 63))):
                return pieces
        self = cls.__new__(cls)
        self.a = array("d", [p[0] for p in pieces]); self.b = array("d", [p[1] for p in pieces])
        self.d = array("q", [p[2] for p in pieces])
        self.n = array("q", [_GF21_NO_NODE if p[3] is None else p[3] for p in pieces])
        return self

    def __len__(self):
        return len(self.a)

    def __getitem__(self, i):
        n = self.n[i]
        return (self.a[i], self.b[i], self.d[i], None if n == _GF21_NO_NODE else n)

    def __iter__(self):
        for a, b, d, n in zip(self.a, self.b, self.d, self.n):
            yield (a, b, d, None if n == _GF21_NO_NODE else n)


def accumulate_drive_counts_by_route(movements, route_districts: RouteDistricts, day: int, drive_counts: dict,
                                     time_step_minutes: int, weight: float) -> None:
    """S45: driving vehicle counts per district and bin of calendar day `day`, allocated to the district occupied along
    the executed route (RouteDistricts), split at bin and calendar boundaries."""
    step_h = float(time_step_minutes) / 60.0
    origin = (int(day) - 1) * 24.0
    end = origin + 24.0
    for m in movements:
        if float(m["absolute_end_h"]) <= origin or float(m["absolute_start_h"]) >= end:
            continue
        for a, b, d in route_districts.movement_pieces(m):
            a, b = max(a, origin), min(b, end)
            if b <= a + 1e-12:
                continue
            target = drive_counts.get(int(d))
            if target is None:
                raise ValueError(f"S45: district {d} of a route piece is not a reporting district")
            k = int(math.floor((a - origin) / step_h + 1e-12))
            while k < len(target):
                lo, hi = max(a, origin + k * step_h), min(b, origin + (k + 1) * step_h)
                if hi > lo:
                    target[k] += float(weight) * (hi - lo) / step_h
                if origin + (k + 1) * step_h >= b - 1e-12:
                    break
                k += 1
