"""gridfix18 (port of engine_lowmem LAB-C/D, extended): disk-backed records for the chronological runtime, so finished
event records do not stay in memory.

SpillLog     append-only list of records kept on disk as pickled chunks. Iteration returns the records in append order with
             identical content (pickle keeps dict key order, value types and exact float bits).
DayBuckets   one SpillLog per calendar day; a record goes to every day d it may overlap (stop > origin_d and
             start < origin_d + 24), a superset of what calendar_intervals and the station history keep for that day.
write_csv_like_pandas
             writes rows in chunks with bytes identical to pd.DataFrame(list(rows)).to_csv(path, index=False,
             float_format=...): pass 1 finds the column order (first appearance) and each column's dtype by the same rules
             pandas uses for a list of dicts; pass 2 writes each chunk with those columns and dtypes.
"""
import csv
import math
import os
import pickle

import numpy as np
import pandas as pd

_PROTO = pickle.HIGHEST_PROTOCOL


class SpillLog:
    def __init__(self, path, chunk=256):
        self.path, self._chunk, self._buf, self._n, self._fh = str(path), int(chunk), [], 0, None

    def append(self, rec):
        self._buf.append(rec)
        self._n += 1
        if len(self._buf) >= self._chunk:
            self._flush()

    def extend(self, recs):
        for r in recs:
            self.append(r)

    def _flush(self):
        if self._buf:
            if self._fh is None:
                self._fh = open(self.path, "ab")
            pickle.dump(self._buf, self._fh, protocol=_PROTO)
            self._buf = []

    def close(self):
        self._flush()
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __len__(self):
        return self._n

    def __iter__(self):
        self._flush()
        if self._fh is not None:
            self._fh.flush()
        if os.path.exists(self.path):
            with open(self.path, "rb") as f:
                while True:
                    try:
                        chunk = pickle.load(f)
                    except EOFError:
                        break
                    yield from chunk


class DayBuckets:
    def __init__(self, root, name, num_days):
        self.root, self.name, self.num_days, self.logs = str(root), name, int(num_days), {}

    def _log(self, d):
        if d not in self.logs:
            self.logs[d] = SpillLog(os.path.join(self.root, f"{self.name}_day{d:03d}.pkl"))
        return self.logs[d]

    def add(self, rec, start, stop, payload=None):
        start, stop = float(start), float(stop)
        lo = max(1, int(math.floor(start / 24.0)))
        hi = min(self.num_days, int(math.floor(stop / 24.0)) + 1)
        for d in range(lo, hi + 1):
            origin = (d - 1) * 24.0
            if stop > origin and start < origin + 24.0:
                self._log(d).append(rec if payload is None else payload)

    def day(self, d):
        return list(self.logs[d]) if d in self.logs else []


_TAG_BY_TYPE = {float: "float", int: "int", bool: "bool", str: "obj", type(None): "none"}


def _tag(v):
    t = _TAG_BY_TYPE.get(type(v))  # gridfix18: exact builtin types first (same tags as the checks below)
    if t is not None:
        return t
    if v is None:
        return "none"
    if isinstance(v, (bool, np.bool_)):
        return "bool"
    if isinstance(v, (int, np.integer)):
        return "int"
    if isinstance(v, (float, np.floating)):
        return "float"
    return "obj"


def _dtype(tags, absent):
    s = set(tags) | ({"float"} if absent else set())  # a missing key is filled with NaN (a float) by pandas
    if s == {"int"}:
        return "int64"
    if s == {"bool"}:
        return "bool"
    if s <= {"int", "float", "none"} and s & {"int", "float"}:
        return "float64"
    return "object"


_FAST_KINDS = {"int64", "float64", "bool", "object"}


def fast_to_csv(frame, fh, *, float_format, header=True, lineterminator=None, index=False):
    """gridfix18: the bytes of frame.to_csv(fh, index=False, header=header, float_format=float_format,
    lineterminator=lineterminator) for int64, float64, bool and object columns, without pandas' per-value formatter
    calls. The values reach the same csv writer pandas uses (QUOTE_MINIMAL, '"', doublequote, ','): float columns as
    float_format % value (missing values as ''), other columns as the objects pandas passes (missing values as '').
    Any other column type, an index or a missing float_format falls back to frame.to_csv."""
    if index or float_format is None or not isinstance(float_format, str) or len(frame.columns) == 0 \
            or any(str(t) not in _FAST_KINDS for t in frame.dtypes) \
            or frame.columns.duplicated().any() or getattr(frame.columns, "nlevels", 1) != 1:
        frame.to_csv(fh, index=index, header=header, float_format=float_format,
                     **({} if lineterminator is None else {"lineterminator": lineterminator}))
        return
    lt = os.linesep if lineterminator is None else lineterminator
    writer = csv.writer(fh, lineterminator=lt, delimiter=",", quoting=csv.QUOTE_MINIMAL, doublequote=True,
                        escapechar=None, quotechar='"')
    if header:
        writer.writerow([str(c) for c in frame.columns])
    if not len(frame):
        return
    fmt = float_format.__mod__
    cols = []
    for c in frame.columns:
        ser = frame[c]
        kind = str(ser.dtype)
        if kind == "float64":
            cols.append([fmt(v) if v == v else "" for v in ser.to_numpy().tolist()])
        elif kind == "object":
            vals = ser.to_numpy()
            mask = pd.isna(vals)
            if mask.any():
                lst = vals.tolist()
                cols.append(["" if m else v for v, m in zip(lst, mask.tolist())])
            else:
                cols.append(vals.tolist())
        else:  # int64, bool: the Python int / bool objects pandas hands to the writer
            cols.append(ser.to_numpy().tolist())
    writer.writerows(zip(*cols))


def write_csv_like_pandas(rows_factory, path, float_format="%.9f", chunk=50000, spec=None):
    """rows_factory(): returns a fresh iterator over the rows (dicts) in final order; it is called twice (once with
    gridfix18 spec=frame_spec(...) computed elsewhere)."""
    cols, dtypes, n = spec if spec is not None else frame_spec(rows_factory)
    nan = float("nan")

    def frame(buf):
        data = {}
        for c in cols:
            vals = [r.get(c, nan) for r in buf]
            t = dtypes[c]
            if t == "int64":
                data[c] = np.array(vals, dtype=np.int64)
            elif t == "bool":
                data[c] = np.array(vals, dtype=bool)
            elif t == "float64":
                data[c] = np.array([nan if v is None else v for v in vals], dtype=np.float64)
            else:
                a = np.empty(len(vals), dtype=object)
                a[:] = vals
                data[c] = a
        return pd.DataFrame(data, columns=cols)

    with open(path, "w", newline="", encoding="utf-8") as fh:
        if n == 0:
            pd.DataFrame([]).to_csv(fh, index=False, float_format=float_format)
            return 0
        buf, first = [], True
        for row in rows_factory():
            buf.append(row)
            if len(buf) >= chunk:
                fast_to_csv(frame(buf), fh, header=first, float_format=float_format)
                buf, first = [], False
        if buf:
            fast_to_csv(frame(buf), fh, header=first, float_format=float_format)
    return n


def frame_like_pandas(rows_factory):
    """A DataFrame equal to pd.DataFrame(list(rows)) (same columns, order, dtypes and values), built column by column from
    two passes over the rows, so the rows never have to be in memory all at once."""
    cols, seen, tags, present, n = [], set(), {}, {}, 0
    for row in rows_factory():
        n += 1
        for k, v in row.items():
            if k not in seen:
                seen.add(k); cols.append(k); tags[k] = set(); present[k] = 0
            tags[k].add(_tag(v))
            present[k] += 1
    if n == 0:
        return pd.DataFrame([])
    dtypes = {c: _dtype(tags[c], present[c] < n) for c in cols}
    nan = float("nan")
    data = {}
    for c in cols:
        t = dtypes[c]
        data[c] = (np.empty(n, dtype=np.int64) if t == "int64" else np.empty(n, dtype=bool) if t == "bool"
                   else np.full(n, nan, dtype=np.float64) if t == "float64" else np.full(n, nan, dtype=object))
    for i, row in enumerate(rows_factory()):
        for k, v in row.items():
            if dtypes[k] == "float64" and v is None:
                continue
            data[k][i] = v
    return pd.DataFrame(data, columns=cols)


def frame_spec(rows_factory, on_row=None):
    """gridfix18: pass 1 of write_csv_like_pandas / frame_like_pandas on its own: (columns, dtypes, row count) of
    pd.DataFrame(list(rows)); on_row(row) is called for every row (another use of the same pass)."""
    cols, types, present, n = [], {}, {}, 0
    for row in rows_factory():
        if on_row is not None:
            on_row(row)
        n += 1
        for k, v in row.items():
            ts = types.get(k)
            if ts is None:
                cols.append(k); ts = types[k] = set(); present[k] = 0
            ts.add(type(v))  # _tag depends on the value's type only: tagged once per type below
            present[k] += 1
    return cols, {c: _dtype({_tag_of_type(t) for t in types[c]}, present[c] < n) for c in cols}, n


def _tag_of_type(t):
    """_tag(v) for a value of type t (the same subclass checks)."""
    if t is type(None):
        return "none"
    if issubclass(t, (bool, np.bool_)):
        return "bool"
    if issubclass(t, (int, np.integer)):
        return "int"
    if issubclass(t, (float, np.floating)):
        return "float"
    return "obj"


def frame_from_rows(rows, cols, dtypes):
    """gridfix18: the rows (a list of dicts, a slice of the whole table) as columns of the dtypes the whole table has."""
    nan = float("nan")
    data = {}
    for c in cols:
        vals = [r.get(c, nan) for r in rows]
        t = dtypes[c]
        if t == "int64":
            data[c] = np.array(vals, dtype=np.int64)
        elif t == "bool":
            data[c] = np.array(vals, dtype=bool)
        elif t == "float64":
            data[c] = np.array([nan if v is None else v for v in vals], dtype=np.float64)
        else:
            a = np.empty(len(vals), dtype=object)
            a[:] = vals
            data[c] = a
    return pd.DataFrame(data, columns=cols)


class FrameSpool:
    """gridfix18: a list of DataFrames kept on disk (pickle keeps dtypes and values exactly) that stands in for
    `frames` in pd.concat(frames, ignore_index=True). Only one row per frame stays in memory: the result columns and
    dtypes of the concatenation depend only on each frame's columns, their dtypes and whether a column is entirely missing
    (pandas 2.2 leaves all-NA columns out of the dtype choice), so pd.concat of one representative row per frame (for
    every column its first non-missing value, or a missing value when the column has none) gives them. write_csv writes the bytes of pd.concat(frames, ignore_index=True).to_csv(path, index=False, **kw) one frame at
    a time; concat_columns returns pd.concat of the frames restricted to some columns (the same values and dtypes as
    those columns of the whole concatenation)."""

    def __init__(self, path):
        self.log = SpillLog(path, chunk=1)
        self.heads = []

    def append(self, frame):
        parts = {}
        for c in frame.columns:
            col = frame[c]
            nn = col.notna().to_numpy()
            pos = int(nn.argmax()) if nn.any() else 0
            parts[c] = col.iloc[pos:pos + 1].reset_index(drop=True)
        self.heads.append(pd.DataFrame(parts, columns=frame.columns))
        self.log.append(frame)

    def __len__(self):
        return len(self.heads)

    def __bool__(self):
        return bool(self.heads)

    def prototype(self):
        return pd.concat(self.heads, ignore_index=True)

    def _conform(self, frame, proto):
        out = frame.reindex(columns=proto.columns)
        for c in proto.columns:
            if out[c].dtype != proto[c].dtype:
                out[c] = out[c].astype(proto[c].dtype)
        return out

    def write_csv(self, path, **kw):
        proto = self.prototype()
        with open(path, "w", newline="", encoding="utf-8") as fh:
            first = True
            for frame in self.log:
                fast_to_csv(self._conform(frame, proto), fh, header=first, **kw)
                first = False
        return proto

    def concat_columns(self, columns):
        return pd.concat([f.reindex(columns=[c for c in columns if c in f.columns]) for f in self.log], ignore_index=True)

    def close(self):
        self.log.close()
