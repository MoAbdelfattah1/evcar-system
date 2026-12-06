"""gridfix24 (vehicles): per model DC charging curves for public DC charging.

Data (loaded once per process, cached):
  data/sources/ev_dc_curves_1pct.csv  one row per model and integer SOC (columns model, soc_percent, power_kw, source):
      the Fastned charge curves of the 14 models of ev_models_v2.csv at 1 % SOC steps (power_kw_for_simulation of
      ENGINE_AUDIT_DEV44_20261011/REALISM_PUBLIC_CHARGING/charging_curves/fastned_curves_1pct.csv; Fastned B.V., "Brands
      overview", fastnedcharging.com, accessed 15 October 2026). Skoda Enyaq rows are the Fastned MEB 77 kWh shape capped
      at 135 kW (Skoda press kit, 4 December 2023); their source cell says so ('..._capped_135kw_derived').
  data/sources/ev_models_v2.csv        the approved model table (dc_peak_kw = the car's DC peak, the cap).
  data/sources/ev_ac_phases.csv        model -> AC phases of the standard onboard charger (EV Database). Reference data
      only, NOT read by the engine: AC power stays min(point, onboard limit), because no station row and no home / work
      setting says whether a charge point is one- or three-phase (a single-phase rule would have to guess it).

Curve between and beyond the measured points (assumptions, no data behind the two end rules):
  * linear interpolation of power over SOC between measured points (also across the one internal gap, Model Y 80-82 %);
  * below the first measured SOC the first measured power is held;
  * above the last measured SOC the power falls linearly to half the last measured power at 100 % SOC
    (TOP_END_FRACTION; charging_curves/README.md section 9 point 2). No curve has a value at 0 % or 100 %.

Delivered power at SOC s: P(s) = min(usable charger power, curve(s), car DC peak). The usable charger power is
USABLE_AT_50_KW = 45 kW at a DC charger with a nominal 50 kW rating and the nameplate otherwise (a DC charger below
50 kW delivers its nameplate): a typical 50 kW unit is
limited to 125 A, so a 400 V car gets about 40 to 48 kW (Fastned, L. Bronk, "Everything you always wanted to know about
fast charging", January 2024; Trentadue et al. 2018, Energies 11(8) 1937, doi:10.3390/en11081937: seven 50 kW units
delivered 37.6 to 48.9 kW at 25 C). The usable value is never written into a station row: tariffs use the nameplate.

Energy basis. The Fastned curve is the power the car takes at the charger's DC output. The engine treats it as the power
into the battery: the charging time from SOC a to b is T(b) - T(a) with T(s) = (capacity / 100) x integral_0^s du / P(u)
(this reproduces the Fastned / EV Database 10 to 80 % times). The grid draw is the battery power divided by
charging_parameters.charge_efficiency (0.90), the engine's one lumped grid-to-battery loss, so a session's constant
equivalent grid power is energy / (duration x efficiency) and the runtime, which credits grid power x efficiency, delivers
exactly the curve energy in the curve time. The efficiency is applied once (the curve time is not stretched by 1/0.9).
Consequence: a car taking 150 kW from a 150 kW charger draws 166.7 kW from the grid in the engine (the lumped loss).

Time tables. For each (model, power cap) the cumulative integral of 1/P over SOC is built once (lazily, cached) on the
curve's 1 % knots plus the points where the curve crosses the cap. Between breakpoints P is linear in SOC, so the integral
and its inverse are exact closed forms (logarithm / exponential); no per-step integration is done in the run loop.

Unknown models raise UnknownVehicleModelError. master refuses, before a run, a population with a model outside the tables
or a DC column that is not the model's dc_peak_kw (gridfix24 check_population_vehicles).
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import math
from functools import lru_cache
from typing import NamedTuple

from evcn.config import project_root, resolve_path

CURVE_FILE = "data/sources/ev_dc_curves_1pct.csv"
MODEL_FILE = "data/sources/ev_models_v2.csv"
PHASE_FILE = "data/sources/ev_ac_phases.csv"  # reference data, not read by the engine (module docstring)
NOMINAL_50_KW = 50.0
USABLE_AT_50_KW = 45.0
TOP_END_FRACTION = 0.5


class UnknownVehicleModelError(LookupError):
    """A vehicle model without a DC curve (or without a row in the model / phase tables)."""


def _path(rel):
    return resolve_path(rel, project_root())


def file_sha256() -> dict:
    """SHA-256 of the two vehicle tables the engine reads (run metadata)."""
    return {rel: hashlib.sha256(_path(rel).read_bytes()).hexdigest() for rel in (CURVE_FILE, MODEL_FILE)}


@lru_cache(maxsize=1)
def _curves() -> dict:
    """model -> (knot SOCs, knot powers) covering 0 to 100 % with the two end rules applied."""
    raw: dict[str, dict[int, float]] = {}
    with open(_path(CURVE_FILE), newline="") as f:
        for r in csv.DictReader(f):
            soc = int(r["soc_percent"]); p = float(r["power_kw"])
            if not (0 <= soc <= 100) or not (p > 0.0 and math.isfinite(p)):
                raise ValueError(f"{CURVE_FILE}: invalid row {r}")
            pts = raw.setdefault(r["model"], {})
            if soc in pts:
                raise ValueError(f"{CURVE_FILE}: {r['model']} has SOC {soc} twice")
            pts[soc] = p
    out = {}
    for model, pts in raw.items():
        socs = sorted(pts)
        s = [float(x) for x in socs]; p = [pts[x] for x in socs]
        if s[0] > 0.0:  # hold the first measured value down to 0 %
            s.insert(0, 0.0); p.insert(0, p[0])
        if s[-1] < 100.0:  # linear fall to TOP_END_FRACTION x the last measured value at 100 %
            s.append(100.0); p.append(TOP_END_FRACTION * p[-1])
        out[model] = (tuple(s), tuple(p))
    return out


@lru_cache(maxsize=1)
def _models() -> dict:
    with open(_path(MODEL_FILE), newline="") as f:
        return {r["model"]: r for r in csv.DictReader(f)}


def known_models() -> frozenset:
    """Models with a DC curve and a model row."""
    return frozenset(_curves()) & frozenset(_models())


def _check_model(model) -> str:
    m = str(model)
    if m not in _curves():
        raise UnknownVehicleModelError(f"vehicle model {m!r} has no DC charging curve in {CURVE_FILE} "
                                       f"(known: {sorted(_curves())})")
    return m


def dc_peak_kw(model) -> float:
    m = str(model)
    if m not in _models():
        raise UnknownVehicleModelError(f"vehicle model {m!r} is not in {MODEL_FILE}")
    return float(_models()[m]["dc_peak_kw"])


def curve_power_kw(model, soc_percent: float) -> float:
    """The model's curve at soc_percent (linear between knots; end rules applied; SOC clipped to [0, 100])."""
    s, p = _curves()[_check_model(model)]
    x = min(100.0, max(0.0, float(soc_percent)))
    k = min(max(bisect.bisect_right(s, x) - 1, 0), len(s) - 2)
    return p[k] + (p[k + 1] - p[k]) * (x - s[k]) / (s[k + 1] - s[k])


def usable_charger_power_kw(nameplate_kw: float) -> float:
    """Usable DC output of a public charger: 45 kW at a nominal 50 kW charger, the nameplate otherwise."""
    n = float(nameplate_kw)
    return USABLE_AT_50_KW if abs(n - NOMINAL_50_KW) < 1e-9 else n


def _seg_integral(p0: float, b: float, u: float) -> float:
    """integral_0^u dx / (p0 + b x), p0 > 0, p0 + b u > 0."""
    x = b * u / p0
    if abs(x) < 1e-8:
        return u / p0 * (1.0 - x / 2.0 + x * x / 3.0)
    return math.log1p(x) / b


def _seg_inverse(p0: float, b: float, tau: float) -> float:
    """u with integral_0^u dx / (p0 + b x) = tau."""
    y = b * tau
    if abs(y) < 1e-8:
        return p0 * tau * (1.0 + y / 2.0 + y * y / 6.0)
    return p0 * math.expm1(y) / b


class CurveTable:
    """Delivered power min(cap, curve) as a piecewise linear function of SOC with its exact cumulative integral of 1/P
    (units: % SOC per kW; hours = capacity_kwh / 100 x integral)."""
    __slots__ = ("model", "cap_kw", "s", "p", "b", "cum")

    def __init__(self, model: str, cap_kw: float):
        if not cap_kw > 0.0:
            raise ValueError(f"DC power cap must be positive (got {cap_kw})")
        cs, cp = _curves()[_check_model(model)]
        s, p = [cs[0]], [min(cap_kw, cp[0])]
        for i in range(len(cs) - 1):
            s0, s1, p0, p1 = cs[i], cs[i + 1], cp[i], cp[i + 1]
            if (p0 - cap_kw) * (p1 - cap_kw) < 0.0:  # the curve crosses the cap inside this step
                sx = s0 + (cap_kw - p0) * (s1 - s0) / (p1 - p0)
                if s0 < sx < s1:
                    s.append(sx); p.append(cap_kw)
            s.append(s1); p.append(min(cap_kw, p1))
        b = [(p[i + 1] - p[i]) / (s[i + 1] - s[i]) for i in range(len(s) - 1)]
        cum = [0.0]
        for i in range(len(s) - 1):
            cum.append(cum[-1] + _seg_integral(p[i], b[i], s[i + 1] - s[i]))
        self.model, self.cap_kw, self.s, self.p, self.b, self.cum = model, float(cap_kw), s, p, b, cum

    def power(self, soc: float) -> float:
        x = min(100.0, max(0.0, float(soc)))
        k = min(max(bisect.bisect_right(self.s, x) - 1, 0), len(self.s) - 2)
        return self.p[k] + self.b[k] * (x - self.s[k])

    def integral(self, soc: float) -> float:
        x = min(100.0, max(0.0, float(soc)))
        k = min(max(bisect.bisect_right(self.s, x) - 1, 0), len(self.s) - 2)
        return self.cum[k] + _seg_integral(self.p[k], self.b[k], x - self.s[k])

    def soc_at(self, integral: float) -> float:
        j = float(integral)
        if j <= 0.0:
            return 0.0
        if j >= self.cum[-1]:
            return 100.0
        k = min(max(bisect.bisect_right(self.cum, j) - 1, 0), len(self.s) - 2)
        u = _seg_inverse(self.p[k], self.b[k], j - self.cum[k])
        return min(self.s[k + 1], self.s[k] + max(0.0, u))


_TABLES: dict = {}


def table(model, cap_kw: float) -> CurveTable:
    """The cached time table of (model, power cap)."""
    key = (str(model), float(cap_kw))
    t = _TABLES.get(key)
    if t is None:
        t = _TABLES[key] = CurveTable(key[0], key[1])
    return t


def duration_h(model, cap_kw: float, capacity_kwh: float, soc0: float, soc1: float) -> float:
    """Charging time from soc0 to soc1 = T(soc1) - T(soc0)."""
    t = table(model, cap_kw)
    return float(capacity_kwh) / 100.0 * max(0.0, t.integral(soc1) - t.integral(soc0))


def soc_after_h(model, cap_kw: float, capacity_kwh: float, soc0: float, hours: float) -> float:
    """SOC reached from soc0 after `hours` of charging (reverse lookup)."""
    t = table(model, cap_kw)
    return t.soc_at(t.integral(soc0) + max(0.0, float(hours)) * 100.0 / float(capacity_kwh))


class DCSessionPlan(NamedTuple):
    energy_to_target_kwh: float   # battery energy from soc0 to the target
    energy_kwh: float             # battery energy delivered (to the target, or reachable within the window)
    duration_h: float             # min(full_duration_h, window)
    full_duration_h: float        # curve time from soc0 to the target, T(target) - T(soc0)
    end_soc_percent: float        # the target, or the SOC reached at the end of the window (reverse lookup)
    grid_power_kw: float          # constant equivalent grid power = energy / (duration x efficiency)
    window_cut: bool              # the window ends before the target is reached


def plan_dc_session(model, cap_kw: float, capacity_kwh: float, soc0: float, energy_kwh: float, efficiency: float,
                    window_h: float | None = None) -> DCSessionPlan:
    """One public DC session on the curve: from soc0, `energy_kwh` into the battery (the target), within `window_h` when
    the window is known in advance (None = no window). When the window is shorter than the curve time, the energy is the
    reverse lookup's (the SOC reached at the window's end) and the duration is the window. The grid power is the one
    constant power the runtime integrates; with no energy or no time it is the instantaneous delivered power / efficiency."""
    cap = float(capacity_kwh)
    if not cap > 0.0 or not 0.0 < float(efficiency) <= 1.0:
        raise ValueError(f"capacity and efficiency must be valid (got {capacity_kwh}, {efficiency})")
    t = table(model, cap_kw)
    s0 = min(100.0, max(0.0, float(soc0)))
    e_full = max(0.0, float(energy_kwh))
    target = min(100.0, s0 + 100.0 * e_full / cap)
    i0 = t.integral(s0)
    full = cap / 100.0 * max(0.0, t.integral(target) - i0)
    if window_h is None or float(window_h) >= full:
        energy, dur, end, cut = e_full, full, target, False
    else:
        dur = max(0.0, float(window_h))
        end = min(target, t.soc_at(i0 + dur * 100.0 / cap))
        energy, cut = min(e_full, max(0.0, (end - s0) * cap / 100.0)), True
    if dur > 0.0 and energy > 0.0:
        grid = energy / (dur * float(efficiency))
    else:
        grid = t.power(s0) / float(efficiency)
    return DCSessionPlan(e_full, energy, dur, full, end, grid, cut)
