"""Population CSV validator.

The engine consumes a population cache produced by `generate_population()` —
see `src/evcn/agents/population.py::EVAgent`. Users who bring their own data
need to satisfy the same column schema and value ranges; this module enforces
that and surfaces clean errors instead of letting the engine crash deep
inside numpy.

Public surface:
    REQUIRED_COLUMNS  - list of column names that MUST be present
    OPTIONAL_COLUMNS  - additional columns the engine accepts but doesn't require
    validate(df, *, allowed_districts) -> ValidationResult
    example_dataframe(n=10) -> pandas.DataFrame
"""
from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd

# gridfix8 (check S31): this validator and the engine's core loader share one schema
# (evcn.agents.population_schema). dev44 to gridfix7 kept a separate, looser schema here: it accepted the occupation
# labels full_time / part_time (its own example used them) and retired / student / non_worker, which the trip chain
# tables do not know (KeyError in the engine), and it tested booleans with astype(bool), so the string "False" passed
# and the engine then read it as True. The core loader never called this validator. Now: aliases full_time / part_time
# are mapped to the canonical labels, every other unknown label is an error, booleans are parsed strictly, and the
# engine runs the same validation on every load (master._load_population_frame).
from evcn.agents.population_schema import (  # noqa: E402
    ALLOWED_VEHICLE_CLASSES as _VC, CANONICAL_OCCUPATIONS, OCCUPATION_ALIASES, OPTIONAL_COLUMNS as _OPT,
    REQUIRED_COLUMNS as _REQ, ValidationResult, normalise_and_validate,
)

REQUIRED_COLUMNS: list[str] = list(_REQ)
OPTIONAL_COLUMNS: list[str] = list(_OPT)
# labels accepted in a file: the canonical ones and the documented aliases (mapped before validation)
ALLOWED_OCCUPATIONS: set[str] = set(CANONICAL_OCCUPATIONS) | set(OCCUPATION_ALIASES)
ALLOWED_VEHICLE_CLASSES: set[str] = set(_VC)


def validate(
    df: pd.DataFrame,
    *,
    allowed_districts: Optional[Iterable[int]] = None,
    strict_occupations: bool = True,
    strict_vehicle_classes: bool = True,
) -> ValidationResult:
    """Check that `df` is a population the engine simulates as written (the engine's own schema, S31).

    `allowed_districts` defaults to None, which skips the district check; pass the active network's districts.
    The strict_* arguments are kept for callers of the old signature; validation is always strict now (an unknown
    occupation or vehicle class is an error in the engine, so it is an error here)."""
    del strict_occupations, strict_vehicle_classes
    _norm, res = normalise_and_validate(df, allowed_districts=allowed_districts, min_rows_warning=3500)
    if res.ok:
        res.summary.update({
            "mean_initial_soc": float(pd.to_numeric(_norm["initial_soc"]).mean()),
            "mean_battery_kwh": float(pd.to_numeric(_norm["battery_capacity_kwh"]).mean()),
            "home_charging_share": float(_norm["has_home_charging"].astype(bool).mean()),
        })
    return res


def example_dataframe(n: int = 10) -> pd.DataFrame:
    """Build a minimal valid example. Useful for the `/api/population/example.csv`
    download endpoint and as documentation by example.
    """
    import numpy as np

    rng = np.random.default_rng(42)
    occupations = rng.choice(  # gridfix8 (S31): canonical labels (full_time / part_time are accepted aliases)
        ["full-time", "part-time", "unemployed"], size=n, p=[0.75, 0.20, 0.05],
    )
    vehicle_classes = rng.choice(
        ["small", "medium", "large"], size=n, p=[0.25, 0.55, 0.20],
    )
    rows = []
    for i in range(n):
        occ = str(occupations[i])
        vc = str(vehicle_classes[i])
        battery = {"small": 40.0, "medium": 60.0, "large": 90.0}[vc]
        cons = {"small": 14.0, "medium": 17.0, "large": 21.0}[vc]
        max_dc = {"small": 100, "medium": 150, "large": 270}[vc]
        rows.append({
            "agent_id": i + 1,
            "occupation": occ,
            "has_job": occ != "unemployed",
            "vehicle_class": vc,
            "vehicle_model": f"{vc}_default",
            "soc_floor_percent": 10,
            "battery_capacity_kwh": battery,
            "energy_consumption_kwh_100km": cons,
            "max_charge_power_dc_kw": max_dc,
            "max_charge_power_ac_kw": 11,
            "home_node": int(rng.integers(1, 24)),
            "home_district": int(rng.choice([1, 4, 6])),
            "work_node": int(rng.integers(1, 24)) if occ != "unemployed" else None,
            "work_district": int(rng.choice([2, 3, 5])) if occ != "unemployed" else None,
            "shop_node": int(rng.integers(1, 24)),
            "shop_district": int(rng.choice([1, 2, 3, 4, 5, 6])),
            "has_home_charging": bool(rng.random() < 0.62),
            "has_work_charging": bool(occ != "unemployed" and rng.random() < 0.18),
            "initial_soc": float(min(100.0, max(20.0, rng.normal(70, 12)))),
            "home_charging_trigger_soc_percent":
                float(min(90.0, max(40.0, rng.normal(70, 8)))),
        })
    return pd.DataFrame(rows)
