"""energy-balance diagnostic.

Computes per-bin energy conservation residuals:

    residual = Σ delivered_kwh − Σ (ΔSOC% / 100 × battery_capacity_kwh)

If the simulator is accounting correctly, both sides are equal per time bin.
Any silent loss of energy between the charger-side event record and the
agent-side SOC update surfaces here as a non-zero residual. `tolerance_rel`
is the SELF_HEAL_PROTOCOL §3 immutable threshold — do not widen it.
"""
from __future__ import annotations

import pandas as pd

TOLERANCE_REL_DEFAULT = 1e-3

def compute_energy_balance(
    charging_events: pd.DataFrame,
    soc_trace: pd.DataFrame,
    time_step_minutes: int = 30,
    tolerance_rel: float = TOLERANCE_REL_DEFAULT,
) -> pd.DataFrame:
    """Return a per-bin residual frame and raise if the tolerance is exceeded.

    Expected columns:
      charging_events: day, time_bin, energy_kwh
      soc_trace:      day, time_bin, delta_soc_percent, battery_capacity_kwh
    """
    if charging_events is None or charging_events.empty:
        return pd.DataFrame(columns=[
            "day", "time_bin", "delivered_kwh", "soc_gain_kwh",
            "residual_kwh", "residual_rel",
        ])

    delivered = (
        charging_events.groupby(["day", "time_bin"], sort=True)["energy_kwh"]
        .sum()
        .rename("delivered_kwh")
    )
    gain_df = soc_trace.copy()
    gain_df["soc_gain_kwh"] = (
        gain_df["delta_soc_percent"].astype(float) / 100.0
        * gain_df["battery_capacity_kwh"].astype(float)
    )
    soc_gain = (
        gain_df.groupby(["day", "time_bin"], sort=True)["soc_gain_kwh"].sum()
    )
    frame = pd.concat([delivered, soc_gain], axis=1).fillna(0.0)
    frame["residual_kwh"] = frame["delivered_kwh"] - frame["soc_gain_kwh"]
    magnitude = (
        frame[["delivered_kwh", "soc_gain_kwh"]].abs().sum(axis=1).replace(0.0, 1.0)
    )
    frame["residual_rel"] = frame["residual_kwh"].abs() / magnitude
    worst = float(frame["residual_rel"].max()) if not frame.empty else 0.0
    if worst > float(tolerance_rel):
        bad = frame[frame["residual_rel"] > float(tolerance_rel)]
        raise AssertionError(
            f"energy conservation violated. max relative residual "
            f"{worst:.3e} > tolerance {float(tolerance_rel):.1e}. "
            f"Offending bins (up to 20):\n{bad.head(20)}"
        )
    return frame.reset_index()
