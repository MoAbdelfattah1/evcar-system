from __future__ import annotations

import pandas as pd

def compute_district_tipping_flags(
    daily_metrics: pd.DataFrame,
    thresholds: dict[str, float] | None = None,
    consecutive_days: int = 3,
) -> pd.DataFrame:
    thresholds = thresholds or {
        "uf": 1.0,
        "nvd_delta": 0.03,
        "r_conn": 0.90,
        "tlr": 1.0,
    }
    trigger_order = list(thresholds.keys())
    flagged_frames = []
    sort_cols = ["scenario_id", "district_id", "day"]
    for (_scenario_id, _district_id), group in daily_metrics.sort_values(sort_cols).groupby(
        ["scenario_id", "district_id"], sort=True
    ):
        running = 0
        streak_triggers: set[str] = set()
        group = group.copy()
        tipped_values = []
        triggers = []
        for _, row in group.iterrows():
            active_triggers = []
            if float(row["peak_uf"]) >= float(thresholds["uf"]):
                active_triggers.append("uf")
            if float(row["peak_nvd_delta"]) >= float(thresholds["nvd_delta"]):
                active_triggers.append("nvd_delta")
            if float(row["min_r_conn"]) <= float(thresholds["r_conn"]):
                active_triggers.append("r_conn")
            if float(row["peak_tlr"]) >= float(thresholds["tlr"]):
                active_triggers.append("tlr")
            if active_triggers:
                running += 1
                streak_triggers.update(active_triggers)
            else:
                running = 0
                streak_triggers = set()
            tipped_values.append(running >= int(consecutive_days))
            triggers.append("+".join(trigger for trigger in trigger_order if trigger in streak_triggers))
        group["tipped"] = tipped_values
        group["trigger"] = triggers
        flagged_frames.append(group)
    if not flagged_frames:
        return daily_metrics.copy()
    return pd.concat(flagged_frames, ignore_index=True)

def extract_system_tipping_points(flagged_daily_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if flagged_daily_metrics.empty:
        return pd.DataFrame(columns=["location_key", "tipping_duration_h", "trigger", "tipped_districts"])
    for location_key, group in flagged_daily_metrics.groupby("location_key", sort=True):
        tipped_rows = group[group["tipped"]].sort_values(["outage_duration_h", "district_id", "day"])
        if tipped_rows.empty:
            rows.append(
                {
                    "location_key": str(location_key),
                    "tipping_duration_h": None,
                    "trigger": "",
                    "tipped_districts": "",
                }
            )
            continue
        first = tipped_rows.iloc[0]
        tipped_districts = sorted(set(int(value) for value in tipped_rows["district_id"].tolist()))
        rows.append(
            {
                "location_key": str(location_key),
                "tipping_duration_h": float(first["outage_duration_h"]),
                "trigger": str(first["trigger"]),
                "tipped_districts": ",".join(str(value) for value in tipped_districts),
            }
        )
    return pd.DataFrame(rows).sort_values("location_key").reset_index(drop=True)
