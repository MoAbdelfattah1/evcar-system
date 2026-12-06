from __future__ import annotations

from evcn.simulation.gridfix7 import bins_per_day as _gf7_bins_per_day

def build_day_type_calendar(
    num_days: int,
    sunday_aware: bool = False,
    warmup_days: int = 0,
    production_start_weekday: int = 0,
) -> list[str]:
    """Day-type calendar.

    Default: binary `{weekday, weekend}` (back-compat).
    `sunday_aware=True` : `{weekday, saturday, sunday}` —
    Monday=0, ..., Sunday=6.

    Warmup days are allowed to run as ordinary weekdays, then the reported
    production calendar restarts at `production_start_weekday`. With the
    final-run setup (`warmup_days=2`, `production_start_weekday=0`), day 3 is
    Monday and day 9 is Sunday.
    """
    warmup_days = max(0, int(warmup_days))
    production_start_weekday = int(production_start_weekday) % 7
    labels: list[str] = []
    for day in range(1, int(num_days) + 1):
        if day <= warmup_days:
            weekday_idx = (day - 1) % 7
        else:
            production_idx = day - warmup_days - 1
            weekday_idx = (production_start_weekday + production_idx) % 7
        if sunday_aware:
            if weekday_idx < 5:
                labels.append("weekday")
            elif weekday_idx == 5:
                labels.append("saturday")
            else:
                labels.append("sunday")
        else:
            labels.append("weekday" if weekday_idx < 5 else "weekend")
    return labels

def is_in_outage(day: int, hour_in_day: float, outage_config: dict) -> bool:
    if not outage_config or not bool(outage_config.get("enabled", False)):
        return False
    injection_day = int(outage_config["injection_day"])
    start_abs_h = (injection_day - 1) * 24.0 + float(outage_config["outage_start_hour"])
    end_abs_h = start_abs_h + float(outage_config["outage_duration_h"])
    current_abs_h = (int(day) - 1) * 24.0 + float(hour_in_day)
    return start_abs_h <= current_abs_h < end_abs_h

def outage_districts_at(day: int, hour_in_day: float, outage_config: dict) -> set[int]:
    if not is_in_outage(day=day, hour_in_day=hour_in_day, outage_config=outage_config):
        return set()
    return {int(district_id) for district_id in outage_config.get("outage_districts", [])}


def outage_districts_overlapping_interval(
    day: int,
    start_hour_in_day: float,
    end_hour_in_day: float,
    outage_config: dict,
) -> set[int]:
    """Return physically outaged districts intersecting a half-open interval."""
    if not outage_config or not bool(outage_config.get("enabled", False)):
        return set()
    interval_start = (int(day) - 1) * 24.0 + float(start_hour_in_day)
    interval_end = (int(day) - 1) * 24.0 + float(end_hour_in_day)
    if interval_end <= interval_start:
        return set()
    injection_day = int(outage_config["injection_day"])
    outage_start = (
        (injection_day - 1) * 24.0
        + float(outage_config["outage_start_hour"])
    )
    outage_end = outage_start + float(outage_config["outage_duration_h"])
    if interval_start < outage_end and interval_end > outage_start:
        return {
            int(district_id)
            for district_id in outage_config.get("outage_districts", [])
        }
    return set()

def hour_to_time_bin(hour_in_day: float, time_step_minutes: int = 30) -> int:
    return max(0, min(int((float(hour_in_day) * 60.0) // time_step_minutes), _gf7_bins_per_day(time_step_minutes) - 1))  # gridfix7 (S27): one bin count


def available_service_window(day: int, start_h: float, duration_h: float,
                             district_id: int | None, outage_config: dict | None) -> float:
    """Continuous powered interval from service start, including future outages.

    A session stops at the scheduled loss of supply. A request made while the
    district is unavailable has no service window; rerouting remains the caller's
    responsibility. Absolute time also handles sessions crossing midnight.
    """
    duration = max(0.0, float(duration_h))
    cfg = outage_config or {}
    if not cfg.get("enabled") or district_id not in {int(x) for x in cfg.get("outage_districts", [])}:
        return duration
    begin = (int(cfg["injection_day"]) - 1) * 24.0 + float(cfg["outage_start_hour"])
    end = begin + float(cfg["outage_duration_h"])
    start = (int(day) - 1) * 24.0 + float(start_h)
    if begin <= start < end:
        return 0.0
    if start < begin:
        return min(duration, max(0.0, begin - start))
    return duration
