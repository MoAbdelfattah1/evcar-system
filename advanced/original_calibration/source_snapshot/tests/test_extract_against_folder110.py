#!/usr/bin/env python3
"""Check: the package's metric extraction reproduces the folder 110 analysis (a4_effect.py) on stored V19D test runs.
Calculation on stored runs only. Usage: python3 -B test_extract_against_folder110.py [ARM ...]"""
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import evcar_nsga_common as C  # noqa: E402
import evcar_nsga_extract as X  # noqa: E402

F110 = Path("<original_project_folder>/LATEST_PAPERS_JUNE_JULY_2026/04_EVCAR_System/"
            "110_EVCAR_V19D_METHOD_OPENINGS_TESTS_20261022_v1")
A4 = pd.read_csv(F110 / "analysis" / "csv" / "a4_effect_by_arm_district_period.csv")
COLS = ("attempt_wait_p95_min", "reliability_on_arrival", "uf_p95", "long_waits_over_30min", "attempts", "arrivals",
        "tlr_max", "nvd_delta_max")


def main(arms):
    timing = C.case_timing("D4_H024")
    worst = 0.0
    for arm in arms:
        run = Path([p for p in glob.glob(str(F110 / "runs" / f"{arm}_*" / "*"))
                    if Path(p, "charging_requests.csv").is_file()][0])
        f = X.RunFiles(run)
        for period, (s, e) in (("outage_60_84", (60.0, 84.0)), ("next_day_84_108", (84.0, 108.0))):
            mine = f.window_service(s, e)
            ref = A4[(A4.arm == arm) & (A4.period == period) & (A4.district.astype(str) == "city")].iloc[0]
            for c in COLS:
                d = abs(float(mine[c]) - float(ref[c]))
                worst = max(worst, d)
                flag = "" if d < 1e-9 else "  <-- DIFFERS"
                print(f"{arm} {period} {c}: package {mine[c]} folder110 {ref[c]}{flag}")
        r = X.recovery_report(run)
        print(arm, "recovery", r["stays_recovered"]["status"], r["stays_recovered"]["stays_recovered_after_restoration_h"])
        assert timing["onset_h"] == 60.0 and timing["restoration_h"] == 84.0
    print(f"largest absolute difference: {worst}")
    return 0 if worst < 1e-9 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["A1", "M1", "M3", "X5"]))
