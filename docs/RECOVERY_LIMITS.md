# Recovery limits

The final recovery classification of the EVCAR paper uses windows of 24 hours that start every half hour after power returns and cover all six districts. A window passes only when every district has power and a valid power flow solution, a thermal loading ratio of at most 1 and a nodal voltage deviation of at most 0.057 per unit, no half hour with charging demand reaches a utilisation of 1, and every district stays within the service limits below. Recovery starts at the first window of the final uninterrupted run of passing windows, which must contain at least 48 window starts and reach the last window start, 24 hours before the run ends. The engine's strict recovery record is reported separately.

The limits come from five normal operation runs with seeds 42, 100042, 200042, 300042 and 400042. For each district and day type, the reference takes the more permissive of the initial normal week, as saved by the engine, and all normal days. On weekdays, District 5 uses its weekend reference and tolerance.

- Utilisation: the 95th percentile of the half hour values in a window may not exceed 1.2 times the normal maximum.
- Connection reliability: the share of arrivals that connect without waiting may not fall below the smaller of 0.90 and the normal minimum.
- Waiting: the 95th percentile waiting time may not exceed the larger of 15 minutes and the normal maximum.
- Long waits (waits over 30 minutes, including the onward drive): the count may not exceed the larger of 1.4 times the normal maximum and that maximum plus 2.

Each limit then widens by a normal tolerance: the largest nonnegative exceedance found when each of the five seeds in turn supplies the tested windows and the other four supply the reference. Cases with a recovery system receive four further allowances: 0.02 on utilisation, 0.03 on connection reliability, 3 minutes on waiting and one long wait. For these cases, utilisation and reliability and their limits are rounded half up to two decimals, and waiting to whole minutes, before the allowances apply. The case without EVCAR uses unrounded utilisation and reliability, compares waiting at 0.1 minute resolution and receives no further allowance. A district window without charging requests is not tested against the service limits.

In the comparison table, a run that does not confirm recovery counts the time from power restoration to the run end and keeps its unconfirmed flag. The per run function `recovery_time` returns the last window start instead, 24 hours before the run ends. These limits define the analysis of the paper; they are not an empirical standard for recovery.

Code: `src/evcar_recovery/paper_metrics/windows.py`, `recovery.py` and `recovery_rules.py`; `src/evcar_recovery/_reported_comparison_rules.py`; engine thresholds in `src/evcar_recovery/_runtime/overlays/coordinated_operation/src/evcn/recovery/evcar_v19.py`.
