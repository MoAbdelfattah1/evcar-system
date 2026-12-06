from __future__ import annotations

import pandas as pd

from evcn.qos.basic_metrics import aggregate_station_metrics_to_district

def aggregate_station_reports(station_metrics: pd.DataFrame) -> pd.DataFrame:
    return aggregate_station_metrics_to_district(station_metrics)
