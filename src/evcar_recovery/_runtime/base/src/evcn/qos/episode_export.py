"""dev39-F4: charging-episode tables written by the engine at the end of a run (switch, default off).

The episodes follow ``evcn.qos.charging_episodes`` (first-attempt reliability, waiting from the first attempt to connection).
Failed attempts are the rows of ``deferred_events.csv`` except reason ``simulation_horizon``. The end of the stay of a failed
attempt (``_parking_end_h``, read by the module) is the agent's next departure to an activity (``movement_events.csv``,
reason ``activity_trip``), so retries at one stop form one episode. A session counts as rerouted when the car was sent to
another station (``original_station_id`` differs from ``final_station_id``); ``physical_reroute_h`` is not passed, because
with physical access it holds every access drive to a station.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

EV_COLS = ["agent_id", "day", "district_id", "location_kind", "start_time_h", "requested_start_time_h", "service_start_time_h",
           "queue_wait_h", "original_station_id", "final_station_id"]


def _read(path: Path, **kw) -> pd.DataFrame:
    try:
        return pd.read_csv(path, low_memory=False, **kw)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def write_episode_tables(results_root, time_step_minutes: int = 30) -> dict[str, str]:
    from evcn.qos.charging_episodes import build_episodes, episode_metrics
    root = Path(results_root)
    if not (root / "charging_events.csv").is_file():
        return {}
    ev = _read(root / "charging_events.csv", usecols=lambda c: c in EV_COLS)
    de = _read(root / "deferred_events.csv")
    st = _read(root / "stranded_events.csv")
    att = de[de["reason"] != "simulation_horizon"].copy() if "reason" in de else de
    if len(att) and (root / "movement_events.csv").is_file():
        mv = _read(root / "movement_events.csv", usecols=["agent_id", "reason", "absolute_start_h"])
        dep = (mv[mv["reason"] == "activity_trip"][["agent_id", "absolute_start_h"]]
               .rename(columns={"absolute_start_h": "next_dep"}).dropna().sort_values("next_dep"))
        att["t_abs"] = (att["day"] - 1) * 24.0 + pd.to_numeric(att.get("requested_start_time_h"), errors="coerce").fillna(att["time_h"])
        att = pd.merge_asof(att.sort_values("t_abs"), dep, left_on="t_abs", right_on="next_dep", by="agent_id",
                            direction="forward", allow_exact_matches=False)
        att["_parking_end_h"] = att["next_dep"] - (att["day"] - 1) * 24.0
        att = att.drop(columns=["t_abs", "next_dep"])
    ep = build_episodes(ev, att, st)
    ep_path = root / "charging_episodes.csv"
    ep.to_csv(ep_path, index=False)
    em_path = root / "charging_episode_metrics.csv"
    episode_metrics(ep, int(time_step_minutes)).to_csv(em_path, index=False)
    return {"charging_episodes_path": str(ep_path), "charging_episode_metrics_path": str(em_path)}
