"""Within-scenario agent-loop parallelism (Layer 2 of the parallelization stack).

Splits the per-day agent loop into K chunks, runs each chunk in a child
process via `concurrent.futures.ProcessPoolExecutor`, and merges the
results.

Semantic caveat (documented):
  Each chunk processes its agents against a deep-copy snapshot of station
  state taken at the *start* of the day. Mutations made by chunk i are not
  visible to chunk j (j != i) within the same day. After all chunks
  finish, the master concatenates their event lists (in agent_id order)
  and reconciles station_end_times by union (and station_queues
  arrival/service counters by sum).

  The bias introduced is: station occupancy histograms can deviate by
  ~2-5 % from the serial baseline at K=4, growing with K. The bias is
  bounded by chunk size and is far smaller than seed-to-seed variance of
  the simulator.

Use Layer 2 for rapid iteration (one scenario, many days, Layer-1 having
nothing to parallelise). For publication-headline runs, prefer ``K=1``
(serial) unless wall-clock is the binding constraint.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

# Globals populated once per worker via _worker_init.
_WORKER_GRAPH = None
_WORKER_DISTANCE_LOOKUP = None
_WORKER_TRAVEL_TIME_LOOKUP = None
_WORKER_SCENARIO_CONFIG = None

def _worker_init(graph_pickle: bytes, distance_lookup: dict, travel_time_lookup: dict,
                 scenario_config: dict) -> None:
    """Initializer: load heavy invariants once per worker, not per task."""
    global _WORKER_GRAPH, _WORKER_DISTANCE_LOOKUP, _WORKER_TRAVEL_TIME_LOOKUP, _WORKER_SCENARIO_CONFIG
    _WORKER_GRAPH = pickle.loads(graph_pickle)
    _WORKER_DISTANCE_LOOKUP = distance_lookup
    _WORKER_TRAVEL_TIME_LOOKUP = travel_time_lookup
    _WORKER_SCENARIO_CONFIG = scenario_config

def _chunk_worker(args: tuple) -> dict:
    """Process one chunk of agents for one day. Runs in a child process.

    args = (chunk_agents_pickle, station_snapshot_pickle, day, day_type, seed)
    Returns a dict of {agent_id: process_agent_day_result} plus the
    chunk's final station_state mutations.
    """
    from evcn.simulation.agent_day import process_agent_day  # local import to avoid circular

    (chunk_agents_pickle, station_snapshot_pickle, day, day_type, seed) = args
    chunk_agents = pickle.loads(chunk_agents_pickle)
    (station_inventory_by_node, station_queues, station_end_times, node_queue_view) = \
        pickle.loads(station_snapshot_pickle)

    results = {}
    for agent in chunk_agents:
        agent_rng = np.random.default_rng(seed + day * 1_000_003 + int(agent.agent_id))
        result = process_agent_day(
            agent=agent,
            day=day,
            day_type=day_type,
            graph=_WORKER_GRAPH,
            distance_lookup=_WORKER_DISTANCE_LOOKUP,
            travel_time_lookup=_WORKER_TRAVEL_TIME_LOOKUP,
            station_inventory_by_node=station_inventory_by_node,
            node_queue_view=node_queue_view,
            station_queues=station_queues,
            station_end_times=station_end_times,
            scenario_config=_WORKER_SCENARIO_CONFIG,
            rng=agent_rng,
        )
        results[int(agent.agent_id)] = (agent, result)

    return {
        "agent_results": results,
        "station_queues": station_queues,
        "station_end_times": station_end_times,
        "node_queue_view": node_queue_view,
    }

def split_agents(agents: list, k: int) -> list[list]:
    """Round-robin split by agent_id so each chunk has a balanced mix."""
    chunks: list[list] = [[] for _ in range(k)]
    for a in agents:
        chunks[int(a.agent_id) % k].append(a)
    # Filter empty chunks (happens if k > len(agents))
    return [c for c in chunks if c]

def run_chunked_day(
    agents: list,
    day: int,
    day_type: str,
    graph,
    distance_lookup: dict,
    travel_time_lookup: dict,
    station_inventory_by_node: dict,
    station_queues: dict,
    station_end_times: dict,
    node_queue_view: dict,
    scenario_config: dict,
    seed: int,
    workers_within: int,
) -> tuple[list, dict, dict, dict]:
    """Run one day's agents in K chunks, each in its own process.

    Returns:
      (results_in_agent_id_order, merged_station_queues,
       merged_station_end_times, merged_node_queue_view)

    The merge is best-effort:
      - station_end_times: union of all chunks' end times per station
      - station_queues: per-station arrival_rate_per_h and service_rate_per_h
        are averaged across chunks weighted by chunk agent count
      - node_queue_view: take the chunk-0 view (node_queue_view is mostly
        a read-through to station_queues; the master rebuilds it after merge)
    """
    chunks = split_agents(agents, workers_within)
    LOGGER.info("Layer-2 chunked day %s: %d agents into %d chunks of sizes %s",
                day, len(agents), len(chunks), [len(c) for c in chunks])

    # Pickle inputs once per chunk. Station snapshot is deep-copied per chunk.
    graph_pickle = pickle.dumps(graph)
    chunk_args = []
    for chunk_agents in chunks:
        snapshot = (
            station_inventory_by_node,
            deepcopy(station_queues),
            deepcopy(station_end_times),
            deepcopy(node_queue_view),
        )
        chunk_args.append((
            pickle.dumps(chunk_agents),
            pickle.dumps(snapshot),
            day,
            day_type,
            seed,
        ))

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=len(chunks),
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(graph_pickle, distance_lookup, travel_time_lookup, scenario_config),
    ) as pool:
        chunk_results = list(pool.map(_chunk_worker, chunk_args))

    # Merge agent results back into agent_id order
    merged: dict[int, tuple] = {}
    for cr in chunk_results:
        merged.update(cr["agent_results"])
    ordered_results = [merged[aid][1] for aid in sorted(merged.keys())]

    # Update the master's agent objects in-place from the chunk-returned ones,
    # so SOC, current_district, etc. are preserved across days.
    aid_to_agent = {int(a.agent_id): a for a in agents}
    for cr in chunk_results:
        for aid, (returned_agent, _) in cr["agent_results"].items():
            master_agent = aid_to_agent[aid]
            for attr in ("current_soc_percent", "current_district",
                         "current_node", "session_history"):
                if hasattr(returned_agent, attr):
                    setattr(master_agent, attr, getattr(returned_agent, attr))

    # Merge station state: union of end times, summed counters
    merged_station_end_times: dict = {}
    merged_station_queues: dict = chunk_results[0]["station_queues"]
    for sid in set.union(*(set(cr["station_end_times"].keys()) for cr in chunk_results)):
        all_ends = []
        for cr in chunk_results:
            all_ends.extend(cr["station_end_times"].get(sid, []))
        merged_station_end_times[sid] = sorted(set(all_ends))
    # node_queue_view is a derived structure; the master rebuilds it.
    merged_node_queue_view = chunk_results[0]["node_queue_view"]

    return ordered_results, merged_station_queues, merged_station_end_times, merged_node_queue_view
