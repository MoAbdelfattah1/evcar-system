"""Live visualization layer for EVCN-Simulator.

A FastAPI app that:
  - lists scenarios from `config/scenarios/`
  - launches a simulation in a worker process
  - streams per-day tick events over a WebSocket to the browser dashboard
  - replays finished runs from `ticks.jsonl`
"""
__all__ = ["server", "runner", "static"]
