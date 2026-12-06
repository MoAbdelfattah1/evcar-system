"""Queuing subpackage."""
from evcn.queuing.erlang import erlang_b, erlang_c
from evcn.queuing.station_queue import StationQueue

__all__ = ["StationQueue", "erlang_b", "erlang_c"]
