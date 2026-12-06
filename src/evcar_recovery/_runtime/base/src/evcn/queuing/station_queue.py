from __future__ import annotations

from dataclasses import dataclass, field

from evcn.queuing.erlang import erlang_b, erlang_c

@dataclass
class StationQueue:
    station_id: int
    node_id: int
    num_chargers: int
    arrival_rate_per_h: float
    service_rate_per_h: float
    current_queue_length: int = 0
    # Chronological runtime state published separately from the total physical
    # line.  ``current_queue_length`` remains active + waiting for arrival-side
    # FCFS handling; pre-departure public information may expose occupied ports
    # but must not disclose the remote physical waiting line.
    current_active_count: int = 0
    arrival_times_h: list[float] = field(default_factory=list)
    service_durations_h: list[float] = field(default_factory=list)

    def offered_load_erlangs(self) -> float:
        if self.service_rate_per_h <= 0.0:
            raise ValueError("service_rate_per_h must be positive.")
        return float(self.arrival_rate_per_h / self.service_rate_per_h)

    def blocking_probability(self) -> float:
        return erlang_b(self.num_chargers, self.offered_load_erlangs())

    def waiting_probability(self) -> float:
        return erlang_c(self.num_chargers, self.offered_load_erlangs())

    def record_arrival(self, time_h: float, service_duration_h: float | None = None) -> None:
        self.arrival_times_h.append(float(time_h))
        if service_duration_h is not None:
            self.service_durations_h.append(float(service_duration_h))
        self.current_queue_length += 1

    def reset_daily_statistics(self) -> None:
        self.arrival_times_h.clear()
        self.service_durations_h.clear()
        self.current_queue_length = 0
        self.current_active_count = 0

    def record_departure(self) -> None:
        if self.current_queue_length <= 0:
            raise ValueError("Cannot record a departure from an empty queue.")
        self.current_queue_length -= 1

    def query_state(self) -> dict:
        return {
            "station_id": self.station_id,
            "node_id": self.node_id,
            "num_chargers": self.num_chargers,
            "arrival_rate_per_h": float(self.arrival_rate_per_h),
            "service_rate_per_h": float(self.service_rate_per_h),
            "current_queue_length": int(self.current_queue_length),
            "current_active_count": int(self.current_active_count),
            "blocking_probability": float(self.blocking_probability()),
            "waiting_probability": float(self.waiting_probability()),
        }
