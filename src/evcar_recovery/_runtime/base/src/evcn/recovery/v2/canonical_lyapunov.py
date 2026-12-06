"""Central ordered-slot Lyapunov drift-plus-penalty coordinator.

This module implements the mathematical core required by a canonical slotted
drift-plus-penalty controller.  It deliberately accepts only *complete* slot
batches.  It does not adapt the current agent-ordered simulator implicitly:
the caller must collect every request for one control slot, order the slots,
and let exactly one central owner commit the virtual-queue update.

The finite action minimization uses the standard drift-plus-penalty form

    V f(a) + sum_k Q_k g_k(a, omega)

and the virtual queues use Q_k(t+1) = max(Q_k(t) + g_k(t), 0).  The constraint
functions below are EVCAR's bounded surrogate model, not a theorem about the
physical network.  Neely's performance bounds apply only if the assumptions
of the stochastic network model are established separately.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from typing import Iterable, Mapping, Sequence

from .agents import ALPHA_GRID, DISTRICTS, SOC_CLASSES, DistrictObservation


@dataclass(frozen=True, order=True)
class SlotKey:
    day: int
    bin_idx: int


@dataclass(frozen=True)
class SlotSample:
    """One decision request included in a complete control-slot batch."""

    event_id: str
    slot: SlotKey
    origin_district: int
    soc_class: str
    per_district: Mapping[int, DistrictObservation]
    reachable_districts: tuple[int, ...] = tuple(DISTRICTS)
    outage_districts: tuple[int, ...] = ()

    def validate(self) -> None:
        if not self.event_id:
            raise ValueError("slot sample event_id must be nonempty")
        if self.origin_district not in DISTRICTS:
            raise ValueError("slot sample origin_district is invalid")
        if self.soc_class not in SOC_CLASSES:
            raise ValueError("slot sample soc_class is invalid")
        if set(self.per_district) != set(DISTRICTS):
            raise ValueError("slot sample must contain all district observations")
        if any(d not in DISTRICTS for d in self.reachable_districts):
            raise ValueError("slot sample reachable_districts is invalid")
        if any(d not in DISTRICTS for d in self.outage_districts):
            raise ValueError("slot sample outage_districts is invalid")


@dataclass(frozen=True)
class SlotDecision:
    slot: SlotKey
    sample_count: int
    demand_counts: dict[int, dict[str, int]]
    alpha_by_district_class: dict[int, dict[str, float]]
    target_by_event: dict[str, int]
    route_score_by_district: dict[int, float]
    queues_before: dict[int, dict[str, float]]
    queues_after: dict[int, dict[str, float]]
    aggregate_observations: dict[int, dict[str, float | bool]]
    objective_tables: dict[int, dict[str, list[dict[str, float]]]]

    def as_dict(self) -> dict:
        return {
            "slot": {"day": self.slot.day, "bin_idx": self.slot.bin_idx},
            "sample_count": self.sample_count,
            "demand_counts": self.demand_counts,
            "alpha_by_district_class": self.alpha_by_district_class,
            "target_by_event": self.target_by_event,
            "route_score_by_district": self.route_score_by_district,
            "queues_before": self.queues_before,
            "queues_after": self.queues_after,
            "aggregate_observations": self.aggregate_observations,
            "objective_tables": self.objective_tables,
        }


class OrderedSlotLyapunovDPP:
    """Single-owner coordinator for complete, monotonically ordered slots."""

    queue_names = ("Q", "G", "N", "W")

    def __init__(
        self,
        thresholds: Mapping[int, Mapping[str, float]],
        *,
        V: float = 2.0,
        eta_queue: float = 1.0,
        eta_grid: float = 1.0,
        eta_voltage: float = 1.0,
        eta_wait: float = 1.0,
    ) -> None:
        if V <= 0.0:
            raise ValueError("Lyapunov V must be positive")
        self.V = float(V)
        self.etas = {
            "Q": float(eta_queue),
            "G": float(eta_grid),
            "N": float(eta_voltage),
            "W": float(eta_wait),
        }
        if any(value <= 0.0 for value in self.etas.values()):
            raise ValueError("all virtual-queue step sizes must be positive")
        self.thresholds = {
            int(d): {
                "queue_pressure": float(values.get(
                    "queue_pressure", max(0.10, 4.0 * float(values["wt_h"]))
                )),
                "uf": float(values["uf"]),
                "tlr": float(values["tlr"]),
                "nvd_abs": float(values["nvd_abs"]),
                "wt_h": float(values["wt_h"]),
            }
            for d, values in thresholds.items()
        }
        if set(self.thresholds) != set(DISTRICTS):
            raise ValueError("thresholds must contain all districts")
        self.queues = {
            d: {name: 0.0 for name in self.queue_names}
            for d in DISTRICTS
        }
        self.last_slot: SlotKey | None = None

    @staticmethod
    def merge_worker_partitions(
        partitions: Iterable[Iterable[SlotSample]],
    ) -> list[SlotSample]:
        """Merge worker outputs centrally with a deterministic total order."""
        merged = [sample for partition in partitions for sample in partition]
        merged.sort(key=lambda sample: sample.event_id)
        event_ids = [sample.event_id for sample in merged]
        if len(event_ids) != len(set(event_ids)):
            raise ValueError("duplicate event_id in slot batch")
        return merged

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        if not values:
            raise ValueError("cannot aggregate an empty observation vector")
        return float(fsum(float(value) for value in values) / len(values))

    def _aggregate(
        self, samples: Sequence[SlotSample],
    ) -> dict[int, DistrictObservation]:
        aggregate: dict[int, DistrictObservation] = {}
        for d in DISTRICTS:
            rows = [sample.per_district[d] for sample in samples]
            aggregate[d] = DistrictObservation(
                district_id=d,
                queue_pressure=self._mean([row.queue_pressure for row in rows]),
                r_conn=self._mean([row.r_conn for row in rows]),
                mean_wait_h=self._mean([row.mean_wait_h for row in rows]),
                utilization_factor=self._mean([row.utilization_factor for row in rows]),
                line_loading=self._mean([row.line_loading for row in rows]),
                voltage_deviation=self._mean([abs(row.voltage_deviation) for row in rows]),
                outage_active=any(row.outage_active for row in rows),
                time_since_outage_h=self._mean([row.time_since_outage_h for row in rows]),
            )
        return aggregate

    @staticmethod
    def _service_cost(alpha: float, soc_class: str) -> float:
        weight = {"critical": 5.0, "low": 2.0, "medium": 1.0, "high": 0.3}[soc_class]
        return float(weight * (1.0 - alpha))

    def constraint_residuals(
        self, district: int, obs: DistrictObservation, alpha: float,
    ) -> dict[str, float]:
        target = self.thresholds[district]
        return {
            "Q": float(obs.queue_pressure + 0.10 * alpha - target["queue_pressure"]),
            "G": float(
                0.5 * (obs.utilization_factor + 0.05 * alpha - target["uf"])
                + 0.5 * (obs.line_loading + 0.05 * alpha - target["tlr"])
            ),
            "N": float(abs(obs.voltage_deviation) + 0.005 * alpha - target["nvd_abs"]),
            "W": float(obs.mean_wait_h + 0.02 * (1.0 - alpha) - target["wt_h"]),
        }

    def _objective(
        self,
        district: int,
        obs: DistrictObservation,
        soc_class: str,
        alpha: float,
    ) -> tuple[float, dict[str, float]]:
        residuals = self.constraint_residuals(district, obs, alpha)
        penalty = self.V * self._service_cost(alpha, soc_class)
        drift = fsum(self.queues[district][name] * residuals[name]
                     for name in self.queue_names)
        return float(penalty + drift), residuals

    def process_complete_slot(
        self,
        samples: Sequence[SlotSample],
        *,
        ra_enabled: bool = True,
        da_enabled: bool = True,
    ) -> SlotDecision:
        """Commit exactly one complete slot and return its frozen policy."""
        if not samples:
            raise ValueError("a complete slot batch cannot be empty")
        ordered = sorted(samples, key=lambda sample: sample.event_id)
        for sample in ordered:
            sample.validate()
        event_ids = [sample.event_id for sample in ordered]
        if len(event_ids) != len(set(event_ids)):
            raise ValueError("duplicate event_id in slot batch")
        slot = ordered[0].slot
        if any(sample.slot != slot for sample in ordered):
            raise ValueError("a complete batch must contain exactly one slot")
        if self.last_slot is not None and slot <= self.last_slot:
            raise ValueError("control slots must be committed once in strict chronological order")

        aggregate = self._aggregate(ordered)
        queue_before = {
            d: dict(self.queues[d]) for d in DISTRICTS
        }
        alpha_by_class: dict[int, dict[str, float]] = {}
        objective_tables: dict[int, dict[str, list[dict[str, float]]]] = {}
        for d in DISTRICTS:
            alpha_by_class[d] = {}
            objective_tables[d] = {}
            for soc_class in SOC_CLASSES:
                rows = []
                action_grid = ALPHA_GRID if da_enabled else (1.0,)
                for alpha in action_grid:
                    objective, residuals = self._objective(
                        d, aggregate[d], soc_class, float(alpha)
                    )
                    rows.append({
                        "alpha": float(alpha),
                        "objective": objective,
                        "service_penalty": self.V * self._service_cost(
                            float(alpha), soc_class
                        ),
                        **{f"g_{name}": residuals[name] for name in self.queue_names},
                    })
                selected = min(rows, key=lambda row: (row["objective"], row["alpha"]))
                alpha_by_class[d][soc_class] = float(selected["alpha"])
                objective_tables[d][soc_class] = rows

        routing_penalties: dict[int, float] = {}
        for d in DISTRICTS:
            target = self.thresholds[d]
            routing_penalties[d] = float(
                float(aggregate[d].queue_pressure)
                + 5.0 * max(0.0, 1.0 - float(aggregate[d].r_conn))
                + float(aggregate[d].mean_wait_h)
                + max(0.0, float(aggregate[d].utilization_factor) - target["uf"])
                + max(0.0, float(aggregate[d].line_loading) - target["tlr"])
                + 5.0 * max(0.0, abs(float(aggregate[d].voltage_deviation)) - target["nvd_abs"])
                + (1_000_000.0 if aggregate[d].outage_active else 0.0)
            )

        # Joint slot action: choose a feasible destination for every request
        # using that destination's selected service action and backlog-weighted
        # DPP objective. Demand is then attributed to the executed destination,
        # not to the request's origin district.
        target_by_event: dict[str, int] = {}
        demand_counts = {
            d: {soc_class: 0 for soc_class in SOC_CLASSES}
            for d in DISTRICTS
        }
        for sample in ordered:
            feasible = sorted(
                ({int(d) for d in sample.reachable_districts}
                 | {int(sample.origin_district)})
                - {int(d) for d in sample.outage_districts}
            )
            feasible = [d for d in feasible if not aggregate[d].outage_active]
            if not feasible:
                raise RuntimeError("canonical Lyapunov slot has no live reachable district")
            if ra_enabled:
                selected = min(
                    feasible,
                    key=lambda d: (
                        min(row["objective"] for row in objective_tables[d][sample.soc_class])
                        + self.V * routing_penalties[d],
                        d,
                    ),
                )
            else:
                selected = (
                    int(sample.origin_district)
                    if int(sample.origin_district) in feasible
                    else int(feasible[0])
                )
            target_by_event[sample.event_id] = int(selected)
            demand_counts[selected][sample.soc_class] += 1

        route_scores: dict[int, float] = {}
        for d in DISTRICTS:
            counts = demand_counts[d]
            total = sum(counts.values())
            if total:
                applied_alpha = fsum(
                    counts[soc_class] * alpha_by_class[d][soc_class]
                    for soc_class in SOC_CLASSES
                ) / total
            else:
                applied_alpha = 0.0
            realized = self.constraint_residuals(d, aggregate[d], float(applied_alpha))
            for name in self.queue_names:
                self.queues[d][name] = max(
                    0.0,
                    self.queues[d][name] + self.etas[name] * realized[name],
                )
            route_scores[d] = float(
                self.V * routing_penalties[d]
                + fsum(queue_before[d][name] * realized[name]
                       for name in self.queue_names)
            )

        self.last_slot = slot
        return SlotDecision(
            slot=slot,
            sample_count=len(ordered),
            demand_counts=demand_counts,
            alpha_by_district_class=alpha_by_class,
            target_by_event=target_by_event,
            route_score_by_district=route_scores,
            queues_before=queue_before,
            queues_after={d: dict(self.queues[d]) for d in DISTRICTS},
            aggregate_observations={
                d: {
                    "queue_pressure": float(aggregate[d].queue_pressure),
                    "r_conn": float(aggregate[d].r_conn),
                    "mean_wait_h": float(aggregate[d].mean_wait_h),
                    "utilization_factor": float(aggregate[d].utilization_factor),
                    "line_loading": float(aggregate[d].line_loading),
                    "voltage_deviation": float(aggregate[d].voltage_deviation),
                    "outage_active": bool(aggregate[d].outage_active),
                    "time_since_outage_h": float(aggregate[d].time_since_outage_h),
                }
                for d in DISTRICTS
            },
            objective_tables=objective_tables,
        )

    def process_partitioned_slot(
        self,
        partitions: Iterable[Iterable[SlotSample]],
        *,
        ra_enabled: bool = True,
        da_enabled: bool = True,
    ) -> SlotDecision:
        """Central merge adapter for deterministic worker-slot aggregation."""
        return self.process_complete_slot(
            self.merge_worker_partitions(partitions),
            ra_enabled=ra_enabled,
            da_enabled=da_enabled,
        )

    def state_snapshot(self) -> dict:
        return {
            "last_slot": None if self.last_slot is None else {
                "day": self.last_slot.day,
                "bin_idx": self.last_slot.bin_idx,
            },
            "queues": {d: dict(self.queues[d]) for d in DISTRICTS},
        }
