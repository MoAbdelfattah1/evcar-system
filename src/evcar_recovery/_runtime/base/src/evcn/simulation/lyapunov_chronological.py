"""Master-owned chronological execution mode for canonical Lyapunov DPP.

Agents are cooperative coroutines. Each pauses before building its recovery
observation. The master identifies the earliest event-time slot, releases all
observations for that slot against the same pre-action physical state, commits
one DPP policy, and then executes the events in deterministic event-id order.
No controller state is owned by a worker.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from heapq import heappop, heappush
from typing import Callable, Iterable, Mapping

from evcn.recovery import build_recovery_decision
from evcn.recovery.controllers import RecoveryDecision, redistribution_trigger
from evcn.recovery.v2.agents import DISTRICTS, SOC_CLASSES, build_observations, soc_class_for_percent
from evcn.recovery.v2.bridge import _mask_observations, _umbrella_observations
from evcn.recovery.v2.canonical_lyapunov import OrderedSlotLyapunovDPP, SlotKey, SlotSample


@dataclass(frozen=True)
class LyapunovTimeIntent:
    event_id: str
    agent_id: int
    day: int
    hour_in_day: float
    event_sequence: int

    @property
    def time_key(self) -> tuple[int, int]:
        return int(self.day), int(round(float(self.hour_in_day) * 1_000_000_000))


@dataclass(frozen=True)
class LyapunovDecisionIntent:
    event_id: str
    agent_id: int
    day: int
    hour_in_day: float
    event_sequence: int
    soc_percent: float
    origin_district: int
    candidate_districts: tuple[int, ...] | None
    outage_districts: tuple[int, ...]
    queue_pressure: float
    grid_stress: float
    system_state: dict
    active: bool


@dataclass(frozen=True)
class RedistributionCommitmentStart:
    """One controller-issued public redistribution now physically underway.

    This is controller memory, not a charger reservation.  It records only
    the district selected by EVCAR while the vehicle travels toward a public
    point.  Station admission remains physical-arrival FCFS.
    """

    event_id: str
    agent_id: int
    absolute_start_h: float
    origin_district: int
    target_district: int
    expected_arrival_h: float | None = None
    requested_energy_kwh: float | None = None
    approximate_service_duration_h: float | None = None


@dataclass(frozen=True)
class RedistributionCommitmentEnd:
    """Release a tentative redistribution that ended before public arrival."""

    event_id: str
    agent_id: int
    absolute_end_h: float
    outcome: str


@dataclass(frozen=True)
class RecoveryPublicIntentStart:
    """One genuine public-charging intention before District Agent control."""

    event_id: str
    agent_id: int
    absolute_start_h: float
    intended_district: int
    origin_district: int
    soc_percent: float
    soc_class: str
    layer: str
    evcar_v19_group: str | None = None  # V19: U1 to U8 of the request (logging and the live reserve count)


@dataclass(frozen=True)
class RecoveryPublicIntentEnd:
    """Terminal classification of a previously recorded public intention."""

    event_id: str
    agent_id: int
    absolute_end_h: float
    outcome: str
    final_district: int | None = None
    final_station_id: int | None = None


@dataclass(frozen=True)
class ChronologicalActionResult:
    """New terminal evidence emitted after one chronological request."""

    event_id: str
    charging_events: tuple[dict, ...] = ()
    deferred_events: tuple[dict, ...] = ()
    stranded_events: tuple[dict, ...] = ()
    recovery_actions: tuple[dict, ...] = ()
    final: bool = False


def evcar_v17_guard_intent(config: dict, intent: "LyapunovDecisionIntent") -> None:
    """V17: fail closed guard.

    The EVCAR state carried by a car's request (read by the car's decision
    step) must equal the live EVCAR state of the master at the moment the
    master answers the request. Both are read at the same physical clock, so a
    difference can only come from a stale configuration copy; the run then
    stops instead of letting EVCAR act on a stale switch position.
    """
    from evcn.recovery.interface import live_evcar_state
    live = live_evcar_state(config)
    if live is None:
        return
    live_active = bool(live.get("evcar_active"))
    carried = (intent.system_state or {}).get("evcar_active")
    counters = config.get("_evcar_v17_counters")
    if isinstance(counters, dict):
        counters["guard_checks"] = int(counters.get("guard_checks", 0)) + 1
    if carried is None or bool(carried) != live_active or bool(intent.active) != live_active:
        if isinstance(counters, dict):
            counters["guard_mismatches"] = int(counters.get("guard_mismatches", 0)) + 1
        raise RuntimeError(
            "V17 fail closed guard: the EVCAR state of request "
            f"{intent.event_id} (carried evcar_active={carried!r}, intent active={bool(intent.active)}) "
            f"differs from the live master state (evcar_active={live_active})"
        )


class GenericChronologicalDecisionFactory:
    """Run any existing EVCAR controller in deterministic global time order."""

    def __init__(
        self,
        config: dict,
        *,
        public_points_by_district: Mapping[int, int] | None = None,
    ) -> None:
        self.config = config
        self.public_points_by_district = {
            int(d): max(1, int(n))
            for d, n in (public_points_by_district or {}).items()
        }
        self._redistribution_commitments: dict[int, RedistributionCommitmentStart] = {}
        # Keep the six district totals incrementally.  Recounting the entire
        # active ledger before every EV decision is logically equivalent but
        # needlessly makes the projection O(active commitments).  The live
        # counters make starts/releases O(1) and every projection O(6).
        self._redistribution_commitment_counts = {d: 0 for d in DISTRICTS}
        self.projection_events: list[dict] = []

    def _counts_by_district(self) -> dict[int, int]:
        return dict(self._redistribution_commitment_counts)

    def register_commitment(self, row: RedistributionCommitmentStart) -> dict:
        """Remember one real controller dispatch until physical public arrival."""
        if int(row.target_district) == int(row.origin_district):
            raise ValueError("a redistribution commitment must change district")
        aid = int(row.agent_id)
        if aid in self._redistribution_commitments:
            raise RuntimeError(f"agent {aid} already has an active redistribution commitment")
        target = int(row.target_district)
        if target not in self._redistribution_commitment_counts:
            raise ValueError(f"unknown redistribution target district: {target}")
        self._redistribution_commitments[aid] = row
        self._redistribution_commitment_counts[target] += 1
        counts = self._counts_by_district()
        return {
            "event_id": str(row.event_id),
            "agent_id": aid,
            "absolute_time_h": float(row.absolute_start_h),
            "event": "started",
            "origin_district": int(row.origin_district),
            "target_district": target,
            "expected_arrival_h": (
                None if row.expected_arrival_h is None else float(row.expected_arrival_h)
            ),
            "requested_energy_kwh": (
                None if row.requested_energy_kwh is None else float(row.requested_energy_kwh)
            ),
            "approximate_service_duration_h": (
                None
                if row.approximate_service_duration_h is None
                else float(row.approximate_service_duration_h)
            ),
            "release_reason": None,
            "active_target_count_after": int(counts[int(row.target_district)]),
        }

    def release_commitment(
        self,
        *,
        agent_id: int,
        absolute_h: float,
        reason: str,
        event_id: str | None = None,
        actual_district: int | None = None,
    ) -> dict | None:
        """Release controller memory; this never alters a physical queue."""
        aid = int(agent_id)
        row = self._redistribution_commitments.get(aid)
        if row is None:
            return None
        if event_id is not None and str(row.event_id) != str(event_id):
            raise RuntimeError(
                f"redistribution commitment event mismatch for agent {aid}: "
                f"{row.event_id!r} != {event_id!r}"
            )
        target = int(row.target_district)
        del self._redistribution_commitments[aid]
        self._redistribution_commitment_counts[target] -= 1
        if self._redistribution_commitment_counts[target] < 0:
            raise RuntimeError(f"negative redistribution commitment count for district {target}")
        counts = self._counts_by_district()
        return {
            "event_id": str(row.event_id),
            "agent_id": aid,
            "absolute_time_h": float(absolute_h),
            "event": "released",
            "origin_district": int(row.origin_district),
            "target_district": target,
            "expected_arrival_h": (
                None if row.expected_arrival_h is None else float(row.expected_arrival_h)
            ),
            "requested_energy_kwh": (
                None if row.requested_energy_kwh is None else float(row.requested_energy_kwh)
            ),
            "approximate_service_duration_h": (
                None
                if row.approximate_service_duration_h is None
                else float(row.approximate_service_duration_h)
            ),
            "actual_district": None if actual_district is None else int(actual_district),
            "release_reason": str(reason),
            "active_target_count_after": int(counts[int(row.target_district)]),
        }

    def _state_with_commitments(
        self, raw_state: dict, *, absolute_h: float | None = None,
    ) -> dict:
        """Project the RA's own unresolved dispatches into its next observation.

        For each candidate district, the next EV's expected arrival interval
        is overlapped with the expected arrival/service interval of every
        unresolved controller dispatch.  The resulting equivalent concurrent
        demand is divided by the district's public positions and added to the
        live queue-pressure observation.  No station is reserved and no
        external driver's route is inferred.
        """
        state = dict(raw_state)
        raw_per = state.get("per_district_state") or {}
        per = {
            int(d): dict(raw_per.get(d) or raw_per.get(str(d)) or {})
            for d in DISTRICTS
        }
        counts = self._counts_by_district()
        now = 0.0 if absolute_h is None else float(absolute_h)
        interval_h = max(
            1e-9,
            float((self.config.get("simulation") or {}).get("time_step_minutes", 30))
            / 60.0,
        )
        vehicle_feasibility = raw_state.get("ra_vehicle_feasibility") or {}
        snapshot = {}
        for d in DISTRICTS:
            count = int(counts[d])
            points = int(self.public_points_by_district.get(d, 1))
            candidate = vehicle_feasibility.get(d) or vehicle_feasibility.get(str(d)) or {}
            candidate_arrival_h = now + max(0.0, float(candidate.get("outbound_h", 0.0)))
            candidate_window_end_h = candidate_arrival_h + interval_h
            equivalent_port_demand = 0.0
            committed_energy_kwh = 0.0
            for commitment in self._redistribution_commitments.values():
                if int(commitment.target_district) != int(d):
                    continue
                arrival_h = (
                    float(commitment.absolute_start_h)
                    if commitment.expected_arrival_h is None
                    else float(commitment.expected_arrival_h)
                )
                duration_h = (
                    interval_h
                    if commitment.approximate_service_duration_h is None
                    else max(0.0, float(commitment.approximate_service_duration_h))
                )
                end_h = arrival_h + duration_h
                overlap_h = max(
                    0.0,
                    min(end_h, candidate_window_end_h)
                    - max(arrival_h, candidate_arrival_h),
                )
                equivalent_port_demand += overlap_h / interval_h
                committed_energy_kwh += max(
                    0.0,
                    0.0
                    if commitment.requested_energy_kwh is None
                    else float(commitment.requested_energy_kwh),
                )
            share = equivalent_port_demand / float(points)
            observed = float(per[d].get("queue_pressure", 0.0))
            per[d]["observed_queue_pressure"] = observed
            per[d]["incoming_redirect_commitments"] = count
            per[d]["incoming_commitment_share"] = share
            per[d]["incoming_committed_energy_kwh"] = committed_energy_kwh
            per[d]["incoming_equivalent_port_demand"] = equivalent_port_demand
            per[d]["queue_pressure"] = observed + share
            snapshot[d] = {
                "active": count,
                "public_points": points,
                "share": share,
                "candidate_arrival_h": candidate_arrival_h,
                "equivalent_port_demand": equivalent_port_demand,
                "committed_energy_kwh": committed_energy_kwh,
            }
        state["per_district_state"] = per
        state["ra_commitment_projection"] = snapshot
        state["ra_commitment_projection_kind"] = (
            "controller_owned_expected_arrival_and_service_overlap_per_public_position"
        )
        return state

    def __call__(
        self, intents: list[LyapunovDecisionIntent],
    ) -> dict[str, RecoveryDecision | None]:
        if not bool((self.config.get("evcar") or {}).get("enabled", False)):
            # No-EVCAR still participates in the exact same chronological
            # decision slots.  None is a strict no-op: the controller is not
            # called and no controller state can be mutated.
            return {intent.event_id: None for intent in intents}
        decisions = {}
        for intent in sorted(intents, key=lambda row: row.event_id):
            evcar_v17_guard_intent(self.config, intent)
            absolute_h = (int(intent.day) - 1) * 24.0 + float(intent.hour_in_day)
            projected_state = self._state_with_commitments(
                intent.system_state, absolute_h=absolute_h,
            )
            projection = projected_state.get("ra_commitment_projection") or {}
            if any(int((projection.get(d) or {}).get("active", 0)) for d in DISTRICTS):
                self.projection_events.append({
                    "event_id": str(intent.event_id),
                    "agent_id": int(intent.agent_id),
                    "absolute_time_h": (int(intent.day) - 1) * 24.0 + float(intent.hour_in_day),
                    **{
                        f"d{d}_active": int((projection.get(d) or {}).get("active", 0))
                        for d in DISTRICTS
                    },
                    **{
                        f"d{d}_share": float((projection.get(d) or {}).get("share", 0.0))
                        for d in DISTRICTS
                    },
                })
            decisions[intent.event_id] = build_recovery_decision(
                config=self.config,
                agent_id=int(intent.agent_id),
                day=int(intent.day),
                hour_in_day=float(intent.hour_in_day),
                soc_percent=float(intent.soc_percent),
                origin_district=int(intent.origin_district),
                candidate_districts=None
                if intent.candidate_districts is None
                else set(intent.candidate_districts),
                outage_districts=set(intent.outage_districts),
                queue_pressure=float(intent.queue_pressure),
                grid_stress=float(intent.grid_stress),
                system_state=projected_state,
            )
        return decisions


def _service_tier(alpha: float) -> str:
    if alpha >= 0.95:
        return "full"
    if alpha >= 0.65:
        return "partial_80"
    if alpha >= 0.35:
        return "partial_50"
    return "defer"


def _service_probs(alpha: float) -> tuple[float, float, float, float]:
    tier = _service_tier(alpha)
    return tuple(1.0 if name == tier else 0.0
                 for name in ("full", "partial_80", "partial_50", "defer"))


def refine_canonical_service_district(
    decision: RecoveryDecision, service_district: int,
) -> RecoveryDecision:
    if not decision.da_enabled:
        return replace(
            decision,
            service_district=int(service_district),
            service_tier="full",
            service_probs=(1.0, 0.0, 0.0, 0.0),
            service_alpha_continuous=1.0,
            da_executed=False,
            da_seed=None,
        )
    state = decision.system_state or {}
    policy = state.get("alpha_by_district_class") or {}
    district_policy = policy.get(int(service_district)) or policy.get(str(int(service_district)))
    if not district_policy:
        raise RuntimeError("canonical Lyapunov policy lacks the executed service district")
    alpha = float(district_policy[decision.soc_class])
    return replace(
        decision,
        service_district=int(service_district),
        service_tier=_service_tier(alpha),
        service_probs=_service_probs(alpha),
        service_alpha_continuous=alpha,
        system_state={
            **state,
            "alpha_vector": [float(district_policy[name]) for name in SOC_CLASSES],
        },
        da_executed=True,
    )


class CanonicalLyapunovDecisionFactory:
    def __init__(self, config: dict, coordinator: OrderedSlotLyapunovDPP) -> None:
        self.config = config
        self.coordinator = coordinator
        self.slot_sequence = 0

    def _inactive(self, intent: LyapunovDecisionIntent, soc_class: str) -> RecoveryDecision:
        evcar_cfg = self.config.get("evcar") or {}
        ra_enabled = bool((evcar_cfg.get("redistribution_control") or {}).get("enabled", True))
        da_enabled = bool((evcar_cfg.get("service_control") or {}).get("enabled", True))
        return RecoveryDecision(
            controller_id="lyapunov_v2",
            active=False,
            soc_class=soc_class,
            service_tier="full",
            target_district=None,
            redistribution_probs=(1.0 / 6.0,) * 6,
            service_probs=(1.0, 0.0, 0.0, 0.0),
            queue_pressure=float(intent.queue_pressure),
            grid_stress=float(intent.grid_stress),
            redistribution_trigger=redistribution_trigger(self.config.get("evcar") or {}),
            service_alpha_continuous=1.0,
            system_state={"canonical_lyapunov": True, "inactive": True},
            ra_enabled=ra_enabled,
            da_enabled=da_enabled,
            ra_executed=False,
            da_executed=False,
            ra_seed=None,
            da_seed=None,
        )

    def __call__(
        self, intents: list[LyapunovDecisionIntent],
    ) -> dict[str, RecoveryDecision]:
        if not intents:
            raise ValueError("a chronological slot requires at least one decision intent")
        if bool((self.config.get("evcar") or {}).get("enabled", False)):
            for _evcar_v17_intent in intents:
                evcar_v17_guard_intent(self.config, _evcar_v17_intent)  # V17 (point 2a)
        active_flags = {bool(intent.active) for intent in intents}
        if len(active_flags) != 1:
            raise RuntimeError("one physical event-time slot cannot mix active and inactive recovery gates")
        evcar_cfg = self.config.get("evcar") or {}
        boundaries = evcar_cfg.get("soc_boundaries") or (20.0, 40.0, 70.0)
        classes = {
            intent.event_id: soc_class_for_percent(intent.soc_percent, boundaries)
            for intent in intents
        }
        ra_enabled = bool((evcar_cfg.get("redistribution_control") or {}).get("enabled", True))
        da_enabled = bool((evcar_cfg.get("service_control") or {}).get("enabled", True))
        if not next(iter(active_flags)):
            return {
                intent.event_id: self._inactive(intent, classes[intent.event_id])
                for intent in intents
            }
        if not ra_enabled and not da_enabled:
            return {
                intent.event_id: RecoveryDecision(
                    controller_id="lyapunov_v2",
                    active=True,
                    soc_class=classes[intent.event_id],
                    service_tier="full",
                    target_district=None,
                    redistribution_probs=(1.0 / 6.0,) * 6,
                    service_probs=(1.0, 0.0, 0.0, 0.0),
                    queue_pressure=float(intent.queue_pressure),
                    grid_stress=float(intent.grid_stress),
                    service_district=int(intent.origin_district),
                    redistribution_trigger=redistribution_trigger(evcar_cfg),
                    service_alpha_continuous=1.0,
                    system_state={
                        "canonical_lyapunov": True,
                        "roles_disabled": True,
                    },
                    ra_enabled=False,
                    da_enabled=False,
                    ra_executed=False,
                    da_executed=False,
                    ra_seed=None,
                    da_seed=None,
                )
                for intent in intents
            }

        self.slot_sequence += 1
        slot = SlotKey(int(intents[0].day), int(self.slot_sequence))
        observations = {}
        samples = []
        for intent in sorted(intents, key=lambda row: row.event_id):
            obs = build_observations(
                soc_percent=float(intent.soc_percent),
                origin_district=int(intent.origin_district),
                reachable_districts=list(intent.candidate_districts or DISTRICTS),
                outage_districts=list(intent.outage_districts),
                per_district_state=(intent.system_state or {}).get("per_district_state") or {},
                time_since_outage_h=float((intent.system_state or {}).get("time_since_outage_h", 0.0)),
            )
            obs = _mask_observations(obs, str(evcar_cfg.get("observation_set") or "full"))
            if str(evcar_cfg.get("decision_mode") or "per_district") == "umbrella":
                obs = _umbrella_observations(obs)
            observations[intent.event_id] = obs
            samples.append(SlotSample(
                event_id=intent.event_id,
                slot=slot,
                origin_district=int(intent.origin_district),
                soc_class=classes[intent.event_id],
                per_district=obs.network.per_district,
                reachable_districts=tuple(int(d) for d in obs.network.reachable_districts),
                outage_districts=tuple(int(d) for d in intent.outage_districts),
            ))
        policy = self.coordinator.process_complete_slot(
            samples,
            ra_enabled=ra_enabled,
            da_enabled=da_enabled,
        )
        responses = {}
        for intent in intents:
            obs = observations[intent.event_id]
            feasible = sorted(
                ({int(d) for d in obs.network.reachable_districts} | {int(intent.origin_district)})
                - {int(d) for d in intent.outage_districts}
            )
            if not feasible:
                raise RuntimeError("canonical Lyapunov slot has no live reachable district")
            selected = int(policy.target_by_event[intent.event_id])
            if selected not in feasible:
                raise RuntimeError("canonical Lyapunov policy selected an infeasible destination")
            service_district = selected if ra_enabled else int(intent.origin_district)
            soc_class = classes[intent.event_id]
            alpha = (
                float(policy.alpha_by_district_class[service_district][soc_class])
                if da_enabled else 1.0
            )
            probabilities = [0.0] * 6
            if ra_enabled:
                probabilities[selected - 1] = 1.0
                target = selected
            else:
                probabilities = [1.0 / 6.0] * 6
                target = None
            district_policy = policy.alpha_by_district_class[service_district]
            responses[intent.event_id] = RecoveryDecision(
                controller_id="lyapunov_v2",
                active=True,
                soc_class=soc_class,
                service_tier=_service_tier(alpha),
                target_district=target,
                redistribution_probs=tuple(probabilities),
                service_probs=_service_probs(alpha),
                queue_pressure=float(intent.queue_pressure),
                grid_stress=float(intent.grid_stress),
                service_district=int(service_district),
                redistribution_trigger=redistribution_trigger(evcar_cfg),
                service_alpha_continuous=float(alpha),
                system_state={
                    "canonical_lyapunov": True,
                    "physical_slot": {
                        "day": int(intent.day),
                        "hour_in_day": float(intent.hour_in_day),
                    },
                    "control_slot_sequence": int(self.slot_sequence),
                    "alpha_by_district_class": policy.alpha_by_district_class,
                    "alpha_vector": [float(district_policy[name]) for name in SOC_CLASSES],
                    "queues_before": policy.queues_before,
                    "queues_after": policy.queues_after,
                    "sample_count": policy.sample_count,
                    "claim_boundary": "canonical_dpp_over_bounded_evcar_surrogate_model",
                },
                ra_enabled=ra_enabled,
                da_enabled=da_enabled,
                ra_executed=ra_enabled,
                da_executed=da_enabled,
                ra_seed=None,
                da_seed=None,
            )
        return responses


class MasterOwnedChronologicalScheduler:
    """Drive cooperative agent coroutines in global event-time order."""

    def __init__(
        self,
        decision_factory: Callable[[list[LyapunovDecisionIntent]], Mapping[str, object]],
        *,
        on_bin_closed: Callable[[int, int, Mapping[str, tuple[dict, ...]]], None] | None = None,
        bin_h: float = 0.5,
    ) -> None:
        self.decision_factory = decision_factory
        self.committed_time_keys: list[tuple[int, int]] = []
        self.on_bin_closed = on_bin_closed
        self.bin_h = float(bin_h)
        self._day: int | None = None
        self._next_bin = 0
        self._evidence: dict[str, list[dict]] = {
            "charging_events": [],
            "deferred_events": [],
            "stranded_events": [],
            "recovery_actions": [],
        }

    @staticmethod
    def _advance(coroutine, value_marker=False, value=None):
        try:
            yielded = coroutine.send(value) if value_marker else next(coroutine)
            return False, yielded
        except StopIteration as completed:
            return True, completed.value

    def _collect(self, value: ChronologicalActionResult) -> None:
        for key in self._evidence:
            self._evidence[key].extend(getattr(value, key))

    def _close_before(self, day: int, hour_in_day: float) -> None:
        if self._day is None:
            self._day = int(day)
        if int(day) != self._day:
            raise RuntimeError("one chronological scheduler instance may execute only one day")
        target = int(float(hour_in_day) // self.bin_h)
        while self._next_bin < target:
            if self.on_bin_closed is not None:
                self.on_bin_closed(
                    self._day,
                    self._next_bin,
                    {key: tuple(value) for key, value in self._evidence.items()},
                )
            self._next_bin += 1

    def _close_day(self) -> None:
        if self._day is None:
            return
        bins_per_day = int(round(24.0 / self.bin_h))
        while self._next_bin < bins_per_day:
            if self.on_bin_closed is not None:
                self.on_bin_closed(
                    self._day,
                    self._next_bin,
                    {key: tuple(value) for key, value in self._evidence.items()},
                )
            self._next_bin += 1

    def _accept_next(
        self,
        *,
        agent_id: int,
        coroutine,
        done: bool,
        value,
        earliest: tuple[int, int] | None,
        pending: dict[int, LyapunovTimeIntent],
        results: dict[int, dict],
    ) -> None:
        while not done and isinstance(value, ChronologicalActionResult):
            self._collect(value)
            done, value = self._advance(coroutine, True, None)
        if done:
            results[int(agent_id)] = value
        elif isinstance(value, LyapunovTimeIntent):
            if earliest is not None and value.time_key < earliest:
                raise RuntimeError("agent produced a nonmonotone physical event time")
            pending[int(agent_id)] = value
        else:
            raise RuntimeError("agent must finish, emit action evidence, or yield the next time intent")

    @staticmethod
    def _push_pending(
        heap: list[tuple[tuple[int, int], str, int]],
        intent: LyapunovTimeIntent,
    ) -> None:
        """Queue one exposed agent event using the legacy deterministic keys."""
        heappush(
            heap,
            (intent.time_key, str(intent.event_id), int(intent.agent_id)),
        )

    def run(self, coroutines: Mapping[int, object]) -> list[dict]:
        pending: dict[int, LyapunovTimeIntent] = {}
        event_heap: list[tuple[tuple[int, int], str, int]] = []
        results: dict[int, dict] = {}
        for agent_id in sorted(coroutines):
            done, value = self._advance(coroutines[agent_id])
            self._accept_next(
                agent_id=int(agent_id), coroutine=coroutines[agent_id], done=done,
                value=value, earliest=None, pending=pending, results=results,
            )
            intent = pending.get(int(agent_id))
            if intent is not None:
                self._push_pending(event_heap, intent)

        while event_heap:
            earliest, event_id, agent_id = heappop(event_heap)
            batch_entries = [(event_id, agent_id)]
            while event_heap and event_heap[0][0] == earliest:
                _time_key, same_time_event_id, same_time_agent_id = heappop(event_heap)
                batch_entries.append((same_time_event_id, same_time_agent_id))

            batch_ids = []
            for queued_event_id, queued_agent_id in batch_entries:
                intent = pending.get(queued_agent_id)
                if intent is None or intent.event_id != queued_event_id:
                    raise RuntimeError("chronological event heap diverged from pending intents")
                batch_ids.append(queued_agent_id)

            first = pending[batch_ids[0]]
            self._close_before(int(first.day), float(first.hour_in_day))
            decision_intents: list[LyapunovDecisionIntent] = []
            for agent_id in batch_ids:
                done, value = self._advance(coroutines[agent_id], True, None)
                if done or not isinstance(value, LyapunovDecisionIntent):
                    raise RuntimeError("released agent must yield LyapunovDecisionIntent before execution")
                if value.event_id != pending[agent_id].event_id:
                    raise RuntimeError("time and decision intents refer to different events")
                decision_intents.append(value)
            responses = dict(self.decision_factory(decision_intents))
            if set(responses) != {intent.event_id for intent in decision_intents}:
                raise RuntimeError("decision factory must return exactly one response per event")
            self.committed_time_keys.append(earliest)

            for agent_id in batch_ids:
                event_id = pending.pop(agent_id).event_id
                done, value = self._advance(coroutines[agent_id], True, responses[event_id])
                self._accept_next(
                    agent_id=int(agent_id), coroutine=coroutines[agent_id], done=done,
                    value=value, earliest=earliest, pending=pending, results=results,
                )
                intent = pending.get(int(agent_id))
                if intent is not None:
                    self._push_pending(event_heap, intent)
        if pending:
            raise RuntimeError("chronological event heap exhausted before pending intents")
        self._close_day()
        return [results[agent_id] for agent_id in sorted(results)]

    def run_worker_partitions(
        self, partitions: Iterable[Mapping[int, object]],
    ) -> list[dict]:
        """Merge prepared worker partitions before the central slot commit.

        Workers may prepare independent agent coroutines, but they never own
        queue state or execute a physical event. The master rejects duplicate
        agents, sorts the merged mapping, and then uses the same central path.
        """
        merged = {}
        for partition in partitions:
            for agent_id, coroutine in partition.items():
                if int(agent_id) in merged:
                    raise ValueError("duplicate agent across worker partitions")
                merged[int(agent_id)] = coroutine
        return self.run(merged)


def run_chronological_day(
    *, agents: list, day: int, day_type: str, graph, distance_lookup: dict,
    travel_time_lookup: dict, station_inventory_by_node: dict,
    node_queue_view: dict, station_queues: dict, station_end_times: dict,
    scenario_config: dict, seed: int, coordinator: OrderedSlotLyapunovDPP | None,
    on_bin_closed: Callable[[int, int, Mapping[str, tuple[dict, ...]]], None] | None = None,
) -> list[dict]:
    from evcn.simulation.agent_day import create_agent_day_coroutine

    coroutines = {}
    for agent in sorted(agents, key=lambda row: int(row.agent_id)):
        import numpy as np
        rng = np.random.default_rng(seed + day * 1_000_003 + int(agent.agent_id))
        coroutines[int(agent.agent_id)] = create_agent_day_coroutine(
            agent=agent,
            day=day,
            day_type=day_type,
            graph=graph,
            distance_lookup=distance_lookup,
            travel_time_lookup=travel_time_lookup,
            station_inventory_by_node=station_inventory_by_node,
            node_queue_view=node_queue_view,
            station_queues=station_queues,
            station_end_times=station_end_times,
            scenario_config=scenario_config,
            rng=rng,
        )
    if str((scenario_config.get("evcar") or {}).get("controller_id", "")) == "lyapunov_v2":
        if coordinator is None:
            raise RuntimeError("canonical Lyapunov chronological mode requires its coordinator")
        factory = CanonicalLyapunovDecisionFactory(scenario_config, coordinator)
    else:
        factory = GenericChronologicalDecisionFactory(scenario_config)
    bin_h = float((scenario_config.get("simulation") or {}).get("time_step_minutes", 30)) / 60.0
    return MasterOwnedChronologicalScheduler(
        factory, on_bin_closed=on_bin_closed, bin_h=bin_h
    ).run(coroutines)
