"""One-sided capacity-allocation auction controller for EVCAR.

Districts submit quantity/price offers for accepting charging demand. The RA
clears a one-sided uniform-price auction subject to reachability/outage
constraints. This is a synthetic operational allocation mechanism, not a
wholesale-energy market: every accepted share receives the marginal accepted
ask and the selected district's award limits the DA service fraction. An
emergency dispatch used when no offer clears is logged as a non-market
fallback and never described as a cleared trade.
"""

from __future__ import annotations

import numpy as np

from ..agents import (
    ALPHA_GRID,
    DISTRICTS,
    SOC_CLASSES,
    AgentObservations,
    DistrictAction,
    NetworkAction,
    NetworkObservation,
    POMDPController,
    POMDPDecision,
)
from .common import (
    SOC_URGENCY,
    feasible_districts,
    load_return_to_normal_thresholds,
    normal_envelope_score,
    return_to_normal_gaps,
    sample_from_probabilities,
    snap_alpha,
    snap_opening,
)


class AuctionClearingController(POMDPController):
    controller_id = "auction_clearing_v3"

    def __init__(self, cfg: dict | None = None) -> None:
        super().__init__(cfg)
        cfg = cfg or {}
        self.reserve_price = float(cfg.get("auction_reserve_price", 2.5))
        self.min_quantity = float(cfg.get("auction_min_quantity", 0.02))
        if not np.isfinite(self.reserve_price) or self.reserve_price < 0.0:
            raise ValueError("auction_reserve_price must be finite and non-negative")
        if not np.isfinite(self.min_quantity) or not 0.0 <= self.min_quantity <= 1.0:
            raise ValueError("auction_min_quantity must be finite and in [0, 1]")
        self.rng = np.random.default_rng(int(cfg.get("seed", 0)))
        self.thresholds = load_return_to_normal_thresholds(cfg)
        # V19D (section 135): the DA share is the base formula by class with scarcity, without the
        # market cap and without "0 where the market placed no allocation" (set by the bridge only with the switch)
        self.evcar_v19d_no_market_cap = bool(cfg.get("evcar_v19d_auction_no_market_cap", False))
        handoff = dict(cfg.get("ra_handoff") or {})
        self.ra_market = None
        if handoff:
            accepted = list(handoff.get("accepted_bids") or [])
            accepted_quantity = float(sum(
                float(row.get("allocation", 0.0)) for row in accepted
            ))
            unserved = float(max(0.0, 1.0 - accepted_quantity))
            self.ra_market = {
                "accepted": accepted,
                "fallback_used": bool(handoff.get("fallback_used", False)),
                "clearing_price": handoff.get("clearing_price"),
                "accepted_quantity": accepted_quantity,
                "unserved_market_demand": unserved,
                "conservation_error": float(abs(
                    accepted_quantity + unserved - 1.0
                )),
            }

    def _bid(self, dobs, soc_class: str | None = None) -> dict:
        targets = self.thresholds[int(dobs.district_id)]
        gaps = return_to_normal_gaps(dobs, targets)
        stress = normal_envelope_score(dobs, targets)
        outage_penalty = 5.0 if dobs.outage_active else 0.0
        scarcity = (
            stress
            + outage_penalty
            + 0.5 * max(0.0, dobs.queue_pressure)
        )
        # Quantity is a shadow capacity offer. It shrinks as district metrics
        # depart from their normal envelope; it is zero for outage districts.
        quantity = max(0.0, 1.0 - 0.65 * scarcity)
        if dobs.outage_active:
            quantity = 0.0
        urgency_adj = 0.20 * SOC_URGENCY.get(soc_class or "medium", 0.35)
        price = 0.25 + scarcity - urgency_adj
        return {
            "district": int(dobs.district_id),
            "quantity": float(max(0.0, quantity)),
            "price": float(max(0.0, price)),
            "scarcity": float(scarcity),
            "gaps": gaps,
            "targets": dict(targets),
        }

    def _clear_market(self, nobs) -> dict:
        live = feasible_districts(
            origin_district=nobs.origin_district,
            reachable_districts=nobs.reachable_districts,
            outage_districts=nobs.outage_districts,
        )
        if not live:
            # NetworkAction requires a real district.  Inventing a route here
            # would mislabel an impossible dispatch as an auction outcome.
            raise RuntimeError(
                "auction clearing requires at least one live reachable district"
            )
        bids = [self._bid(nobs.per_district[d], nobs.soc_class) for d in DISTRICTS]
        eligible = [
            bid for bid in bids
            if bid["district"] in live
            and bid["quantity"] >= self.min_quantity
            and bid["price"] <= self.reserve_price
        ]
        eligible.sort(key=lambda bid: (bid["price"], -bid["quantity"], bid["district"]))
        demand = 1.0
        accepted = []
        remaining = demand
        clearing_price = None
        fallback_used = False
        fallback_reason = None
        for bid in eligible:
            if remaining <= 1e-12:
                break
            allocation = min(float(bid["quantity"]), remaining)
            row = dict(bid)
            row["allocation"] = float(allocation)
            accepted.append(row)
            remaining -= allocation
            clearing_price = float(bid["price"])
        # Every accepted capacity offer settles at the marginal accepted ask.
        for row in accepted:
            row["settlement_price"] = clearing_price
        fallback_selected_district = None
        if not accepted:
            fallback = [bid for bid in bids if bid["district"] in live]
            fallback.sort(key=lambda bid: (bid["price"], -bid["quantity"], bid["district"]))
            if fallback:
                fallback_used = True
                fallback_reason = "no_eligible_bid"
                fallback_selected_district = int(fallback[0]["district"])
            else:
                fallback_reason = "no_live_district"
        weights = np.zeros(6, dtype=float)
        for row in accepted:
            weights[int(row["district"]) - 1] = max(0.0, float(row.get("allocation", 0.0)))
        if weights.sum() <= 1e-12:
            if fallback_selected_district is not None:
                weights[fallback_selected_district - 1] = 1.0
            else:
                for d in live:
                    weights[d - 1] = 1.0
        probs = weights / float(weights.sum())
        accepted_quantity = float(sum(row["allocation"] for row in accepted))
        conservation_error = float(abs(accepted_quantity + max(0.0, remaining) - demand))
        return {
            "bids": bids,
            "eligible_bid_count": int(len(eligible)),
            "accepted": accepted,
            "clearing_price": clearing_price,
            "accepted_quantity": accepted_quantity,
            "unserved_market_demand": float(max(0.0, remaining)),
            "conservation_error": conservation_error,
            "fallback_used": bool(fallback_used),
            "fallback_reason": fallback_reason,
            "fallback_selected_district": fallback_selected_district,
            "probabilities": tuple(float(x) for x in probs),
            "live": live,
        }

    def _alpha_from_local_market(
        self, dobs, soc_class: str, market: dict | None = None,
    ) -> tuple[float, dict]:
        bid = self._bid(dobs, soc_class)
        urgency = SOC_URGENCY.get(soc_class, 0.2)
        scarcity = float(bid["scarcity"])
        if soc_class == "critical":
            raw = max(0.8, 1.0 - 0.10 * scarcity)
        elif soc_class == "low":
            raw = 1.0 - 0.30 * scarcity
        elif soc_class == "medium":
            raw = 0.95 - 0.50 * scarcity
        else:
            raw = 0.85 - 0.75 * scarcity
        raw = max(0.0, min(1.0, raw + 0.15 * urgency))
        selected_allocation = None
        market_service_cap = None
        if market is not None and not market.get("fallback_used", False) and not self.evcar_v19d_no_market_cap:
            accepted = {
                int(row["district"]): float(row["allocation"])
                for row in market.get("accepted", [])
            }
            selected_allocation = accepted.get(int(dobs.district_id), 0.0)
            market_service_cap = float(market.get("accepted_quantity", 0.0))
            # Allocation shares already determine how frequently each district
            # is selected by the RA. Applying the selected share again as an
            # individual EV alpha cap would double-count the same allocation.
            raw = (
                min(raw, market_service_cap)
                if selected_allocation > 0.0
                else 0.0
            )
        extra = {"evcar_v19d_no_market_cap": True} if self.evcar_v19d_no_market_cap else {}
        return snap_alpha(raw), {
            **extra,
            "bid": bid,
            "alpha_raw": float(raw),
            "selected_district_allocation": selected_allocation,
            "market_service_cap": market_service_cap,
            "clearing_price": None if market is None else market.get("clearing_price"),
            "fallback_used": False if market is None else bool(market.get("fallback_used", False)),
        }

    def decide_DA(self, dobs, soc_class: str, market: dict | None = None) -> DistrictAction:
        if market is None:
            market = self.ra_market
        served, info = self._alpha_from_local_market(dobs, soc_class, market)
        alpha_vec = []
        class_info = {}
        for cls in SOC_CLASSES:
            a, row = self._alpha_from_local_market(dobs, cls, market)
            alpha_vec.append(float(a))
            class_info[cls] = row
        return DistrictAction(
            served_alpha=float(served),
            soc_class=soc_class,
            alpha_vector=tuple(float(a) for a in alpha_vec),
            trace={
                "alpha_raw": float(info["alpha_raw"]),
                "objective": {
                    "kind": "cleared_fraction_limited_alpha",
                    "terms": info["bid"],
                    "class_terms": class_info,
                },
                "solver": {
                    "type": "auction_clearing",
                    "status": "feasible",
                    "iters": 1,
                    "feasible": True,
                },
                "controller_state": {
                    "return_to_normal_targets": dict(self.thresholds[int(dobs.district_id)]),
                    "bid": info["bid"],
                },
            },
        )

    def district_openings(self, per_district: dict, lit: list[int], soc_class: str,
                          time_since_outage_h: float = 0.0) -> tuple[dict[int, float], dict]:
        """V19D (section 135): the opening of each lit district = the market's accepted quantity in
        that district, normalised across the lit districts (the largest = 1), snapped to the nearest 10 %. The market
        is this method's own uniform price clearing (_clear_market), cleared over all lit districts (the half hour
        opening is not tied to one car's reach). No offer clears: the method's logged fallback district (the cheapest
        live bid) gets 1 and the others 0, as the method dispatches."""
        live = tuple(sorted(int(d) for d in lit))
        if not live:
            return {}, {"accepted": {}, "fallback_used": False}
        nobs = NetworkObservation(
            soc_percent=50.0, soc_class=str(soc_class), origin_district=int(live[0]), reachable_districts=live,
            outage_districts=tuple(d for d in DISTRICTS if d not in live), per_district=per_district,
            time_since_outage_h=float(time_since_outage_h))
        market = self._clear_market(nobs)
        alloc = {int(row["district"]): float(row["allocation"]) for row in market["accepted"]}
        if market["fallback_used"] and market["fallback_selected_district"] is not None:
            alloc = {int(market["fallback_selected_district"]): 1.0}
        top = max((alloc.get(d, 0.0) for d in live), default=0.0)
        out = {}
        for d in live:
            raw = 1.0 if top <= 1e-12 else alloc.get(d, 0.0) / top
            out[d] = snap_opening(raw)
        return out, {"accepted": alloc, "fallback_used": bool(market["fallback_used"]),
                     "clearing_price": market["clearing_price"],
                     "bids": {int(b["district"]): {"quantity": float(b["quantity"]), "price": float(b["price"])}
                              for b in market["bids"] if int(b["district"]) in live}}

    def district_openings_proportional(self, per_district: dict, lit: list[int], soc_class: str,
                                       time_since_outage_h: float = 0.0,
                                       relative: dict | None = None) -> tuple[dict[int, float], dict]:
        """V19E (item 2): a PROPORTIONAL allocation instead of winner takes all. The lit districts
        bid with this method's own offer (_bid: quantity = 1 - 0.65 x scarcity, price = 0.25 + scarcity - urgency
        term); with ``relative`` the scarcity is the district NORMAL RELATIVE excess (evcar_v19.district_relative_stress:
        0 inside the district's normal) plus 0.5 x queue pressure, in place of the envelope score against the
        controller thresholds file (another scale). Every offer at or below the reserve price with at least the
        minimum quantity is accepted at one uniform clearing price (the highest accepted ask), and the market demand
        (1) is filled pro rata to the offered quantities (partial fills, never above an offer). Opening = the
        district's accepted share / the largest accepted share, snapped to the nearest 10 %. No eligible offer: every
        lit district gets opening 1 (no market signal; the RA's own reserve then decides), logged as fallback."""
        live = tuple(sorted(int(d) for d in lit))
        if not live:
            return {}, {"accepted": {}, "fallback_used": False}
        bids = {}
        for d in live:
            dobs = per_district[d]
            if relative is not None and d in relative:
                rel = relative[d]
                scarcity = float(rel.get("excess", 0.0)) + 0.5 * max(0.0, float(dobs.queue_pressure))
                quantity = max(0.0, 1.0 - 0.65 * scarcity)
                urgency_adj = 0.20 * SOC_URGENCY.get(soc_class or "medium", 0.35)
                price = max(0.0, 0.25 + scarcity - urgency_adj)
                bids[d] = {"district": d, "quantity": float(quantity), "price": float(price),
                           "scarcity": float(scarcity), "scarcity_source": "normal_relative"}
            else:
                b = self._bid(dobs, soc_class)
                bids[d] = {"district": d, "quantity": float(b["quantity"]), "price": float(b["price"]),
                           "scarcity": float(b["scarcity"]), "scarcity_source": "controller_thresholds"}
        eligible = [b for b in bids.values() if b["quantity"] >= self.min_quantity and b["price"] <= self.reserve_price]
        total_q = float(sum(b["quantity"] for b in eligible))
        demand = 1.0
        alloc = {}
        clearing_price = None
        if total_q > 1e-12:
            filled = min(demand, total_q)
            for b in eligible:
                alloc[int(b["district"])] = float(min(b["quantity"], filled * b["quantity"] / total_q))
            clearing_price = float(max(b["price"] for b in eligible))
        top = max((alloc.get(d, 0.0) for d in live), default=0.0)
        out = {}
        for d in live:
            raw = 1.0 if top <= 1e-12 else alloc.get(d, 0.0) / top
            out[d] = snap_opening(raw)
        return out, {"accepted": alloc, "fallback_used": bool(total_q <= 1e-12), "clearing_price": clearing_price,
                     "allocation_rule": "capacity_proportional_partial_fills_uniform_price",
                     "bids": {int(d): {"quantity": b["quantity"], "price": b["price"], "scarcity": b["scarcity"],
                                       "source": b["scarcity_source"]} for d, b in bids.items()}}

    def _network_action(self, market: dict) -> NetworkAction:
        target, draw = sample_from_probabilities(market["probabilities"], self.rng)
        scores = [
            None if bid["district"] not in market["live"] else float(bid["price"])
            for bid in market["bids"]
        ]
        return NetworkAction(
            target_district=int(target),
            probabilities=tuple(float(x) for x in market["probabilities"]),
            trace={
                "rng_draw_u01": float(draw),
                "probabilities_raw": tuple(float(x) for x in market["probabilities"]),
                "objective": {
                    "kind": "uniform_price_capacity_auction",
                    "ra_scores": scores,
                    "terms": {
                        "clearing_price": market["clearing_price"],
                        "accepted_quantity": market["accepted_quantity"],
                        "unserved_market_demand": market["unserved_market_demand"],
                        "conservation_error": market["conservation_error"],
                    },
                },
                "solver": {
                    "type": "auction_clearing",
                    "status": (
                        "handled_fallback"
                        if market["fallback_used"]
                        else ("feasible" if market["accepted"] else "infeasible_no_live")
                    ),
                    "iters": 1,
                    "feasible": bool(
                        market["accepted"]
                        and not market["fallback_used"]
                        and market["unserved_market_demand"] <= 1e-12
                    ),
                },
                "controller_state": {
                    "bids": market["bids"],
                    "accepted_bids": market["accepted"],
                    "eligible_bid_count": market["eligible_bid_count"],
                    "fallback_used": market["fallback_used"],
                    "fallback_reason": market["fallback_reason"],
                    "fallback_selected_district": market["fallback_selected_district"],
                    "reachable_live": market["live"],
                    "reserve_price": self.reserve_price,
                    "min_quantity": self.min_quantity,
                },
            },
        )

    def decide_RA(self, nobs) -> NetworkAction:
        return self._network_action(self._clear_market(nobs))

    def decide(self, obs: AgentObservations, soc_class: str) -> POMDPDecision:
        market = self._clear_market(obs.network)
        network = self._network_action(market)
        service_obs = obs.network.per_district[int(network.target_district)]
        district = self.decide_DA(service_obs, soc_class, market)
        trace = {
            "ra": network.trace,
            "da": district.trace,
            "solver": network.trace.get("solver", {}),
            "objective": {
                "kind": "auction_clearing",
                "ra_scores": network.trace.get("objective", {}).get("ra_scores"),
                "terms": network.trace.get("objective", {}).get("terms"),
            },
            "controller_state": {
                "market": network.trace.get("controller_state", {}),
                "da": district.trace.get("controller_state", {}),
            },
            "rng_draw_u01": network.trace.get("rng_draw_u01"),
        }
        return POMDPDecision(
            controller_id=self.controller_id,
            active=True,
            network=network,
            district=district,
            trace=trace,
        )
