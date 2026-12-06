"""Auction / market coordination controller (§5.2 item 5 and D8 in the
optimisation analysis report).

Archetype: decentralised market coordination. Each district acts as a seller
that bids a price for accepting incoming demand; the RA is the auctioneer
that clears the market and routes the requesting EV to the lowest-price
(highest-supply) district. The DA's alpha is then driven by the local
clearing price: a high clearing price means demand outstrips supply, so the
DA rations service.

This is the mechanism-design archetype that none of the other six v2
controllers cover. Decisions emerge from independent district bids, not
from a central optimisation or a learned policy.

Literature anchors:
- Vandael et al. 2013 (market-based coordination of EV charging)
- Bahrami & Sheikhi 2016 (peer-to-peer charging market)
- Liu et al. 2018 (double-auction for EV demand response)
"""
from __future__ import annotations

import numpy as np

from .agents import (
    ALPHA_GRID, DISTRICTS, SOC_CLASSES,
    DistrictAction, DistrictObservation,
    NetworkAction, NetworkObservation, POMDPController,
)


def _bid_price(dobs: DistrictObservation) -> float:
    """Local clearing price = local stress signal.

    The price is the marginal cost of accepting one more session given current
    queue length, grid stress, and outage status. Higher price = less capacity.
    """
    queue_term = 1.0 * dobs.queue_pressure
    grid_term = 0.7 * (max(0.0, dobs.utilization_factor - 1.0)
                       + max(0.0, dobs.line_loading - 1.0))
    voltage_term = 0.3 * max(0.0, dobs.voltage_deviation - 0.02)
    rconn_term = 0.5 * max(0.0, 0.95 - dobs.r_conn)
    outage_term = 5.0 if dobs.outage_active else 0.0
    return float(queue_term + grid_term + voltage_term + rconn_term + outage_term)


def _alpha_from_price(price: float, soc_class: str) -> float:
    """Map local clearing price to alpha. Higher price -> stronger rationing.

    Critical SoC is exempted (always full to honour the safety floor).
    """
    if soc_class == "critical":
        return 1.0
    # Sigmoid-like mapping: alpha = 1 - logistic(price - threshold).
    if soc_class == "low":
        base = 1.0 - 1.0 / (1.0 + np.exp(-(price - 1.2)))
    elif soc_class == "medium":
        base = 0.9 - 1.0 / (1.0 + np.exp(-(price - 0.7)))
    else:  # high
        base = 0.7 - 1.0 / (1.0 + np.exp(-(price - 0.3)))
    return float(max(0.0, min(1.0, base)))


class AuctionMarketController(POMDPController):
    controller_id = "auction_market_v2"

    def __init__(self, cfg: dict | None = None) -> None:
        super().__init__(cfg)
        self.rng = np.random.default_rng(int((cfg or {}).get("seed", 0)))
        self.temperature = float((cfg or {}).get("auction_temperature", 1.5))

    def decide_DA(self, dobs: DistrictObservation, soc_class: str) -> DistrictAction:
        price = _bid_price(dobs)
        served = _alpha_from_price(price, soc_class)
        served = float(min(ALPHA_GRID, key=lambda a: abs(a - served)))
        alpha_vec = tuple(
            float(min(ALPHA_GRID, key=lambda a: abs(a - _alpha_from_price(price, c))))
            for c in SOC_CLASSES
        )
        return DistrictAction(
            served_alpha=served,
            soc_class=soc_class,
            alpha_vector=alpha_vec,
        )

    def decide_RA(self, nobs: NetworkObservation) -> NetworkAction:
        # Districts bid; the auctioneer clears the market by sampling proportional
        # to inverse-price (cheaper district more likely to be chosen). Outage
        # districts are excluded. Reachable-district mask is honoured.
        prices = np.full(6, np.inf)
        for d in DISTRICTS:
            if d in nobs.outage_districts:
                continue
            if d not in nobs.reachable_districts and d != nobs.origin_district:
                continue
            prices[d - 1] = _bid_price(nobs.per_district[d])
        finite = np.isfinite(prices)
        if not finite.any():
            return NetworkAction(target_district=int(nobs.origin_district),
                                 probabilities=(0,) * 6)
        weights = np.zeros(6)
        min_p = prices[finite].min()
        for i in range(6):
            if finite[i]:
                weights[i] = np.exp(-self.temperature * (prices[i] - min_p))
        probs = weights / weights.sum()
        target = int(self.rng.choice(DISTRICTS, p=probs))
        return NetworkAction(
            target_district=target,
            probabilities=tuple(float(x) for x in probs),
        )
