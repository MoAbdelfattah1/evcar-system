"""Data-gated public-point eligibility.

No connector or operator restriction is inferred from power, operator name or
vehicle model.  Missing station eligibility fields therefore preserve the
established universal-access reference.  When verified fields are supplied,
the filter is deterministic and applies before station choice.
"""
from __future__ import annotations

import math
import re


def _missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or not str(value).strip()


def _tokens(value) -> set[str]:
    if _missing(value):
        return set()
    raw = re.split(r"[;,|]", str(value))
    out = set()
    aliases = {
        "ccscombo2": "ccs2",
        "ccs2": "ccs2",
        "dcfahrzeugkupplungtypcombo2ccs": "ccs2",
        "dcfahrzeugkupplungcombo2ccs": "ccs2",
        "combinedchargingsystem2": "ccs2",
        "iec62196type2": "type2",
        "typ2": "type2",
        "type2": "type2",
        "actyp2steckdose": "type2",
        "actyp2fahrzeugkupplung": "type2",
        "chademo": "chademo",
        "dcchademo": "chademo",
        "acschuko": "schuko",
    }
    for item in raw:
        token = re.sub(r"[^a-z0-9]+", "", item.strip().lower())
        if token:
            out.add(aliases.get(token, token))
    return out


def eligibility_reason(agent, station: dict) -> str | None:
    """Return None when eligible, otherwise the exact data-backed reason."""
    station_connectors = _tokens(station.get("connector_types", station.get("connectors")))
    if station_connectors:
        vehicle_connectors = _tokens(getattr(agent, "connector_ac", None)) | _tokens(
            getattr(agent, "connector_dc", None)
        )
        if not vehicle_connectors or not station_connectors.intersection(vehicle_connectors):
            return "connector_incompatible"

    accepted = _tokens(station.get("accepted_memberships"))
    ad_hoc = station.get("ad_hoc_access")
    restricted = bool(accepted)
    if not _missing(ad_hoc):
        token = str(ad_hoc).strip().lower()
        if token in {"true", "1", "yes"}:
            restricted = False
        elif token in {"false", "0", "no"}:
            restricted = True
        else:
            raise ValueError(f"station ad_hoc_access is not boolean: {ad_hoc!r}")
    if restricted:
        memberships = _tokens(getattr(agent, "charging_memberships", None))
        if not accepted or not memberships.intersection(accepted):
            return "membership_required"
    return None


def station_is_eligible(agent, station: dict) -> bool:
    return eligibility_reason(agent, station) is None
