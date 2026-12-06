from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from evcn.agents.population_schema import canonical_occupation, parse_bool

@dataclass
class EVAgentState:
    agent_id: int
    occupation: str
    vehicle_class: str
    vehicle_model: str
    soc_floor_percent: float
    battery_capacity_kwh: float
    energy_consumption_kwh_100km: float
    max_charge_power_dc_kw: float
    max_charge_power_ac_kw: float
    home_node: int
    home_district: int
    work_node: int | None
    work_district: int | None
    shop_node: int
    shop_district: int
    has_home_charging: bool
    has_work_charging: bool
    current_soc_percent: float
    home_charging_trigger_soc_percent: float = 70.0
    # Optional finite shared-private-site data.  Missing values preserve the
    # established dedicated/private-access abstraction exactly; populated
    # values make residents/employees compete for the declared site ports.
    home_site_id: str | None = None
    home_site_ports: int | None = None
    # H2 experimental input: aggregate AC import available to every active
    # connector at this home site.  The runtime max-min shares this budget;
    # it is deliberately distinct from the physical connector count above.
    home_site_power_kw: float | None = None
    work_site_id: str | None = None
    work_site_ports: int | None = None
    connector_ac: str | None = None
    connector_dc: str | None = None
    charging_memberships: str | None = None
    # Berlin substrate: real per-agent activity coordinates (EPSG:25832).
    # When two activities collapse to the same district node, agent_day uses
    # Euclidean(home/work/shop_x/y) × 1.3 as the intra-PGR distance.
    home_x: float | None = None
    home_y: float | None = None
    work_x: float | None = None
    work_y: float | None = None
    shop_x: float | None = None
    shop_y: float | None = None
    h_x:    float | None = None     # alias for "H" label lookup
    h_y:    float | None = None
    w_x:    float | None = None     # alias for "W"
    w_y:    float | None = None
    o_x:    float | None = None     # alias for "O"
    o_y:    float | None = None
    daily_plan: list[dict] | None = None
    # gridfix24 (vehicles): public DC sessions follow the model's DC curve (evcn.charging.dc_curves). False only when the
    # run overrides every car's DC power (charging_policy.legacy_uniform_charge_power_kw, s00_tang): then the uniform power
    # is held flat (min(usable charger power, that power)), as before, because the curve belongs to the model, not to it.
    dc_curve: bool = True

    @classmethod
    def from_record(
        cls,
        row: pd.Series,
        legacy_uniform_battery_kwh: float | None = None,
        legacy_uniform_dc_power_kw: float | None = None,
        strict: bool = True,
    ) -> "EVAgentState":
        # gridfix8 (check S31): strict booleans (true/false/1/0; the string "False" is False, not truthy) and canonical
        # occupation labels (aliases full_time / part_time mapped; unknown labels refused). strict=False is the dev44 to
        # gridfix7 rule (Python truthiness, label as written), used under the legacy switch population_unvalidated_truthiness.
        _bool = parse_bool if strict else bool
        _occ = canonical_occupation if strict else str
        work_node = None if pd.isna(row["work_node"]) else int(row["work_node"])
        work_district = None if pd.isna(row["work_district"]) else int(row["work_district"])
        battery_capacity_kwh = (
            float(legacy_uniform_battery_kwh)
            if legacy_uniform_battery_kwh is not None
            else float(row["battery_capacity_kwh"])
        )
        max_charge_power_dc_kw = (
            float(legacy_uniform_dc_power_kw)
            if legacy_uniform_dc_power_kw is not None
            else float(row["max_charge_power_dc_kw"])
        )
        trigger = 70.0
        if "home_charging_trigger_soc_percent" in row and not pd.isna(row["home_charging_trigger_soc_percent"]):
            trigger = float(row["home_charging_trigger_soc_percent"])
        # Optional per-activity coords (Berlin substrate). Default to None when
        # the population CSV is the legacy 6-district one without these columns.
        def _opt(name):
            if name not in row.index:
                return None
            v = row[name]
            return None if pd.isna(v) else float(v)
        def _opt_text(name):
            if name not in row.index or pd.isna(row[name]):
                return None
            text = str(row[name]).strip()
            return text or None
        def _opt_int(name):
            if name not in row.index or pd.isna(row[name]):
                return None
            return int(row[name])
        home_x, home_y = _opt("home_x"), _opt("home_y")
        work_x, work_y = _opt("work_x"), _opt("work_y")
        shop_x, shop_y = _opt("shop_x"), _opt("shop_y")
        # If shop coords missing, fall back to home (so HO-OH on intra-PGR
        # uses home Euclidean → 0 km — but most shop_districts are sampled to
        # different commercial PGRs anyway, so the OD lookup fires).
        if shop_x is None: shop_x = home_x
        if shop_y is None: shop_y = home_y
        daily_plan = None
        if "daily_plan_json" in row.index and not pd.isna(row["daily_plan_json"]):
            try:
                parsed = json.loads(str(row["daily_plan_json"]))
                if isinstance(parsed, list) and len(parsed) >= 2:
                    daily_plan = parsed
            except json.JSONDecodeError:
                daily_plan = None
        return cls(
            agent_id=int(row["agent_id"]),
            occupation=_occ(row["occupation"]),
            vehicle_class=str(row["vehicle_class"]),
            vehicle_model=str(row["vehicle_model"]),
            soc_floor_percent=float(row["soc_floor_percent"]),
            battery_capacity_kwh=battery_capacity_kwh,
            energy_consumption_kwh_100km=float(row["energy_consumption_kwh_100km"]),
            max_charge_power_dc_kw=max_charge_power_dc_kw,
            max_charge_power_ac_kw=float(row["max_charge_power_ac_kw"]),
            home_node=int(row["home_node"]),
            home_district=int(row["home_district"]),
            work_node=work_node,
            work_district=work_district,
            shop_node=int(row["shop_node"]),
            shop_district=int(row["shop_district"]),
            has_home_charging=_bool(row["has_home_charging"]),
            has_work_charging=_bool(row["has_work_charging"]),
            current_soc_percent=float(row["initial_soc"]),
            home_charging_trigger_soc_percent=float(trigger),
            home_site_id=_opt_text("home_site_id"),
            home_site_ports=_opt_int("home_site_ports"),
            home_site_power_kw=_opt("home_site_power_kw"),
            work_site_id=_opt_text("work_site_id"),
            work_site_ports=_opt_int("work_site_ports"),
            connector_ac=_opt_text("connector_ac"),
            connector_dc=_opt_text("connector_dc"),
            charging_memberships=_opt_text("charging_memberships"),
            home_x=home_x, home_y=home_y,
            work_x=work_x, work_y=work_y,
            shop_x=shop_x, shop_y=shop_y,
            h_x=home_x, h_y=home_y,
            w_x=work_x, w_y=work_y,
            o_x=shop_x, o_y=shop_y,
            daily_plan=daily_plan,
            dc_curve=legacy_uniform_dc_power_kw is None,  # gridfix24 (vehicles)
        )

    def node_for_label(self, label: str) -> int:
        if label == "H":
            return self.home_node
        if label == "W":
            if self.work_node is None:
                raise ValueError(f"Agent {self.agent_id} has no work node for a work-labelled trip.")
            return int(self.work_node)
        if label == "O":
            return self.shop_node
        raise ValueError(f"Unknown location label: {label}")

    def district_for_label(self, label: str) -> int:
        if label == "H":
            return self.home_district
        if label == "W":
            if self.work_district is None:
                raise ValueError(f"Agent {self.agent_id} has no work district for a work-labelled trip.")
            return int(self.work_district)
        if label == "O":
            return self.shop_district
        raise ValueError(f"Unknown location label: {label}")
