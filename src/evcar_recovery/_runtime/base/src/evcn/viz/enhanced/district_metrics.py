"""District-wise exported measures, preserving unavailable archived fields."""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np
import pandas as pd
from fastapi import HTTPException



def _bus_map(run_path, cfg, case, voltages):
    if case != 'berlin':
        return {str(x): x for x in range(1, 7)}, 'RBTS exported bus IDs.'
    from evcn.config import project_root
    engine = project_root()
    configured = Path(cfg.get('power', {}).get('berlin_grid_json', 'data/berlin/berlin_grid.json'))
    grid_path = configured if configured.is_absolute() else engine / configured
    if not grid_path.is_file():
        grid_path = engine / 'data/berlin/berlin_grid.json'
    grid = json.loads(grid_path.read_text())['_object']
    buses = json.loads(grid['bus']['_object'])
    names = {int(i): row[buses['columns'].index('name')] for i, row in zip(buses['index'], buses['data'])}
    ids = set(int(x) for x in voltages.bus_id.unique())
    native = set(names)
    if ids == native:
        offset = 0
    elif ids == {x + 1 for x in native}:
        offset = 1
    else:
        return {}, 'Bus numbering does not match the supplied grid; absolute district voltage is withheld.'
    year = str(cfg.get('access_year', 'today'))
    cache = engine / 'data' / ('network_cache_berlin_bnetza' + {'today':'','2030':'_SENATE_2030_full','2040':'_SENATE_2040_full'}.get(year,''))
    centers = pd.read_csv(cache / 'district_centers.csv')
    crosswalk = {str(int(row.pgr_id_external)).zfill(4): int(row.district_id) for row in centers.itertuples()}
    result = {str(bus + offset): crosswalk[name.rsplit('_', 1)[-1]] for bus, name in names.items() if name.startswith('LV_PGR_') and name.rsplit('_', 1)[-1] in crosswalk}
    return result, f'LV_PGR names matched to planning areas; recorded bus numbering uses offset {offset} from the grid index.'

@lru_cache(maxsize=8)
def _load(path, stamp):
    p = Path(path)
    m = pd.read_csv(p / 'aggregated_metrics.csv')
    cfg = json.loads((p / 'config_snapshot.json').read_text())
    case = 'berlin' if cfg.get('network', {}).get('source') == 'berlin' else 'rbts'
    sources = {'request_outcomes': ('Public requests are grouped by actual site-arrival time. Positive delivered battery energy counts as connected, including later interrupted or incomplete top-ups. Zero-delivery requests still pending at the horizon are censored and excluded from the counted denominator; censored and total requests remain exported. These outcome summaries are retrospective.' if 'request_outcome_basis' in m and 'public_site_requests_at_recording_horizon_v1' in set(m.request_outcome_basis.dropna()) else 'Historical recording: the original counted-request inclusion rule is preserved. The dashboard does not retrofit the new all-public-request/censoring rule to these outputs.'), 'service_estimator': 'Historical service-rate estimator; exact station-history provenance is shown where available.', 'uf': 'Exported district utilisation factor (station history unavailable).',
               'voltage': 'Absolute bus-voltage records unavailable.',
               'waiting': 'Public physical queue delay, public access-plus-queue time, and private managed scheduling delay are separate measures.'}
    m['energized'] = pd.Series(pd.NA, index=m.index, dtype='boolean')
    m['observed_vm'] = np.nan
    if (p / 'bus_voltages.csv').is_file():
        v = pd.read_csv(p / 'bus_voltages.csv')
        bus_map, bus_note = _bus_map(p, cfg, case, v)
        v['district_id'] = v.bus_id.map(lambda b: bus_map.get(str(int(b))))
        v = v.dropna(subset=['district_id'])
        v['energized'] = v.vm_pu > 1e-9
        observed = v.groupby(['day', 'time_bin', 'district_id']).agg(energized=('energized', 'all'), observed_vm=('vm_pu', 'min')).reset_index()
        m = m.drop(columns=['energized', 'observed_vm']).merge(observed, on=['day', 'time_bin', 'district_id'], how='left')
        sources['voltage'] = 'Minimum recorded bus voltage within the district; disconnected buses remain distinct from voltage stress. ' + bus_note
    m['utilisation'] = pd.to_numeric(m['uf'], errors='coerce')
    if (p / 'station_queue_history.csv').is_file():
        q = pd.read_csv(p / 'station_queue_history.csv')
        q['capacity'] = q.num_chargers * q.service_rate_per_h
        if 'service_estimator' in q and 'request_time_parking_limited_v1' in set(q.service_estimator.dropna()):
            sources['service_estimator'] = 'Chronological-run service rates use requested charging durations limited by the known parking window. Bins with no arrivals use preceding requests; before the first positive request, the recorded initial-duration assumption applies. Future session completion does not determine earlier rates.'
        qg = q.groupby(['day', 'time_bin', 'district_id']).agg(arrival=('arrival_rate_per_h', 'sum'), capacity=('capacity', 'sum')).reset_index()
        qg['utilisation'] = np.where(qg.capacity > 0, qg.arrival / qg.capacity, np.where(qg.arrival > 0, np.inf, 0.))
        m = m.drop(columns=['utilisation']).merge(qg[['day', 'time_bin', 'district_id', 'utilisation']], on=['day', 'time_bin', 'district_id'], how='left')
        sources['uf'] = 'Sum of station arrival rates divided by sum of station port/service capacities.'
    total_available = False
    m['queue_min'] = np.nan
    m['total_min'] = np.nan
    m['public_queue_min'] = np.nan
    m['public_total_min'] = np.nan
    m['private_schedule_min'] = np.nan
    if (p / 'charging_events.csv').is_file():
        e = pd.read_csv(p / 'charging_events.csv', low_memory=False)
        e = e[pd.to_numeric(e.energy_kwh, errors='coerce') > 1e-9].copy()
        dt = float(cfg.get('simulation', {}).get('time_step_minutes', 30)) / 60
        absolute = (e.day - 1) * 24 + pd.to_numeric(e.start_time_h, errors='coerce')
        e['day'] = np.floor(absolute / 24).astype('Int64') + 1
        e['time_bin'] = np.floor((absolute % 24) / dt).astype('Int64')
        e['queue_min'] = pd.to_numeric(e.queue_wait_h, errors='coerce') * 60
        e['private_schedule_min'] = pd.to_numeric(
            e.get('private_scheduling_delay_h', pd.Series(0.0, index=e.index)), errors='coerce'
        ).fillna(0.0) * 60
        total_available = 'reroute_travel_time_h' in e.columns
        e['total_min'] = e.queue_min + pd.to_numeric(e['reroute_travel_time_h'], errors='coerce') * 60 if total_available else np.nan
        eg = e.groupby(['day', 'time_bin', 'district_id']).agg(queue_min=('queue_min', 'mean'), total_min=('total_min', 'mean')).reset_index()
        m = m.drop(columns=['queue_min', 'total_min']).merge(eg, on=['day', 'time_bin', 'district_id'], how='left')
        public = e[(e.location_kind == 'public') & e.station_id.notna()]
        pg = public.groupby(['day','time_bin','district_id']).agg(public_queue_min=('queue_min','mean'),public_total_min=('total_min','mean')).reset_index()
        m = m.drop(columns=['public_queue_min','public_total_min']).merge(pg,on=['day','time_bin','district_id'],how='left')
        private = e[e.location_kind.astype(str).isin(['home', 'work'])]
        private_g = private.groupby(['day','time_bin','district_id']).agg(
            private_schedule_min=('private_schedule_min', 'mean')
        ).reset_index()
        m = m.drop(columns=['private_schedule_min']).merge(
            private_g, on=['day', 'time_bin', 'district_id'], how='left'
        )
        if total_available:
            sources['waiting'] = ('Public access-plus-queue is request-to-public-service start: the initial access drive '
                                  'plus physical queueing. It is not labelled rerouting. Private managed scheduling '
                                  'is exported separately and is not driver waiting.')
    m['reliability'] = np.where(m.charging_attempts_evt > 0, m.charging_served_evt / m.charging_attempts_evt, 1.)
    return m, cfg, case, sources, total_available


def metrics(engine, scope, day=0, district=0):
    base = (Path(engine) / 'data/results').resolve()
    p = (base / scope).resolve()
    if not p.is_relative_to(base) or not (p / 'aggregated_metrics.csv').is_file():
        raise HTTPException(404, 'Select a completed results folder')
    names = ['aggregated_metrics.csv','charging_events.csv','station_queue_history.csv','bus_voltages.csv','config_snapshot.json']
    stamp = tuple((p/name).stat().st_mtime_ns if (p/name).exists() else 0 for name in names)
    m, cfg, case, sources, total_available = _load(str(p), stamp)
    days = sorted(int(x) for x in m.day.unique())
    warmup = int(cfg.get('simulation', {}).get('warmup_days', 0))
    day = day or next((d for d in days if d > warmup), days[0])
    if day not in days:
        raise HTTPException(400, 'Selected day is not present in this recording')
    ds = sorted(int(x) for x in m.district_id.unique())
    m = m[m.day == day]
    if district:
        m = m[m.district_id == district]
    curves = []
    for d, g in m.groupby('district_id'):
        g = g.sort_values('hour_of_day')
        ac = (g.power_flow_mode == 'ac') & (g.base_power_flow_mode == 'ac')
        energized = g.energized.astype('boolean').fillna(True).astype(bool)
        nvd_valid = ac & energized
        for flag in ['nvd_delta_valid', 'nvd_valid']:
            if flag in g:
                nvd_valid &= g[flag].fillna(False).astype(bool)
        tlr_valid = ac & energized & g.get('tlr_valid', pd.Series(True, index=g.index)).fillna(False).astype(bool)
        curves.append({'district': int(d), 'hour': g.hour_of_day.tolist(), 'load': g.ev_load_mw.tolist(),
                       'uf': g.utilisation.tolist(), 'rconn': g.reliability.tolist(),
                       'rconn_observed': g.reliability.where(g.charging_attempts_evt > 0).tolist(),
                       'attempts': g.charging_attempts_evt.tolist(), 'served': g.charging_served_evt.tolist(),
                       'censored': g.get('public_requests_censored_evt', pd.Series(np.nan, index=g.index)).tolist(),
                       'requests_total': g.get('public_requests_total_evt', pd.Series(np.nan, index=g.index)).tolist(),
                       'rconn_capacity': g.r_conn_erlang_b.tolist(), 'waiting': g.total_min.tolist(),
                       'queue': g.queue_min.tolist(), 'queue_public': g.public_queue_min.tolist(),
                       'total_public': g.public_total_min.tolist(), 'public_access_queue': g.public_total_min.tolist(),
                       'private_schedule': g.private_schedule_min.tolist(), 'nvd': g.nvd_delta.where(nvd_valid).tolist(),
                       'vm': g.observed_vm.where(ac).tolist(), 'tlr': g.tlr.where(tlr_valid).tolist(),
                       'energized_fraction': g.get('energized_fraction', pd.Series(np.nan, index=g.index)).tolist(),
                       'disconnected': g.hour_of_day.where(g.energized == False).dropna().tolist()})
    out = {'case': case, 'days': days, 'day': day, 'districts': ds, 'curves': curves,
           'availability': {'total_waiting': total_available}, 'sources': sources,
           'config': {'seed': cfg.get('seed'), 'sample': cfg.get('population_sample_size'),
                      'warmup_days': warmup, 'time_step_minutes': cfg.get('simulation', {}).get('time_step_minutes', 30),
                      'scenario': cfg.get('scenario_id'), 'controls': cfg.get('grid_reactive'), 'outage': cfg.get('outage')},
           'notes': ['Each line is one district. Selecting one district filters all curves.',
                     'Connection reliability defaults to successful public connection attempts divided by all recorded public attempts: charging_served_evt / charging_attempts_evt, with raw empty-bin ratios stored as one by convention. The chart shows gaps when no counted requests exist; exported raw ratios and counts retain the convention. This follows the canonical simulator method definition. The separately selectable capacity-based estimate uses the unchanged r_conn_erlang_b output; sparse samples and short windows can make that estimate low even when the success share is high. Historical figure pipelines used both definitions, so they must not be treated as interchangeable.',
                     'Capacity estimate at a station: 1 − B(c, λ/μ), where c is its port count and λ and μ are hourly arrival and per-port service rates. The current engine weights district station values by arrival rate (by port count when there are no arrivals); the dashboard reads each recording’s exported district field.',
                     'Public queue waiting is station arrival to service start for successful positive-energy PUBLIC sessions. Public access-plus-queue is request to service start. Private home/work managed scheduling delay is a separate coordination measure while the car is parked; it is not driver waiting. Sessions are grouped by actual calendar service-start bin.',
                     sources['request_outcomes'], sources['service_estimator'], sources['uf'], sources['waiting'], sources['voltage'],
                     'Nodal voltage deviation is the absolute change in voltage magnitude divided by the matched no-EV baseline magnitude: abs(abs(V) − abs(V_noEV)) / abs(V_noEV). The baseline uses the same grid topology and operating interval with EV demand removed. It is a fraction of baseline voltage, not deviation from nominal 1 p.u. Invalid or non-AC rows are omitted; new interval-mode bins that are partly disconnected are omitted from voltage/thermal stress curves while their supply fraction remains available; where bus records exist, disconnected districts are omitted from voltage-stress and thermal-loading curves.']}
    return json.loads(json.dumps(out, default=str).replace('NaN', 'null').replace('Infinity', 'null'))
