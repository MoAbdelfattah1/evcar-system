"""Time-bound positions from saved simulation routes and activity/service records.

No route is generated here. When a route was not saved, driving positions remain
unavailable. Between recorded route nodes the display interpolates model time.
"""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import json
import math
import numpy as np
import pandas as pd
from pyproj import Transformer


def _finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


@lru_cache(maxsize=24)
def _table(path, stamp):
    try:
        frame = pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    if 'absolute_start_h' not in frame:
        frame['absolute_start_h'] = (frame.day - 1) * 24 + frame.start_time_h
        frame['absolute_end_h'] = (frame.day - 1) * 24 + frame.end_time_h
    return frame


@lru_cache(maxsize=8)
def _routes(path, stamp):
    routes = {}
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                route = json.loads(line)
                routes[str(route['route_id'])] = route
    return routes


def active_rows(path, now):
    if not path.is_file():
        return pd.DataFrame()
    frame = _table(str(path), path.stat().st_mtime_ns)
    if frame.empty:
        return frame
    return frame[(frame.absolute_start_h <= now) & (frame.absolute_end_h > now)]


def interpolate(route, elapsed_fraction):
    """Interpolate only a saved route, weighted by saved segment travel times."""
    points = np.asarray(route.get('coordinates', []), dtype=float)
    if points.ndim != 2 or points.shape[1] < 2 or len(points) < 2 or not np.isfinite(points).all():
        return None
    durations = route.get('segment_travel_time_h', [])
    if isinstance(durations, list) and len(durations) == len(points) - 1 and all(_finite(x) and x >= 0 for x in durations) and sum(durations) > 0:
        weights = np.asarray(durations, dtype=float)
        method = 'Saved route; interpolation weighted by simulated segment travel times.'
    else:
        # This is an explicit display reconstruction, never a claim of recorded
        # per-second positions. The saved total trip interval is authoritative.
        weights = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
        method = 'Saved route; distance-weighted display interpolation within the recorded trip interval (segment times unavailable).'
    if weights.sum() <= 0:
        return points[0, :2].tolist(), method
    target = min(max(float(elapsed_fraction), 0.), 1.) * weights.sum()
    cumulative = np.cumsum(weights)
    index = min(int(np.searchsorted(cumulative, target, side='right')), len(weights) - 1)
    previous = cumulative[index - 1] if index else 0.
    ratio = (target - previous) / weights[index] if weights[index] else 0.
    point = points[index, :2] + min(max(ratio, 0.), 1.) * (points[index + 1, :2] - points[index, :2])
    return point.tolist(), method


def _point(row):
    coords = row.get('coordinates')
    if isinstance(coords, str):
        try:
            coords = json.loads(coords)
        except ValueError:
            coords = None
    if isinstance(coords, (list, tuple)) and len(coords) >= 2 and all(_finite(x) for x in coords[:2]):
        return list(map(float, coords[:2]))
    if _finite(row.get('x')) and _finite(row.get('y')):
        return [float(row['x']), float(row['y'])]
    if _finite(row.get('longitude')) and _finite(row.get('latitude')):
        return [float(row['longitude']), float(row['latitude'])]
    return None


def display_point(point, crs, case, road):
    if point is None:
        return None
    if case == 'berlin':
        label = str(crs).upper()
        if label in {'EPSG:4326', 'WGS84', 'WGS 84', 'OGC:CRS84'}:
            lon, lat = point
        elif label in {'EPSG:25832', 'EPSG:25833'}:
            lon, lat = Transformer.from_crs(label, 4326, always_xy=True).transform(*point)
        else:
            return None
        return {'lon': float(lon), 'lat': float(lat)}
    nodes = road.get('nodes', [])
    # Apply the same affine display transform as the actual RBTS road nodes.
    if not nodes:
        return None
    def transform(axis, value):
        candidates = [n for n in nodes if _finite(n.get(axis)) and _finite(n.get('viz_' + axis))]
        if not candidates:
            return None
        a, b = min(candidates, key=lambda n: n[axis]), max(candidates, key=lambda n: n[axis])
        if b[axis] == a[axis]:
            return float(a['viz_' + axis])
        return float(a['viz_' + axis] + (value - a[axis]) * (b['viz_' + axis] - a['viz_' + axis]) / (b[axis] - a[axis]))
    x, y = transform('x', point[0]), transform('y', point[1])
    return {'viz_x': x, 'viz_y': y} if x is not None and y is not None else None


def positions(engine, scope, day, hour, district, road, stations, max_agents=2500, strict_station_match=False):
    p = Path(engine) / 'data/results' / scope
    cfg = json.loads((p / 'config_snapshot.json').read_text())
    case = 'berlin' if cfg.get('network', {}).get('source') == 'berlin' else 'rbts'
    now = (day - 1) * 24 + hour
    route_path = p / 'routes.jsonl'
    routes = _routes(str(route_path), route_path.stat().st_mtime_ns) if route_path.is_file() else {}
    manifest_path = p / 'causal_execution_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    modelled_agents = int(manifest.get('agents', cfg.get('population_sample_size', 0)) or 0)
    observed_ids = set()
    result = {}
    conflicts = set()
    unlocated = 0
    withheld_station_records = 0
    method_counts = Counter()
    road_nodes = {int(n['id']): n for n in road.get('nodes', [])}
    activities = active_rows(p / 'activity_intervals.csv', now)
    if not activities.empty:
        observed_ids.update(int(x) for x in activities.agent_id)
        conflicts.update(int(x) for x in activities.loc[activities.agent_id.duplicated(keep=False), 'agent_id'])
    for row in activities.to_dict('records'):
        aid = int(row['agent_id'])
        point = display_point(_point(row), row.get('coordinate_reference_system'), case, road)
        if point is None and case == 'rbts' and _finite(row.get('node_id')):
            node = road_nodes.get(int(row['node_id']))
            if node:
                point = {k: node[k] for k in ['viz_x', 'viz_y']}
        if point is None:
            unlocated += 1
            continue
        result[aid] = {**point, 'agent_id': aid, 'state': 'charging' if row.get('state') == 'charging' else 'stopped',
                       'detail': {'H':'Home','W':'Work','O':'Other activity'}.get(str(row.get('location_label')), str(row.get('location_label', 'Activity'))),
                       'district': int(row.get('district_id', 0)), 'method': 'Saved stationary activity interval.'}
    movements = active_rows(p / 'movement_events.csv', now)
    if not movements.empty:
        observed_ids.update(int(x) for x in movements.agent_id)
        duplicate = movements.agent_id.duplicated(keep=False)
        conflicts.update(int(x) for x in movements.loc[duplicate, 'agent_id'])
        for row in movements[~duplicate].to_dict('records'):
            aid = int(row['agent_id'])
            route = routes.get(str(row.get('route_id')))
            duration = row['absolute_end_h'] - row['absolute_start_h']
            if not route or duration <= 0:
                result.pop(aid, None)
                unlocated += 1
                continue
            fraction = (now - row['absolute_start_h']) / duration
            if _finite(row.get('route_fraction_end')):
                fraction *= min(max(float(row['route_fraction_end']), 0.), 1.)
            elif _finite(row.get('planned_arrival_absolute_h')) and row['planned_arrival_absolute_h'] > row['absolute_start_h']:
                fraction = (now - row['absolute_start_h']) / (row['planned_arrival_absolute_h'] - row['absolute_start_h'])
            value = interpolate(route, fraction)
            point = display_point(value[0], route.get('coordinate_reference_system'), case, road) if value else None
            if point is None:
                result.pop(aid, None)
                unlocated += 1
                continue
            method_counts[value[1]] += 1
            # The selected district is the exported movement destination. This
            # is stated explicitly; polygon containment is not fabricated here.
            result[aid] = {**point, 'agent_id': aid, 'state': 'driving', 'detail': str(row['reason']).replace('_',' ') if isinstance(row.get('reason'),str) else 'Travel between activities',
                           'district': int(row.get('destination_district', 0)), 'route_id': str(row['route_id']),
                           'method': value[1]}
    service_file = p / 'charging_service_segments.csv'
    services = active_rows(service_file if service_file.is_file() else p / 'charging_events.csv', now)
    if not services.empty:
        observed_ids.update(int(x) for x in services.agent_id)
        conflicts.update(int(x) for x in services.loc[services.agent_id.duplicated(keep=False), 'agent_id'])
    station_map = {int(s['id']): s for s in stations}
    # Individual home/work anchors are loaded only for a verified local input.
    people = {}
    population_path = Path(cfg.get('population_cache', ''))
    if not population_path.is_absolute():
        population_path = Path(engine) / population_path
    if case == 'berlin' and population_path.is_file() and not services.empty and (services.location_kind != 'public').any():
        from .charging_positions import population
        people = population(str(population_path), population_path.stat().st_mtime_ns)
    for row in services.to_dict('records'):
        if float(row.get('energy_kwh', 0)) <= 0:
            continue
        aid = int(row['agent_id'])
        if aid in result and result[aid]['state'] == 'driving':
            conflicts.add(aid)
            continue
        kind = str(row.get('location_kind', 'public'))
        source = station_map.get(int(row['station_id'])) if kind == 'public' and _finite(row.get('station_id')) else None
        # Chronological service segments carry their own actual coordinates.
        # Historical event files still require a verified inventory/anchor join.
        point = display_point(_point(row), row.get('coordinate_reference_system'), case, road)
        if source and strict_station_match:
            expected = source.get('station_road_node_i')
            matches = (_finite(row.get('exact_station_road_node_i')) and expected is not None
                       and int(row['exact_station_road_node_i']) == int(expected)
                       and int(row.get('district_id', -1)) == int(source['district_id'])
                       and int(row.get('node', -1)) == int(source['node'])
                       and int(row.get('num_chargers_at_station', -1)) == int(source['n_chargers'])
                       and float(row.get('power_kw', math.inf)) <= float(source['power_kw_max']) + 1e-6)
            if not matches:
                withheld_station_records += 1
                result.pop(aid, None)
                continue
        if point is None and source:
            keys = ['lat', 'lon'] if case == 'berlin' else ['viz_x', 'viz_y']
            point = {k: source[k] for k in keys if k in source}
            if len(point) != 2:
                point = None
        elif point is None and case == 'rbts' and _finite(row.get('node')):
            node = road_nodes.get(int(row['node']))
            if node:
                point = {k: node[k] for k in ['viz_x', 'viz_y']}
        elif point is None and case == 'berlin' and kind in {'home', 'work'}:
            person = people.get(aid, {})
            x, y = person.get(kind + '_x'), person.get(kind + '_y')
            if _finite(x) and _finite(y):
                point = display_point([x, y], 'EPSG:25832', case, road)
        if point is None:
            # A simultaneous saved stationary interval may have the exact
            # private charging coordinate even when the original input moved.
            previous = result.get(aid)
            if previous and previous['state'] != 'driving':
                point = {k: previous[k] for k in (['lat', 'lon'] if case == 'berlin' else ['viz_x', 'viz_y'])}
        if point is None:
            unlocated += 1
            continue
        result[aid] = {**point, 'agent_id': aid, 'state': 'charging', 'detail': kind,
                       'district': int(row.get('district_id', 0)), 'method': 'Recorded positive-energy service interval at its actual site/activity coordinate.'}
    for aid in conflicts:
        result.pop(aid, None)
    global_states = dict(Counter(value['state'] for value in result.values()))
    unavailable_agents = max(0, modelled_agents - len(result))
    missing_record_agents = max(0, modelled_agents - len(observed_ids))
    items = [value for _, value in sorted(result.items()) if not district or value['district'] == district]
    state_counts = dict(Counter(item['state'] for item in items))
    limit = max(1, min(int(max_agents), 20000))
    sampled = len(items) > limit
    if sampled:
        indices = np.linspace(0, len(items) - 1, limit, dtype=int)
        items = [items[i] for i in indices]
    return {'case': case, 'year': cfg.get('access_year'), 'day': day, 'hour': hour,
            'absolute_hour': now, 'positions': items, 'state_counts': state_counts,
            'modelled_agents': modelled_agents, 'global_state_counts': global_states,
            'unavailable_agent_count': unavailable_agents, 'missing_record_agent_count': missing_record_agents,
            'active_record_agent_count': len(observed_ids),
            'recording_agent_count': manifest.get('recorded_agent_count', manifest.get('agents')),
            'displayed_agents': len(items), 'sampled_display': sampled, 'display_limit': limit,
            'unlocated_records': unlocated, 'withheld_station_records': withheld_station_records, 'conflicting_agents': len(conflicts),
            'route_methods': dict(method_counts), 'trajectory_available': bool(routes),
            'method': 'Simulated positions interpolated along saved routes and timed activity/service intervals; not GPS observations. Driving district filters use the recorded trip destination district.'}
