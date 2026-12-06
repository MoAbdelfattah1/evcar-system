"""Charging-state reconstruction from recorded intervals, never vehicle trajectories."""
from pathlib import Path
from functools import lru_cache
import json
import pandas as pd
from pyproj import Transformer
from fastapi import HTTPException

@lru_cache(maxsize=6)
def load_events(path,stamp):
    p=Path(path); cfg=json.loads((p/'config_snapshot.json').read_text());df=pd.read_csv(p/'charging_events.csv')
    df['begin_abs']=(df.day-1)*24+df.start_time_h;df['end_abs']=(df.day-1)*24+df.end_time_h
    return df,cfg

@lru_cache(maxsize=6)
def population(path,stamp):
    df=pd.read_csv(path); key='agent_id' if 'agent_id' in df else 'id';return df.set_index(key).to_dict('index')

def positions(engine,scope,day,hour,district,road,stations):
    base=(Path(engine)/'data/results').resolve();p=(base/scope).resolve()
    if not p.is_relative_to(base) or not(p/'charging_events.csv').is_file():raise HTTPException(404,'Recorded charging events unavailable')
    if day<1 or not 0<=hour<24:raise HTTPException(400,'Day must be positive and hour in [0,24)')
    e,cfg=load_events(str(p),(p/'charging_events.csv').stat().st_mtime_ns);case='berlin'if cfg.get('network',{}).get('source')=='berlin'else'rbts';now=(day-1)*24+hour
    rows=e[(e.begin_abs<=now)&(e.end_abs>now)&(e.energy_kwh>0)]
    if district:rows=rows[rows.district_id==district]
    sm={int(s['id']):s for s in stations};nm={int(n['id']):n for n in road['nodes']};pop={}
    if case=='berlin':
        pp=Path(cfg.get('population_cache',''));pp=pp if pp.is_absolute() else Path(engine)/pp
        if pp.is_file():pop=population(str(pp),pp.stat().st_mtime_ns)
    transform=Transformer.from_crs(25832,4326,always_xy=True);groups={};unlocated=0
    for r in rows.itertuples():
        kind=str(r.location_kind);d=int(r.district_id);aid=int(r.agent_id);s=None
        if kind=='public' and pd.notna(r.station_id):s=sm.get(int(r.station_id))
        elif case=='rbts' and pd.notna(r.node):s=nm.get(int(r.node))
        elif case=='berlin' and kind in {'home','work'}:
            a=pop.get(aid,{});x=a.get(kind+'_x');y=a.get(kind+'_y')
            if x is not None and y is not None and pd.notna(x) and pd.notna(y):lon,lat=transform.transform(x,y);s={'lat':lat,'lon':lon}
        if s is None:unlocated+=1;continue
        pos={'lat':s.get('lat'),'lon':s.get('lon')}if case=='berlin'else{'viz_x':s.get('viz_x'),'viz_y':s.get('viz_y')}
        if any(v is None for v in pos.values()):unlocated+=1;continue
        key=(kind,d,*pos.values());g=groups.setdefault(key,{**pos,'location_kind':kind,'district':d,'count':0,'agent_ids':[]});g['count']+=1
        if len(g['agent_ids'])<40:g['agent_ids'].append(aid)
    return {'case':case,'year':str(cfg.get('access_year','today')),'day':day,'hour':hour,'active_events':len(rows),'located_events':len(rows)-unlocated,'unlocated_events':unlocated,'positions':list(groups.values()),'method':'Recorded start <= absolute time < recorded end, positive-energy sessions. Actual station/node or population home/work coordinates. No position inferred while driving.'}
