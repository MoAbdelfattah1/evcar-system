"""State-complete replay intervals derived from executed movements and service."""
import json
from bisect import bisect_right
from collections import defaultdict
from pyproj import Transformer


def export_position_intervals(agents,movements,services,requests,registry,until_h,initial_positions=None,route_districts=None):
    by_agent=defaultdict(list);svc_agent=defaultdict(list);req_agent=defaultdict(list)
    for m in movements:by_agent[int(m['agent_id'])].append(m)
    for s in services:svc_agent[int(s['agent_id'])].append(s)
    for r in requests:req_agent[int(r['agent_id'])].append(r)
    transform=Transformer.from_crs('EPSG:25832','EPSG:4326',always_xy=True) if registry.access is not None else None
    stationary=[]
    for agent in agents:
        aid=int(agent.agent_id);moves=sorted(by_agent[aid],key=lambda m:(m['absolute_end_h'],m['absolute_start_h']))
        _mend=[m['absolute_end_h'] for m in moves]  # gridfix18: ends are sorted, so the completed moves are a prefix
        svcs=svc_agent[aid]
        position=(initial_positions or {}).get(aid,{'node':int(agent.home_node),'district':int(agent.home_district),'x':getattr(agent,'home_x',None),'y':getattr(agent,'home_y',None),'label':'H'})
        initial_node=int(position['node']);initial_district=int(position['district'])
        if transform is not None:
            if position.get('x') is None or position.get('y') is None:raise ValueError('Berlin day-start anchor requires actual initial activity coordinates')
            initial=list(transform.transform(float(position['x']),float(position['y'])));crs='EPSG:4326'
        else:
            node=registry.graph.nodes[initial_node];initial=[float(node['x']),float(node['y'])];crs='RBTS_model_layout'
        def position_at(t):
            _k=bisect_right(_mend,t+1e-9)  # gridfix18: = len([m for m in moves if m['absolute_end_h']<=t+1e-9])
            if not _k:return initial,initial_node,initial_district
            last=moves[_k-1]
            _ends=getattr(registry,'_end_xy',None)  # dev39-F3: end point kept in memory when routes are streamed to disk
            if _ends is not None and float(last.get('route_fraction_end',1.))>=1.-1e-9:
                return _ends[str(last['route_id'])],int(last['destination_node']),int(last['destination_district'])
            route=registry.routes[str(last['route_id'])]
            xy=route['coordinates'][-1]
            if float(last.get('route_fraction_end',1.))<1.-1e-9:
                remaining=sum(route['segment_travel_time_h'])*float(last['route_fraction_end'])
                for idx,duration in enumerate(route['segment_travel_time_h']):
                    if remaining<=duration+1e-12:
                        fraction=0. if duration<=0 else remaining/duration
                        xy=[route['coordinates'][idx][j]+fraction*(route['coordinates'][idx+1][j]-route['coordinates'][idx][j])for j in [0,1]];break
                    remaining-=duration
            if route_districts is not None and float(last.get('route_fraction_end',1.))<1.-1e-9:
                # gridfix10 (check S58): a car stopped part way along its route (depleted, cut by the horizon) is reported in
                # the district of the route piece at that fraction with its reference node (gridfix8.RouteDistricts
                # convention), not at the destination it never reached
                _d10,_n10=route_districts.at_fraction(last['route_id'],last['origin_district'],last['destination_district'],
                                                     float(last['route_fraction_end']),fallback_node=last.get('origin_node'))
                return xy,(int(last['origin_node']) if _n10 is None else int(_n10)),int(_d10)
            return xy,int(last['destination_node']),int(last['destination_district'])
        for s in svcs:
            xy,node,district=position_at(float(s['absolute_start_h']))
            if s.get('station_id') is not None and registry.access is not None:
                site=registry.access.sites[int(s['station_id'])];xy=list(transform.transform(float(site['x_25832']),float(site['y_25832'])))
            elif s.get('station_id') is not None:
                n=registry.graph.nodes[int(s['node'])];xy=[float(n['x']),float(n['y'])]
            s.update(x=float(xy[0]),y=float(xy[1]),coordinate_reference_system=crs)
        occupied=[(float(m['absolute_start_h']),float(m['absolute_end_h']))for m in moves]+[(float(s['absolute_start_h']),float(s['absolute_end_h']))for s in svcs]
        points=sorted({0.,float(until_h)}|{max(0.,min(float(until_h),v))for interval in occupied for v in interval}|{float(d)*24. for d in range(1,int(until_h/24.))})
        # gridfix18: any(a<=midpoint<b) as a lookup: intervals by start, running maximum of their ends
        _occ=sorted(occupied);_starts=[a for a,_ in _occ];_maxend=[];_mx=None
        for _a,_b in _occ:
            _mx=_b if _mx is None or _b>_mx else _mx;_maxend.append(_mx)
        for start,end in zip(points[:-1],points[1:]):
            if end<=start+1e-9:continue
            midpoint=(start+end)/2.
            _j=bisect_right(_starts,midpoint)
            if _j and _maxend[_j-1]>midpoint:continue
            xy,node,district=position_at(start)
            waiting=any(float(r['absolute_request_h'])<=midpoint<float(r.get('actual_service_start_h',r.get('actual_end_h',until_h))) for r in req_agent[aid])
            day=int(start//24.)+1
            stationary.append({'agent_id':aid,'day':day,'state':'waiting' if waiting else 'stopped',
                'node_id':node,'district_id':district,'absolute_start_h':start,'absolute_end_h':end,
                'start_time_h':start-(day-1)*24.,'end_time_h':end-(day-1)*24.,
                'x':float(xy[0]),'y':float(xy[1]),'coordinate_reference_system':crs,
                'position_basis':'day_start_first_activity_input' if not bisect_right(_mend,start+1e-9) else 'last_completed_executed_route'})
    return stationary


def calendar_intervals(events,day):
    origin=(day-1)*24.;end=origin+24.;rows=[]
    for event in events:
        start=float(event['absolute_start_h']);stop=float(event['absolute_end_h'])
        a=max(start,origin);b=min(stop,end)
        if b<=a+1e-9:continue
        row=dict(event);row.update(day=day,start_time_h=a-origin,end_time_h=b-origin,absolute_start_h=a,absolute_end_h=b)
        fraction=(b-a)/max(1e-9,stop-start)
        for field in ['energy_kwh','grid_energy_kwh','distance_km']:
            if field in row:row[field]=float(row[field])*fraction
        rows.append(row)
    return rows


def materialize_physical_states(runtime,agents,day,day_type,time_step_minutes,outage_config):
    """Compatibility materializer; production export uses the bounded iterator."""
    return list(iter_physical_states(runtime,agents,day,day_type,time_step_minutes,outage_config))


def iter_physical_states(runtime,agents,day,day_type,time_step_minutes,outage_config,route_districts=None):
    from evcn.simulation.outage import outage_districts_at
    dt=time_step_minutes/60.
    moves=defaultdict(list);services=defaultdict(list);stops=defaultdict(list);adjusts=defaultdict(list)
    for event in runtime.movements:moves[int(event['agent_id'])].append(event)
    for event in runtime.service_segments:services[int(event['agent_id'])].append(event)
    for event in runtime.stationary_intervals:stops[int(event['agent_id'])].append(event)
    for event in runtime.battery_adjustments:adjusts[int(event['agent_id'])].append(event)
    for agent in sorted(agents,key=lambda a:int(a.agent_id)):
        aid=int(agent.agent_id)
        state_intervals=[(m['absolute_start_h'],m['absolute_end_h'],'driving',m)for m in moves[aid]]+[(s['absolute_start_h'],s['absolute_end_h'],'charging',s)for s in services[aid]]+[(s['absolute_start_h'],s['absolute_end_h'],'parking',s)for s in stops[aid]]
        checkpoints=[(0.,float(runtime.initial_soc[aid]))]+[(float(m['absolute_end_h']),float(m['soc_end_percent']))for m in moves[aid]]+[(float(s['absolute_end_h']),float(s['soc_after_charge_percent']))for s in services[aid]]+[(float(a['absolute_time_h']),float(a['soc_after_percent']))for a in adjusts[aid]]
        checkpoints.sort(key=lambda x:x[0])
        from evcn.simulation.gridfix7 import bins_per_day as _bpd  # gridfix7 (S27)
        for tb in range(_bpd(round(dt*60.))):
            hour=(tb+.5)*dt;t=(day-1)*24.+hour
            found=[(state,event)for a,b,state,event in state_intervals if a<=t<b]
            if len(found)!=1:raise ValueError(f'Physical state coverage must be unique: agent {aid} at {t}, matches {len(found)}')
            state,event=found[0]
            if state=='driving':
                frac=(t-event['absolute_start_h'])/max(1e-9,event['absolute_end_h']-event['absolute_start_h'])
                soc=float(event['soc_start_percent'])+frac*(float(event['soc_end_percent'])-float(event['soc_start_percent']))
                if route_districts is not None:
                    # gridfix8 (check S45): the position interpolated along the executed route (district occupied,
                    # last node passed; Berlin: centre node of the planning area); dev44 to gridfix7 reported the
                    # destination from the first sample of the drive
                    district,node,_frac=route_districts.position_at(event,t)
                else:
                    district=int(event['destination_district']);node=int(event['destination_node'])
            elif state=='charging':
                frac=(t-event['absolute_start_h'])/max(1e-9,event['absolute_end_h']-event['absolute_start_h'])
                soc=float(event['soc_before_charge_percent'])+frac*(float(event['soc_after_charge_percent'])-float(event['soc_before_charge_percent']))
                district=int(event['district_id']);node=int(event['node'])
            else:
                soc=[value for when,value in checkpoints if when<=t+1e-9][-1]
                district=int(event['district_id']);node=int(event['node_id'])
            yield {'agent_id':aid,'day':day,'day_type':day_type,'time_bin':tb,'hour_of_day':tb*dt,'sample_time_h':hour,'state':state,'district_id':district,'node_id':node,'location_label':event.get('reason',event.get('location_kind',event.get('state','activity'))),'soc_percent':soc,'station_id':event.get('station_id'),'outage_active':bool(outage_districts_at(day,hour,outage_config))}
