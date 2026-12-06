"""Physical position continuity between generated daily activity chains."""
from pyproj import Transformer


def route_point(route,fraction):
    remaining=sum(route['segment_travel_time_h'])*float(fraction)
    for idx,duration in enumerate(route['segment_travel_time_h']):
        if remaining<=duration+1e-12:
            part=0. if duration<=0. else max(0.,min(1.,remaining/duration))
            return [route['coordinates'][idx][j]+part*(route['coordinates'][idx+1][j]-route['coordinates'][idx][j])for j in [0,1]]
        remaining-=duration
    return list(route['coordinates'][-1])


def carry_position(local_position,movements,registry,horizon_censored=True,route_districts=None):
    """A depleted partial drive is an immobilised roadside position, not home.

    gridfix8 (check S37): a drive cut by the simulation horizon (movement_outcome 'simulation_horizon') is not a
    depleted car: it stays censored in transit at its last position (label 'in_transit_at_horizon', not immobilised), so
    no recovery is created after the horizon. dev44 to gridfix7 treated every partial last movement as an immobilised
    roadside car (horizon_censored=False reproduces that: legacy switch day_boundary_recovery_instant).

    gridfix10 (check S58): with route_districts (gridfix8.RouteDistricts) the roadside position follows the one
    documented convention of RouteDistricts.at_fraction: coordinates = the route point at the executed fraction,
    district = the district of the route piece containing it, node = that piece's reference node (RBTS: a route node in
    that district; Berlin: the planning area's centre node); the departure node and district are kept as
    partial_route_origin_node / _district. gridfix8 and gridfix9 always reported the departure node and district, also
    after the car had crossed into another district (route_districts=None keeps that: legacy switch
    drive_counted_in_destination_district)."""
    position=None if local_position is None else dict(local_position)
    if not movements:return position,False
    last=movements[-1]
    if float(last.get('route_fraction_end',1.))>=1.-1e-9:return position,False
    route=registry.routes[str(last['route_id'])]
    x,y=route_point(route,last['route_fraction_end'])
    if registry.access is not None:
        x,y=Transformer.from_crs('EPSG:4326','EPSG:25832',always_xy=True).transform(x,y)
    censored=bool(horizon_censored and str(last.get('movement_outcome'))=='simulation_horizon')
    node,district=int(last['origin_node']),int(last['origin_district'])
    convention='departure node reference (legacy)'
    if route_districts is not None:
        district,ref=route_districts.at_fraction(last['route_id'],last['origin_district'],last['destination_district'],
                                                 float(last['route_fraction_end']),fallback_node=last['origin_node'])
        node=int(ref) if ref is not None else node
        convention='gridfix10 S58: route point at the executed fraction; district of the route piece; its reference node'
    out={'node':node,'district':district,
        'label':'in_transit_at_horizon' if censored else 'immobilised_roadside','x':x,'y':y,'position_basis':'executed_partial_route',
        'routing_node_role':'last departure node reference; coordinates specify actual roadside position',
        'partial_route_id':last['route_id'],'partial_route_fraction':last['route_fraction_end'],
        **({'censored_at_horizon_h':float(last.get('absolute_end_h',float('nan')))} if censored else {})}
    if route_districts is not None:  # gridfix10 (S58): the convention, recorded with the position
        out.update(routing_node_role='reference node of the route piece holding the roadside point; coordinates specify the actual roadside position',
                   position_convention=convention,partial_route_origin_node=int(last['origin_node']),
                   partial_route_origin_district=int(last['origin_district']))
    return out,(not censored)


def _gf9_node_district(graph,n):
    attrs=graph.nodes[int(n)];return int(attrs.get('district_id',attrs.get('district')))


def tow_home_leg(registry,position,agent,legacy_route_id=False):
    """gridfix8 (check S37): the tow of an immobilised car from its actual roadside position to its home: distance, time
    and route id. The tow drives at the road's free flow time, the convention of every dev9 tow (no dispatch delay).

    gridfix9 (check S56): RBTS: the tow's route is one composite route registered for it: the remaining part of
    the link the car stopped on (from the roadside point to the link's end node), then the registry's fastest route from
    that node home. Its coordinates, segment times, distances, districts (segment_districts: a link between two districts
    is split at its time midpoint, the S45 rule; the roadside part takes the side of the midpoint the car is on) and
    reference nodes describe exactly the movement recorded with it, so distance, time, fractions and the district /
    position exports agree. gridfix8 returned the route from the next node only (or, when that node was home, the whole
    partial route from its origin) while the movement reported the roadside remainder too (legacy_route_id=True keeps that
    for comparison). Berlin (exact road access): the road route from the roadside coordinates to the home coordinates
    already starts at the roadside point (its first connector), unchanged."""
    route=registry.routes[str(position['partial_route_id'])];frac=float(position['partial_route_fraction'])
    home_node=int(agent.home_node)
    if registry.access is None and route.get('node_ids'):
        times=[float(t)for t in route['segment_travel_time_h']];dists=[float(d)for d in route['segment_distance_km']]
        nodes=[int(n)for n in route['node_ids']];coords=[list(map(float,c))for c in route['coordinates']]
        # gridfix28: a same-node access drive can carry the registry's
        # zero-length route id while the movement itself represents the
        # configured local access distance. If that movement is interrupted,
        # the route has one node but no edge arrays. Treat the roadside
        # reference as that node and route the tow from it; indexing edge -1
        # crashed only at full-fleet scale. No unrepresented local-loop
        # distance or energy is invented.
        if not times:
            current_node = int(nodes[-1])
            if current_node == home_node:
                return 0.0, 0.0, str(position['partial_route_id'])
            rid, onward = registry.between(current_node, home_node)
            return float(onward['distance_km']), float(onward['travel_time_h']), rid
        if len(dists) != len(times) or len(nodes) < len(times) + 1 or len(coords) < len(times) + 1:
            raise ValueError(
                "recovery route arrays are inconsistent: "
                f"route={position['partial_route_id']!r}, times={len(times)}, distances={len(dists)}, "
                f"nodes={len(nodes)}, coordinates={len(coords)}"
            )
        target=sum(times)*frac;cum=0.;idx=len(times)-1;part=1.
        for k,t in enumerate(times):
            if target<=cum+t+1e-12:
                idx=k;part=0. if t<=0. else max(0.,min(1.,(target-cum)/t));break
            cum+=t
        if legacy_route_id:
            rest_t=times[idx]*(1.-part);rest_d=dists[idx]*(1.-part);nxt=nodes[idx+1]
            if nxt==home_node:return rest_d,rest_t,str(position['partial_route_id'])
            rid,r=registry.between(nxt,home_node)
            return rest_d+float(r['distance_km']),rest_t+float(r['travel_time_h']),rid
        g=registry.graph
        def lerp(p,q,f):return [p[0]+f*(q[0]-p[0]),p[1]+f*(q[1]-p[1])]
        segs=[]  # (end_xy, time, distance, district, reference node, end node or None)
        a,b=nodes[idx],nodes[idx+1];ca,cb=coords[idx],coords[idx+1];t,dk=times[idx],dists[idx];da,db=_gf9_node_district(g,a),_gf9_node_district(g,b)
        start=lerp(ca,cb,part)
        if da!=db and part<0.5:
            segs.append((lerp(ca,cb,0.5),t*(0.5-part),dk*(0.5-part),da,a,None));segs.append((cb,t*0.5,dk*0.5,db,b,b))  # gridfix10 (S58): the second half refers to b
        elif (1.-part)*t>0. or (1.-part)*dk>0.:
            segs.append((cb,t*(1.-part),dk*(1.-part),db if da!=db else da,b if da!=db else a,b))  # gridfix10 (S58): past the midpoint the reference is b
        if b!=home_node:
            import networkx as nx
            path=nx.shortest_path(g,b,home_node,weight='free_flow_time_h')
            for u,v in zip(path[:-1],path[1:]):
                e=g.edges[u,v];tu,du=float(e['free_flow_time_h']),float(e['length_km'])
                cu=[float(g.nodes[u]['x']),float(g.nodes[u]['y'])];cv=[float(g.nodes[v]['x']),float(g.nodes[v]['y'])]
                du_,dv_=_gf9_node_district(g,u),_gf9_node_district(g,v)
                if du_!=dv_:
                    segs.append((lerp(cu,cv,0.5),tu*0.5,du*0.5,du_,u,None));segs.append((cv,tu*0.5,du*0.5,dv_,v,v))  # gridfix10 (S58)
                else:
                    segs.append((cv,tu,du,du_,u,v))
        if not segs:
            segs.append((cb,0.,0.,db,a,b))
        comp={'node_ids':[None]+[s[5]for s in segs],'coordinates':[start]+[s[0]for s in segs],'coordinate_reference_system':'RBTS_model_layout',
              'segment_travel_time_h':[s[1]for s in segs],'segment_distance_km':[s[2]for s in segs],'connector_segments':[False]*len(segs),
              'segment_districts':[s[3]for s in segs],'segment_reference_nodes':[s[4]for s in segs],
              'distance_km':sum(s[2]for s in segs),'travel_time_h':sum(s[1]for s in segs),
              'method':'recovery_tow_composite_from_roadside','partial_route_id':str(position['partial_route_id']),'partial_route_fraction':frac}
        rid=registry.register(comp)
        return comp['distance_km'],comp['travel_time_h'],rid
    hx,hy=getattr(agent,'home_x',None),getattr(agent,'home_y',None)
    rid,r=registry.between(int(position['node']),home_node,(float(position['x']),float(position['y'])),
                           None if hx is None else (float(hx),float(hy)))
    return float(r['distance_km']),float(r['travel_time_h']),rid


def is_physically_home(position,agent):
    if position is None or position.get('label')!='H' or int(position['node'])!=int(agent.home_node):return False
    hx,hy=getattr(agent,'home_x',None),getattr(agent,'home_y',None)
    if hx is not None and hy is not None:
        return position.get('x') is not None and position.get('y') is not None and abs(float(position['x'])-float(hx))<1e-5 and abs(float(position['y'])-float(hy))<1e-5
    return True
