"""Export the route actually used by a new simulation, with model-time weights."""
import hashlib,json,math,os
import networkx as nx
from pyproj import Transformer

class _StreamedRoutes:
    """dev39-F3: read access to route geometries held on disk (routes.jsonl written as routes are created), with a bounded cache."""
    def __init__(self,reg):self.reg=reg;self._cache={}
    def __getitem__(self,rid):
        rid=str(rid);hit=self._cache.get(rid)
        if hit is not None:return hit
        if self.reg._fh is not None and not self.reg._fh.closed:self.reg._fh.flush()
        off,n=self.reg._offsets[rid]
        with open(self.reg.stream_path,'rb') as f:
            f.seek(off);data=json.loads(f.read(n))
        # gridfix21 (B5): at most 4,096 decoded routes (was 20,000; a decoded Berlin route holds its whole geometry, about
        # 7 kB); a route read again is decoded again from the same bytes
        if len(self._cache)>=4096:self._cache.pop(next(iter(self._cache)))
        self._cache[rid]=data;return data
    def __contains__(self,rid):return str(rid) in self.reg._offsets
    def __len__(self):return len(self.reg._offsets)
    def keys(self):return self.reg._offsets.keys()
    def values(self):
        if self.reg._fh is not None and not self.reg._fh.closed:self.reg._fh.flush()
        with open(self.reg.stream_path,'rb') as f:
            for line in f:yield json.loads(line)

class RouteRegistry:
    def __init__(self,graph,access=None,stream_path=None):
        self.graph=graph;self.access=access;self.requests={};self.stream_path=None if stream_path is None else str(stream_path)
        if self.stream_path is None:self.routes={}
        else:
            # dev39-F3 (switch observability.stream_routes, default off): each new route is written to disk once, in the order and
            # format of the routes.jsonl export; memory keeps only its byte offset, end point, distance and travel time.
            self._offsets={};self._end_xy={};self._pos=0;self._fh=open(self.stream_path,'wb');self.routes=_StreamedRoutes(self)
    def register(self,route):
        payload=json.dumps(route,sort_keys=True,separators=(',',':'));key=hashlib.sha256(payload.encode()).hexdigest()[:24]
        if self.stream_path is None:
            self.routes.setdefault(key,{'route_id':key,**route});return key
        if key not in self._offsets:
            line=(json.dumps({'route_id':key,**route},separators=(',',':'))+'\n').encode()
            self._fh.write(line);self._offsets[key]=(self._pos,len(line));self._pos+=len(line)
            self._end_xy[key]=list(route['coordinates'][-1])
        return key
    def finish_stream(self,final_path):
        """dev39-F3: close the stream and move it to its final name; later reads use the final file."""
        self._fh.flush();self._fh.close();os.replace(self.stream_path,str(final_path));self.stream_path=str(final_path)
    def metrics(self,origin_node,destination_node):
        """gridfix6: distance and travel time of the route between(origin_node, destination_node) returns (node network,
        RBTS), computed the same way but not registered, so ranking candidate chargers adds no unused route to routes.jsonl."""
        key=(int(origin_node),int(destination_node),None,None)
        if key in self.requests:
            route=self.requests[key][1];return {'distance_km':route['distance_km'],'travel_time_h':route['travel_time_h']}
        if self.access is not None:raise ValueError('RouteRegistry.metrics serves the node network only (Berlin uses exact road access)')
        cache=self.__dict__.setdefault('_gf6_metrics',{});k=(int(origin_node),int(destination_node))
        if k not in cache:
            path=nx.shortest_path(self.graph,int(origin_node),int(destination_node),weight='free_flow_time_h')
            times=[float(self.graph.edges[a,b]['free_flow_time_h'])for a,b in zip(path[:-1],path[1:])]
            lengths=[float(self.graph.edges[a,b]['length_km'])for a,b in zip(path[:-1],path[1:])]
            cache[k]={'distance_km':sum(lengths),'travel_time_h':sum(times)}
        return cache[k]
    def between(self,origin_node,destination_node,origin_xy=None,destination_xy=None):
        key=(int(origin_node),int(destination_node),None if origin_xy is None else tuple(origin_xy),None if destination_xy is None else tuple(destination_xy))
        if key in self.requests:return self.requests[key]
        if self.access is not None:
            if origin_xy is None or destination_xy is None:raise ValueError('Berlin road movement requires actual activity/site coordinates')
            route=self.access.geometry_between_points(*origin_xy,*destination_xy)
        else:
            path=nx.shortest_path(self.graph,int(origin_node),int(destination_node),weight='free_flow_time_h')
            coords=[[float(self.graph.nodes[n]['x']),float(self.graph.nodes[n]['y'])]for n in path]
            times=[float(self.graph.edges[a,b]['free_flow_time_h'])for a,b in zip(path[:-1],path[1:])]
            lengths=[float(self.graph.edges[a,b]['length_km'])for a,b in zip(path[:-1],path[1:])]
            route={'node_ids':list(path),'coordinates':coords,'coordinate_reference_system':'RBTS_model_layout','segment_travel_time_h':times,'segment_distance_km':lengths,'connector_segments':[False]*len(times),'distance_km':sum(lengths),'travel_time_h':sum(times),'method':'directed_free_flow_shortest_time'}
        if self.stream_path is None:result=(self.register(route),route)
        else:result=(self.register(route),{'distance_km':route['distance_km'],'travel_time_h':route['travel_time_h']})  # callers use these two only
        self.requests[key]=result;return result
