"""Network/input adapters used by the single shared power-flow/control loop."""
from copy import deepcopy
from pathlib import Path
import math
import pandas as pd
import pandapower as pp
from evcn.config import project_root, resolve_path
from evcn.network.power_flow import create_rbts_power_network, apply_bus_outage, set_proportional_dispatch

class PowerCase:
    def __init__(self, config, profile):
        self.config = config
        self.power = config['power']
        self.berlin = config.get('network', {}).get('source') == 'berlin'
        self.profile = profile
        self.district_buses = {}
        self.district_loads = {}
        self.district_lines = {}
        self.district_trafos = {}  # dev35-M1
        if self.berlin:
            self.template = pp.from_json(str(resolve_path(self.power['berlin_grid_json'], project_root())))
            nodes = pd.read_csv(resolve_path(config['network']['cache_dir'], project_root()) / 'district_nodes.csv', dtype={'pgr_id':str})
            pgr_to_d = {str(row.pgr_id).removesuffix('.0').zfill(4):int(row.district_id) for row in nodes.itertuples()}
            self.districts = sorted(set(pgr_to_d.values()))
            self.pgr_to_d = pgr_to_d
            self.profile_lookup = {}
            for row in profile.itertuples():
                key = str(row.pgr_id).removesuffix('.0').zfill(4)
                if key in pgr_to_d:self.profile_lookup[(pgr_to_d[key],int(row.bin_idx))] = float(row.base_load_mw)
            for idx,row in self.template.load.iterrows():
                name = str(row.get('name',''))
                if name.startswith('BASE_PGR_'):
                    d=pgr_to_d.get(name.replace('BASE_PGR_','').zfill(4))
                    if d is not None:
                        self.district_loads.setdefault(d,[]).append(int(idx));self.district_buses.setdefault(d,[]).append(int(row['bus']))
            missing=set(self.districts)-set(self.district_buses)
            if missing:raise ValueError(f'Berlin grid has no load-bus mapping for districts {sorted(missing)}')
            parents={int(t.lv_bus):int(t.hv_bus) for t in self.template.trafo.itertuples()}
            # dev35-M1: positions of the transformers on each district load bus's chain up to the HV feeder (as the Paper-07
            # producer 2c, master._build_berlin_district_to_branches), so TLR can also be reported over lines + transformers.
            _lv_to_trafo_pos={int(t.lv_bus):pos for pos,t in enumerate(self.template.trafo.itertuples())}
            for d,buses in self.district_buses.items():
                _ts=set()
                for bus in buses:
                    b=int(bus);_seen=set()
                    while b in _lv_to_trafo_pos and b not in _seen:
                        _seen.add(b);_ts.add(_lv_to_trafo_pos[b]);b=parents[b]
                self.district_trafos[d]=sorted(_ts)
            for d,buses in self.district_buses.items():
                ancestors=set(buses)
                for bus in list(buses):
                    while bus in parents:
                        bus=parents[bus]
                        if bus in ancestors:break
                        ancestors.add(bus)
                self.district_lines[d]=[int(idx) for idx,row in self.template.line.iterrows() if int(row['to_bus']) in ancestors or int(row['from_bus']) in set(buses)]
            root_buses=set(int(b) for b in self.template.ext_grid.bus)
            feeder_capacity_mw=sum(math.sqrt(3.0)*float(self.template.bus.loc[int(row.from_bus), 'vn_kv'])*float(row.max_i_ka)*float(self.power['power_factor']) for row in self.template.line.itertuples() if int(row.from_bus) in root_buses)
            if feeder_capacity_mw <= 0:raise ValueError('Berlin grid has no rated supply feeder; set an explicit supply capacity')
            self.capacity_mw=float(self.power.get('supply_capacity_mw',feeder_capacity_mw))
        else:
            self.template=None
            self.districts=[int(d) for d in self.power['buses']]
            self.district_buses={d:[d-1] for d in self.districts}
            self.district_loads={d:[d-1] for d in self.districts}
            self.district_lines={d:[i for i,line in enumerate(self.power['lines'])if d in (int(line['from']),int(line['to']))]for d in self.districts}
            self.capacity_mw=sum(float(g['p_mw'])for g in self.power['generators'])
        self.bus_to_district={b:d for d,buses in self.district_buses.items()for b in buses}
        # dev40-G1 (switch, default = published): how a district is disconnected by a scheduled outage or load shedding.
        #   'remove_bus' (published): the district's grid bus, its lines, load and generators leave service.
        #   'disconnect_load': only the district's load (and with it its chargers) is disconnected; the supply bus
        #   and the lines through it stay energised. On RBTS the bus is a bulk-supply point feeding a distribution
        #   system (Allan et al. 1991, doi:10.1109/59.76730), so losing a district's supply does not remove the
        #   transmission node; removing it leaves D4-D6 on the 250 km lines L2/L7 with no AC operating point.
        self.disconnection_mode=str(self.power.get('district_disconnection_mode','remove_bus'))
        if self.disconnection_mode not in ('remove_bus','disconnect_load'):raise ValueError(f"power.district_disconnection_mode must be 'remove_bus' or 'disconnect_load', got {self.disconnection_mode!r}")
        # dev40-G2 (switch, default = published): generation is dispatched on the total load ('total_load', published)
        # or on the load still connected ('connected_load'), so the slack does not absorb the dispatched output of a
        # disconnected district (generation balances served load: Wood & Wollenberg 1996, Power Generation, Operation and Control).
        self.dispatch_basis=str(self.power.get('dispatch_basis','total_load'))
        if self.dispatch_basis not in ('total_load','connected_load'):raise ValueError(f"power.dispatch_basis must be 'total_load' or 'connected_load', got {self.dispatch_basis!r}")

    def dispatch_total(self,base,ev,disconnected):
        """Load the proportional dispatch is sized on (dev40-G2); 'total_load' reproduces the published sum."""
        total=sum(base.values())+sum(ev.values())
        if self.dispatch_basis=='connected_load':
            total-=sum(float(base[d])+float(ev[d]) for d in disconnected if d in base)
        return total

    def energised_islands(self,net):
        """gridfix1 (audit ENGINE_AUDIT_DEV44_20261011, L2/L3): connected components of the energised network
        (in-service buses joined by in-service lines and transformers and closed switches) that hold no in-service
        external grid but hold load or generation. Sorted by lowest bus; [] when every loaded bus is fed by the
        external grid component, which is the only state dev44 dispatch and gating handle correctly."""
        import pandapower.topology as top
        import networkx as nx
        live={int(b) for b in net.bus.index[net.bus.in_service.astype(bool)]}
        graph=top.create_nxgraph(net,respect_switches=True,include_out_of_service=False)
        ext={int(b) for b,on in zip(net.ext_grid.bus,net.ext_grid.in_service) if bool(on)}
        loaded={int(b) for b,on in zip(net.load.bus,net.load.in_service) if bool(on)}
        gens={int(b) for b,on in zip(net.gen.bus,net.gen.in_service) if bool(on)} if len(net.gen) else set()
        out=[]
        for comp in nx.connected_components(graph):
            buses={int(b) for b in comp}&live
            if not buses or buses&ext or not (buses&(loaded|gens)):continue
            out.append(buses)
        return sorted(out,key=min)

    def disconnect_district_load(self,net,district):
        """gridfix2 (task 1 and 2): load shedding of one district. Only the district's load leaves service; its bus,
        lines, transformers and generators stay energised (a shed feeder, not a removed bus). The caller redispatches."""
        net.load.loc[net.load.bus.isin(set(self.district_buses[district])),'in_service']=False

    def electrical_distance(self,net):
        """gridfix2 (task 1): electrical distance of every district from generation, as the magnitude of the Thevenin
        impedance seen from its buses (per unit on the system base) with every in-service source bus (external grid,
        in-service generator) held at fixed voltage. Series impedances of in-service lines and transformers only;
        line charging and loads are left out. A district's distance is the largest over its in-service buses; a
        district with no in-service bus, or in a component without a source, gets no entry. Used to order emergency
        load shedding when the AC power flow has no solution (voltage collapse): the district electrically farthest
        from generation is shed first (Noebels, Preece and Panteli 2022, doi:10.1109/JSYST.2020.3037400;
        Gharebaghi et al. 2021, doi:10.1109/TPWRS.2021.3075210; Khodadadi Arpanahi and Capitanescu 2026,
        doi:10.1109/TPWRS.2025.3597345)."""
        import numpy as np
        import networkx as nx
        sn=float(net.sn_mva) if float(getattr(net,'sn_mva',0.) or 0.)>0 else 1.
        live=[int(b) for b in net.bus.index[net.bus.in_service.astype(bool)]]
        pos={b:i for i,b in enumerate(live)}
        branches=[]
        for _,r in net.line.iterrows():
            if not bool(r['in_service']):continue
            f,t=int(r['from_bus']),int(r['to_bus'])
            if f not in pos or t not in pos:continue
            par=float(r.get('parallel',1) or 1);L=float(r['length_km'])
            z_ohm=complex(float(r['r_ohm_per_km'])*L,float(r['x_ohm_per_km'])*L)/par
            vn=float(net.bus.loc[f,'vn_kv']);branches.append((f,t,z_ohm/(vn*vn/sn)))
        for _,r in (net.trafo.iterrows() if len(net.trafo) else []):
            if not bool(r['in_service']):continue
            f,t=int(r['hv_bus']),int(r['lv_bus'])
            if f not in pos or t not in pos:continue
            par=float(r.get('parallel',1) or 1);zk=float(r['vk_percent'])/100.*sn/float(r['sn_mva']);rk=float(r['vkr_percent'])/100.*sn/float(r['sn_mva'])
            branches.append((f,t,complex(rk,math.sqrt(max(0.,zk*zk-rk*rk)))/par))
        src={int(b) for b,on in zip(net.ext_grid.bus,net.ext_grid.in_service) if bool(on)}
        if len(net.gen):src|={int(b) for b,on,p in zip(net.gen.bus,net.gen.in_service,net.gen.max_p_mw) if bool(on) and float(p)>0}
        src&=set(pos)
        g=nx.Graph();g.add_nodes_from(live);g.add_edges_from((f,t) for f,t,_ in branches)
        dist={}
        for comp in nx.connected_components(g):
            comp=set(comp)
            if not comp&src:continue
            loads=sorted(comp-src)
            if not loads:
                for b in comp:dist[b]=0.
                continue
            idx={b:i for i,b in enumerate(loads)};Y=np.zeros((len(loads),len(loads)),dtype=complex)
            for f,t,z in branches:
                if f not in comp:continue
                y=1./z if abs(z)>1e-12 else 1e12
                for a,b in ((f,t),(t,f)):
                    if a in idx:
                        Y[idx[a],idx[a]]+=y
                        if b in idx:Y[idx[a],idx[b]]-=y
            Z=np.linalg.inv(Y)
            for b in comp:dist[b]=0. if b in src else float(abs(Z[idx[b],idx[b]]))
        out={}
        for d,buses in self.district_buses.items():
            vals=[dist[int(b)] for b in buses if int(b) in dist]
            if vals:out[int(d)]=max(vals)
        return out

    def dispatch_islands(self,net,base,ev,disconnected,islands,*,min_generation_load_ratio=1.0,load_shed=()):
        """gridfix1 (audit L2): dispatch per connected component once relay trips (or a remove_bus outage) split the
        network. dev44 dispatched every generator on one system total, so an island's generators kept their share of
        the whole system load and the slack absorbed the rest (signed slack down to -157 MW in T2 r5).
          slack component: the dev44 proportional rule (power_flow.set_proportional_dispatch: rated x min(1, 1.03 x
            load / capacity)) on the load and the non-slack capacity outside the islands;
          island with generators whose rated capacity covers its connected load (capacity >= ratio x load, ratio as
            protection_aware island_min_generation_load_ratio, default 1.0): its generators share its load on the
            same proportional rule and its largest generator becomes the island's reference (pandapower gen slack),
            so the AC power flow solves the island;
          island without generators, or whose load exceeds their capacity: not supplied; its loads and generators
            are taken out of service.
        Returns one dict per island: buses, generator capacity, connected load, supplied flag and reason."""
        info=[]
        island_buses=set().union(*islands) if islands else set()
        load_p={}
        for idx,row in net.load.iterrows():
            if bool(row['in_service']):load_p[int(row['bus'])]=load_p.get(int(row['bus']),0.)+float(row['p_mw'])
        gen_rows=[(int(i),int(r['bus']),float(r['max_p_mw'])) for i,r in net.gen.iterrows() if bool(r['in_service'])] if len(net.gen) else []
        for buses in islands:
            g=[(i,cap) for i,b,cap in gen_rows if b in buses];cap=sum(c for _,c in g);load=sum(load_p.get(b,0.) for b in buses)
            row={'buses':sorted(buses),'generation_capacity_mw':cap,'load_mw':load}
            if not g:row.update(supplied=False,reason='island_no_generator')
            elif cap+1e-9<float(min_generation_load_ratio)*load:row.update(supplied=False,reason='island_generation_inadequate')
            else:
                ratio=min(1.,max(0.,load*1.03/cap)) if cap>0 else 0.
                for i,_ in g:net.gen.loc[i,'p_mw']=max(0.,float(net.gen.loc[i,'max_p_mw'])*ratio)
                ref=max(g,key=lambda x:(x[1],-x[0]))[0]
                if 'slack' not in net.gen.columns:net.gen['slack']=False
                net.gen.loc[ref,'slack']=True
                row.update(supplied=True,reason='island_own_generation',reference_gen=int(ref))
            if not row['supplied']:self.disconnect_island(net,buses)
            info.append(row)
        if not self.berlin and len(net.gen):
            nonslack=[g for g in self.power['generators'] if not g['is_slack']]
            cfg_cap=float(sum(float(g['p_mw']) for g in nonslack))
            island_cap=sum(cap for _,b,cap in gen_rows if b in island_buses)
            total=self.dispatch_total(base,ev,disconnected)
            # gridfix2 (task 1/2): load shed for voltage collapse or undervoltage is not served, so generation follows
            # the load that stays connected (whatever the dispatch basis). Empty in every state gridfix1 handles.
            shed={int(d) for d in load_shed if d not in disconnected}
            total-=sum(float(base[d])+float(ev[d]) for d in shed)
            total-=sum(float(base[d])+float(ev[d]) for d,bs in self.district_buses.items() if d not in disconnected and d not in shed and bs and all(int(b) in island_buses for b in bs))
            cap_s=cfg_cap-island_cap
            ratio=min(1.,max(0.,total*1.03/cap_s)) if cap_s>0 else 0.
            for i in net.gen.index:
                if int(net.gen.loc[i,'bus']) not in island_buses:net.gen.loc[i,'p_mw']=max(0.,float(net.gen.loc[i,'max_p_mw'])*ratio)
        return info

    def disconnect_island(self,net,buses):
        """gridfix1: an unsupplied island draws nothing: its loads and generators leave service."""
        buses=set(int(b) for b in buses)
        net.load.loc[net.load.bus.isin(buses),'in_service']=False
        if len(net.gen):
            net.gen.loc[net.gen.bus.isin(buses),'in_service']=False
            if 'slack' in net.gen.columns:net.gen.loc[net.gen.bus.isin(buses),'slack']=False

    def make_net(self):
        # dev42-P1: build the RBTS network once and copy it, as the Berlin case already does; the copy
        # holds exactly the tables create_rbts_power_network builds (it was rebuilt at every solve).
        if not self.berlin and self.template is None:
            self.template=create_rbts_power_network(self.power)
        net=deepcopy(self.template)
        net['_evcn_district_buses']=self.district_buses
        return net

    def base_loads(self,time_bin):
        if self.berlin:
            missing=[d for d in self.districts if (d,int(time_bin)) not in self.profile_lookup]
            if missing:raise ValueError(f'Missing Berlin base-profile values in bin {time_bin}: {missing}')
            return {d:self.profile_lookup[d,int(time_bin)]for d in self.districts}
        row=self.profile.iloc[time_bin]
        return {d:float(row[f'bus_{d}_mw'])for d in self.districts}

    def set_loads(self,net,base,ev,base_reactive_multiplier,ev_reactive_multiplier=None):
        """Set P and independently account for ambient/EV reactive demand."""
        if ev_reactive_multiplier is None:
            ev_reactive_multiplier = base_reactive_multiplier
        for d in self.districts:
            indices=self.district_loads[d]
            if len(indices)!=1:raise ValueError('Case adapter requires one aggregate base-load record per district')
            idx=indices[0];base_mw=float(base[d]);ev_mw=float(ev[d]);load=base_mw+ev_mw
            net.load.loc[idx,'p_mw']=load
            net.load.loc[idx,'q_mvar']=(base_mw*float(base_reactive_multiplier)
                                        +ev_mw*float(ev_reactive_multiplier))

    def dispatch(self,net,total):
        if not self.berlin:set_proportional_dispatch(net,float(total),self.power)

    def apply_outage(self,net,district):
        if district not in self.district_buses:raise ValueError(f'Unknown outage district: {district}')
        if self.disconnection_mode=='disconnect_load':  # dev40-G1: load (and chargers) off, bus and branches energised
            net.load.loc[net.load.bus.isin(set(self.district_buses[district])),'in_service']=False;return
        if not self.berlin:
            apply_bus_outage(net,self.power,outage_bus_id=district,allow_slack_reassignment=bool(self.power.get('allow_slack_reassignment',False)));return
        buses=set(self.district_buses[district])
        if buses & set(int(b)for b in net.ext_grid.bus):raise ValueError('Outage would disconnect the external supply bus')
        net.bus.loc[list(buses),'in_service']=False
        net.load.loc[net.load.bus.isin(buses),'in_service']=False
        net.line.loc[net.line.from_bus.isin(buses)|net.line.to_bus.isin(buses),'in_service']=False
        net.trafo.loc[net.trafo.hv_bus.isin(buses)|net.trafo.lv_bus.isin(buses),'in_service']=False
