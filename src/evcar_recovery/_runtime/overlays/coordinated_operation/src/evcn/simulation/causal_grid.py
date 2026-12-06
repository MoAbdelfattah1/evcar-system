"""Elapsed-time grid controls for the chronological engine.

Persistence and action windows use explicit hours internally. Legacy ambiguous
``*_min`` input fields are migrated as their former *implemented* hour values;
the resolved minute values are written to the run configuration. New inputs use
``relay_trip_persistence_minutes`` and ``shed_trigger_persistence_minutes``.
"""
from __future__ import annotations
from collections import defaultdict
import hashlib
import math
import numpy as np
import pandas as pd
import pandapower.topology as topology
import logging
LOGGER=logging.getLogger(__name__)
from evcn.case_studies.power_case import PowerCase
from evcn.simulation.outage import outage_districts_at
from evcn.simulation import gridfix7 as _gf7  # gridfix8 (S44)
from evcn.qos.basic_metrics import calculate_nvd_both

EPS=1e-9

class CausalGrid:
    def __init__(self,config,profile,solve,*,power_load_weight=1.):
        self.config=config;self.case=PowerCase(config,profile);self.solve=solve
        self.electrical_mode=str(
            (config.get('power') or {}).get('electrical_formulation_mode','corrected')
        )
        if self.electrical_mode not in {'corrected','historical_high_response'}:
            raise ValueError(
                "power.electrical_formulation_mode must be 'corrected' or "
                "'historical_high_response'"
            )
        self.historical_raw=self.electrical_mode=='historical_high_response'
        self.dt=float(config['simulation']['time_step_minutes'])/60.
        from evcn.simulation.gridfix7 import bins_per_day as _bpd;self.bins_per_day=_bpd(config['simulation']['time_step_minutes'])  # gridfix7 (S27): one bin count
        self.weight=float(power_load_weight);self.cfg=config.get('grid_reactive',{})
        self.relay=config['_relay_state'];self.shed=config['_shed_state']
        self.relay_since={};self.shed_since=None;self.shed_end=None
        self.scheduled=set();self.relay_dead=set();self.blocked=set()
        self.records=[];self.intervals=[];self.sequence=0;self.now=0.
        self.relay_delay=self._duration('relay_trip_persistence_minutes','relay_trip_persistence_min',30.)
        self.shed_delay=self._duration('shed_trigger_persistence_minutes','shed_trigger_persistence_min',0.)
        if float(self.cfg.get('shed_window_h',.25))<=0:raise ValueError('shed_window_h must be positive')
        self.shed_mode=str(self.cfg.get('shed_trigger_mode','slack')).lower()  # dev40-G3: 'slack' (published) | 'stress'
        if self.shed_mode not in ('slack','stress'):raise ValueError("grid_reactive.shed_trigger_mode must be 'slack' or 'stress'")
        self.last_signature=None;self.last_snapshot=None;self.baseline_cache={};self.solver_calls=0
        # gridfix1 (audit ENGINE_AUDIT_DEV44_20261011, L3): supply gate threshold. A district outside the external
        # grid component counts as supplied only if the AC power flow solved every one of its buses at or above this
        # voltage. Same key precedence and default (0.90 pu) as protection_aware.evaluate_relay_serviceability.
        _pa=config.get('protection_aware') or {}
        self.supply_vm_min=float(_pa.get('voltage_service_threshold_pu',config['power'].get('undervoltage_threshold_pu',.90)))
        self.island_ratio=float(_pa.get('island_min_generation_load_ratio',1.))
        config['execution_semantics']={'engine':'chronological_events_v1','electrical_formulation_mode':self.electrical_mode,'historical_raw_ac_dc_fallback':self.historical_raw,'relay_trip_persistence_minutes':60*self.relay_delay,'shed_trigger_persistence_minutes':60*self.shed_delay,'shed_window_h':float(self.cfg.get('shed_window_h',.25)),'control_evaluation':'at actual load, scheduled-outage, expiry and persistence-boundary events; re-solve before delivery','power_bin_reporting':'duration-weighted observed states','legacy_ambiguous_persistence_fields':'migrated from historically implemented hours when explicit minute field absent','supply_gate':(f'gridfix1: per connected component; external grid component supplied; island supplied only with adequate own generation and AC voltage >= {self.supply_vm_min} pu at every district bus' if not self.historical_raw else 'historical audit-only: no corrected island adequacy/voltage gate'),'shed_trigger_direction':'gridfix1: import overload only; reverse flow exceedance recorded, never shed'}
        # gridfix2 (task 1): voltage collapse. When the AC power flow has no solution, district loads are shed one at
        # a time, farthest from generation first (Thevenin impedance, PowerCase.electrical_distance), and the network
        # is solved again until the AC flow converges; the shed districts are blocked ('voltage_collapse') until a
        # later evaluation finds that the network converges with them restored. Always active: no switch. Following
        # AC cascading failure models that shed load when the flow does not converge and black out what cannot be
        # solved (Noebels, Preece and Panteli 2022, IEEE Systems Journal 16(1) 374-385, doi:10.1109/JSYST.2020.3037400;
        # Gharebaghi et al. 2021, IEEE TPWRS 36(6) 5645-5656, doi:10.1109/TPWRS.2021.3075210; Khodadadi Arpanahi and
        # Capitanescu 2026, IEEE TPWRS 41(1) 214-228, doi:10.1109/TPWRS.2025.3597345).
        self.collapse=set();self.load_estimate={}
        # gridfix2 (task 2): undervoltage load shedding (switch grid_reactive.undervoltage_load_shedding_enabled,
        # default off). A district whose lowest bus voltage stays below the threshold (default 0.90 pu, the lower
        # limit for 110 to 300 kV connection points in Commission Regulation (EU) 2017/1485, Annex II, Table 1, and the
        # minus 10 % limit of EN 50160) for the delay is shed at district level, lowest voltage first, one at a time
        # (undervoltage load shedding relays: Gharebaghi et al. 2021, doi:10.1109/TPWRS.2021.3075210).
        self.uv_enabled=bool(self.cfg.get('undervoltage_load_shedding_enabled',False))
        self.uv_threshold=float(self.cfg.get('undervoltage_load_shedding_threshold_pu',.90))
        self.uv_delay=float(self.cfg.get('undervoltage_load_shedding_delay_minutes',30.))/60.
        if not (0.<self.uv_threshold<1.5) or self.uv_delay<0 or not math.isfinite(self.uv_delay):raise ValueError('grid_reactive.undervoltage_load_shedding_threshold_pu must be in (0, 1.5) and undervoltage_load_shedding_delay_minutes >= 0')
        self.uv_shed=set();self.uv_since={}
        # gridfix2 (task 4): transformer relays. dev44 configs set grid_reactive.relay_trip_transformers_enabled but
        # no code read it; it now trips transformers on the line rule (loading of the rating above the trip fraction
        # for the persistence time, same reset rule). A network without transformers cannot honour it.
        self.trafo_relays=bool(self.cfg.get('relay_trip_transformers_enabled',False))
        if self.trafo_relays and not (self.case.berlin and len(self.case.template.trafo)):
            raise ValueError('grid_reactive.relay_trip_transformers_enabled is true, but this network has no transformers '
                             '(the RBTS six district network is built from lines only, power_flow.create_rbts_power_network); '
                             'remove the key or set it to false')
        self.trafo_since={}
        # gridfix3 (task A): emergency shedding granularity for voltage collapse and undervoltage shedding.
        #   'district' (default): the gridfix2 rule, whole districts (byte identical outputs).
        #   'stepwise': the literature practice of shedding a fixed share of the pre-shedding load per step at most
        #   emergency_shed_max_steps times, then tripping the whole load: AC-CFM (Noebels, Preece and Panteli 2022,
        #   doi:10.1109/JSYST.2020.3037400; code github.com/mnoebels/AC-CFM commit 48eebaa, get_default_settings.m:13-14
        #   uvls_per_step = 0.05, uvls_max_steps = 5; accfm.m:503-530) and Gharebaghi et al. 2021
        #   (doi:10.1109/TPWRS.2021.3075210, Sec. III eq. (1), k_shed^max = 5). Each district is split into
        #   1/step_fraction equal feeders (base load shared equally; every charging location assigned to one feeder by a
        #   seed free rule, build_feeder_map); shedding k steps switches off whole feeders.
        # gridfix3 (task B): the fixes for the chronological path (baseline shedding state, no 0 pu as a voltage,
        # island generation above rating). LegacyDayGrid switches them off so legacy_daily behaves as in gridfix2.
        self.gridfix3_fixes=not self.historical_raw
        # gridfix3 (check S4, review F17): relay and load shedding decisions must never read a solve without an AC
        # solution. grid_reactive.non_ac_control_policy 'error' (default): with relays or shedding enabled, a decision
        # state that has no AC solution even after emergency shedding stops the run; 'warn': logged loudly, recorded
        # as event non_ac_decision_state, and no relay or shedding decision is taken on that state.
        self.non_ac_policy=str(self.cfg.get('non_ac_control_policy','error')).lower()
        if self.non_ac_policy not in ('error','warn'):raise ValueError("grid_reactive.non_ac_control_policy must be 'error' or 'warn'")
        self.vshed_mode=str(self.cfg.get('emergency_shed_mode','district')).lower()
        if self.vshed_mode not in ('district','stepwise'):raise ValueError("grid_reactive.emergency_shed_mode must be 'district' or 'stepwise'")
        self.stepwise=self.vshed_mode=='stepwise'
        self.step=float(self.cfg.get('emergency_shed_step_fraction',.05))
        self.max_steps=int(self.cfg.get('emergency_shed_max_steps',5))
        if not (0.<self.step<=.5) or abs(1./self.step-round(1./self.step))>1e-9:raise ValueError('grid_reactive.emergency_shed_step_fraction must be 1/n for an integer n >= 2 (default 0.05)')
        self.n_feeders=int(round(1./self.step))
        if not (1<=self.max_steps<=self.n_feeders//2):raise ValueError('grid_reactive.emergency_shed_max_steps must be between 1 and half the number of feeders (1/step_fraction)')
        self.c_steps={};self.u_steps={}  # collapse feeders 1..c, undervoltage feeders n-u+1..n per district
        self.feeder_loads={};self.feeder_estimate={};self.feeder_map={}
        self.uls_resolution=.005  # Gharebaghi et al. 2021, Sec. V p.5653: uniform load shedding in 0.5 % steps
        if self.stepwise:
            config['execution_semantics'].update(emergency_shed_mode='gridfix3: stepwise',emergency_shed_step_fraction=self.step,emergency_shed_max_steps=self.max_steps,emergency_shed_feeders_per_district=self.n_feeders)
        config['execution_semantics'].update(voltage_collapse=('historical audit-only: raw AC/DC fallback; corrected emergency collapse shedding disabled' if self.historical_raw else 'gridfix2: no AC solution -> shed district loads one at a time, largest Thevenin impedance from generation first, until AC converges; re-evaluated at every control evaluation'),
            undervoltage_load_shedding=(f'gridfix2: on, {self.uv_threshold} pu for {60*self.uv_delay:g} min, district level, lowest voltage first' if self.uv_enabled else 'gridfix2: off'),
            transformer_relays=('gridfix2: on, line rule on transformer rating' if self.trafo_relays else 'off'))

    def _duration(self,new,old,default_minutes):
        minutes=float(self.cfg[new]) if new in self.cfg else 60.*float(self.cfg[old]) if old in self.cfg else default_minutes
        if minutes<0 or not math.isfinite(minutes):raise ValueError(f'Invalid {new}')
        return minutes/60.

    def _calendar(self,t):
        d=int(math.floor((t+EPS)/24.))+1;return d,t-(d-1)*24.

    def _tripped_any(self):
        """gridfix2: a relay has opened a line or (task 4) a transformer."""
        return bool(self.relay._tripped or self.relay._tripped_trafos)

    def _voltage_shed(self):
        """gridfix2: districts whose load is shed for voltage collapse (task 1) or undervoltage (task 2)."""
        return set(self.collapse)|set(self.uv_shed)

    def grid_dead(self):
        """gridfix2: districts without supply for a grid reason drivers learn only on arrival (relay isolation,
        island without supply, voltage collapse, undervoltage); the same role relay_dead had in dev44."""
        return set(self.relay_dead)|self._voltage_shed()

    def _state_key(self):
        key=(tuple(sorted(self.scheduled)),tuple(sorted(self.relay._tripped)),self.shed._active_shed_district,
                tuple(sorted(self.relay._tripped_trafos)),tuple(sorted(self.collapse)),tuple(sorted(self.uv_shed)))
        if self.stepwise:key+=(tuple(sorted(self.c_steps.items())),tuple(sorted(self.u_steps.items())))  # gridfix3
        return key

    # ---- gridfix3 (task A): feeder model for stepwise shedding -------------------------------------------------
    @staticmethod
    def _stable_hash(text):
        return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'big')

    def build_feeder_map(self,stations,agents):
        """gridfix3: assign every charging location to one of the n feeders of its district, without any random
        draw. Locations: public stations (weight = number of charging points), the home charging point of every agent
        with home charging and the work charging point of every agent with work charging. Per district and kind the
        locations are ordered by a SHA-256 hash of their id ('public:<station_id>', 'home:<agent_id>',
        'work:<agent_id>'); a location takes the feeder holding the midpoint of its share of the cumulative weight, so
        feeders 1..k hold k/n of the district's charging points of that kind to within one location. The rule depends
        only on the location ids and the set of locations, never on the run seed."""
        groups=defaultdict(list)
        for d,sid,w in stations:groups[(int(d),'public')].append((f'public:{int(sid)}',int(sid),max(1,int(w))))
        for a in agents:
            if getattr(a,'has_home_charging',False):groups[(int(a.home_district),'home')].append((f'home:{int(a.agent_id)}',int(a.agent_id),1))
            if getattr(a,'has_work_charging',False) and a.work_district is not None:groups[(int(a.work_district),'work')].append((f'work:{int(a.agent_id)}',int(a.agent_id),1))
        self.feeder_map={}
        for (d,kind),rows in groups.items():
            rows.sort(key=lambda r:(self._stable_hash(r[0]),r[0]));total=sum(r[2] for r in rows);cum=0
            for _,ident,w in rows:
                self.feeder_map[(d,kind,ident)]=min(self.n_feeders,int(math.floor(self.n_feeders*(cum+w/2.)/total))+1);cum+=w
        return self.feeder_map

    def feeder_of(self,r):
        """Feeder (1..n) of the charging location of request r; a location missing from the map gets the hash rule."""
        kind=str(r.location_kind);ident=int(r.station_id) if (kind=='public' and r.station_id is not None) else int(r.agent.agent_id)
        key=(int(r.district_id),kind,ident);f=self.feeder_map.get(key)
        if f is None:f=self.feeder_map[key]=self._stable_hash(f'{kind}:{ident}')%self.n_feeders+1
        return f

    def _dark(self,d,cs=None,us=None):
        """Shed feeders of district d: collapse sheds feeders 1..c, undervoltage sheds n-u+1..n (opposite ends, so
        one never renumbers the other)."""
        c=(self.c_steps if cs is None else cs).get(d,0);u=(self.u_steps if us is None else us).get(d,0)
        return set(range(1,c+1))|set(range(self.n_feeders-u+1,self.n_feeders+1)) if (c or u) else set()

    def feeder_dark_reason(self,r):
        """Reason a request's own feeder is without supply ('voltage_collapse' or 'undervoltage'), or None."""
        d=int(r.district_id)
        if not (self.c_steps.get(d) or self.u_steps.get(d)):return None
        f=self.feeder_of(r)
        if f<=self.c_steps.get(d,0):return 'voltage_collapse'
        if f>self.n_feeders-self.u_steps.get(d,0):return 'undervoltage'
        return None

    def partially_shed_districts(self):
        return sorted(d for d in set(self.c_steps)|set(self.u_steps) if self.c_steps.get(d) or self.u_steps.get(d))

    def shed_fraction(self,d):
        """Share of district d's customers (base load and charging points) without supply for a voltage reason."""
        if d in self.collapse or d in self.uv_shed:return 1.
        return len(self._dark(d))/self.n_feeders

    def _update_feeder_estimates(self,before):
        """Keep, for every feeder that is dark, the EV load it carried when it went dark (restoration test)."""
        for d in self.case.districts:
            now=set(range(1,self.n_feeders+1)) if (d in self.collapse or d in self.uv_shed) else self._dark(d)
            for f in now-before.get(d,set()):self.feeder_estimate[(d,f)]=float(self.feeder_loads.get((d,f),0.))
            for f in before.get(d,set())-now:self.feeder_estimate.pop((d,f),None)

    def _dark_map(self):
        return {d:(set(range(1,self.n_feeders+1)) if (d in self.collapse or d in self.uv_shed) else self._dark(d)) for d in self.case.districts}

    def _with_feeder_estimates(self,loads,feeder_loads,feeders):
        """Trial loads with the EV load each restored feeder had when it went dark (its measured load is about zero
        while it is dark), as _with_estimates does for whole districts."""
        out=dict(loads);fl=dict(feeder_loads)
        for d,f in feeders:
            est=float(self.feeder_estimate.get((d,f),0.));m=float(fl.get((d,f),0.))
            if est>m:out[d]=float(out.get(d,0.))+est-m;fl[(d,f)]=est
        return out,fl

    def advance_clock(self,t):
        self.now=t;day,hour=self._calendar(t)
        before=(tuple(sorted(self.scheduled)),tuple(sorted(self.relay._tripped)),self.shed._active_shed_district,tuple(sorted(self.relay._tripped_trafos)))
        self.scheduled=outage_districts_at(day,hour,self.config.get('outage',{}))
        if self.shed_end is not None and t>=self.shed_end-EPS:
            self._record(t,'shed_end',district_id=self.shed._active_shed_district)
            self.shed._active_shed_district=None;self.shed_end=None;self.shed_since=None
        reset=float(self.cfg.get('relay_reset_after_h',0.) or 0.)
        if reset>0:
            for lid,start in list(self.relay._trip_time_h.items()):
                if t>=start+reset-EPS:
                    self.relay._tripped.discard(lid);self.relay._trip_time_h.pop(lid,None);self.relay_since.pop(lid,None)
                    _nm=str(self.case.template.line.loc[lid,'name']) if self.case.template is not None and lid in self.case.template.line.index else ''  # gridfix2: dev44 wrote ''
                    self.relay._reset_log.append({
                        'line_id':lid,'line_name':_nm,'day':day,'hour_in_day':hour,
                        'absolute_time_h':float(t),'trip_age_h':t-start,
                        'reason':'configured_unconditional_reclose',
                    })
                    self._record(t,'relay_reset',line_id=lid)
            for tid,start in list(self.relay._trafo_trip_time_h.items()):  # gridfix2 (task 4): same reset rule as lines
                if t>=start+reset-EPS:
                    self.relay._tripped_trafos.discard(tid);self.relay._trafo_trip_time_h.pop(tid,None);self.trafo_since.pop(tid,None)
                    self.relay._reset_log.append({
                        'line_id':None,'line_name':str(self.case.template.trafo.loc[tid,'name']),
                        'day':day,'hour_in_day':hour,'absolute_time_h':float(t),
                        'trip_age_h':t-start,'reason':'configured_unconditional_reclose',
                        'element':'trafo','trafo_id':tid,
                    })
                    self._record(t,'relay_reset',trafo_id=tid)
        after=(tuple(sorted(self.scheduled)),tuple(sorted(self.relay._tripped)),self.shed._active_shed_district,tuple(sorted(self.relay._tripped_trafos)))
        if before!=after:
            net,_,_=self._net(t,{})
            self.relay_dead=self._supply_gate(net,solved=False)  # gridfix1 (L3): was topology only, any generator counted as supply
        self._publish()

    def _record(self,t,kind,**kw):
        self.sequence+=1;self.records.append({'sequence':self.sequence,'absolute_time_h':float(t),'event':kind,**kw})

    def _publish(self):
        self.blocked=set(self.scheduled)|set(self.relay_dead)|self._voltage_shed()  # gridfix2: + voltage collapse, undervoltage
        if self.shed._active_shed_district is not None:self.blocked.add(int(self.shed._active_shed_district))
        self.config['_relay_voltage_isolated_districts']=set(self.relay_dead)
        self.config['_relay_isolated_by_bin']={}
        self.config['_causal_live_blocked']=set(self.blocked)

    def block_reason(self,d):
        if d in self.scheduled:return 'scheduled_outage'
        if d==self.shed._active_shed_district:return 'load_shedding'
        if d in self.collapse:return 'voltage_collapse'  # gridfix2 (task 1)
        if d in self.uv_shed:return 'undervoltage'  # gridfix2 (task 2)
        # gridfix1: a district can now also lose supply in an island left by a remove_bus outage with no relay trip
        return 'relay_isolation' if self._tripped_any() else 'island_no_supply'

    def _net(self,t,loads,*,baseline=False,voltage_shed=None,feeder_state=None,feeder_loads=None):
        day,hour=self._calendar(t);time_bin=min(int(hour/self.dt+EPS),self.bins_per_day-1)  # gridfix7 (S27)
        net=self.case.make_net();base=self.case.base_loads(time_bin)
        ev={d:0. if baseline else float(loads.get(d,0.))*self.weight for d in self.case.districts}
        power_cfg = self.config['power']
        # Direct unit/integration constructors do not necessarily pass through
        # master._prepare_runtime_config.  Apply the same documented defaults at
        # this entry point so the physical rule is complete on every code path.
        base_rm=math.tan(math.acos(float(power_cfg.get('base_power_factor', power_cfg.get('power_factor', 0.90)))))
        ev_rm=math.tan(math.acos(float(power_cfg.get('evse_power_factor', 0.99))))
        off=set(self.scheduled)
        if self.shed._active_shed_district is not None:off.add(int(self.shed._active_shed_district))
        # gridfix2 (task 1/2): districts whose load is shed for voltage reasons (the applied set unless a trial
        # passes its own); their load leaves service and generation follows the load that stays connected.
        vs={int(d) for d in (self._voltage_shed() if voltage_shed is None else voltage_shed) if int(d) not in off}
        if self.stepwise:
            # gridfix3 (task A): shed feeders take their share of the base load and their own EV load out of the flow
            cs,us=(self.c_steps,self.u_steps) if feeder_state is None else feeder_state
            fl=self.feeder_loads if feeder_loads is None else feeder_loads
            base=dict(base);ev=dict(ev)
            for d in self.case.districts:
                dark=self._dark(d,cs,us)
                if not dark or d in off or d in vs:continue
                base[d]=float(base[d])*(1.-len(dark)/self.n_feeders)
                ev[d]=max(0.,float(ev[d])-self.weight*sum(float(fl.get((d,f),0.)) for f in dark))
        total=self.case.dispatch_total(base,ev,off)
        if vs:total-=sum(float(base[d])+float(ev[d]) for d in vs)
        self.case.set_loads(net,base,ev,base_rm,ev_rm);self.case.dispatch(net,total)  # gridfix26 A9; dispatch P unchanged
        for d in off:self.case.apply_outage(net,d)
        for d in sorted(vs):self.case.disconnect_district_load(net,d)
        for lid in self.relay._tripped:
            if lid in net.line.index:net.line.loc[lid,'in_service']=False
        for tid in self.relay._tripped_trafos:  # gridfix2 (task 4)
            if tid in net.trafo.index:net.trafo.loc[tid,'in_service']=False
        # gridfix1 (audit L2, power_case.py:80-88 and causal_grid.py:85-87 in dev44): dispatch per connected
        # component. Islands can only exist after a relay trip or a remove_bus outage; otherwise the dev44 dispatch
        # above stands unchanged (identity with every paper run, where relays and shedding are off).
        net['_evcn_islands']=[]
        if not self.historical_raw and (
            self._tripped_any() or (off and self.case.disconnection_mode=='remove_bus')
        ):
            islands=self.case.energised_islands(net)
            if islands:net['_evcn_islands']=self.case.dispatch_islands(net,base,ev,off,islands,min_generation_load_ratio=self.island_ratio,load_shed=vs)
        net['_evcn_build']=(t,dict(loads),bool(baseline),frozenset(vs))  # gridfix2: lets _solve rebuild with more load shed
        if self.stepwise:net['_evcn_build_feeders']=(dict(cs),dict(us),dict(fl))  # gridfix3
        return net,base,ev

    @staticmethod
    def _replace_net(dst,src):
        for k in list(dst.keys()):
            if k not in src:del dst[k]
        for k,v in src.items():dst[k]=v

    def _emergency_shed(self,net):
        """gridfix2 (task 1): the AC power flow of `net` has no solution (voltage collapse). Shed district loads one
        at a time, in descending electrical distance from generation (Thevenin impedance at the district's buses,
        PowerCase.electrical_distance; ties: larger load first, then lower district id), rebuilding and solving after
        each, until the AC flow converges (AC cascading failure models shed load when the flow does not converge:
        Noebels, Preece and Panteli 2022, doi:10.1109/JSYST.2020.3037400; Gharebaghi et al. 2021,
        doi:10.1109/TPWRS.2021.3075210; Khodadadi Arpanahi and Capitanescu 2026, doi:10.1109/TPWRS.2025.3597345).
        If no shed restores convergence every candidate stays shed, so no district is ever supplied in a state
        without an AC solution. The net is replaced in place; the shed list is in net['_evcn_collapse_extra']."""
        t,loads,baseline,vs=net['_evcn_build']
        dist=self.case.electrical_distance(net)
        load_mw={}
        for b,p,on in zip(net.load.bus,net.load.p_mw,net.load.in_service):
            d=self.case.bus_to_district.get(int(b))
            if d is not None and bool(on):load_mw[d]=load_mw.get(d,0.)+float(p)
        cand=sorted((d for d in self.case.districts if d in dist and load_mw.get(d,0.)>EPS and d not in vs),key=lambda d:(-dist[d],-load_mw[d],d))
        shed=[];vm=line=mode=None;new=None
        for d in cand:
            shed.append(d)
            new,_,_=self._net(t,loads,baseline=baseline,voltage_shed=set(vs)|set(shed))
            vm,line,mode=self.solve(new);self.solver_calls+=1
            if mode=='ac':break
        if new is None:return self.solve(net)
        self._replace_net(net,new)
        net['_evcn_collapse_extra']=[{'district_id':d,'rank':i+1,'thevenin_pu':dist[d],'load_mw':load_mw[d]} for i,d in enumerate(shed)]
        net['_evcn_collapse_converged']=mode=='ac'
        return vm,line,mode

    def _uls_voltages(self,net):
        """gridfix3: Gharebaghi et al. 2021 (Sec. III, p.5648): when the AC flow diverges, uniform load shedding (ULS)
        of all loads gives an auxiliary converged state whose voltages identify the candidate buses for undervoltage
        load shedding, which is then applied to the pre-ULS network. The smallest uniform share on their 0.5 % grid
        (Sec. V, p.5653) is found by bisection instead of 0.5 % increments (same result when convergence is monotone
        in the shed share). Returns (share, vm) or (None, None) when even shedding all load does not converge."""
        from copy import deepcopy
        def trial(i):
            x=min(1.,i*self.uls_resolution);n=deepcopy(net)
            n.load['p_mw']=n.load['p_mw']*(1.-x);n.load['q_mvar']=n.load['q_mvar']*(1.-x)
            vm,_,mode=self.solve(n);self.solver_calls+=1
            return mode=='ac',vm
        hi=int(round(1./self.uls_resolution));ok,vm=trial(hi)
        if not ok:return None,None
        lo=0;best=vm  # lo: known to fail (the caller's solve)
        while hi-lo>1:
            mid=(lo+hi)//2;ok,v=trial(mid)
            if ok:hi,best=mid,v
            else:lo=mid
        return hi*self.uls_resolution,best

    def _emergency_shed_stepwise(self,net):
        """gridfix3 (task A, stepwise): the AC power flow of `net` has no solution. Following Gharebaghi et al. 2021
        (doi:10.1109/TPWRS.2021.3075210, Sec. III and Fig. 1, layer L_div): (1) an auxiliary uniform load shedding
        state (_uls_voltages) identifies the candidate districts, those with a bus below the undervoltage threshold
        (gamma = 0, their validation case, p.5650), ordered by voltage; when none is below, the district with the
        lowest voltage; (2) on the network as it was, one step (one feeder, step_fraction of the pre-shedding load,
        AC-CFM accfm.m:511-513) is shed at every candidate at once, then the flow is solved again, until it converges
        or the candidates reach emergency_shed_max_steps. (3) There both references black out the whole island
        (Gharebaghi Sec. III: 'the island is assumed to have a complete blackout'; AC-CFM accfm.m:802-811 trips the
        island when its OPF fails). The engine instead continues with the gridfix2 district rule from the stepwise
        state: whole districts, farthest from generation first, until the flow converges (if nothing converges every
        candidate stays shed, so no district is supplied in a state without an AC solution). Replaces `net` in place;
        rows in net['_evcn_collapse_extra'], the new state in net['_evcn_collapse_state']."""
        t,loads,baseline,vs=net['_evcn_build'];cs0,us0,fl=net['_evcn_build_feeders']
        load_mw={}
        for b,pw,on in zip(net.load.bus,net.load.p_mw,net.load.in_service):
            d=self.case.bus_to_district.get(int(b))
            if d is not None and bool(on):load_mw[d]=load_mw.get(d,0.)+float(pw)
        live=[d for d in self.case.districts if load_mw.get(d,0.)>EPS and d not in vs]
        share,uvm=self._uls_voltages(net)
        uls_v={}
        if uvm is not None:
            for d in live:
                v=self._min_vm(net,uvm,d)
                if v is not None:uls_v[d]=v
        cand=sorted((d for d in uls_v if uls_v[d]<self.uv_threshold),key=lambda d:(uls_v[d],d))
        if not cand and uls_v:cand=[min(uls_v,key=lambda d:(uls_v[d],d))]
        cs=dict(cs0);whole=[];vm=line=mode=None;new=None;steps=0
        while True:
            grow=[d for d in cand if cs.get(d,0)<self.max_steps]
            if not grow:break
            for d in grow:cs[d]=cs.get(d,0)+1
            new,_,_=self._net(t,loads,baseline=baseline,voltage_shed=set(vs),feeder_state=(cs,us0),feeder_loads=fl)
            vm,line,mode=self.solve(new);self.solver_calls+=1;steps+=1
            if mode=='ac':break
        dist={}
        if mode!='ac':
            dist=self.case.electrical_distance(net)
            order=sorted((d for d in live if d in dist),key=lambda d:(-dist[d],-load_mw[d],d))
            for d in order:
                whole.append(d)
                new,_,_=self._net(t,loads,baseline=baseline,voltage_shed=set(vs)|set(whole),feeder_state=({k:v for k,v in cs.items() if k not in whole},us0),feeder_loads=fl)
                vm,line,mode=self.solve(new);self.solver_calls+=1
                if mode=='ac':break
        if new is None:return self.solve(net)
        self._replace_net(net,new)
        rank={d:i+1 for i,d in enumerate(cand)}
        for d in whole:rank.setdefault(d,len(rank)+1)
        rows=[]
        for d in sorted(set(cand)|set(whole),key=lambda d:rank[d]):
            if d not in whole and cs.get(d,0)==cs0.get(d,0):continue
            rows.append({'district_id':d,'rank':rank[d],'thevenin_pu':dist.get(d),'load_mw':load_mw.get(d,0.),'uls_vm_pu':uls_v.get(d),'uls_share':share,
                         'steps_before':cs0.get(d,0),'steps_after':(self.n_feeders if d in whole else cs.get(d,0)),'whole_district':d in whole})
        net['_evcn_collapse_extra']=rows
        net['_evcn_collapse_state']=({d:k for d,k in cs.items() if k>0 and d not in whole},set(whole))
        net['_evcn_collapse_converged']=mode=='ac';net['_evcn_collapse_step_rounds']=steps
        return vm,line,mode

    def _solve(self,net,*,emergency=True):
        """gridfix1 (audit L3/L4): solve, then check every supplied island. An island counts as supplied only if
        the AC power flow gave each of its district buses a voltage >= supply_vm_min. A DC fallback or failed solve
        gives no voltage magnitude (the solver writes 0 pu), so islands are then not supplied. Failing islands leave
        service and the net is solved again, so the reported flow never carries load the gate calls unsupplied.
        gridfix2 (task 1): dev44 and gridfix1 kept the external grid component supplied by topology under a DC
        fallback. Now a solve without an AC solution sheds district loads (_emergency_shed) until it converges;
        `emergency=False` (counterfactual baseline solves only) keeps the plain solve."""
        vm,line,mode=self.solve(net)
        if self.historical_raw:
            return vm,line,mode
        net['_evcn_collapse_extra']=[]
        if mode!='ac' and emergency and net.get('_evcn_build') is not None:
            first=mode;vm,line,mode=(self._emergency_shed_stepwise if self.stepwise else self._emergency_shed)(net);net['_evcn_mode_without_shedding']=first  # gridfix3: stepwise option
        live=[i for i in (net.get('_evcn_islands') or []) if i['supplied']]
        failed=[i for i in live if not (mode=='ac' and all(math.isfinite(float(vm[b])) and float(vm[b])>=self.supply_vm_min for b in i['buses'] if b in self.case.bus_to_district))]
        # gridfix3 (task B4): the island adequacy test (dispatch_islands) compares rated capacity with load, and the
        # island's reference generator takes the losses. An island whose AC solution needs more than the rated output
        # of its generators cannot run (AC-CFM sheds load in such an island down to capacity / (1 + P_overhead),
        # P_overhead = 0.1, accfm.m:325-339, get_default_settings.m:16); at district level it is not supplied, the
        # same outcome as the existing inadequacy rule. Every such case is recorded.
        if mode=='ac' and live and self.gridfix3_fixes:
            over=self._island_generation_excess(net,[i for i in live if i not in failed])
            for i,p,cap in over:
                failed.append(i);i['reason_detail']=f'generation {p:.3f} MW above rating {cap:.3f} MW'
            net['_evcn_island_excess']=[{'island_buses':list(i['buses']),'generation_mw':p,'rating_mw':cap,'reference_gen':i.get('reference_gen')} for i,p,cap in over]
        if failed:
            for i in failed:
                self.case.disconnect_island(net,i['buses']);i['supplied']=False
                i['reason']=('island_generation_above_rating' if i.get('reason_detail') else 'island_voltage_below_threshold') if mode=='ac' else f'island_voltage_unknown_{mode}'
            vm,line,mode=self.solve(net);self.solver_calls+=1
        return vm,line,mode

    def _island_generation_excess(self,net,islands):
        """gridfix3 (task B4): supplied islands whose solved generator output exceeds the sum of their ratings."""
        out=[]
        res=getattr(net,'res_gen',None)
        if res is None or not len(res) or not len(net.gen):return out
        for i in islands:
            rows=[g for g in net.gen.index if int(net.gen.loc[g,'bus']) in set(i['buses']) and bool(net.gen.loc[g,'in_service'])]
            if not rows:continue
            p=sum(float(res.loc[g,'p_mw']) for g in rows if g in res.index and math.isfinite(float(res.loc[g,'p_mw'])))
            cap=sum(float(net.gen.loc[g,'max_p_mw']) for g in rows)
            if p>cap*(1.+1e-6)+1e-6:out.append((i,p,cap))
        return out

    def _supply_gate(self,net,*,solved=True):
        """gridfix1 (audit L3, replaces dev44 _isolation at causal_grid.py:111-121): districts, other than the
        scheduled and shed ones, with a bus in an island that is not supplied. dev44 counted any island holding a
        generator bus as supplied without an adequacy or voltage test (34.7 MWh charged at no voltage in T2 r3)."""
        islands=net.get('_evcn_islands') or []
        if not islands:return set()
        if not solved and any(i['supplied'] for i in islands):
            self._solve(net);self.solver_calls+=1
        dead={int(b) for i in islands if not i['supplied'] for b in i['buses']}
        off=set(self.scheduled)
        if self.shed._active_shed_district is not None:off.add(int(self.shed._active_shed_district))
        return {d for d,buses in self.case.district_buses.items() if d not in off and buses and any(int(b) in dead for b in buses)}

    def _slack_component_districts(self,net):
        """gridfix1: districts fed by the external grid component; only their load changes the slack import."""
        isl={int(b) for i in (net.get('_evcn_islands') or []) for b in i['buses']}
        return {d for d,buses in self.case.district_buses.items() if not any(int(b) in isl for b in buses)}

    def _stress_pick(self,net,mode='ac'):
        """dev40-G3: most stressed connected district as (district, reason, value), or (None, None, None).
        gridfix3 (task B2): after a solve without AC solution net.res_bus holds no voltage magnitude (pandapower's DC
        flow writes a flat profile), so the voltage criterion is skipped there; the thermal one is kept."""
        v_thr=float(self.cfg.get('shed_voltage_trigger_pu',.90));l_thr=100.*float(self.cfg.get('shed_tlr_trigger_fraction',1.))
        worst_v=None;worst_l=None
        for d in self.case.districts:
            if d in self.blocked:continue
            for b in self.case.district_buses[d]:
                if b not in net.res_bus.index or not bool(net.bus.loc[b,'in_service']):continue
                if mode!='ac' and self.gridfix3_fixes:break
                v=float(net.res_bus.loc[b,'vm_pu'])
                if math.isfinite(v) and v>EPS and v<v_thr and (worst_v is None or v<worst_v[0]):worst_v=(v,d)
            for i in self.case.district_lines.get(d,[]):
                if i not in net.res_line.index or not bool(net.line.loc[i,'in_service']):continue
                l=float(net.res_line.loc[i,'loading_percent'])
                if math.isfinite(l) and l>l_thr and (worst_l is None or l>worst_l[0]):worst_l=(l,d)
        if worst_v is not None:return worst_v[1],'voltage_stress',worst_v[0]
        if worst_l is not None:return worst_l[1],'thermal_stress',worst_l[0]/100.
        return None,None,None

    def _note_voltage_state(self,net):
        """gridfix2: mark the last solve record when that solve needed emergency load shedding (task 1), i.e. the
        state it describes had no AC solution with the loads as they were."""
        extra=net.get('_evcn_collapse_extra') or []
        if extra:self.records[-1].update(collapse_extra_districts=[r['district_id'] for r in extra],collapse_converged=bool(net.get('_evcn_collapse_converged')),solver_without_shedding=net.get('_evcn_mode_without_shedding'))
        if self.collapse or self.uv_shed:self.records[-1].update(voltage_collapse=sorted(self.collapse),undervoltage=sorted(self.uv_shed))
        if self.stepwise and (self.c_steps or self.u_steps):self.records[-1].update(collapse_feeders_shed=dict(sorted(self.c_steps.items())),undervoltage_feeders_shed=dict(sorted(self.u_steps.items())))  # gridfix3
        if extra and self.stepwise:self.records[-1].update(collapse_extra_steps={r['district_id']:r['steps_after'] for r in extra})
        for x in net.get('_evcn_island_excess') or []:self._record(self.now,'island_generation_above_rating',**x)  # gridfix3 (task B4)

    def _with_estimates(self,loads,districts):
        """gridfix2: interval loads with the EV load each restored district had when it was shed (its measured load
        is zero while it is blocked), so a restoration test does not assume an empty district."""
        out=dict(loads)
        for d in districts:out[d]=max(float(out.get(d,0.)),float(self.load_estimate.get(d,0.)))
        return out

    def _min_vm(self,net,vm,d):
        vals=[float(vm[b]) for b in self.case.district_buses[d] if b < len(vm) and bool(net.bus.loc[b,'in_service'])]
        vals=[v for v in vals if math.isfinite(v) and v>EPS]
        return min(vals) if vals else None

    def _voltage_controls(self,t,source_t,loads,net,base,ev,vm,line,mode,observation_start,*,allow_uv=True):
        """gridfix2 (task 1 and task 2) at a control evaluation.
        Task 1: the set of districts shed for voltage collapse is decided again from scratch: the network is solved
        with every collapse district restored (EV load estimated as when it was shed); _emergency_shed gives the
        districts that must stay shed (none when the AC flow converges). Events voltage_collapse_shed and
        voltage_collapse_restore go to grid_control_timeline.csv.
        Task 2 (switch): a shed undervoltage district is restored when a trial solve with it restored gives all its
        buses at least the threshold; a district whose lowest bus voltage stays below the threshold for the delay is
        shed, lowest voltage first, one at a time, re-solving after each (undervoltage load shedding relays:
        Gharebaghi et al. 2021, doi:10.1109/TPWRS.2021.3075210; threshold from Commission Regulation (EU) 2017/1485,
        Annex II, and EN 50160). Returns the final net state and whether the shed sets changed."""
        if self.stepwise:return self._voltage_controls_stepwise(t,source_t,loads,net,base,ev,vm,line,mode,observation_start,allow_uv=allow_uv)  # gridfix3
        day,hour=self._calendar(t);changed=False
        extra=list(net.get('_evcn_collapse_extra') or [])
        if self.collapse or extra:
            if self.collapse:
                trial,_,_=self._net(source_t,self._with_estimates(loads,self.collapse),voltage_shed=self.uv_shed)
                self._solve(trial);self.solver_calls+=1
                rows=list(trial.get('_evcn_collapse_extra') or [])
            else:rows=extra
            new={int(r['district_id']) for r in rows}
            if new!=self.collapse:
                for r in rows:
                    if r['district_id'] not in self.collapse:
                        self.load_estimate[r['district_id']]=float(loads.get(r['district_id'],0.))
                        self._record(t,'voltage_collapse_shed',district_id=r['district_id'],shed_rank=r['rank'],thevenin_pu=r['thevenin_pu'],district_load_mw=r['load_mw'],ac_converged_after=bool((trial if self.collapse else net).get('_evcn_collapse_converged')))
                for d in sorted(self.collapse-new):
                    self._record(t,'voltage_collapse_restore',district_id=d);self.load_estimate.pop(d,None)
                self.collapse=new;changed=True
        if changed:
            net,base,ev=self._net(source_t,loads);vm,line,mode=self._solve(net);self.solver_calls+=1
        if self.uv_enabled and allow_uv:
            for d in sorted(self.uv_shed):
                trial,_,_=self._net(source_t,self._with_estimates(loads,{d}),voltage_shed=self._voltage_shed()-{d})
                tvm,_,tmode=self._solve(trial,emergency=False);self.solver_calls+=1
                v=self._min_vm(trial,tvm,d)
                if tmode=='ac' and v is not None and v>=self.uv_threshold-EPS:
                    self.uv_shed.discard(d);self.load_estimate.pop(d,None);changed=True
                    self._record(t,'undervoltage_restore',district_id=d,trial_vm_pu=v)
                    net,base,ev=self._net(source_t,loads);vm,line,mode=self._solve(net);self.solver_calls+=1
            blocked=set(self.scheduled)|set(self.relay_dead)|self._voltage_shed()
            if self.shed._active_shed_district is not None:blocked.add(int(self.shed._active_shed_district))
            below={}
            if mode=='ac':
                for d in self.case.districts:
                    if d in blocked:continue
                    v=self._min_vm(net,vm,d)
                    if v is not None and v<self.uv_threshold:below[d]=v
            for d in list(self.uv_since):
                if d not in below:self.uv_since.pop(d,None)
            for d in below:self.uv_since.setdefault(d,observation_start)
            due={d for d in below if t>=self.uv_since[d]+self.uv_delay-EPS}
            while due:
                d=min(due,key=lambda x:(below[x],x))
                since=self.uv_since.pop(d,observation_start)
                self.uv_shed.add(d);self.load_estimate[d]=float(loads.get(d,0.));changed=True
                self._record(t,'undervoltage_shed',district_id=d,vm_pu=below[d],threshold_pu=self.uv_threshold,below_since_h=since,delay_h=self.uv_delay)
                net,base,ev=self._net(source_t,loads);vm,line,mode=self._solve(net);self.solver_calls+=1
                due.discard(d)
                for x in list(due):
                    v=self._min_vm(net,vm,x) if mode=='ac' else None
                    if v is None or v>=self.uv_threshold:due.discard(x);self.uv_since.pop(x,None)
                    else:below[x]=v
        return net,base,ev,vm,line,mode,changed

    def _voltage_controls_stepwise(self,t,source_t,loads,net,base,ev,vm,line,mode,observation_start,*,allow_uv=True):
        """gridfix3 (task A), emergency_shed_mode 'stepwise', at a control evaluation.
        Collapse: as in gridfix2 the state is decided again from scratch: a trial with every collapse feeder and
        collapse district restored (EV load of each restored feeder as when it went dark) goes through
        _emergency_shed_stepwise, whose result is the new state; feeders return in reverse order (highest first).
        Undervoltage (switch): decentralised relays (Gharebaghi et al. 2021, Sec. II-B and III; AC-CFM accfm.m:503-530).
        Every district whose lowest bus voltage stays below the threshold for the delay sheds one step (one feeder,
        step_fraction of its pre-shedding load) at once with the others; after a step the next step of that district
        needs the delay again ('following each shedding, the minimum time before the next allowed shedding is set at
        the predefined delay', Gharebaghi Sec. IV-A, p.5650). A district already at emergency_shed_max_steps that is
        still below for the delay loses its whole load ('maximum number of UVLS steps before all loads at a bus are
        tripped', AC-CFM README; accfm.m:524-530). Restoration keeps the gridfix2 rule per step, in reverse order: a
        trial with the step restored (EV load as when it went dark) must give every bus of the district at least the
        threshold. One step per district per evaluation, also after a whole district trip (gridfix5, check S14: the
        district returns one feeder at a time from 20 dark feeders), so load returns gradually (5 % of the district's load per
        30 min at the defaults; the WECC off nominal frequency rule for automatic restoration after load shedding asks
        for no more than 2 % of system load every 5 minutes, WECC 2005, item 3A). Neither AC-CFM nor Gharebaghi et al.
        restores shed load within a cascade."""
        day,hour=self._calendar(t);changed=False
        before=self._dark_map()
        extra=list(net.get('_evcn_collapse_extra') or [])
        if self.c_steps or self.collapse or extra:
            if self.c_steps or self.collapse:
                restored=[(d,f) for d in self.case.districts for f in (range(1,self.n_feeders+1) if d in self.collapse else range(1,self.c_steps.get(d,0)+1))]
                tl,tfl=self._with_feeder_estimates(loads,self.feeder_loads,restored)
                trial,_,_=self._net(source_t,tl,voltage_shed=self.uv_shed,feeder_state=({},self.u_steps),feeder_loads=tfl)
                self._solve(trial);self.solver_calls+=1
                ref=trial
            else:ref=net
            rows={r['district_id']:r for r in (ref.get('_evcn_collapse_extra') or [])}
            cs_new,whole_new=ref.get('_evcn_collapse_state') or ({},set())
            if (cs_new,set(whole_new))!=(self.c_steps,self.collapse):
                for d in sorted(set(cs_new)|set(whole_new)|set(self.c_steps)|self.collapse):
                    old=self.n_feeders if d in self.collapse else self.c_steps.get(d,0)
                    new=self.n_feeders if d in whole_new else cs_new.get(d,0)
                    r=rows.get(d,{})
                    if new>old:
                        self._record(t,'voltage_collapse_shed',district_id=d,shed_rank=r.get('rank'),thevenin_pu=r.get('thevenin_pu'),district_load_mw=r.get('load_mw'),
                            ac_converged_after=bool(ref.get('_evcn_collapse_converged')),feeders=list(range(old+1,new+1)),steps_after=new,shed_fraction_after=new/self.n_feeders,
                            whole_district=d in whole_new,uls_vm_pu=r.get('uls_vm_pu'),uls_share=r.get('uls_share'))
                    elif new<old:
                        self._record(t,'voltage_collapse_restore',district_id=d,feeders=list(range(old,new,-1)),steps_after=new,shed_fraction_after=new/self.n_feeders)
                self.c_steps=dict(cs_new);self.collapse=set(whole_new);changed=True
                self._update_feeder_estimates(before);before=self._dark_map()
        if changed:
            net,base,ev=self._net(source_t,loads);vm,line,mode=self._solve(net);self.solver_calls+=1
        if self.uv_enabled and allow_uv:
            for d in sorted(set(self.u_steps)|self.uv_shed):
                # at most one step per district per evaluation (gradual restoration; see CHANGES.md item B3)
                if d in self.uv_shed or self.u_steps.get(d,0)>0:
                    us=dict(self.u_steps);vs=self._voltage_shed()
                    # gridfix5 (check S14): a whole district returns one feeder at a time like every other step (20 -> 19
                    # dark feeders, then 18, ...), not to its last step state (gridfix3/4 brought back 15 of 20 feeders,
                    # 75 % of the district, in one evaluation). A partly restored district above emergency_shed_max_steps
                    # that falls below the threshold again for the delay loses its whole load again (k >= max_steps below).
                    if d in self.uv_shed:vs=vs-{d};us[d]=self.n_feeders-1
                    else:us[d]=us[d]-1
                    if not us.get(d):us.pop(d,None)
                    restored=[(d,f) for f in before[d]-(set() if d in vs else self._dark(d,self.c_steps,us))]
                    tl,tfl=self._with_feeder_estimates(loads,self.feeder_loads,restored)
                    trial,_,_=self._net(source_t,tl,voltage_shed=vs,feeder_state=(self.c_steps,us),feeder_loads=tfl)
                    tvm,_,tmode=self._solve(trial,emergency=False);self.solver_calls+=1
                    v=self._min_vm(trial,tvm,d)
                    if not (tmode=='ac' and v is not None and v>=self.uv_threshold-EPS):continue
                    self.uv_shed.discard(d);self.u_steps=us;changed=True
                    self._record(t,'undervoltage_restore',district_id=d,trial_vm_pu=v,feeders=sorted(f for _,f in restored)[::-1],steps_after=us.get(d,0),shed_fraction_after=us.get(d,0)/self.n_feeders)
                    self._update_feeder_estimates(before);before=self._dark_map()
                    net,base,ev=self._net(source_t,loads);vm,line,mode=self._solve(net);self.solver_calls+=1
            blocked=set(self.scheduled)|set(self.relay_dead)|self._voltage_shed()
            if self.shed._active_shed_district is not None:blocked.add(int(self.shed._active_shed_district))
            below={}
            if mode=='ac':
                for d in self.case.districts:
                    if d in blocked:continue
                    v=self._min_vm(net,vm,d)
                    if v is not None and v<self.uv_threshold:below[d]=v
            for d in list(self.uv_since):
                if d not in below:self.uv_since.pop(d,None)
            for d in below:self.uv_since.setdefault(d,observation_start)
            due=sorted(d for d in below if t>=self.uv_since[d]+self.uv_delay-EPS)
            if due:
                for d in due:
                    since=self.uv_since[d];k=self.u_steps.get(d,0)
                    if k<self.max_steps:
                        self.u_steps[d]=k+1
                        self._record(t,'undervoltage_shed',district_id=d,vm_pu=below[d],threshold_pu=self.uv_threshold,below_since_h=since,delay_h=self.uv_delay,
                            feeders=[self.n_feeders-k],steps_after=k+1,shed_fraction_after=(k+1)/self.n_feeders,whole_district=False)
                    else:
                        self.u_steps.pop(d,None);self.uv_shed.add(d)
                        self._record(t,'undervoltage_shed',district_id=d,vm_pu=below[d],threshold_pu=self.uv_threshold,below_since_h=since,delay_h=self.uv_delay,
                            feeders=sorted(set(range(1,self.n_feeders+1))-before[d])[::-1],steps_after=self.n_feeders,shed_fraction_after=1.,whole_district=True)
                    # the next step needs the delay again, counted from this step (Gharebaghi Sec. IV-A)
                    self.uv_since[d]=t
                changed=True
                self._update_feeder_estimates(before);before=self._dark_map()
                net,base,ev=self._net(source_t,loads);vm,line,mode=self._solve(net);self.solver_calls+=1
                for d in due:
                    v=self._min_vm(net,vm,d) if mode=='ac' else None
                    if v is None or v>=self.uv_threshold or d in self.uv_shed:self.uv_since.pop(d,None)
        return net,base,ev,vm,line,mode,changed

    def resolve(self,t,loads,*,observed_interval=None,allow_controls=True):
        from evcn.simulation.gridfix7 import PF_CONTEXT;PF_CONTEXT['absolute_time_h']=float(t)  # gridfix7 (S29): failed attempts carry the time
        signature=(int(t/self.dt+EPS),tuple(sorted((int(d),round(v,12))for d,v in loads.items())),*self._state_key())  # gridfix2: + transformers, voltage shed sets
        # A persistence timer can be due even when no load changed.
        timer_due=any(t>=v+self.relay_delay-EPS for v in self.relay_since.values()) or (self.shed_since is not None and t>=self.shed_since+self.shed_delay-EPS)
        timer_due=timer_due or any(t>=v+self.relay_delay-EPS for v in self.trafo_since.values()) or any(t>=v+self.uv_delay-EPS for v in self.uv_since.values())  # gridfix2
        if observed_interval is None and signature==self.last_signature and not timer_due:return self.last_snapshot
        day,hour=self._calendar(t)
        source_t=t if observed_interval is None else observed_interval[0]
        observation_start=t if observed_interval is None else observed_interval[0]
        net,base,ev=self._net(source_t,loads);vm,line,mode=self._solve(net);self.solver_calls+=1
        self._record(t,'pre_control_solve',solver=mode,ev_load_mw=sum(ev.values()),tripped_lines=sorted(self.relay._tripped))
        self._note_voltage_state(net)  # gridfix2: only adds fields when transformers trip or loads are shed for voltage
        if observed_interval is not None:
            self.observed_snapshot=self._snapshot(net,base,ev,vm,line,mode,source_t)
            self.records[-1].update(observation_start_h=observed_interval[0],observation_end_h=observed_interval[1],load_basis='measured interval mean')
        changed=False
        controls_ok=self._ac_decision_state(t,mode,allow_controls,'relay and shedding')  # gridfix3 (S4/F17)
        if self.relay.enabled and allow_controls and controls_ok:
            threshold=100.*float(self.cfg.get('relay_current_trip_fraction',1.2))
            for lid,row in net.res_line.iterrows():
                lid=int(lid)
                if lid in self.relay._tripped:continue
                loading=float(row.get('loading_percent',0.))
                if math.isfinite(loading) and loading>threshold:
                    self.relay_since.setdefault(lid,observation_start)
                    if t>=self.relay_since[lid]+self.relay_delay-EPS:
                        self.relay._tripped.add(lid);self.relay._trip_time_h[lid]=t
                        self.relay._trip_log.append({
                            'line_id':lid,'line_name':str(net.line.loc[lid,'name']),
                            'day':day,'hour_in_day':hour,'absolute_time_h':float(t),
                            'loading_percent_at_trip':loading,
                            'trip_fraction':float(self.cfg.get('relay_current_trip_fraction',1.2)),
                            'persistence_minutes_configured':60.*self.relay_delay,
                            'persistence_bins_elapsed':(t-self.relay_since[lid])/self.dt,
                            'persistence_elapsed_h':t-self.relay_since[lid],
                            'solver_mode':'ac',
                        })
                        self._record(t,'relay_trip',line_id=lid,loading_percent=loading,persistence_elapsed_h=t-self.relay_since[lid]);self.relay_since.pop(lid,None);changed=True
                else:self.relay_since.pop(lid,None)
            if self.trafo_relays and getattr(net,'res_trafo',None) is not None and len(net.res_trafo):
                # gridfix2 (task 4): transformer relays, the line rule on the transformer's loading of its rating
                for tid,row in net.res_trafo.iterrows():
                    tid=int(tid)
                    if tid in self.relay._tripped_trafos:continue
                    loading=float(row.get('loading_percent',0.))
                    if math.isfinite(loading) and loading>threshold:
                        self.trafo_since.setdefault(tid,observation_start)
                        if t>=self.trafo_since[tid]+self.relay_delay-EPS:
                            self.relay._tripped_trafos.add(tid);self.relay._trafo_trip_time_h[tid]=t
                            self.relay._trip_log.append({
                                'line_id':None,'line_name':str(net.trafo.loc[tid,'name']),
                                'day':day,'hour_in_day':hour,'absolute_time_h':float(t),
                                'loading_percent_at_trip':loading,
                                'trip_fraction':float(self.cfg.get('relay_current_trip_fraction',1.2)),
                                'persistence_minutes_configured':60.*self.relay_delay,
                                'persistence_bins_elapsed':(t-self.trafo_since[tid])/self.dt,
                                'persistence_elapsed_h':t-self.trafo_since[tid],
                                'solver_mode':'ac','element':'trafo','trafo_id':tid,
                            })
                            self._record(t,'relay_trip',trafo_id=tid,loading_percent=loading,persistence_elapsed_h=t-self.trafo_since[tid]);self.trafo_since.pop(tid,None);changed=True
                    else:self.trafo_since.pop(tid,None)
        if changed:
            net,base,ev=self._net(source_t,loads);vm,line,mode=self._solve(net);self.solver_calls+=1
            self._record(t,'post_relay_solve',solver=mode,tripped_lines=sorted(self.relay._tripped))
            controls_ok=self._ac_decision_state(t,mode,allow_controls,'load shedding after relay trips')  # gridfix3 (S4/F17)
        self.relay_dead=self._supply_gate(net);self._publish()  # gridfix1 (L3)
        if self.shed.enabled and self.shed._active_shed_district is None and allow_controls and controls_ok and self.shed_mode=='stress':
            # dev40-G3: stress-triggered shedding (the Berlin engine line's shed_trigger_mode 'stress'). The most
            # stressed connected district is shed: lowest bus voltage below shed_voltage_trigger_pu (undervoltage load
            # shedding, Taylor 1992, doi:10.1109/61.127040), else highest line loading above shed_tlr_trigger_fraction.
            pick,reason,value=self._stress_pick(net,mode)
            if pick is not None:
                self.shed_since=observation_start if self.shed_since is None else self.shed_since
                if t>=self.shed_since+self.shed_delay-EPS:
                    d=pick;self.shed._active_shed_district=d;self.shed_end=t+float(self.cfg.get('shed_window_h',.25));self.shed_since=None
                    self.shed._shed_windows.append({
                        'shed_district':int(d),'start_abs_h':float(t),
                        'end_abs_h':float(self.shed_end),'cause':str(reason),
                    })
                    self.shed._shed_log.append({
                        'day':day,'hour_in_day':hour,
                        'absolute_start_h':float(t),'absolute_end_h':float(self.shed_end),
                        'shed_district':d,'shed_window_h':self.shed_end-t,
                        'slack_import_mw_at_trigger':float('nan'),
                        'slack_utilization_at_trigger':float('nan'),
                        'solver_mode':'ac','reason':reason,'trigger_value':value,
                    })
                    self._record(t,'shed_start',district_id=d,reason=reason,trigger_value=value,end_absolute_h=self.shed_end)
                    self._publish();net,base,ev=self._net(source_t,loads);vm,line,mode=self._solve(net);self.solver_calls+=1
                    self._record(t,'post_shed_solve',solver=mode,district_id=d);changed=True
            else:self.shed_since=None
        if self.shed.enabled and self.shed._active_shed_district is None and allow_controls and controls_ok and self.shed_mode=='slack':
            # gridfix1 (audit note b / L1): dev44 took abs() here, so reverse flow (slack absorbing surplus
            # generation, p_mw < 0) counted as overload. Shedding load cannot relieve a reverse flow; it deepens it.
            # Only an import overload sheds; a reverse flow exceedance is recorded in the timeline and sheds nothing.
            slack=float(net.res_ext_grid.p_mw.iloc[0]) if len(net.res_ext_grid) else 0.
            util=slack/max(EPS,self.shed.slack_capacity_mw);trigger=float(self.cfg.get('slack_utilization_trigger_fraction',.95))
            if math.isfinite(util) and -util>trigger:
                self._record(t,'reverse_flow_exceedance',slack_p_mw=slack,slack_utilization=util,trigger_fraction=trigger)
            eligible=self._slack_component_districts(net)  # gridfix1: shedding an island district cannot relieve the slack
            if math.isfinite(util) and util>trigger:
                self.shed_since=observation_start if self.shed_since is None else self.shed_since
                if t>=self.shed_since+self.shed_delay-EPS:
                    order=self.shed.priority_order
                    for _ in order:
                        d=int(order[self.shed._next_priority_idx%len(order)]);self.shed._next_priority_idx+=1
                        if d in self.case.districts and d not in self.blocked and d in eligible:
                            self.shed._active_shed_district=d;self.shed_end=t+float(self.cfg.get('shed_window_h',.25));self.shed_since=None
                            self.shed._shed_windows.append({
                                'shed_district':int(d),'start_abs_h':float(t),
                                'end_abs_h':float(self.shed_end),'cause':'positive_slack_import',
                            })
                            self.shed._shed_log.append({
                                'day':day,'hour_in_day':hour,
                                'absolute_start_h':float(t),'absolute_end_h':float(self.shed_end),
                                'shed_district':d,'shed_window_h':self.shed_end-t,
                                'slack_import_mw_at_trigger':float(slack),
                                'slack_utilization_at_trigger':util,
                                'solver_mode':'ac','reason':'slack_import_over_capacity',
                            })
                            self._record(t,'shed_start',district_id=d,slack_utilization=util,end_absolute_h=self.shed_end)
                            self._publish();net,base,ev=self._net(source_t,loads);vm,line,mode=self._solve(net);self.solver_calls+=1
                            self._record(t,'post_shed_solve',solver=mode,district_id=d);changed=True;break
            else:self.shed_since=None
        if allow_controls and (self.collapse or self.uv_enabled or net.get('_evcn_collapse_extra') or self.c_steps):  # gridfix3: + collapse feeders
            # gridfix2 (task 1, task 2): voltage collapse and undervoltage controls on the post control state
            self.relay_dead=self._supply_gate(net);self._publish()
            net,base,ev,vm,line,mode,vchanged=self._voltage_controls(t,source_t,loads,net,base,ev,vm,line,mode,observation_start)
            if vchanged:self._record(t,'post_voltage_control_solve',solver=mode,voltage_collapse=sorted(self.collapse),undervoltage=sorted(self.uv_shed));changed=True
        self.relay_dead=self._supply_gate(net);self._publish()  # gridfix1 (L3)
        snapshot=self._snapshot(net,base,ev,vm,line,mode,source_t)
        self.last_signature=(int(t/self.dt+EPS),signature[1],*self._state_key())
        self.last_snapshot=snapshot
        return snapshot

    def _ac_decision_state(self,t,mode,allow_controls,what):
        """gridfix3 (S4/F17): True when relay / shedding decisions may read this solve. A non AC state with relays or
        shedding enabled raises (policy 'error') or is logged, recorded and skipped (policy 'warn'). The legacy day grid
        keeps the gridfix2 behaviour."""
        if mode=='ac' or not allow_controls or not self.gridfix3_fixes or not (self.relay.enabled or self.shed.enabled):return True
        msg=(f'gridfix3: {what} decision state at t={t:.4f} h has no AC solution (solver {mode}) even after emergency '
             f'shedding; relays/shedding must not act on it (grid_reactive.non_ac_control_policy={self.non_ac_policy})')
        if self.non_ac_policy=='error':raise RuntimeError(msg)
        LOGGER.warning('NON_AC_DECISION_STATE %s',msg);print('NON_AC_DECISION_STATE',msg,flush=True)
        self._record(t,'non_ac_decision_state',solver=mode,decision=what)
        return False

    def _snapshot(self,net,base,ev,vm,line,mode,source_t):
        # gridfix3 (task B1): the counterfactual baseline (no EV load, NVD delta) gets exactly the emergency shedding
        # state of the scenario solve it is compared with: the districts (and in stepwise mode the feeders) shed in
        # that solve, including emergency shedding found in the solve itself and not yet applied by a control
        # evaluation (gridfix2 built the baseline on the applied sets only, so it could carry load the scenario had
        # shed, or fail where the scenario was solved). Without EV load and with the same shedding it is solved without
        # further emergency shedding; a baseline that still has no AC solution makes nvd_delta NaN in day_frames.
        build=net.get('_evcn_build') if self.gridfix3_fixes else None;vs=frozenset(build[3]) if build is not None else None
        fs=net.get('_evcn_build_feeders') if self.stepwise else None
        fkey=(tuple(sorted(fs[0].items())),tuple(sorted(fs[1].items()))) if fs is not None else ()
        baseline_key=(int((source_t%24.)/self.dt+EPS),*self._state_key(),tuple(sorted(vs)) if vs is not None else None,fkey)
        if baseline_key not in self.baseline_cache:
            base_net,_,_=self._net(source_t,{},baseline=True,voltage_shed=vs,feeder_state=(fs[0],fs[1]) if fs is not None else None);base_vm,_,base_mode=self._solve(base_net,emergency=False);self.solver_calls+=1  # gridfix2: counterfactual, no emergency shed
            self.baseline_cache[baseline_key]=(list(base_vm),base_mode)
        base_vm,base_mode=self.baseline_cache[baseline_key]
        _tr=[]  # dev35-M1: transformer loading (percent) of the solved net, positional as net.trafo
        if _gf7.legacy(self.config,'decision_fallbacks_silent'):
            try:
                if getattr(net,'res_trafo',None) is not None and len(net.res_trafo) and 'loading_percent' in net.res_trafo:
                    _tr=[float(x) for x in net.res_trafo['loading_percent'].tolist()]
            except Exception:
                _tr=[]
        elif getattr(net,'res_trafo',None) is not None and len(net.res_trafo) and 'loading_percent' in net.res_trafo:
            # gridfix8 (check S44): no broad catch; a malformed result table is a fault (transformer loading feeds the
            # transformer relays and tlr_incl_transformers), dev44 to gridfix7 replaced it by an empty list silently
            _tr=[float(x) for x in net.res_trafo['loading_percent'].tolist()]
        snapshot={'vm':list(vm),'base_vm':list(base_vm),'line':list(line),'trafo':_tr,'mode':mode,'base_mode':base_mode,'base':{d:0. if d in self.blocked else float(base[d]) for d in self.case.districts},'ev':{d:0. if d in self.blocked else float(ev[d]) for d in self.case.districts},'outage':bool(self.scheduled),'blocked':sorted(self.blocked)}
        if self.stepwise:snapshot['shed_fraction']={d:self.shed_fraction(d) for d in self.case.districts if d not in self.blocked and self.shed_fraction(d)>0}  # gridfix3
        if ((self.config.get('evcar_v21q') or {}).get('m16') or {}).get('enabled') is True and getattr(self,'shed',None) is not None:
            # V21Q M16 (experimental, default off): the slack import of this solved state over the slack capacity
            # and the districts fed by the external grid, read by the District Charging Agent at its next decisions
            _sl=float(net.res_ext_grid.p_mw.iloc[0]) if len(net.res_ext_grid) else 0.
            snapshot['evcar_v21q_slack_util']=_sl/max(EPS,float(self.shed.slack_capacity_mw))
            snapshot['evcar_v21q_slack_districts']=sorted(int(d) for d in self._slack_component_districts(net))
            snapshot['evcar_v21q_shed_order']=[int(d) for d in self.shed.priority_order]
        return snapshot

    def next_transition(self,t):
        values=[(math.floor((t+EPS)/self.dt)+1)*self.dt]
        cfg=self.config.get('outage',{})
        if cfg.get('enabled'):
            start=(int(cfg['injection_day'])-1)*24.+float(cfg['outage_start_hour']);values.extend([start,start+float(cfg['outage_duration_h'])])
        if self.shed_end is not None:values.append(self.shed_end)
        values.extend(v+self.relay_delay for v in self.relay_since.values())
        values.extend(v+self.relay_delay for v in self.trafo_since.values())  # gridfix2 (task 4)
        values.extend(v+self.uv_delay for v in self.uv_since.values())  # gridfix2 (task 2)
        if self.shed_since is not None:values.append(self.shed_since+self.shed_delay)
        reset=float(self.cfg.get('relay_reset_after_h',0.) or 0.)
        if reset>0:values.extend(v+reset for v in list(self.relay._trip_time_h.values())+list(self.relay._trafo_trip_time_h.values()))
        return min(v for v in values if v>t+EPS)

    def integrate(self,start,end,snapshot,*,loads=None,feeder_loads=None):
        if snapshot is not None:self.intervals.append((float(start),float(end),snapshot))

    def recovery_bin_metrics(self, start_h, end_h):
        """Return exact duration-weighted electrical recovery metrics.

        This is the same electrical definition used by ``day_frames`` but only
        for the just-closed chronological interval.  Iterating backwards stops
        at the first earlier interval, so recovery monitoring does not rescan a
        complete multi-day run at every half-hour boundary.
        """
        begin=float(start_h);end=float(end_h);duration=end-begin
        if duration<=0.:raise ValueError('recovery interval must have positive duration')
        pieces=[]
        for a,b,s in reversed(self.intervals):
            if b<=begin+EPS:break
            if a<end-EPS and b>begin+EPS:
                pieces.append((max(0.,min(b,end)-max(a,begin)),s))
        pieces.reverse()
        covered=sum(w for w,_ in pieces)
        if not pieces or covered<duration-EPS:
            return {
                int(d):{
                    'tlr':float('nan'),'nvd_delta':float('nan'),
                    'power_flow_valid':False,'powered':False,
                    'covered_h':float(covered),'required_h':float(duration),
                }
                for d in self.case.districts
            }

        bus_nvd=defaultdict(lambda:defaultdict(float))
        for w,s in pieces:
            for b,d in self.case.bus_to_district.items():
                sv=float(s['vm'][b]);bv=float(s['base_vm'][b])
                sv=sv if math.isfinite(sv) else 0.
                bv=bv if math.isfinite(bv) and abs(bv)>EPS else 1.
                vals=calculate_nvd_both(
                    sv,bv,
                    undervoltage_threshold_pu=float(
                        self.config['power'].get('undervoltage_threshold_pu',.9)
                    ),
                )
                if s['base_mode']!='ac' and self.gridfix3_fixes:
                    vals['nvd_delta']=float('nan')
                for key,value in vals.items():
                    bus_nvd[b][key]+=w*float(value)/duration

        result={}
        for district in self.case.districts:
            has_v=lambda s:s['mode']=='ac' and all(
                math.isfinite(float(s['vm'][bus])) and float(s['vm'][bus])>EPS
                for bus in self.case.district_buses[district]
            )
            energized_fraction=sum(
                w for w,s in pieces
                if district not in s['blocked'] and (s['mode']!='ac' or has_v(s))
            )/duration
            if self.stepwise:
                energized_fraction=sum(
                    w*(1.-s.get('shed_fraction',{}).get(district,0.))
                    for w,s in pieces
                    if district not in s['blocked'] and (s['mode']!='ac' or has_v(s))
                )/duration
            if self.case.disconnection_mode=='disconnect_load':
                grid_ok=sum(w for w,s in pieces if has_v(s))/duration
            else:
                grid_ok=sum(
                    w for w,s in pieces
                    if district not in s['blocked'] and has_v(s)
                )/duration
            nvd_delta=max(
                bus_nvd[bus]['nvd_delta']
                for bus in self.case.district_buses[district]
            )
            tlr=sum(
                w*max([
                    float(s['line'][index])/100.
                    if math.isfinite(float(s['line'][index])) else 0.
                    for index in self.case.district_lines[district]
                ] or [0.])
                for w,s in pieces
            )/duration
            result[int(district)]={
                'tlr':float(tlr),
                'nvd_delta':float(nvd_delta),
                'power_flow_valid':bool(
                    grid_ok>=1.-EPS and math.isfinite(float(nvd_delta))
                    and math.isfinite(float(tlr))
                ),
                'powered':bool(energized_fraction>=1.-EPS),
                'covered_h':float(covered),
                'required_h':float(duration),
                'energized_fraction':float(energized_fraction),
            }
        return result

    def day_frames(self,day,day_type):
        rows=[];brows=[];lrows=[];n=self.bins_per_day  # gridfix7 (S27)
        for tb in range(n):
            begin=(day-1)*24.+tb*self.dt;end=begin+self.dt
            pieces=[(max(0.,min(b,end)-max(a,begin)),s)for a,b,s in self.intervals if a<end-EPS and b>begin+EPS]
            if not pieces:continue
            base={d:sum(w*s['base'][d] for w,s in pieces)/self.dt for d in self.case.districts}
            ev={d:sum(w*s['ev'][d] for w,s in pieces)/self.dt for d in self.case.districts}
            modes={s['mode'] for _,s in pieces};mode='ac' if modes=={'ac'} else '+'.join(sorted(modes))
            bmodes={s['base_mode'] for _,s in pieces};bmode='ac' if bmodes=={'ac'} else '+'.join(sorted(bmodes))
            bus_nvd=defaultdict(lambda:defaultdict(float))
            for w,s in pieces:
                for b,d in self.case.bus_to_district.items():
                    sv=float(s['vm'][b]);bv=float(s['base_vm'][b]);sv=sv if math.isfinite(sv) else 0.;bv=bv if math.isfinite(bv) and abs(bv)>EPS else 1.
                    vals=calculate_nvd_both(sv,bv,undervoltage_threshold_pu=float(self.config['power'].get('undervoltage_threshold_pu',.9)))
                    # gridfix3 (task B1/B2): a baseline without AC solution has no voltage; its delta is not a number
                    # (gridfix2 replaced its 0 pu by 1.0 pu, so nvd_delta silently became nvd_abs). Never reached by
                    # production runs (every baseline solve AC).
                    if s['base_mode']!='ac' and self.gridfix3_fixes:vals['nvd_delta']=float('nan')
                    for k,v in vals.items():bus_nvd[b][k]+=w*float(v)/self.dt
            total=sum(base.values())+sum(ev.values())
            for d in self.case.districts:
                # gridfix1 (audit L4, master.py:2592-2603): a DC fallback or failed solve writes 0 pu at every bus, which
                # dev44 read here as "not energised" for every district. Those solves carry no voltage magnitude, so the
                # supply gate decides energized_fraction there and the grid values are invalid (no voltage known).
                # For AC solves both expressions are exactly the dev44 ones.
                has_v=lambda s:s['mode']=='ac' and all(math.isfinite(float(s['vm'][b])) and float(s['vm'][b])>EPS for b in self.case.district_buses[d])
                energized_fraction=sum(w for w,s in pieces if d not in s['blocked'] and (s['mode']!='ac' or has_v(s)))/self.dt
                if self.stepwise:energized_fraction=sum(w*(1.-s.get('shed_fraction',{}).get(d,0.)) for w,s in pieces if d not in s['blocked'] and (s['mode']!='ac' or has_v(s)))/self.dt  # gridfix3: customers on live feeders
                # dev43-V1: in disconnect_load mode the dark district's supply node stays energised, so its grid
                # values are valid wherever the AC power flow solved; energized_fraction (customers supplied) is unchanged
                if self.case.disconnection_mode=='disconnect_load':
                    grid_ok=sum(w for w,s in pieces if has_v(s))/self.dt
                else:grid_ok=sum(w for w,s in pieces if d not in s['blocked'] and has_v(s))/self.dt
                validity={'energized_fraction':energized_fraction,'nvd_valid':grid_ok>=1.-EPS,'tlr_valid':grid_ok>=1.-EPS}
                nvd={key:max(bus_nvd[b][key]for b in self.case.district_buses[d])for key in ['nvd_abs','nvd_delta','nvd_below_floor','nvd_paper']}
                tlr=sum(w*max([float(s['line'][i])/100. if math.isfinite(float(s['line'][i]))else 0. for i in self.case.district_lines[d]] or [0.])for w,s in pieces)/self.dt
                _dtr=getattr(self.case,'district_trafos',{}).get(d,[])  # dev35-M1: lines + transformers (Paper-07 producer definition); tlr above unchanged
                tlr_incl=sum(w*max([float(s['line'][i])/100. if math.isfinite(float(s['line'][i]))else 0. for i in self.case.district_lines[d]]
                                  +[float(s['trafo'][j])/100. if j<len(s.get('trafo',[])) and math.isfinite(float(s['trafo'][j])) else 0. for j in _dtr] or [0.])for w,s in pieces)/self.dt
                rows.append({'day':day,'day_type':day_type,'district_id':d,'time_bin':tb,'hour_of_day':tb*self.dt,'base_load_mw':base[d],'ev_load_mw':ev[d],'total_load_mw':base[d]+ev[d],'system_base_load_mw':sum(base.values()),'system_ev_load_mw':sum(ev.values()),'system_total_load_mw':total,'generation_capacity_mw':self.case.capacity_mw,'generation_headroom_mw':self.case.capacity_mw-total,'over_generation_limit':total>self.case.capacity_mw+EPS,'outage_active':any(s['outage']for _,s in pieces),**nvd,**validity,'tlr':tlr,'tlr_incl_transformers':tlr_incl,'nvd_delta_censored':(nvd['nvd_delta'] if validity['nvd_valid'] else float('nan')),'nvd_abs_censored':(nvd['nvd_abs'] if validity['nvd_valid'] else float('nan')),'power_flow_mode':mode,'base_power_flow_mode':bmode})
            for idx in range(len(pieces[0][1]['vm'])):
                # gridfix3 (task B2): a solve without AC solution carries NaN, never 0 pu, so a bin with such a piece
                # writes NaN (empty field) instead of a voltage. AC solves write finite values (0.0 at dead buses) as before.
                avg=lambda key:sum(w*(float(s[key][idx])if math.isfinite(float(s[key][idx]))else (0. if (s['mode' if key=='vm' else 'base_mode']=='ac' or not self.gridfix3_fixes) else float('nan')))for w,s in pieces)/self.dt
                brows.append({'day':day,'time_bin':tb,'bus_id':idx+1,'vm_pu':avg('vm'),'base_vm_pu':avg('base_vm'),'power_flow_mode':mode,'base_power_flow_mode':bmode})
            for idx in range(len(pieces[0][1]['line'])):
                value=sum(w*(float(s['line'][idx])if math.isfinite(float(s['line'][idx]))else 0.)for w,s in pieces)/self.dt
                lrows.append({'day':day,'time_bin':tb,'line_id':str(self.case.template.line.loc[idx,'name'])if self.case.berlin else self.config['power']['lines'][idx]['name'],'loading_percent':value,'tlr':value/100.,'power_flow_mode':mode})
        return pd.DataFrame(rows),pd.DataFrame(brows),pd.DataFrame(lrows)
