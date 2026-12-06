"""Connect unchanged driver policy continuations to the chronological kernel."""
from collections import defaultdict
from collections.abc import MutableMapping
from copy import copy
import hashlib,json,os,time
from pathlib import Path
import numpy as np
import pandas as pd
from evcn.simulation.agent_day import process_agent_day_steps, _normalise_station_reservation
from evcn.simulation.causal_events import WaitUntil
from evcn.simulation.causal_grid import CausalGrid
from evcn.simulation.interval_causal_grid import IntervalCausalGrid
from evcn.simulation.causal_runtime import CausalRuntime, GF21Interval
from evcn.simulation.movement_routes import RouteRegistry
from evcn.case_studies.road_context import get_access
from evcn.simulation.causal_observation import export_position_intervals
from evcn.simulation.causal_positions import carry_position, tow_home_leg
from evcn.simulation import outage_response
from evcn.simulation import gridfix7 as _gf7

class DayReservations(MutableMapping):
    """A driver's relative-day view over one absolute-time station ledger."""
    def __init__(self,source,day):self.source=source;self.offset=(day-1)*24.
    def __getitem__(self,key):return [(a-self.offset,b-self.offset)for a,b in self.source[key]]
    def __setitem__(self,key,value):self.source[key]=[(a+self.offset,b+self.offset)for a,b in value]
    def __delitem__(self,key):del self.source[key]
    def __iter__(self):return iter(self.source)
    def __len__(self):return len(self.source)
    def gf21_unexpired(self,key,current_time_h):
        """gridfix21 (S2): agent_day._unexpired_station_reservations(self[key], current_time_h) in one pass: the same
        shifted pairs (a - offset, b - offset), the same normalisation and the same filter, without the intermediate
        shifted list."""
        src=self.source[key]
        if not src:return []
        off=self.offset;cur=float(current_time_h);out=[]
        for a,b in src:
            s=a-off;e=b-off
            if s.__class__ is float and e.__class__ is float:  # the fast path of _normalise_station_reservation
                if e>s and e>cur:out.append((s,e))
            else:
                p=_normalise_station_reservation((s,e))
                if p is not None and p[1]>cur:out.append(p)
        return out

class AgentDayStore:
    """gridfix18 (engine_lowmem LAB-C, extended): finished agent-day results on disk per generation day (replaces the
    in-memory by_day lists). The movement export rows are built here exactly as the former export loop built them, with
    their by-day position as the sort tie-breaker. gridfix8 (S34) calendar grouping: each charging, deferred and stranded
    row is annotated here (gridfix8.annotate_calendar, as group_events_by_calendar_day did after the kernel) and also
    kept by calendar day with its (generation day, position) key, so the day loop reads the rows of one calendar day in
    the order of the former grouping."""
    def __init__(self,root,runtime,num_days,calendar=False):
        from evcn.simulation.spill import SpillLog
        import os,math
        self.root=Path(root);os.makedirs(self.root,exist_ok=True);self.runtime=runtime;self.counts={};self.results={};self.move_export={}
        self._SpillLog=SpillLog;self._floor=math.floor;self.num_days=int(num_days)
        self.calendar=bool(calendar);self.cal_logs={k:{} for k in ('charging','deferred','stranded')};self.cal_beyond=defaultdict(int)
        self.cal_first={k:{} for k in ('charging','deferred','stranded')};self.mobile=[]
    def _cal(self,gday,k,result):
        from evcn.simulation.gridfix8 import annotate_calendar
        for kind,key in (('charging','charging_events'),('deferred','deferred_events'),('stranded','stranded_events')):
            for j,ev in enumerate(result.get(key,[]) or []):
                place=annotate_calendar(ev,int(gday))
                if place is None:raise ValueError(f"gridfix8 (S34): {key} row without a time field: {ev!r}")
                d=place[0]
                if d>self.num_days:self.cal_beyond[kind]+=1;continue
                rank=(int(gday),k,j)
                logs=self.cal_logs[kind]
                if d not in logs:logs[d]=self._SpillLog(self.root/f'cal_{kind}_d{d:04d}.pkl')
                logs[d].append((rank,ev))
                if d not in self.cal_first[kind] or rank<self.cal_first[kind][d]:self.cal_first[kind][d]=rank
                if kind=='charging' and str(ev.get("location_kind"))=="recovery_mobile" and ev.get("absolute_start_h") is not None:
                    self.mobile.append((d,rank,ev))
    def add(self,day,result):
        k=self.counts.get(day,0);self.counts[day]=k+1
        events=result.pop('movement_events')
        self.runtime.spill_agent_day_movements(events)
        for j,event in enumerate(events):
            row=dict(event);row['absolute_start_h']=(day-1)*24.+float(row['start_time_h']);row['absolute_end_h']=(day-1)*24.+float(row['end_time_h'])
            b=int(self._floor(row['absolute_start_h']/24.))
            if b not in self.move_export:self.move_export[b]=self._SpillLog(self.root/f'moves_export_b{b:04d}.pkl')
            self.move_export[b].append(((row['absolute_start_h'],int(row['agent_id']),row['absolute_end_h'],day,k,j),row))
        result.pop('state_segments',None);result.pop('parking_events',None)  # not read in chronological runs
        if self.calendar:self._cal(day,k,result)
        if day not in self.results:self.results[day]=self._SpillLog(self.root/f'results_day{day:03d}.pkl',chunk=128)
        self.results[day].append(result)
    def pop(self,day,default=None):
        log=self.results.pop(day,None)
        return list(log) if log is not None else ([] if default is None else default)
    def calendar_view(self):
        """The gridfix8 group_events_by_calendar_day result: ({'charging': {day: rows}, ...}, beyond_horizon_counts), with
        the rows of a day read from disk on demand, and cal['_mobile'] (the mobile recovery charges, as
        master._gf8_daily_energy_rows collected them) precomputed."""
        cal=_CalendarDays(self)
        return cal,dict(self.cal_beyond)

class _CalendarKind:
    def __init__(self,store,kind):self.store=store;self.kind=kind;self._cache=(None,None)
    def get(self,day,default=None):
        if self._cache[0]==int(day):return self._cache[1]
        log=self.store.cal_logs[self.kind].get(int(day))
        if log is None:return default
        rows=[ev for _,ev in sorted(log,key=lambda x:x[0])]
        self._cache=(int(day),rows);return rows

class _CalendarDays(dict):
    def __init__(self,store):
        super().__init__(charging=_CalendarKind(store,'charging'),deferred=_CalendarKind(store,'deferred'),stranded=_CalendarKind(store,'stranded'))
        first=store.cal_first['charging'];order={d:i for i,d in enumerate(sorted(first,key=lambda d:first[d]))}
        self['_mobile']=[ev for _,_,ev in sorted(store.mobile,key=lambda x:(order[x[0]],x[1]))]

def run_causal_drivers(*,agents,day_types,config,graph,distance_lookup,station_inventory,station_inventory_by_node,station_queues,station_end_times,node_queue_view,base_profile,solve,seed,power_load_weight,results_root):
    if config.get('mcs',{}).get('reset_soc_each_day',False):
        raise ValueError('Chronological execution does not permit unaccounted daily SoC reset; use an explicit physical charging or battery-adjustment process')
    num_days=len(day_types);until_h=num_days*24.
    coupling=config['simulation'].get('grid_coupling','event')
    if coupling not in {'event','interval_average'}:raise ValueError('grid_coupling must be event or interval_average')
    grid_class=IntervalCausalGrid if coupling=='interval_average' else CausalGrid
    grid=grid_class(config,base_profile,solve,power_load_weight=power_load_weight)
    _evcar_cfg=config.get('evcar') or {}
    _evcar_execution_mode=_evcar_cfg.get('execution_mode')
    _global_recovery_slots=(str(_evcar_execution_mode)=='global_ordered_slots' if _evcar_execution_mode is not None
                            else bool(_evcar_cfg.get('enabled',False)))
    config['_evcar_chronological_mode']=bool(_global_recovery_slots)
    _recovery_factory=None
    _recovery_activation_machine=None
    if _global_recovery_slots:
        from evcn.simulation.lyapunov_chronological import GenericChronologicalDecisionFactory
        _public_points_by_district=defaultdict(int)
        for _station in station_inventory.itertuples():
            _district=getattr(_station,'district_id',None)
            if _district is None:
                _node=int(getattr(_station,'node_id'))
                _attrs=graph.nodes[_node]
                _district=_attrs.get('district_id',_attrs.get('district'))
            _public_points_by_district[int(_district)]+=int(getattr(_station,'num_chargers'))
        _recovery_factory=GenericChronologicalDecisionFactory(
            config,public_points_by_district=_public_points_by_district)
        _activation_cfg=_evcar_cfg.get('activation') or {}
        from evcn.recovery import evcar_v19 as _v19
        if str(_activation_cfg.get('mode',''))=='same_seed_operational_state' and _v19.on(config,'recovery'):
            # V19: the recovery rule. Replaces the old monitor settings:
            # zero demand fail, the 105 h horizon, the pooled weekly P95 and the folder 84 boundaries. The window is
            # judged to the end of the run; confirmed recovery (the EVCAR switch off) = 24 h of passing window starts.
            from evcn.recovery.operational_state import RecoveryActivationStateMachine,DistrictBoundary
            _outage_cfg=config.get('outage') or {}
            _onset=(int(_outage_cfg.get('injection_day',1))-1)*24.+float(_outage_cfg.get('outage_start_hour',0.))
            _restoration=_onset+float(_outage_cfg.get('outage_duration_h',0.))
            _v19_rule=_v19.settings(config,'recovery')
            if not _v19_rule.get('normal_lines_path'):
                raise ValueError('evcar_v19.recovery.normal_lines_path is required when the V19 recovery rule is on')
            _lines_path=Path(str(_v19_rule['normal_lines_path']))
            if not _lines_path.is_absolute():_lines_path=Path(__file__).resolve().parents[3]/_lines_path
            _v19_lines=_v19.load_normal_lines(_lines_path)
            config['_evcar_v19_normal_lines']=_v19_lines
            _bin_h=float(config['simulation']['time_step_minutes'])/60.
            _v19_lim={d:_v19.window_limits(_v19_lines,d,'weekday',_v19_rule) for d in range(1,7)}
            _recovery_activation_machine=RecoveryActivationStateMachine(
                boundaries={d:DistrictBoundary(uf_max=_v19_lim[d]['uf_p95_limit'],
                                               wait_p95_max_min=_v19_lim[d]['wait_limit_min'],
                                               reliability_min=_v19_lim[d]['reliability_limit'],
                                               uf_reference=_v19_lim[d]['uf_reference'],
                                               uf_multiplier=float(_v19_rule['uf_factor']),
                                               tlr_max=float(_v19_rule['tlr_max']),
                                               nvd_delta_max=float(_v19_rule['nvd_delta_max'])) for d in range(1,7)},
                outage_start_h=_onset,restoration_h=_restoration,max_horizon_h=float(until_h),
                bin_h=_bin_h,evaluation_mode='evcar_v19_recovery',
                evaluation_window_bins=int(round(float(_v19_rule['window_h'])/_bin_h)),
                zero_demand_policy='pass',reliability_view='raw',
                monitored_districts=(1,2,3,4,5,6),
                evcar_v19_lines=_v19_lines,evcar_v19_rule=_v19_rule,evcar_v19_calendar=_v19.calendar_from_config(config),
                evcar_v19_confirmation_bins=int(round(float(_v19_rule['confirmation_streak_h'])/_bin_h)))
            # V19C items 4 and 3; off: the machine is V19B
            if _v19.v19c_on(config,'reliability_on_arrival'):
                _v19.check_on_arrival_lines(_v19_lines)
                _recovery_activation_machine.evcar_v19c_reliability_on_arrival=True
            if _v19.v19c_on(config,'gradual_release') and bool((config.get('evcar') or {}).get('enabled',False)):
                # EVCAR runs only (the behaviour rules act only in EVCAR runs; the no EVCAR monitor and its
                # recovery report stay unchanged)
                _rel=_v19.v19c_settings(config,'gradual_release')
                _recovery_activation_machine.evcar_v19c_release_enabled=True
                _recovery_activation_machine.evcar_v19c_release_step_h=float(_rel['step_h'])
                _recovery_activation_machine.evcar_v19c_release_factors=tuple(float(f) for f in _rel['factors'])
            config['_recovery_activation_state']=_recovery_activation_machine.snapshot()
        elif str(_activation_cfg.get('mode',''))=='same_seed_operational_state':
            from evcn.recovery.operational_state import RecoveryActivationStateMachine,load_same_seed_boundaries
            _outage_cfg=config.get('outage') or {}
            _onset=(int(_outage_cfg.get('injection_day',1))-1)*24.+float(_outage_cfg.get('outage_start_hour',0.))
            _restoration=_onset+float(_outage_cfg.get('outage_duration_h',0.))
            _maximum=min(until_h,_restoration+float(_activation_cfg.get('max_horizon_after_restoration_h',until_h-_restoration)))
            _boundary_path=Path(str(_activation_cfg['same_seed_boundaries_path']))
            if not _boundary_path.is_absolute():_boundary_path=Path(__file__).resolve().parents[3]/_boundary_path
            _evaluation_mode=str(_activation_cfg.get('evaluation_mode','per_bin'))
            _recovery_activation_machine=RecoveryActivationStateMachine(
                boundaries=load_same_seed_boundaries(
                    _boundary_path,seed,evaluation_mode=_evaluation_mode,
                    uf_reference_statistic=str(
                        _activation_cfg.get('uf_reference_statistic','auto')
                    )),
                outage_start_h=_onset,restoration_h=_restoration,max_horizon_h=_maximum,
                bin_h=float(config['simulation']['time_step_minutes'])/60.,
                evaluation_mode=_evaluation_mode,
                evaluation_window_bins=int(_activation_cfg.get('evaluation_window_bins',48)),
                qualification_bins=int(_activation_cfg.get('qualification_bins',48)),
                off_monitor_bins=int(_activation_cfg.get('off_monitor_bins',48)),
                reactivation_bins=int(_activation_cfg.get('reactivation_bins',1)),
                reliability_view=str(_activation_cfg.get('reliability_view','raw')),
                zero_demand_policy=str(_activation_cfg.get('zero_demand_policy','fail')),
                monitored_districts=tuple(int(x)for x in _activation_cfg.get('monitored_districts',[1,2,3,4,5,6])))
            config['_recovery_activation_state']=_recovery_activation_machine.snapshot()
        # V17: the holders below are
        # created once, here, before any agent day copies the configuration;
        # the activation monitor then updates them in place at every closed
        # half hour (evcar_activation.py), so every agent day reads the live
        # EVCAR state and the latest closed half hour figures.
        from evcn.recovery.interface import evcar_v17_live_switch as _evcar_v17_switch
        if _evcar_v17_switch(config):
            config['_latest_closed_recovery_qos']={}
            config['_evcar_v17_counters']={
                'guard_checks':0,'guard_mismatches':0,
                'retry_attempts_after_withdrawal_no_evcar':0,
                'retry_chains_after_withdrawal_no_evcar':set(),
            }
    config['execution_semantics']['grid_coupling']=coupling
    if getattr(grid,'stepwise',False):
        # gridfix3 (task A): feeder of every charging location (public stations, home and work charging points)
        def _station_district(r):
            if 'district_id' in station_inventory.columns:return int(r.district_id)
            n=graph.nodes[int(r.node_id)];return int(n.get('district_id',n.get('district')))
        fmap=grid.build_feeder_map([(_station_district(r),int(r.station_id),int(r.num_chargers)) for r in station_inventory.itertuples()],agents)
        config['execution_semantics']['emergency_shed_feeder_map_size']=len(fmap)
        pd.DataFrame([{'district_id':d,'location_kind':k,'location_id':i,'feeder':f} for (d,k,i),f in sorted(fmap.items())]).to_csv(Path(results_root)/'feeder_map.csv',index=False)
    # gridfix28: optional finite shared home/work sites.  The population
    # validator has already required one consistent positive capacity per
    # site.  Deterministic negative resource IDs keep private capacity out of
    # the public station namespace and out of station_id result fields.
    _private_rows = {}
    _private_power_rows = {}
    _private_member_rows = {}
    for _agent in agents:
        for _kind in ("home", "work"):
            _site = getattr(_agent, f"{_kind}_site_id", None)
            _ports = getattr(_agent, f"{_kind}_site_ports", None)
            if _site is not None:
                _private_rows[(_kind, str(_site))] = int(_ports)
                if bool(getattr(_agent, f"has_{_kind}_charging", False)):
                    _member_key = (_kind, str(_site))
                    _private_member_rows[_member_key] = int(_private_member_rows.get(_member_key, 0)) + 1
                _site_power = getattr(_agent, f"{_kind}_site_power_kw", None)
                if _site_power is not None:
                    _private_power_rows[(_kind, str(_site))] = float(_site_power)
    _private_capacity_ids = {
        f"{kind}:{site}": -(index + 1)
        for index, (kind, site) in enumerate(sorted(_private_rows))
    }
    config['_private_capacity_ids'] = _private_capacity_ids
    # gridfix34: a future private stop may suppress an optional public top-up
    # only when its position is genuinely guaranteed.  Keep the exact number
    # of access vehicles assigned to each explicit site so agent_day can
    # distinguish dedicated/fully connected sites from constrained sharing.
    config['_private_capacity_members'] = {
        f"{kind}:{site}": int(members)
        for (kind, site), members in _private_member_rows.items()
    }
    _station_ports = {int(r.station_id): int(r.num_chargers) for r in station_inventory.itertuples()}
    _station_ports.update({
        _private_capacity_ids[f"{kind}:{site}"]: int(ports)
        for (kind, site), ports in _private_rows.items()
    })
    config['execution_semantics']['shared_private_sites'] = len(_private_rows)
    config['execution_semantics']['shared_private_ports'] = int(sum(_private_rows.values()))
    _station_power_caps = {
        _private_capacity_ids[f"{kind}:{site}"]: float(power_kw)
        for (kind, site), power_kw in _private_power_rows.items()
    }
    config['execution_semantics']['shared_private_power_sites'] = len(_station_power_caps)
    # A completed workplace charge does not free its connector instantaneously:
    # the employee is notified and has a short, reproducible movement interval.
    # This is a physical resource hold, not electrical load and not reported as
    # public waiting.  The range is fixed by the publication configuration;
    # hashing makes each site's value stable across process order and machines.
    _turnover_cfg=config['charging_parameters'].get('workplace_turnover_grace_h_range',[0.0,0.0])
    if not isinstance(_turnover_cfg,(list,tuple)) or len(_turnover_cfg)!=2:
        raise ValueError('workplace_turnover_grace_h_range must be [minimum_h, maximum_h]')
    _turnover_lo,_turnover_hi=map(float,_turnover_cfg)
    if _turnover_lo<0.0 or _turnover_hi<_turnover_lo:
        raise ValueError('workplace_turnover_grace_h_range must satisfy 0 <= minimum <= maximum')
    def _work_turnover(site):
        if _turnover_hi<=0.0:return 0.0
        digest=hashlib.sha256(f'{int(seed)}|work-turnover|{site}'.encode('utf-8')).digest()
        unit=int.from_bytes(digest[:8],'big')/(2**64-1)
        return _turnover_lo+unit*(_turnover_hi-_turnover_lo)
    _station_turnover_h={
        _private_capacity_ids[f"work:{site}"]:_work_turnover(site)
        for kind,site in _private_rows if kind=='work'
    }
    _station_turnover_h={k:v for k,v in _station_turnover_h.items() if v>0.0}
    _turnover_values=list(_station_turnover_h.values())
    config['execution_semantics']['workplace_turnover_grace_h_range']=list(map(float,_turnover_cfg))
    config['execution_semantics']['workplace_turnover_sites']=len(_station_turnover_h)
    config['execution_semantics']['workplace_turnover_grace_h_realized']={
        'minimum':min(_turnover_values,default=0.0),
        'mean':(sum(_turnover_values)/len(_turnover_values) if _turnover_values else 0.0),
        'maximum':max(_turnover_values,default=0.0),
    }
    _activation_monitor=None
    if _global_recovery_slots:
        from evcn.simulation.evcar_activation import CausalRecoveryActivationMonitor
        _activation_monitor=CausalRecoveryActivationMonitor(
            config=config,machine=_recovery_activation_machine,
            station_inventory=station_inventory,results_root=results_root)
    runtime=CausalRuntime(station_ports=_station_ports,station_power_caps=_station_power_caps,
                          station_turnover_h=_station_turnover_h,grid=grid,until_h=until_h,
                          station_end_times=station_end_times,station_queues=station_queues,
                          node_queue_view=node_queue_view,
                          station_inventory_by_node=station_inventory_by_node,
                          recovery_decision_factory=_recovery_factory,
                          recovery_bin_observer=(None if _activation_monitor is None else _activation_monitor.observe))
    runtime.progress_path=Path(results_root)/'run_progress.json'
    # V19 (points 5, 6 and 8): runtime holders, created only when a V19 part is on (V18 otherwise).
    from evcn.recovery import evcar_v19 as _v19rt
    if _v19rt.any_on(config):
        for _item in _v19rt.V19C_ITEMS:_v19rt.v19c_settings(config,_item)  # V19C: fail early on a bad v19c block
        for _item in _v19rt.V19D_ITEMS:_v19rt.v19d_settings(config,_item)  # V19D: fail early on a bad v19d block
        for _item in _v19rt.V19E_ITEMS:_v19rt.v19e_settings(config,_item)  # V19E: fail early on a bad v19e block
        if (_v19rt.on(config,'ra') or _v19rt.on(config,'da')) and '_evcar_v19_normal_lines' not in config:
            _hist_path=(_v19rt.settings(config,'ra').get('reserve_history_path')
                        or _v19rt.settings(config,'recovery').get('normal_lines_path'))
            if not _hist_path:
                raise ValueError('evcar_v19: the RA and DA reserve needs the normal history '
                                 '(evcar_v19.ra.reserve_history_path or evcar_v19.recovery.normal_lines_path)')
            _hist_path=Path(str(_hist_path))
            if not _hist_path.is_absolute():_hist_path=Path(__file__).resolve().parents[3]/_hist_path
            config['_evcar_v19_normal_lines']=_v19rt.load_normal_lines(_hist_path)
        if ((_v19rt.on(config,'ra') or _v19rt.on(config,'da')) and bool((config.get('evcar') or {}).get('enabled',False))
                and not isinstance((config.get('_evcar_v19_normal_lines') or {}).get('request_history_above'),dict)):
            # V19B (checker R16): the reserve reads the history of the COMBINED count of the groups above
            raise ValueError('evcar_v19: the normal lines file has no request_history_above (combined count of the groups '
                             'above); rebuild it with the V19B tools/build_evcar_v19_normal_lines.py')
        # layer 1 (spec 2): every car's chosen public building and its exact arrival (absolute h), all cars
        runtime.evcar_v19_en_route={} if (_v19rt.on(config,'layer1') and bool((config.get('evcar') or {}).get('enabled',False))) else None
        if (_v19rt.v21w_on(config,'m21b') and bool((config.get('evcar') or {}).get('enabled',False))
                and float((config.get('outage') or {}).get('outage_duration_h',0.0))>=float(_v19rt.v21w_settings(config,'m21b')['min_duration_h'])-1e-9):
            # V21W M21b: restoration to the end of the elevated window plus the patience decay day
            from evcn.simulation.agent_day import _elevated_window_multiplier as _ewm
            _o=config.get('outage') or {};_on=(int(_o['injection_day'])-1)*24.+float(_o['outage_start_hour']);_d=float(_o['outage_duration_h'])
            _cp=config.get('charging_parameters') or {}
            _end=_on+_d+_ewm(_d,config.get('outage_behaviour') or {})*_d+(float(_cp.get('queue_wait_decay_h',24.0)) if bool(_cp.get('queue_wait_smooth_decay',False)) else 0.0)
            _elev=_on+_d+_ewm(_d,config.get('outage_behaviour') or {})*_d
            runtime.evcar_v21w_m21b_window=((_elev,_end) if _v19rt.v21w_settings(config,'m21b')['window']=='decay_only' else (_on+_d,_end))
            runtime.evcar_v21w_m21b_no_repeat_h=float(_v19rt.v21w_settings(config,'m21b')['no_repeat_h'])
        # live public requests by (district, group) for the reserve forecast (spec 3.3), all cars
        runtime.evcar_v19_request_log=[]
        runtime.evcar_v19_reset_deferral_after_charge=bool(_v19rt.on(config,'measures'))
        runtime.evcar_v19_counters={'ra_decisions':0,'ra_managed':0,'ra_empty_lists':0,'ra_sent_to_home_or_work':0,
                                'ra_offline':0,'ra_u1_fallback':0,'ra_retry_decisions':0,'da_umbrella_raised':0,
                                'da_u6_u8_deferrals':0,'layer1_registrations':0,'deferral_counter_resets':0,
                                'panic_redirect_da':0,
                                # V19B counters
                                'retry_group_changes':0,'da_retry_deferrals':0,'da_share_raised_at_charger':0,
                                'predeparture_requests':0,'da_predeparture':0}
        # V19C counters and the hold log (only with a V19C item on, so V19B outputs stay)
        if _v19rt.on(config,'ra') and _v19rt.v19c_on(config,'long_redirect_buffer'):
            runtime.evcar_v19_counters.update({'v19c_buffer_decisions_long_redirect':0,'v19c_buffer_removed_stations':0,
                                           'v19c_buffer_changed_list':0,'v19c_buffer_changed_choice':0})
        if _v19rt.on(config,'ra') and _v19rt.v19c_on(config,'district_uf_limit'):
            if not isinstance((config.get('_evcar_v19_normal_lines') or {}).get('recovery_lines'),dict):
                raise ValueError('evcar_v19.v19c.district_uf_limit needs the normal lines (recovery_lines)')
            runtime.evcar_v19_counters.update({'v19c_limit_removed_stations':0,'v19c_limit_changed_list':0,
                                           'v19c_limit_changed_choice':0,'v19c_limit_no_live_value':0,
                                           'v19c_limit_u1_exempt_decisions':0})
        if _v19rt.on(config,'da') and _v19rt.v19c_on(config,'energy_guard_floors'):
            runtime.evcar_v19_counters.update({'v19c_guard_floor_cases':0})
        if _v19rt.v19c_on(config,'gradual_release') and (_v19rt.on(config,'ra') or _v19rt.on(config,'da')):
            runtime.evcar_v19_counters.update({'v19c_release_da_decisions':0,'v19c_release_da_raised':0,
                                           'v19c_release_reserve_scaled':0})
        if (_v19rt.on(config,'ra') and _v19rt.v19c_on(config,'hold_ra_sent')
                and runtime.evcar_v19_en_route is not None):
            runtime.evcar_v19c_hold_open={}
            runtime.evcar_v19c_holds=[]
            runtime.evcar_v19c_hold_effects=[]
            runtime.evcar_v19_counters.update({'v19c_holds_started':0,'v19c_holds_arrived':0,'v19c_holds_cancelled':0,'v19c_hold_pending_not_matched':0,
                                           'v19c_hold_changed_driver_choice':0,'v19c_hold_changed_ra_choice':0})
        # V19D (variant B): the method openings state (bin cache, managed log, records) and counters, only with the
        # switch on, so V19C outputs stay
        if _v19rt.on(config,'ra') and _v19rt.v19d_on(config,'method_openings'):
            from evcn.recovery.evcar_v19d_openings import SUPPORTED as _evcar_v19d_supported
            if str((config.get('evcar') or {}).get('controller_id')) not in _evcar_v19d_supported:
                raise ValueError('evcar_v19.v19d.method_openings: controller '+str((config.get('evcar') or {}).get('controller_id'))
                                 +' has no opening logic')
            config['_evcar_v19d_state']={'cache':{},'managed_log':[],'records':[]}
            runtime.evcar_v19_counters.update({'v19d_opening_bins':0,'v19d_opening_decisions':0,'v19d_opening_cut_lists':0,
                                           'v19d_opening_cut_stations':0,'v19d_opening_changed_choice':0,
                                           'v19d_opening_emptied_list':0,'v19d_opening_no_context':0})
        config['_evcar_v19_counters']=runtime.evcar_v19_counters
    runtime.initial_soc={int(a.agent_id):float(a.current_soc_percent)for a in agents}
    from evcn.simulation import gridfix18 as _gf18
    _gf18.register_cleanup(lambda:Path(results_root,'run_progress.tmp').unlink(missing_ok=True))  # gridfix20: the progress record's temporary file
    _spill=_gf18.low_memory_records(config)  # gridfix18: finished records on disk (default)
    _tmp_root=Path(results_root)/'_gf18_spill'  # gridfix19: the run's temporary folder, removed at the end (also on failure)
    if _spill:
        _gf18.register_cleanup(lambda:_gf18.remove_tree(_tmp_root))
        store=AgentDayStore(Path(results_root)/'_gf18_spill',runtime,num_days,calendar=not _gf7.legacy(config,'event_metrics_by_generation_day'))
        runtime.enable_spill(str(Path(results_root)/'_gf18_spill'),agents,num_days,
                             keep_decisions=_gf18.writes(config,'driver_decision_timeline.csv'),
                             keep_adjustments=_gf18.writes(config,'battery_adjustments.csv'))
    else:
        store=None
    by_day=defaultdict(list)
    _stream_routes=bool((config.get('observability') or {}).get('stream_routes',False))  # dev39-F3 (switch, default off)
    _stream_path=None
    if _stream_routes:
        if _gf18.writes(config,'routes.jsonl'):_stream_path=Path(results_root)/'routes.jsonl.partial'
        else:
            # gridfix19 (check P13): output mode 'results' does not publish routes.jsonl; the streamed routes (read by the
            # position exports and the day loop) live in the temporary folder and are removed with it
            os.makedirs(_tmp_root,exist_ok=True);_stream_path=_tmp_root/'routes.jsonl.partial'
            _gf18.register_cleanup(lambda:_gf18.remove_tree(_tmp_root))
    registry=RouteRegistry(graph,get_access(config['charging_parameters']),stream_path=_stream_path)
    if _stream_path is not None:
        # gridfix20 (check P14): in both output modes the partial routes file is closed and removed when the run ends; a
        # successful full-mode run has already renamed it to routes.jsonl (finish_stream), so the removal finds nothing.
        # Clean-up steps run in reverse order: close first, then remove.
        _gf18.register_cleanup(lambda:Path(_stream_path).unlink(missing_ok=True))
        _gf18.register_cleanup(lambda:(registry._fh.close() if getattr(registry,'_fh',None) is not None and not registry._fh.closed else None))
    config['_route_registry']=registry
    # gridfix10 (check S58): one position convention for every roadside / partial position (carry_position, in-trip tows,
    # the day-boundary tow); off under the legacy switch drive_counted_in_destination_district
    config['_gf10_route_districts']=None
    if not _gf7.legacy(config,'drive_counted_in_destination_district'):
        from evcn.simulation.gridfix8 import RouteDistricts
        _centers=None
        if registry.access is not None:
            _centers=[{'district_id':int(a.get('district_id',a.get('district'))),'x':float(a['x']),'y':float(a['y']),'center_node':int(n)}for n,a in graph.nodes(data=True)]
        config['_gf10_route_districts']=RouteDistricts(registry,graph,district_centers=_centers)
    config['_causal_enabled']=True;config['_causal_runtime']=runtime
    # gridfix22 (fix 5): what the terminal look-ahead needs to generate the next plan day's plan (agent_day.
    # _gf22_next_day_first_trip_km): the run seed and the day types, one day beyond the last simulated day (master's
    # calendar rule, outage.build_day_type_calendar, with the same settings)
    from evcn.simulation.outage import build_day_type_calendar as _gf22_cal
    from evcn.simulation.agent_day import _gf22_agent_day_rng
    _gf22_dtc=config.get('day_type_calendar',{}) or {}
    config['_gf22_seed']=int(seed)
    config['_gf22_day_types']=list(day_types)+[_gf22_cal(len(day_types)+1,sunday_aware=bool(_gf22_dtc.get('sunday_aware',False)),
        warmup_days=int((config.get('simulation') or {}).get('warmup_days',0)),
        production_start_weekday=int(_gf22_dtc.get('production_start_weekday',0)))[-1]]
    def sequence(agent):
        physical_position=None;immobilised=False
        response_gate=outage_response.agent_gate(config,agent,seed)  # dev40-B1: None under the published uniform model
        for day,day_type in enumerate(day_types,1):
            yield WaitUntil((day-1)*24.)
            local=_gf7.tracked_copy(config);local['_current_day']=day;local['_causal_day_start_h']=max(0.,runtime.now-(day-1)*24.);local['_causal_horizon_h']=until_h  # gridfix7 (S21): tracked_copy keeps recording reads
            if response_gate is not None:local['_outage_response']=response_gate
            if runtime.now>=until_h-1e-9:
                # gridfix4 (check S5, review C6; recording only): the previous plan day ran to the simulation horizon, so
                # this and every later plan day of the agent are not simulated. Counted (manifest
                # skipped_agent_days_at_horizon, list of [agent_id, day] in skipped_agent_days_at_horizon_list); no
                # simulated behaviour or existing output changes.
                runtime.skipped_agent_days_at_horizon.extend((int(agent.agent_id),int(d))for d in range(day,len(day_types)+1))
                break
            if physical_position is not None:local['_causal_position']=dict(physical_position)
            local['_causal_immobilised']=immobilised
            local['_gf21_discard_day_records']=True  # gridfix21 (M1): the day's lists this layer never reads are not kept
            rng=_gf22_agent_day_rng(seed,day,int(agent.agent_id))  # gridfix22 (fix 5): the same seed, one definition
            result=yield from process_agent_day_steps(agent=agent,day=day,day_type=day_type,graph=graph,distance_lookup=distance_lookup,travel_time_lookup=graph.graph['travel_time_lookup'],station_inventory_by_node=station_inventory_by_node,node_queue_view=node_queue_view,station_queues=station_queues,station_end_times=DayReservations(station_end_times,day),scenario_config=local,rng=rng)
            if store is None:result['movement_events']=[dict(m)for m in runtime.movements_by_agent_day[(int(agent.agent_id),day)]]
            else:result['movement_events']=runtime.movements_by_agent_day[(int(agent.agent_id),day)]  # gridfix18: the list itself, not copies
            _gf8_legacy_rec=_gf7.legacy(config,'day_boundary_recovery_instant')  # gridfix8 (S37)
            physical_position,newly_immobilised=carry_position(local.get('_causal_position'),result['movement_events'],registry,horizon_censored=not _gf8_legacy_rec,route_districts=config['_gf10_route_districts'])
            immobilised=immobilised or newly_immobilised
            # dev7 recovery process (fixes the permanent-immobilisation defect): a vehicle that ended
            # its generation day battery-depleted at the roadside is recovered to its home position
            # at the day boundary (an explicit, recorded tow; no battery energy is credited). The
            # next day then applies the ordinary overnight-home-charging rule, exactly as the
            # legacy daily engine did implicitly by starting every day at home.
            if immobilised and day<len(day_types) and not _gf8_legacy_rec:
                # gridfix8 (check S37): a battery depleted car left at the roadside by the day's plan is towed home
                # from its actual position, starting now (the end of the plan day, never earlier than the stranding)
                # and lasting the tow's road time (tow_home_leg); it is unavailable while towed and reaches home only if
                # the tow ends before the horizon (otherwise it stays censored in transit). dev44 to gridfix7 recorded
                # the recovery at the nominal boundary day x 24 h, also in the past (D4 full test: 23.1 h before the
                # stranding drive began) and moved the car home in zero time.
                aid=int(agent.agent_id);start=float(runtime.now)
                if start<until_h-1e-9:
                    km,hours,rid=tow_home_leg(registry,physical_position,agent,legacy_route_id=_gf7.legacy(config,'drive_counted_in_destination_district'))
                    _gf9_route=registry.routes[str(rid)]  # gridfix9 (S56): the movement's origin district is the route's first segment's
                    _gf9_orig_d=int((_gf9_route.get('segment_districts') or [physical_position['district']])[0]) if hasattr(_gf9_route,'get') else int(physical_position['district'])
                    end=min(until_h,start+max(0.,hours))
                    if end>start+1e-12:yield WaitUntil(end)
                    end=float(runtime.now);share=1. if hours<=0. else min(1.,(end-start)/hours);offset=(day-1)*24.
                    tow={'agent_id':aid,'day':int(day),'origin_node':int(physical_position['node']),'origin_district':_gf9_orig_d,
                         'destination_node':int(agent.home_node),'destination_district':int(agent.home_district),'origin_label':'immobilised_roadside',
                         'destination_label':'H','distance_km':float(km)*share,'route_id':rid,'soc_start_percent':float(agent.current_soc_percent),
                         'reason':'recovery_tow','start_time_h':start-offset,'end_time_h':end-offset,'absolute_start_h':start,'absolute_end_h':end,
                         'energy_kwh':0.0,'travel_time_h':end-start,'route_fraction_start':0.0,'route_fraction_end':share,
                         'planned_arrival_absolute_h':start+max(0.,hours),'movement_outcome':'recovery_tow' if share>=1.-1e-9 else 'simulation_horizon',
                         'soc_end_percent':float(agent.current_soc_percent)}
                    if end>start+1e-12 or km>0.:
                        runtime.movements.append(tow);_rl=runtime.movements_by_agent_day[(aid,int(day))];_rl.append(tow)
                        if result['movement_events'] is not _rl:result['movement_events'].append(tow)  # gridfix18: once when they are one list
                    arrived=share>=1.-1e-9
                    runtime.recovery_events.append({'agent_id':aid,'day_ended':int(day),'absolute_time_h':end,'from_label':physical_position.get('label'),'from_node':physical_position.get('node'),'from_district':physical_position.get('district'),'from_x':physical_position.get('x'),'from_y':physical_position.get('y'),'to_label':'H','to_node':int(agent.home_node),'to_district':int(agent.home_district),'to_x':getattr(agent,'home_x',None),'to_y':getattr(agent,'home_y',None),'soc_percent':float(agent.current_soc_percent),'reason':'battery_depleted_roadside_towed_home' if arrived else 'battery_depleted_roadside_tow_cut_at_horizon','energy_credited_kwh':0.0,'tow_start_absolute_h':start,'tow_duration_h':end-start,'tow_distance_km':float(km)*share})
                    if arrived:
                        physical_position={'label':'H','node':int(agent.home_node),'district':int(agent.home_district),'x':getattr(agent,'home_x',None),'y':getattr(agent,'home_y',None),'departure_time_h':None,'arrival_time_h':None,'source':'recovery_tow_to_home'}
                        immobilised=False
                        result['trace']['recovered_to_home_at_day_end']=1
                    else:
                        physical_position=dict(physical_position,label='recovery_tow_in_transit_at_horizon',censored_at_horizon_h=end)
            if immobilised and day<len(day_types) and _gf8_legacy_rec:
                home={'label':'H','node':int(agent.home_node),'district':int(agent.home_district),'x':getattr(agent,'home_x',None),'y':getattr(agent,'home_y',None),'departure_time_h':None,'arrival_time_h':None,'source':'recovery_to_home_at_day_boundary'}
                runtime.recovery_events.append({'agent_id':int(agent.agent_id),'day_ended':int(day),'absolute_time_h':float(day*24.),'from_label':(physical_position or {}).get('label'),'from_node':(physical_position or {}).get('node'),'from_district':(physical_position or {}).get('district'),'from_x':(physical_position or {}).get('x'),'from_y':(physical_position or {}).get('y'),'to_label':'H','to_node':home['node'],'to_district':home['district'],'to_x':home['x'],'to_y':home['y'],'soc_percent':float(agent.current_soc_percent),'reason':'battery_depleted_roadside_recovered_to_home','energy_credited_kwh':0.0})
                physical_position=home;immobilised=False
                result['trace']['recovered_to_home_at_day_end']=1
            result['trace']['end_position_json']=json.dumps(physical_position,separators=(',',':'))
            result['trace']['immobilised_at_end']=immobilised
            result['trace']['state_end_absolute_h']=float(runtime.now)
            result['trace']['state_start_absolute_h']=(day-1)*24.+local['_causal_day_start_h']
            result['trace']['distance_km']=sum(float(m['distance_km'])for m in result['movement_events'] if m.get('reason')!='recovery_tow')  # dev9: tows are not driving
            result['trace']['driving_energy_kwh']=sum(float(m['energy_kwh'])for m in result['movement_events'])
            if store is None:by_day[day].append(result)
            else:
                store.add(day,result)
                # gridfix21 (M2): the result is on disk now (or in the store's write buffer); the agent's program no longer
                # holds it while its next plan day runs
                result=None
                # gridfix18: the agent's lists of the previous plan day are no longer read (the idle ledger reads the present
                # and the previous plan day, agent_day._gf8_idle_busy_intervals)
                _old=runtime.movements_by_agent_day.pop((int(agent.agent_id),day-1),None)
                if _old:runtime.spill_agent_day_movements([e for e in _old if isinstance(e,dict) and id(e) in runtime._move_seq])
                runtime.service_segments_by_agent_day.pop((int(agent.agent_id),day-1),None)
                # the finished day's lists are read only for their intervals (absolute_start_h / absolute_end_h) from now on:
                # kept as two-field records (the full records are on disk)
                _k=(int(agent.agent_id),day)
                for _lists in (runtime.movements_by_agent_day,runtime.service_segments_by_agent_day):
                    _l=_lists.get(_k)
                    if _l:
                        if _lists is runtime.movements_by_agent_day:
                            _left=[e for e in _l if id(e) in runtime._move_seq]
                            if _left:runtime.spill_agent_day_movements(_left)
                        # gridfix21 (M3): as slotted interval records (the service segment lists hold them already)
                        _lists[_k]=[e if isinstance(e,GF21Interval) else GF21Interval(e['absolute_start_h'],e['absolute_end_h']) for e in _l]
            runtime.completed_agent_days+=1
        return int(agent.agent_id)
    for agent in agents:runtime.add(sequence(agent))
    kernel_start=time.monotonic()
    from evcn.charging.station_selection import static_station_path_graph
    with static_station_path_graph(graph):
        runtime.run()
    if _activation_monitor is not None:_activation_monitor.write()
    if getattr(runtime,'evcar_v19_counters',None) is not None:
        # V19: counters of the RA, DA and layer 1 (logging only)
        Path(results_root,'evcar_v19_counters.json').write_text(json.dumps(runtime.evcar_v19_counters,indent=2,sort_keys=True)+'\n')
    if isinstance(config.get('_evcar_v19d_state'),dict):
        # V19D: the opening of every district in every half hour bin in which the method computed one
        pd.DataFrame(config['_evcar_v19d_state']['records'],columns=['bin_start_h','computed_at_h','district_id','opening','dark',
                                                                'controller_id','context_soc_class',
                                                                'recent_managed_requests','urgency','detail']).to_csv(
            Path(results_root)/'evcar_v19d_openings.csv',index=False,float_format='%.9f')
    if getattr(runtime,'evcar_v19c_holds',None) is not None:
        # V19C item 2: every hold (charger chosen by a car the RA sent, hidden from all other cars) with its duration;
        # holds still open at the run end are closed at the horizon
        for _aid,_h in sorted((getattr(runtime,'evcar_v19c_hold_open',None) or {}).items()):
            _h=dict(_h);_h.update(end_h=float(runtime.now),end_reason='open_at_run_end',
                                 duration_h=float(runtime.now)-float(_h['start_h']))
            runtime.evcar_v19c_holds.append(_h)
        pd.DataFrame(runtime.evcar_v19c_holds,columns=['agent_id','station_id','start_h','expected_arrival_h','end_h',
                                                   'end_reason','duration_h']).to_csv(
            Path(results_root)/'evcar_v19c_holds.csv',index=False,float_format='%.9f')
        pd.DataFrame(runtime.evcar_v19c_hold_effects,columns=['time_h','agent_id','kind','held_station_ids',
                                                          'chosen_station_id']).to_csv(
            Path(results_root)/'evcar_v19c_hold_effects.csv',index=False,float_format='%.9f')
    if runtime.recovery_committed_slots:
        pd.DataFrame(runtime.recovery_committed_slots).to_csv(Path(results_root)/'recovery_committed_slots.csv',index=False,float_format='%.9f')
    if runtime.recovery_commitment_events:
        pd.DataFrame(runtime.recovery_commitment_events).to_csv(
            Path(results_root)/'recovery_redistribution_commitments.csv',
            index=False,float_format='%.9f')
    if runtime.recovery_public_intentions:
        _intent_rows=[]
        for _row in runtime.recovery_public_intentions.values():
            _copy=dict(_row)
            _copy['physical_request_tokens']=';'.join(
                str(value) for value in _copy.get('physical_request_tokens',[])
            )
            _intent_rows.append(_copy)
        pd.DataFrame(_intent_rows).to_csv(
            Path(results_root)/'recovery_public_intentions.csv',
            index=False,float_format='%.9f')
    if _recovery_factory is not None and _recovery_factory.projection_events:
        pd.DataFrame(_recovery_factory.projection_events).to_csv(
            Path(results_root)/'recovery_redistribution_projection_observations.csv',
            index=False,float_format='%.9f')
    kernel_wall_seconds=time.monotonic()-kernel_start
    runtime.progress_path.write_text(json.dumps({'phase':'observation_export','integrated_until_absolute_h':until_h,'kernel_wall_seconds':kernel_wall_seconds,'completed_agent_days':runtime.completed_agent_days},indent=2)+'\n')
    root=Path(results_root)
    if store is not None:
        _export_spilled(store=store,runtime=runtime,grid=grid,registry=registry,agents=agents,config=config,root=root,until_h=until_h,num_days=num_days,coupling=coupling,kernel_wall_seconds=kernel_wall_seconds)
        return store,grid,runtime
    root=Path(results_root)
    W=lambda name:_gf18.writes(config,name)  # gridfix19: the output mode applies with in-memory records too
    if W('charging_requests.csv'):pd.DataFrame(list(runtime.requests.values())).to_csv(root/'charging_requests.csv',index=False,float_format='%.9f')
    pd.DataFrame(grid.records).to_csv(root/'grid_control_timeline.csv',index=False,float_format='%.9f')
    if hasattr(grid,'interval_observations'):
        (root/'grid_interval_observations.jsonl').write_text(''.join(json.dumps(row,separators=(',',':'))+'\n'for row in grid.interval_observations))
    if W('driver_decision_timeline.csv'):pd.DataFrame(runtime.decisions).to_csv(root/'driver_decision_timeline.csv',index=False,float_format='%.9f')
    movements=[];stationary=[]
    for day,results in sorted(by_day.items()):
        for result in results:
            for event in result['movement_events']:
                row=dict(event);row['absolute_start_h']=(day-1)*24.+float(row['start_time_h']);row['absolute_end_h']=(day-1)*24.+float(row['end_time_h']);movements.append(row)
            for event in result.get('state_segments',[]):
                if event['state']=='driving':continue
                stationary.append({'agent_id':result['trace']['agent_id'],'day':day,**event,'absolute_start_h':(day-1)*24.+event['start_time_h'],'absolute_end_h':(day-1)*24.+event['end_time_h']})
    movements.sort(key=lambda m:(m['absolute_start_h'],int(m['agent_id']),m['absolute_end_h']))
    if getattr(registry,'stream_path',None):
        if W('routes.jsonl'):registry.finish_stream(root/'routes.jsonl')  # dev39-F3: already written in export order
    elif W('routes.jsonl'):(root/'routes.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in registry.routes.values()))
    pd.DataFrame(movements).to_csv(root/'movement_events.csv',index=False,float_format='%.9f')
    stationary=export_position_intervals(agents,movements,runtime.service_segments,list(runtime.requests.values()),registry,until_h,initial_positions=runtime.initial_positions,route_districts=config['_gf10_route_districts'])  # gridfix10 (S58)
    runtime.stationary_intervals=stationary
    if W('battery_adjustments.csv'):pd.DataFrame(runtime.battery_adjustments).to_csv(root/'battery_adjustments.csv',index=False,float_format='%.9f')
    _rec_cols=['agent_id','day_ended','absolute_time_h','from_label','from_node','from_district','from_x','from_y','to_label','to_node','to_district','to_x','to_y','soc_percent','reason','energy_credited_kwh']
    if not _gf7.legacy(config,'day_boundary_recovery_instant'):_rec_cols+=['tow_start_absolute_h','tow_duration_h','tow_distance_km']  # gridfix8 (S37): additive columns
    pd.DataFrame(runtime.recovery_events,columns=_rec_cols).to_csv(root/'vehicle_recoveries.csv',index=False,float_format='%.9f')
    if W('activity_intervals.csv'):pd.DataFrame(stationary).to_csv(root/'activity_intervals.csv',index=False,float_format='%.9f')
    if W('charging_service_segments.csv'):pd.DataFrame(runtime.service_segments).to_csv(root/'charging_service_segments.csv',index=False,float_format='%.9f')
    manifest={'runtime':'chronological_events_v1','grid_coupling':coupling,'kernel_wall_seconds':kernel_wall_seconds,'requested_days':num_days,'agents':len(agents),'recorded_agent_count':len(agents),'recording_sampling':'all modelled agents; no additional export sampling','completed_agent_days':{str(d):len(v)for d,v in by_day.items()},'energy_credited_kwh':runtime.energy_credited_kwh,'vehicle_recoveries':len(runtime.recovery_events),'recovery_process':('dev9: battery-depleted vehicles towed to their destination or chosen charger when they run empty (movement reason recovery_tow); dev7 day-boundary recovery to home kept as backstop; no energy credited' if _gf7.legacy(config,'day_boundary_recovery_instant') else 'dev9: battery-depleted vehicles towed to their destination or chosen charger when they run empty (movement reason recovery_tow); gridfix8 (S37): a car left depleted at the roadside at the end of its plan day is towed home from its actual position starting then, for the tow road time (movement recovery_tow, vehicle_recoveries tow_start_absolute_h / tow_duration_h); horizon cuts stay censored in transit; no energy credited'),'service_segments':len(runtime.service_segments),'grid_solves':grid.solver_calls,'secondary_search_retries':int(getattr(runtime,'c4_retries',0)),'secondary_search_retries_with_stale_state':int(getattr(runtime,'c4_retries_stale',0)),'secondary_search_retries_refreshed':int(getattr(runtime,'c4_retries_refreshed',0)),'skipped_agent_days_at_horizon':len(runtime.skipped_agent_days_at_horizon),'skipped_agent_days_at_horizon_list':[list(x)for x in sorted(runtime.skipped_agent_days_at_horizon)],'scenario_grid_solves':sum('solve'in r['event']for r in grid.records),'cross_midnight':'one absolute-time active-session ledger; no future pre-credit','random_stream':('V18 keyed driver draws (randomness.keyed_driver_draws): every driver choice from its own generator, SHA-256 of seed|key_tag|purpose|agent_id|day|stop_index|attempt_index' if bool((config.get('randomness') or {}).get('keyed_driver_draws',False)) else 'seed + day*1000003 + agent_id'),'idle_depletion_timing':('configured rate times actual non-driving, non-charging chain time; energy debit lumped at generation-chain end' if _gf7.legacy(config,'idle_loss_lumped_at_day_end') else 'gridfix8 (S40): configured rate times each actual idle interval (not driving, not charging), debited before the next decision or departure, split at charges and calendar day boundaries (battery_adjustments reason idle_depletion_interval)'),'production_status':'completed kernel; final output and independent validation status are separate gates'}
    (root/'causal_execution_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return by_day,grid,runtime


def _export_spilled(*,store,runtime,grid,registry,agents,config,root,until_h,num_days,coupling,kernel_wall_seconds):
    """gridfix18: the export of run_causal_drivers in disk mode. Every file has the bytes of the in-memory export; the
    files of gridfix18.DASHBOARD_AUDIT_FILES are written only with audit_outputs 'full'. The day loop's per-day records
    (service segments, movements, position intervals) are bucketed by calendar day on disk."""
    from evcn.simulation.spill import write_csv_like_pandas,DayBuckets,SpillLog,frame_spec
    from evcn.simulation import gridfix18 as _gf18
    import numpy as _np
    W=lambda name:_gf18.writes(config,name)
    for _key,_events in list(runtime.movements_by_agent_day.items()):  # agent-days whose movements are not on disk yet
        _left=[e for e in _events if len(e)>2 and id(e) in runtime._move_seq]  # (two-field records are interval copies)
        if _left:runtime.spill_agent_day_movements(_left)
    runtime.movements_by_agent_day.clear();runtime.service_segments_by_agent_day.clear()
    if runtime._move_seq:raise RuntimeError(f'gridfix18: {len(runtime._move_seq)} movements were not written to disk')
    sp=store.root;gsize=runtime._group_size;ngroups=len(runtime._seg_group);grp=runtime._agent_group
    req_group=[SpillLog(sp/f'requests_g{g:03d}.pkl')for g in range(ngroups)]
    public=_PublicRequests()
    for r in runtime.iter_requests():
        g=grp.get(int(r['agent_id']))
        if g is not None:req_group[g].append(r)
        public.add(r)
    runtime.public_requests=public.freeze()
    if W('charging_requests.csv'):write_csv_like_pandas(runtime.iter_requests,root/'charging_requests.csv')
    pd.DataFrame(grid.records).to_csv(root/'grid_control_timeline.csv',index=False,float_format='%.9f')
    if hasattr(grid,'interval_observations'):
        (root/'grid_interval_observations.jsonl').write_text(''.join(json.dumps(row,separators=(',',':'))+'\n'for row in grid.interval_observations))
    if W('driver_decision_timeline.csv'):write_csv_like_pandas(lambda:iter(runtime.decisions),root/'driver_decision_timeline.csv')
    def sorted_moves():  # = movements.sort(key=(absolute_start_h, agent_id, absolute_end_h)) over the by-day order (stable)
        for b in sorted(store.move_export):
            for _,row in sorted(store.move_export[b],key=lambda x:x[0]):yield row
    if getattr(registry,'stream_path',None):
        if W('routes.jsonl'):registry.finish_stream(root/'routes.jsonl')  # dev39-F3: already written in export order
        # gridfix19 (P13): otherwise the streamed routes stay in the temporary folder for the readers below and the day loop
    elif W('routes.jsonl'):(root/'routes.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in registry.routes.values()))
    move_group=[SpillLog(sp/f'moves_g{g:03d}.pkl')for g in range(ngroups)]
    def _to_group(row):
        g=grp.get(int(row['agent_id']))
        if g is not None:move_group[g].append(row)
    # one pass for the column spec and the agent groups, one for the file (the rows are sorted once per pass)
    write_csv_like_pandas(sorted_moves,root/'movement_events.csv',spec=frame_spec(sorted_moves,on_row=_to_group))
    _xy=W('charging_service_segments.csv')  # x / y of the service rows are written only to that file
    nseg=len(runtime.service_segments) if _xy else 0;xs=_np.full(nseg,_np.nan);ys=_np.full(nseg,_np.nan);crs_code=_np.full(nseg,-1,dtype=_np.int16);crs_names=[]
    act_log=SpillLog(sp/'stationary.pkl') if W('activity_intervals.csv') else None;act_days=DayBuckets(sp,'stationary',num_days)
    for g in range(ngroups):  # export_position_intervals is per agent; groups are contiguous slices of the agent order
        agents_g=agents[g*gsize:(g+1)*gsize];pairs=list(runtime._seg_group[g]);svcs_g=[r for _,r in pairs]
        st=export_position_intervals(agents_g,list(move_group[g]),svcs_g,list(req_group[g]),registry,until_h,initial_positions=runtime.initial_positions,route_districts=config['_gf10_route_districts'])  # gridfix10 (S58)
        for (seq,_),r in (zip(pairs,svcs_g) if _xy else ()):
            if 'coordinate_reference_system' in r:
                xs[seq]=r['x'];ys[seq]=r['y'];c=r['coordinate_reference_system']
                if c not in crs_names:crs_names.append(c)
                crs_code[seq]=crs_names.index(c)
        for row in st:
            if act_log is not None:act_log.append(row)
            act_days.add(row,row['absolute_start_h'],row['absolute_end_h'])
        del pairs,svcs_g,st
    runtime.day_stationary=act_days.day
    if W('battery_adjustments.csv'):write_csv_like_pandas(lambda:iter(runtime.battery_adjustments),root/'battery_adjustments.csv')
    _rec_cols=['agent_id','day_ended','absolute_time_h','from_label','from_node','from_district','from_x','from_y','to_label','to_node','to_district','to_x','to_y','soc_percent','reason','energy_credited_kwh']
    if not _gf7.legacy(config,'day_boundary_recovery_instant'):_rec_cols+=['tow_start_absolute_h','tow_duration_h','tow_distance_km']  # gridfix8 (S37): additive columns
    pd.DataFrame(runtime.recovery_events,columns=_rec_cols).to_csv(root/'vehicle_recoveries.csv',index=False,float_format='%.9f')
    if act_log is not None:write_csv_like_pandas(lambda:iter(act_log),root/'activity_intervals.csv')
    def segs_xy():  # the service rows as export_position_intervals left them (x, y, coordinate_reference_system added)
        for seq,row in runtime.service_segments.iter_pairs():
            if crs_code[seq]>=0:row.update(x=float(xs[seq]),y=float(ys[seq]),coordinate_reference_system=crs_names[crs_code[seq]])
            yield row
    # the day loop's per-day service rows were bucketed while the kernel ran (the rows without x / y, which the day loop
    # does not read)
    runtime.day_services=runtime.day_segments
    if _xy:write_csv_like_pandas(segs_xy,root/'charging_service_segments.csv')
    for log in req_group+move_group:log.close()
    manifest={'runtime':'chronological_events_v1','grid_coupling':coupling,'kernel_wall_seconds':kernel_wall_seconds,'requested_days':num_days,'agents':len(agents),'recorded_agent_count':len(agents),'recording_sampling':'all modelled agents; no additional export sampling','completed_agent_days':{str(d):n for d,n in store.counts.items()},'energy_credited_kwh':runtime.energy_credited_kwh,'vehicle_recoveries':len(runtime.recovery_events),'recovery_process':('dev9: battery-depleted vehicles towed to their destination or chosen charger when they run empty (movement reason recovery_tow); dev7 day-boundary recovery to home kept as backstop; no energy credited' if _gf7.legacy(config,'day_boundary_recovery_instant') else 'dev9: battery-depleted vehicles towed to their destination or chosen charger when they run empty (movement reason recovery_tow); gridfix8 (S37): a car left depleted at the roadside at the end of its plan day is towed home from its actual position starting then, for the tow road time (movement recovery_tow, vehicle_recoveries tow_start_absolute_h / tow_duration_h); horizon cuts stay censored in transit; no energy credited'),'service_segments':len(runtime.service_segments),'grid_solves':grid.solver_calls,'secondary_search_retries':int(getattr(runtime,'c4_retries',0)),'secondary_search_retries_with_stale_state':int(getattr(runtime,'c4_retries_stale',0)),'secondary_search_retries_refreshed':int(getattr(runtime,'c4_retries_refreshed',0)),'skipped_agent_days_at_horizon':len(runtime.skipped_agent_days_at_horizon),'skipped_agent_days_at_horizon_list':[list(x)for x in sorted(runtime.skipped_agent_days_at_horizon)],'scenario_grid_solves':sum('solve'in r['event']for r in grid.records),'cross_midnight':'one absolute-time active-session ledger; no future pre-credit','random_stream':('V18 keyed driver draws (randomness.keyed_driver_draws): every driver choice from its own generator, SHA-256 of seed|key_tag|purpose|agent_id|day|stop_index|attempt_index' if bool((config.get('randomness') or {}).get('keyed_driver_draws',False)) else 'seed + day*1000003 + agent_id'),'idle_depletion_timing':('configured rate times actual non-driving, non-charging chain time; energy debit lumped at generation-chain end' if _gf7.legacy(config,'idle_loss_lumped_at_day_end') else 'gridfix8 (S40): configured rate times each actual idle interval (not driving, not charging), debited before the next decision or departure, split at charges and calendar day boundaries (battery_adjustments reason idle_depletion_interval)'),'production_status':'completed kernel; final output and independent validation status are separate gates'}
    (root/'causal_execution_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


class _PublicRequests:
    """gridfix18: the public charging requests the day loop's station history and request metrics read
    (qos.causal_metrics), kept as columns instead of the whole request ledger; rows() gives them back as dicts with the
    fields those functions read, in ledger (token) order."""
    FIELDS=('request_id','location_kind','station_id','district_id','absolute_request_h','parking_limited_service_duration_h',
            'outcome','delivered_energy_kwh','unserved_energy_kwh','actual_service_start_h','actual_end_h')
    def __init__(self):self.cols={f:[] for f in self.FIELDS};self._intern={}
    def add(self,r):
        if r.get('location_kind')!='public' or r.get('station_id') is None:return
        for f in self.FIELDS:
            v=r.get(f,_MISSING)
            if isinstance(v,str):v=self._intern.setdefault(v,v)
            self.cols[f].append(v)
    def freeze(self):return self
    def __len__(self):return len(self.cols['request_id'])
    def rows(self,until_h=None):
        """Dicts of the public requests in ledger order; with until_h, only requests made before until_h (a prefix:
        request times never decrease along the ledger)."""
        c=self.cols;F=self.FIELDS;n=len(self)
        for i in range(n):
            if until_h is not None and not c['absolute_request_h'][i]<until_h:break
            yield {f:c[f][i] for f in F if c[f][i] is not _MISSING}

_MISSING=object()
