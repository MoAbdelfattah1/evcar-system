"""Causal half-hour observations for the EVCAR study recovery activation.

The former daily engine could know a request's eventual outcome while it was
still processing the request's nominal time bin.  The chronological engine
must not use that future information.  This adapter retains the same three
published boundary quantities (UF, public wait p95 and connection
reliability), but closes each bin only with outcomes physically observed by
its right edge.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path

import pandas as pd


def _percentile(values: list[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered=sorted(float(value) for value in values)
    if len(ordered)==1:
        return ordered[0]
    position=(len(ordered)-1)*float(probability)
    lower=int(math.floor(position));upper=int(math.ceil(position))
    if lower==upper:return ordered[lower]
    fraction=position-lower
    return ordered[lower]*(1.-fraction)+ordered[upper]*fraction


class CausalRecoveryActivationMonitor:
    """Publish causal closed-bin state and optionally drive the state machine."""

    def __init__(self, *, config: dict, machine, station_inventory, results_root):
        self.config=config;self.machine=machine;self.results_root=Path(results_root)
        self.station_ports={}
        self.station_district={}
        self.district_stations=defaultdict(list)
        for row in station_inventory.itertuples():
            station_id=int(row.station_id);district=int(row.district_id)
            self.station_ports[station_id]=int(row.num_chargers)
            self.station_district[station_id]=district
            self.district_stations[district].append(station_id)
        self.rows=[]
        # V19 (point 4, section 53; point 8, section 99): pooled window values of the rule. Off: nothing
        # below is computed and every output stays as in V18.
        from evcn.recovery import evcar_v19 as _v19
        self.evcar_v19_recovery=_v19.on(config,'recovery')
        self.evcar_v19_measures=_v19.on(config,'measures')
        self.evcar_v19_rule=_v19.settings(config,'recovery') if self.evcar_v19_recovery else None
        # V19C item 4: the on arrival share per window (computed only with the item on, so V19B outputs stay)
        self.evcar_v19c_on_arrival=bool(self.evcar_v19_recovery and _v19.v19c_on(config,'reliability_on_arrival'))

    def _evcar_v19_window_values(self, *, start_h: float, end_h: float, runtime) -> dict:
        """V19 pooled values of one window [start_h, end_h] per district (section 53):
        attempt wait P95 (the existing physical wait), waits over 30 min including the drive on to the next station of
        the same intention (folder 101 waiting (b)), reliability of the terminal public intentions by final district
        with 'sent to home or work' outcomes counted separately and kept out of the denominator (section 99), and
        the DA deferral share next to waiting (section 99, 8.2). Causal: only what is known at end_h."""
        threshold_min=float(self.evcar_v19_rule['long_wait_threshold_min'])
        requests=runtime.recovery_activation_requests
        intents=runtime.recovery_public_intentions
        waits_a=defaultdict(list);long_waits=defaultdict(int);attempts=defaultdict(int)
        free_arrivals=defaultdict(int)
        if self.evcar_v19c_on_arrival:
            from evcn.recovery.evcar_v19 import free_on_arrival as _free_on_arrival
        for token,request in requests.items():
            requested=float(request['absolute_request_h'])
            if requested<float(start_h)-1e-9 or requested>=float(end_h)-1e-9:continue
            district=int(request['district_id']);attempts[district]+=1
            if self.evcar_v19c_on_arrival and _free_on_arrival(request,float(end_h)):free_arrivals[district]+=1
            service_start=request.get('actual_service_start_h');actual_end=request.get('actual_end_h')
            if service_start is not None and float(service_start)<=float(end_h)+1e-9:
                stop_a=float(service_start);stop_b=float(service_start)
            else:
                stop_a=(float(actual_end) if actual_end is not None and float(actual_end)<=float(end_h)+1e-9
                        else float(end_h))
                stop_b=stop_a
                intent=intents.get(request.get('intent_event_id')) if request.get('intent_event_id') is not None else None
                if intent is not None:
                    tokens=list(intent.get('physical_request_tokens') or [])
                    nxt=None
                    if int(token) in tokens:
                        j=tokens.index(int(token))
                        if j+1<len(tokens):nxt=requests.get(int(tokens[j+1]))
                    if nxt is not None:
                        stop_b=min(float(end_h),float(nxt['absolute_request_h']))
                    elif (actual_end is not None and float(actual_end)<=float(end_h)+1e-9
                          and (intent.get('terminal_h') is None or float(intent['terminal_h'])>float(end_h)+1e-9)):
                        # given up and still searching at the window edge: the drive on counts until the edge
                        stop_b=float(end_h)
            waits_a[district].append(max(0.,stop_a-requested))
            if 60.*max(0.,stop_b-requested)>threshold_min+5e-7:long_waits[district]+=1
        terminal=defaultdict(int);served=defaultdict(int);sent=defaultdict(int);da_deferred=defaultdict(int)
        for row in intents.values():
            terminal_h=row.get('terminal_h')
            if terminal_h is None or not (float(start_h)-1e-9<=float(terminal_h)<=float(end_h)+1e-9):continue
            district=int(row['final_district'] if row.get('final_district') is not None else row['intended_district'])
            outcome=str(row.get('terminal_outcome'))
            if outcome=='sent_to_home_or_work':
                sent[district]+=1;continue
            terminal[district]+=1;served[district]+=int(bool(row.get('served')))
            da_deferred[district]+=int(outcome=='deferred_by_district_agent')
        out={}
        for district in range(1,7):
            n=terminal[district];w=waits_a[district]
            out[district]={
                'attempts':int(attempts[district]),'terminal_intentions':int(n),
                'reliability':(None if n==0 else float(served[district]/n)),
                'wait_a_p95_min':(60.*_percentile(w,.95) if w else (0.0 if n else None)),
                'long_waits':int(long_waits[district]),
                'sent_to_home_or_work':int(sent[district]),
                'da_deferrals':int(da_deferred[district]),
                'deferral_share':(None if n==0 else float(da_deferred[district]/n)),
            }
            if self.evcar_v19c_on_arrival:
                # V19C item 4: public arrivals (physical attempts) in the window and the share that plugged in without
                # waiting and did not time out; no arrivals = not judged
                a=int(attempts[district])
                out[district]['arrivals']=a
                out[district]['free_on_arrival']=int(free_arrivals[district])
                out[district]['reliability_on_arrival']=(None if a==0 else float(free_arrivals[district]/a))
        return out

    def _window_service_metrics(self, *, start_h: float, end_h: float, runtime):
        """Pool all public intentions and physical waits in the active window."""
        started_by_district=defaultdict(list)
        terminal_by_district=defaultdict(list)
        for record in runtime.recovery_public_intentions.values():
            intention_h=float(record['absolute_intention_h'])
            district=(record.get('final_district')
                      if record.get('final_district') is not None
                      else record.get('intended_district'))
            if float(start_h)-1e-9<=intention_h<float(end_h)-1e-9:
                started_by_district[int(district)].append(record)
            terminal_h=record.get('terminal_h')
            if (terminal_h is not None
                    and float(start_h)-1e-9<=float(terminal_h)<=float(end_h)+1e-9):
                terminal_by_district[int(district)].append(record)

        result={}
        physical_waits_by_district=defaultdict(list)
        for request in runtime.recovery_activation_requests.values():
            requested=float(request['absolute_request_h'])
            if requested<float(start_h)-1e-9 or requested>=float(end_h)-1e-9:
                continue
            service_start=request.get('actual_service_start_h')
            actual_end=request.get('actual_end_h')
            if service_start is not None and float(service_start)<=float(end_h)+1e-9:
                stop=float(service_start)
            elif actual_end is not None and float(actual_end)<=float(end_h)+1e-9:
                stop=float(actual_end)
            else:
                # The physically experienced wait at the causal window edge.
                # This is an explicit right-censored observation, never a
                # prediction of a future service time.
                stop=float(end_h)
            physical_waits_by_district[int(request['district_id'])].append(
                max(0.0,stop-requested)
            )
        for district in range(1,7):
            started=started_by_district.get(district,[])
            intentions=terminal_by_district.get(district,[])
            served=sum(bool(row.get('served')) for row in intentions)
            protective=sum(
                row.get('deferral_classification')=='protective'
                for row in intentions
            )
            pending=sum(
                row.get('terminal_h') is None
                or float(row['terminal_h'])>float(end_h)+1e-9
                for row in started
            )
            physical_waits=physical_waits_by_district.get(district,[])
            attempts=len(intentions)
            result[district]={
                'window_public_intentions_started':int(len(started)),
                'window_public_pending_at_end':int(pending),
                'window_public_terminal_outcomes':int(attempts),
                # Backward-compatible state-machine key. The denominator is
                # the causal terminal-outcome cohort, not right-censored
                # intentions that happened to start close to the window edge.
                'window_public_intentions':int(attempts),
                'window_public_served':int(served),
                'window_protective_deferrals':int(protective),
                'window_reliability_raw':(None if attempts==0 else float(served/attempts)),
                'window_reliability_priority_aware':(
                    None if attempts==0 else float((served+protective)/attempts)
                ),
                'window_physical_wait_observations':int(len(physical_waits)),
                'window_physical_wait_p95_min':(
                    (60.*_percentile(physical_waits,.95))
                    if physical_waits else (0.0 if attempts else None)
                ),
                'window_no_demand':bool(attempts==0),
            }
        return result

    def observe(self, start_h: float, end_h: float, runtime) -> None:
        dt=float(end_h)-float(start_h)
        if dt<=0.:raise ValueError('activation bin must have positive duration')
        arrivals=defaultdict(list)
        for record in runtime.recovery_activation_requests.values():
            requested=float(record['absolute_request_h'])
            if float(start_h)-1e-9<=requested<float(end_h)-1e-9:
                arrivals[int(record['district_id'])].append(record)

        values={}
        electrical=runtime.grid.recovery_bin_metrics(float(start_h),float(end_h))
        evaluation_bins=(
            int(self.machine.evaluation_window_bins) if self.machine is not None else 48
        )
        restoration_h=(
            float(self.machine.restoration_h) if self.machine is not None else float('-inf')
        )
        window_start=max(restoration_h,float(end_h)-evaluation_bins*dt)
        window_service=self._window_service_metrics(
            start_h=window_start,end_h=float(end_h),runtime=runtime)
        blocked=set(getattr(runtime.grid,'blocked',set()) or set())
        _v19_window=(self._evcar_v19_window_values(start_h=window_start,end_h=float(end_h),runtime=runtime)
                     if (self.evcar_v19_recovery or self.evcar_v19_measures) else None)
        for district in range(1,7):
            district_rows=arrivals.get(district,[])
            by_station=defaultdict(list)
            for record in district_rows:by_station[record.get('station_id')].append(record)
            capacity_per_h=0.0
            for station_id in self.district_stations.get(district,[]):
                local=by_station.get(station_id,[])
                durations=[max(1e-6,float(row['planned_service_duration_h'])) for row in local]
                if durations:
                    mean_duration=sum(durations)/len(durations)
                    service_rate=1./mean_duration
                else:
                    queue=runtime.station_queues.get(station_id)
                    service_rate=float(getattr(queue,'service_rate_per_h',1.0) or 1.0)
                    if not math.isfinite(service_rate) or service_rate<=0.:service_rate=1.0
                capacity_per_h+=self.station_ports[station_id]*service_rate
            arrival_rate=len(district_rows)/dt
            uf=(arrival_rate/capacity_per_h if capacity_per_h>0. else (float('inf') if district_rows else 0.0))
            served=[];waits=[]
            for record in district_rows:
                service_start=record.get('actual_service_start_h')
                if service_start is not None and float(service_start)<=float(end_h)+1e-9:
                    served.append(record)
                    waits.append(max(0.,float(service_start)-float(record['absolute_request_h'])))
                else:
                    # This is experienced waiting at the closed edge, not a
                    # prediction of when a port will become free.
                    waits.append(max(0.,float(end_h)-float(record['absolute_request_h'])))
            reliability=(1.0 if not district_rows else len(served)/len(district_rows))
            wait_p95_min=60.*_percentile(waits,.95)
            grid_row=electrical.get(district,{})
            values[district]={
                'bin_start_h':float(start_h),'bin_end_h':float(end_h),
                'uf':float(uf),'wait_p95_min':float(wait_p95_min),
                'reliability':float(reliability),
                'tlr':float(grid_row.get('tlr',float('nan'))),
                'nvd_delta':float(grid_row.get('nvd_delta',float('nan'))),
                'power_flow_valid':bool(grid_row.get('power_flow_valid',False)),
                'powered':bool(district not in blocked and grid_row.get('powered',False)),
                **window_service[district],
            }
            if _v19_window is not None:
                values[district]['evcar_v19_window']=dict(_v19_window[district])
            self.rows.append({
                'bin_start_h':float(start_h),'bin_end_h':float(end_h),
                'day':int(math.floor((float(start_h)+1e-9)/24.))+1,
                'time_bin':int(round((float(start_h)%24.)/dt)),
                'district_id':district,'public_attempts':len(district_rows),
                'public_served_by_bin_close':len(served),
                **({k:v for k,v in values[district].items() if k!='evcar_v19_window'} if _v19_window is not None
                   else values[district]),
                **({f'evcar_v19_window_{k}':v for k,v in _v19_window[district].items()} if _v19_window is not None else {}),
            })
        # Controller-integration v2: publish exactly the causal, closed-bin
        # service observation that the EVCAR study activation gate just used.
        # The former bridge gave controllers yesterday's extrema while the
        # gate judged current half-hour outcomes.  Keeping this snapshot on
        # the shared in-memory config lets both components see the same
        # information boundary without exposing future arrivals or release
        # times.
        _qos={
            'bin_start_h':float(start_h),
            'bin_end_h':float(end_h),
            'districts':{int(d):dict(row) for d,row in values.items()},
        }
        # V17: publish into the holders
        # the chronological driver created once before the agents started.
        # Every agent day works on a shallow copy of the configuration taken
        # at its own day start; rebinding the top level key (V16 and earlier)
        # left those copies with the EVCAR state and the closed half hour
        # figures of the moment the copy was taken (often the previous
        # midnight). Updating the same dict objects in place makes every
        # copy read the state of the last closed half hour.
        from evcn.recovery.interface import evcar_v17_live_switch
        _live=evcar_v17_live_switch(self.config)
        _qos_holder=self.config.get('_latest_closed_recovery_qos')
        if _live and isinstance(_qos_holder,dict):
            _qos_holder.clear();_qos_holder.update(_qos)
        else:
            self.config['_latest_closed_recovery_qos']=_qos
        if self.machine is not None:
            self.machine.observe_closed_bin(float(start_h),values)
            _snapshot=self.machine.snapshot()
            _state_holder=self.config.get('_recovery_activation_state')
            if _live and isinstance(_state_holder,dict):
                _state_holder.clear();_state_holder.update(_snapshot)
            else:
                self.config['_recovery_activation_state']=_snapshot

    def write(self) -> None:
        self.results_root.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(self.rows).to_csv(
            self.results_root/'recovery_activation_closed_bins.csv',index=False
        )
        payload={
            'definition':{
                'uf':'public arrival rate divided by present station service capacity in the closed half-hour',
                'wait_p95_min':'95th percentile physically experienced request-to-bin-edge/service-start delay',
                'reliability':'share of public requests physically admitted by the bin right edge',
                'window_reliability_raw':'served terminal public-intention outcomes divided by all terminal public-intention outcomes observed in the rolling window; open right-edge intentions are reported separately, never counted as failures before their outcome exists',
                'window_reliability_priority_aware':'served plus explicitly protective terminal deferrals divided by all terminal public-intention outcomes; diagnostic',
                'window_physical_wait_p95_min':'P95 of physically experienced wait for each public request/retry that began in the rolling window, right-censored at the window edge when still open; excludes travel and controller computation',
                'electrical_feasibility':'every bin uses duration-weighted TLR, NVD delta and AC-validity from the chronological grid',
                'information_boundary':'no future completion, future arrival, en-route reservation or remote queue knowledge',
            },
            'state_machine':None if self.machine is None else self.machine.snapshot(),
            'transition_trace':[] if self.machine is None else self.machine.trace,
        }
        # V17 (point 2): audit counters of the live switch, EVCAR runs only
        # (No EVCAR and normal manifests stay exactly as in V16).
        if bool((self.config.get('evcar') or {}).get('enabled',False)):
            from evcn.recovery.interface import evcar_v17_live_switch
            _counters=self.config.get('_evcar_v17_counters')
            payload['evcar_v17_point2']={
                'evcar_v17_live_switch':bool(evcar_v17_live_switch(self.config)),
                'counters':(None if not isinstance(_counters,dict) else
                            {str(k):(sorted(v) if isinstance(v,set) else v) for k,v in _counters.items()}),
            }
        if self.machine is not None and getattr(self.machine,'evaluation_mode','')=='evcar_v19_recovery':
            # V19 (point 4, section 53): recovery time = start of the first window after which every window passes
            # (read from the run afterwards); confirmed recovery = the EVCAR switch off moment (24 h passing streak).
            from evcn.recovery import evcar_v19 as _v19
            _trace=list(self.machine.evcar_v19_window_trace)
            pd.DataFrame(_trace).to_csv(self.results_root/'evcar_v19_recovery_windows.csv',index=False)
            payload['evcar_v19_recovery']={
                'rule':dict(self.evcar_v19_rule or {}),
                'restoration_h':float(self.machine.restoration_h),
                'windows_evaluated':len(_trace),
                # V19B (censoring flag): confirmed only with a 48 window start passing streak after the last failure
                'stays_recovered':_v19.stays_recovered(_trace,float(self.machine.restoration_h),
                                                       confirmation_windows=int(self.machine.evcar_v19_confirmation_bins),
                                                       step_h=float(getattr(self.machine,'bin_h',0.5))),
                'confirmed_recovery':{
                    'confirmed':bool(self.machine.recovery_confirmed),
                    'streak_start_after_restoration_h':self.machine.tau_return_h,
                    'switch_off_after_restoration_h':self.machine.tau_confirm_h,
                    'switch_off_absolute_h':self.machine.first_deactivation_h,
                    'confirmation_streak_bins':int(self.machine.evcar_v19_confirmation_bins),
                },
                'definition':'rule, : rolling 24 h windows from restoration, all six '
                             'districts together; utilisation every half hour below 1 and window P95 at most '
                             'uf_factor x the busiest normal (district, day type); reliability at least the lower of '
                             '0.90 and the district normal; attempt wait P95 at most the higher of 15 min and the '
                             'busiest normal, compared to 0.1 min; waits over 30 min including the drive on at most the '
                             'higher of 1.4 x normal and normal + 2; TLR <= 1, NVD delta <= 0.057, powered, power flow '
                             'valid; a window with no requests is judged on the grid only',
            }
        if self.machine is not None and getattr(self.machine,'evaluation_mode','')=='evcar_v19_recovery':
            _v19c={}
            if getattr(self.machine,'evcar_v19c_reliability_on_arrival',False):
                _v19c['reliability_on_arrival']={
                    'enabled':True,
                    'definition':'V19C item 4: per 24 h window and district, the share of public arrivals '
                                 '(physical attempts at a station) that plugged in without waiting and did not time out; '
                                 'line = min(0.90, the lowest normal window value of the district and day type); a '
                                 'district with no arrivals is not judged; the old served in the end value is reported, '
                                 'not tested. The live EVCAR switch off uses the same rule.'}
            if getattr(self.machine,'evcar_v19c_release_enabled',False):
                _v19c['gradual_release']={
                    'enabled':True,'step_h':float(self.machine.evcar_v19c_release_step_h),
                    'factors':[float(f) for f in self.machine.evcar_v19c_release_factors],
                    'confirmed_recovery_absolute_h':self.machine.evcar_v19c_release_start_h,
                    'switch_off_absolute_h':self.machine.first_deactivation_h,
                    'release_running_at_run_end':bool(self.machine.evcar_v19c_release_start_h is not None
                                                      and self.machine.first_deactivation_h is None),
                    'trace':list(self.machine.evcar_v19c_release_trace),
                    'definition':'V19C item 3: after confirmed recovery, steps of step_h with factor f; DA share = '
                                 '1 - f x (1 - share after the umbrella), put up on the 10 % grid; RA reserve '
                                 'strictness x f; layer 1 on until off; EVCAR off after the last step'}
            if _v19c:
                payload['evcar_v19c']=_v19c
        (self.results_root/'recovery_activation_manifest.json').write_text(
            json.dumps(payload,indent=2,sort_keys=True)+'\n',encoding='utf-8'
        )
