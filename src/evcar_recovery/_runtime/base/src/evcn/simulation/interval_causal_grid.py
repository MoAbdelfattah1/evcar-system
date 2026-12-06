"""Causal, explicitly sampled coupling using completed-interval mean demand.

Drivers and charging are event based. Electrical observations use the actual
mean delivered grid load since the last coupling boundary, on that interval's
unchanged topology. A control decision acts at the closing boundary only.
"""
from collections import defaultdict
import math
from evcn.simulation.causal_grid import CausalGrid, EPS


class IntervalCausalGrid(CausalGrid):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.interval_start=0.;self.interval_energy=defaultdict(float)
        self.interval_observations=[];self._post_change_solve=False
        self.interval_feeder_energy=defaultdict(float)  # gridfix3: stepwise mode only
        self.config['execution_semantics'].update(
            grid_coupling='interval_average',
            control_evaluation='completed interval mean load; prospective action at closing boundary',
            grid_coupling_minutes=60.*self.dt,
            interval_splits='scheduled outage onset/restoration, relay reset and shedding expiry',
            persistence='accumulated duration of consecutive interval-average exceedances; no claim of continuous sub-interval overload',
            power_bin_reporting='duration-weighted solved interval means; load and power-flow observations use identical interval demand',
            instantaneous_post_action_solve='separate verification diagnostic; excluded from completed-interval reporting')

    def _topology_key(self):
        return self._state_key()  # gridfix2: + tripped transformers, voltage collapse and undervoltage shed sets

    def _observe(self,end,*,allow_controls=True):
        if end<=self.interval_start+EPS:return
        start=self.interval_start;duration=end-start
        loads={d:e/duration for d,e in self.interval_energy.items()}
        if self.stepwise:self.feeder_loads={k:e/duration for k,e in self.interval_feeder_energy.items()}  # gridfix3: interval mean per feeder
        before=self._topology_key();first_record=len(self.records)
        # The previous topology remains active here. advance_clock applies
        # exogenous changes only after this completed interval is observed.
        CausalGrid.resolve(self,end,loads,observed_interval=(start,end),allow_controls=allow_controls)
        snapshot=self.observed_snapshot
        self.intervals.append((start,end,snapshot))
        self.interval_observations.append({'absolute_start_h':start,'absolute_end_h':end,
            'duration_h':duration,'district_ev_load_mw':snapshot['ev'],
            'district_base_load_mw':snapshot['base'],'blocked_districts':snapshot['blocked'],
            'vm_pu':snapshot['vm'],'base_vm_pu':snapshot['base_vm'],
            'line_loading_percent':snapshot['line'],'solver':snapshot['mode']})
        if self.stepwise:self.interval_observations[-1].update(district_shed_fraction={str(d):f for d,f in snapshot.get('shed_fraction',{}).items()})  # gridfix3
        for record in self.records[first_record:]:
            if record['event'] in {'relay_trip','shed_start','reverse_flow_exceedance','voltage_collapse_shed','voltage_collapse_restore','undervoltage_shed','undervoltage_restore','island_generation_above_rating'}:  # gridfix3: + island generation  # gridfix1: reverse flow event; gridfix2: voltage events
                record.update(observation_start_h=start,observation_end_h=end,
                    persistence_basis='consecutive qualifying interval-average observations')
        self._post_change_solve|=before!=self._topology_key()
        self.interval_start=end;self.interval_energy.clear();self.interval_feeder_energy.clear()

    def advance_clock(self,t):
        before=self._topology_key()
        if t>=self.next_transition(self.interval_start)-EPS:self._observe(t)
        super().advance_clock(t)
        self._post_change_solve|=before!=self._topology_key()

    def resolve(self,t,loads):
        # New arrivals are admitted chronologically under the currently known
        # controls. They do not trigger unadvertised extra electrical samples.
        if self._post_change_solve:
            net,base,ev=self._net(t,loads);vm,line,mode=self._solve(net);self.solver_calls+=1
            if self.collapse or net.get('_evcn_collapse_extra') or self.c_steps:  # gridfix3: + collapse feeders
                # gridfix2 (task 1): a topology change can leave (or end) a state without an AC solution; decide the
                # collapse set now, before any energy is delivered in the new state (undervoltage waits for its delay)
                self.relay_dead=self._supply_gate(net);self._publish()
                net,base,ev,vm,line,mode,_=self._voltage_controls(t,t,loads,net,base,ev,vm,line,mode,t,allow_uv=False)
            self.relay_dead=self._supply_gate(net);self._publish()  # gridfix1 (L2/L3): island dispatch, voltage gate
            self.last_snapshot=self._snapshot(net,base,ev,vm,line,mode,t)
            self._record(t,'post_boundary_state_solve',solver=mode,
                ev_load_mw=sum(ev.values()),load_basis='current instantaneous load; verification only')
            self._post_change_solve=False
        return self.last_snapshot

    def integrate(self,start,end,snapshot,*,loads=None,feeder_loads=None):
        if loads is None:raise ValueError('Interval coupling requires actual active grid-side load')
        for district,power in loads.items():self.interval_energy[int(district)]+=float(power)*(end-start)
        if feeder_loads:
            for key,power in feeder_loads.items():self.interval_feeder_energy[key]+=float(power)*(end-start)  # gridfix3

    def recovery_bin_metrics(self,start_h,end_h):
        """Close the measured interval before publishing recovery metrics.

        The runtime reaches a half-hour boundary after integrating demand but
        before its next ``advance_clock`` call. Recovery monitoring runs at
        that boundary, so it must first solve the interval that has just
        closed. This is the same observation that ``advance_clock`` would
        otherwise create a moment later; ``_observe`` is idempotent once
        ``interval_start`` equals ``end_h``.
        """
        self._observe(float(end_h))
        return super().recovery_bin_metrics(start_h,end_h)

    def next_transition(self,t):
        # gridfix18 (check P12): the same candidates and the same min(v for v in values if v>t+EPS), without building the
        # list (called at every event)
        lim=t+EPS;best=None
        v=(math.floor((t+EPS)/self.dt)+1)*self.dt
        if v>lim:best=v
        cfg=self.config.get('outage',{})
        if cfg.get('enabled'):
            start=(int(cfg['injection_day'])-1)*24.+float(cfg['outage_start_hour'])
            for v in (start,start+float(cfg['outage_duration_h'])):
                if v>lim and (best is None or v<best):best=v
        if self.shed_end is not None:
            v=self.shed_end
            if v>lim and (best is None or v<best):best=v
        reset=float(self.cfg.get('relay_reset_after_h',0.) or 0.)
        if reset>0:
            for v in list(self.relay._trip_time_h.values())+list(self.relay._trafo_trip_time_h.values()):  # gridfix2: + transformers
                v=v+reset
                if v>lim and (best is None or v<best):best=v
        if best is None:raise ValueError('min() arg is an empty sequence')
        return best

    def finalize(self,t):
        # The horizon has no subsequent service on which to act.
        self._observe(t,allow_controls=False)
