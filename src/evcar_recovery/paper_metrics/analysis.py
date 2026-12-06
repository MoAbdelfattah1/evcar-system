"""Original paper analysis for the selected EVCAR outage example.

Raw-run, normal-reference and output paths are supplied explicitly. Original
calculation functions are static imports; no historical scripts are executed.
"""
from __future__ import annotations
import hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from . import p12,events,per_run,curves,actions,windows,recovery_rules,recovery,formatting


def _hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def _write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,default=float)+'\n')


def _curve_hash(t,y):
    values=np.column_stack([t,y]).astype('<f8')
    values[np.isnan(values)]=np.nan
    return hashlib.sha256(values.tobytes()).hexdigest()


def _allowance_hash(frame):
    frame=frame[['kind','phase','item','allowance','decisions']].sort_values(['kind','phase','item'])
    return hashlib.sha256(frame.to_csv(index=False,float_format='%.17g').encode()).hexdigest()


def analyse(result,normal,output,check_selected_example=False):
    result,normal,output=[Path(p).expanduser().resolve() for p in [result,normal,output]]
    if output.exists():raise ValueError('Choose a new output directory.')
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in [result,normal]):
        raise ValueError('Keep the analysis output separate from supplied result directories.')
    cfg=json.loads((result/'config_snapshot.json').read_text())
    nc=json.loads((normal/'config_snapshot.json').read_text())
    o=cfg.get('outage') or {}
    onset=(int(o.get('injection_day',0))-1)*24.0+float(o.get('outage_start_hour',0))
    if not o.get('enabled') or o.get('outage_districts')!=[4] or float(o.get('outage_duration_h',0))!=24.0 or onset!=60.0 or cfg.get('seed')!=42 or cfg.get('population_sample_size')!=3500 or cfg['simulation']['num_days']!=9:
        raise ValueError('This workflow selects the3500-EV seed42 D4/24h outage example and its original analysis.')
    if nc.get('seed')!=42 or nc['simulation']['num_days']!=14 or (nc.get('outage') or {}).get('enabled'):
        raise ValueError('Supply the matching seed42 fourteen-day normal reference.')
    reference=Path(__file__).resolve().parent/'reference_data'
    refs=json.loads((reference/'INPUT_SHA256.json').read_text())
    for relative,expected in refs.items():
        if _hash(reference/relative)!=expected:raise ValueError('Original analysis reference changed: '+relative)
    output.mkdir(parents=True)
    events.bind_normal(normal)
    metrics=per_run.lean_core(result)
    metrics.update(per_run.lean_w6(result))
    label='selected'
    cv=per_run.one({'run':label,'path':str(result)})
    rel=curves.rel_curve(result,label)
    ne=events.read_events(normal);ne=ne[ne.pub]
    queue=pd.concat([cv['q'],pd.DataFrame({'run':normal.name,'tbin':ne.tbin,'district':ne.district_id,'q':ne.q})],ignore_index=True)
    meta=pd.DataFrame([{'run':label,'normal':normal.name,'onset':cv['onset']}]).set_index('run')
    base={'uf':(cv['uf'].rel_h.to_numpy(),cv['uf'].uf_inc.to_numpy()),'rel':(rel.rel_h.to_numpy(),rel.rel.to_numpy())}
    curves.bind(meta,queue,base)
    base['wait']=curves.wait_curve(label,[2,3,5,6],t0=-6,t1=74)
    plotted=[];curve_hashes={}
    for kind in ['uf','rel','wait']:
        t,y=curves.curve_smoothed(label,kind)
        plotted.append(pd.DataFrame({'measure':kind,'relative_time_h':t,'value':y,'visible_in_original_figure':(t>=-2)&(t<=72)}))
        curve_hashes[kind]=_curve_hash(t,y)
    normal_t,normal_y=curves.wait_curve(label,[2,3,5,6],t0=-6,t1=74,normal=True)
    plotted.append(pd.DataFrame({'measure':'wait_normal','relative_time_h':normal_t,'value':normal_y,'visible_in_original_figure':(normal_t>=-2)&(normal_t<=72)}))
    curve_hashes['wait_normal']=_curve_hash(normal_t,normal_y)
    pd.concat(plotted,ignore_index=True).to_csv(output/'plotted_curves.csv',index=False)
    agent=actions.agent_summary(result,cv['onset'],cv['rs'])
    intentions=SimpleNamespace(it=pd.read_csv(result/'recovery_public_intentions.csv',low_memory=False))
    original_flows=actions.intention_flows(intentions,cv['onset'],cv['rs'])
    ex={'agents':agent,'int_flows_outage':original_flows}
    actions.bind_inputs(result,label,ex,cv['onset'],cv['rs'])
    flow=actions.flows('D4_H024')
    allowance=pd.DataFrame(actions.allowance('D4_H024'))
    actions.bind_summaries(flow,allowance)
    _,_,_,_,flow_summary=actions.flow_summary('D4_H024')
    flow.to_csv(output/'intention_flows.csv',index=False)
    allowance.to_csv(output/'allowance_by_district_and_soc.csv',index=False)
    _write(output/'action_summary.json',{'original_action_filters':agent,'moved_intention_summary':flow_summary})
    displayed=[]
    for district,value in actions.adist('D4_H024').items():
        displayed.append({'panel':'district','district':district,'phase':'outage','allowance_percent':100*value,'displayed':district!=4,'label':f'{100*value:.0f} %' if np.isfinite(value) else 'none'})
    for phase in ['outage','next24']:
        for soc in ['critical','low','medium']:
            value,count=actions.asoc('D4_H024',phase)[soc]
            value=value if count>0 else np.nan
            displayed.append({'panel':'soc','soc_class':soc,'phase':phase,'allowance_percent':100*value,'decisions':count,'displayed':True,'label':f'{100*value:.0f} %' if np.isfinite(value) else 'none'})
    pd.DataFrame(displayed).to_csv(output/'allowance_figure_labels.csv',index=False)
    rule_data=recovery_rules.reference_rules()
    recovery.bind_rules(rule_data)
    windows.DATA=output/'recovery_windows';windows.DATA.mkdir()
    strict=windows.evaluate(result,write=True,tag='selected',normal_lines=reference/'engine_normal_lines.json')
    W=pd.read_parquet(windows.DATA/'windows/selected.parquet')
    hours,confirmed=recovery.recovery_time(W,strict['rs'],bool((cfg.get('evcar') or {}).get('enabled',False)))
    paper_hours=float(hours) if confirmed else float(strict['end']-strict['rs'])
    rec={'paper_system_recovery_h':paper_hours,'confirmed':bool(confirmed),'recovery_function_return_h':float(hours),
         'engine_strict_recovery_h':strict.get('eng_rec'),'recomputed_strict_recovery_h':strict.get('re_rec'),
         'strict_trace_mismatch':strict.get('trace_mismatch'),
         'definition':'Original final system-recovery criteria and confirmation. This is distinct from the engine strict-recovery report.'}
    _write(output/'recovery_result.json',rec)
    metrics['paper_system_recovery_h']=paper_hours
    metrics['formatted_per_run']={key:formatting.fnum(metrics[key],decimals,sign) for key,decimals,sign in [('BV1_uf_peak_pct',0,True),('REL_erlb_min_outagewin_R1',2,True),('WT_R1_pub_q_p95',0,True),('paper_system_recovery_h',1,False)]}
    _write(output/'indicators.json',metrics)
    inputs={}
    for name,directory in [('result',result),('normal',normal)]:
        inputs[name]={p.name:_hash(p) for p in [directory/f for f in ['config_snapshot.json','input_config_at_start.json','aggregated_metrics.csv','charging_events.csv','recovery_actions.csv','recovery_public_intentions.csv','recovery_activation_manifest.json','recovery_activation_closed_bins.csv']] if p.is_file()}
    report={'scope':'One selected D4/24h outage example; per-run indicators and plotted data, not a six-location printed mean.',
            'result':str(result),'normal':str(normal),'input_sha256':inputs,'analysis_reference_sha256':refs,
            'curve_sha256':curve_hashes,'allowance_sha256':_allowance_hash(allowance),
            'calculation':'Original per-run definitions, event filters, smoothing, recovery and formatting; portable input/output bindings only.',
            'no_simulation_or_input_mutation':True}
    if check_selected_example:
        # Targets enter only here, after every indicator and curve is calculated.
        expected=json.loads((reference/'selected_example.json').read_text());checks={}
        for key,value in expected['scalars'].items():
            actual=metrics[key];checks[key]={'value':actual,'reference':value,'matches':bool(abs(actual-value)<=expected['absolute_tolerance'])}
        for key,value in expected['curve_sha256'].items():checks[key+'_curve']={'matches':curve_hashes[key]==value,'value':curve_hashes[key],'reference':value}
        checks['allowance_data']={'matches':report['allowance_sha256']==expected['allowance_sha256'],'value':report['allowance_sha256'],'reference':expected['allowance_sha256']}
        checks['recovery_confirmed']={'matches':rec['confirmed']==expected['recovery_confirmed']}
        report['selected_example_checks']=checks
        report['all_selected_checks_pass']=all(v['matches'] for v in checks.values())
    _write(output/'analysis_manifest.json',report)
    return report
