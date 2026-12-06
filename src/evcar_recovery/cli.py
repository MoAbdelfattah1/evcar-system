"""Portable front end for the preserved EVCAR recovery implementation."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from .runtime import reconstruct_runtime

HERE = Path(__file__).resolve().parent
MODES = {
    'neither': 'Without EVCAR',
    'redistribution': 'Redistribution Agent only',
    'charging': 'District Charging Agents only',
    'both': 'Both agents together',
}
POLICIES = {'both':'selected_joint.json','redistribution':'selected_redistribution.json','charging':'selected_charging.json'}
ROUTING_GROUP = 'station_path_cache'
ROUTING_FILE = '8e526248000529a3300920a8e70249e9912aaa3f51f16ac9a861950465548eb4.pkl'
CHILD_ENVIRONMENT = {
    'PYTHONHASHSEED':'0', 'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1',
    'MKL_NUM_THREADS':'1', 'NUMEXPR_NUM_THREADS':'1', 'VECLIB_MAXIMUM_THREADS':'1',
    'PYTHONDONTWRITEBYTECODE':'1', 'PYTHONUNBUFFERED':'1',
}

def examples():
    return json.loads((HERE/'_examples/index.json').read_text())

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def runtime_for(mode,duration):
    if mode=='neither': return 'reference'
    if mode=='charging': return 'charging'
    return 'coordinated_short' if mode=='both' and duration<12 else 'coordinated'

def select_example(name):
    for p in examples():
        if p['id']==name:return p
    raise ValueError('Unknown example. Use examples to see the available choices.')

def data_mapping(root, include_saved_routes=True):
    """Map prepared dataset groups to the preserved runtime input folders."""
    root=Path(root).resolve()
    contract=root/'INPUT_PATH_CONTRACT.json'
    if contract.is_file():
        bindings=json.loads(contract.read_text()).get('bindings',[])
        required=['evcar_surrogate3500/network_cache_exp19',
                  'evcar_surrogate3500/population','sources']
        if include_saved_routes:required.append(ROUTING_GROUP)
        mapping={}
        for group in required:
            matches=[b for b in bindings if b.get('engine_path')=='data/'+group]
            if group=='sources':
                matches=[b for b in matches if b.get('dataset_path','').endswith('/current')]
            if len(matches)!=1:
                raise ValueError('The input contract must identify one compatible '+group+' group.')
            source=(root/matches[0]['dataset_path']).resolve()
            if not source.is_relative_to(root):
                raise ValueError('Input contract paths must remain inside the dataset directory.')
            mapping[group]=source
        return mapping
    if (root/'inputs/reduced_3500').is_dir():
        mapping={'evcar_surrogate3500':root/'inputs/reduced_3500','sources':root/'inputs/source_tables/current'}
        if include_saved_routes:mapping[ROUTING_GROUP]=root/'inputs'/ROUTING_GROUP
        return mapping
    data=root/'data' if (root/'data/evcar_surrogate3500').is_dir() else root
    groups=['evcar_surrogate3500','sources']
    if include_saved_routes:groups.append(ROUTING_GROUP)
    return {k:data/k for k in groups}

def verify_data(mapping,strict=True):
    expected=json.loads((HERE/'_inputs/data_identity.json').read_text())
    problems=[];checked=[]
    for rel,sha in expected.items():
        if not strict and rel.startswith(ROUTING_GROUP+'/'):continue
        groups=[g for g in mapping if rel.startswith(g+'/')]
        if not groups:
            problems.append('unmapped '+rel)
            continue
        group=max(groups,key=len)
        tail=rel[len(group)+1:]
        path=mapping[group]/tail
        if not path.is_file():problems.append('missing '+rel)
        elif strict and digest(path)!=sha:problems.append('different '+rel)
        else:checked.append({'engine_path':'data/'+rel,'sha256':digest(path),'bytes':path.stat().st_size})
    if problems:raise ValueError('Study data check failed: '+', '.join(problems[:12]))
    return {'files_checked':len(checked),'identity_checked':strict,'files':checked,
            'routing_table':'verified saved table' if strict else 'generated for the supplied network'}

def prepare(args):
    work=Path(args.work_dir).resolve()
    if args.sample is not None and args.sample < 1:raise ValueError('--sample must be a positive integer.')
    if args.days is not None and args.days < 1:raise ValueError('--days must be a positive integer.')
    if work.exists():raise ValueError('Choose a new work directory. Existing folders are never overwritten.')
    if work.is_relative_to(HERE):raise ValueError('Work directory must be outside the preserved package resources.')
    if args.example:
        p=select_example(args.example)
        cfg=json.loads((HERE/'_examples'/p['settings_file']).read_text())
    else:
        if not args.mode:raise ValueError('--mode is needed with --settings.')
        cfg=json.loads(Path(args.settings).read_text())
        dur=float(cfg.get('outage',{}).get('outage_duration_h',24))
        p={'id':'user-settings','mode':args.mode,'runtime':runtime_for(args.mode,dur),'policy':('selected_joint_short.json' if args.mode=='both' and dur<12 else POLICIES.get(args.mode)),'status':'custom settings, not a published reproduction profile'}
    if args.days is not None:
        warmup=int(cfg.get('simulation',{}).get('warmup_days',0))
        if args.days<=warmup:raise ValueError('The shortened horizon must exceed the recorded warm-up period; use at least '+str(warmup+1)+' days.')
        out=cfg.get('outage',{})
        restoration=(int(out.get('injection_day',1))-1)*24+float(out.get('outage_start_hour',0))+float(out.get('outage_duration_h',0))
        if args.days*24<=restoration:raise ValueError('The shortened horizon must extend beyond the recorded power restoration; choose more than '+str(restoration/24)+' days.')
    mapping=data_mapping(args.data_dir,include_saved_routes=not args.allow_custom_inputs)
    check=verify_data(mapping,strict=not args.allow_custom_inputs)
    for src in mapping.values():
        if work.is_relative_to(src):raise ValueError('Work directory must be outside input data folders.')
    work.mkdir(parents=True)
    engine=work/'engine'
    reconstruction=reconstruct_runtime(p['runtime'],engine)
    for group,src in mapping.items():shutil.copytree(src,engine/'data'/group)
    shutil.copytree(HERE/'_inputs',engine/'runtime_inputs')
    shutil.copytree(HERE/'_policies',engine/'policies')
    def paths(v):
        if isinstance(v,dict):return {k:paths(x) for k,x in v.items()}
        if isinstance(v,list):return [paths(x) for x in v]
        if isinstance(v,str):
            for token,dest in [('@data/',Path('data')),('@inputs/',engine/'runtime_inputs'),('@policy/',engine/'policies'),('@work/',work)]:
                if v.startswith(token):return str(dest/v[len(token):])
        return v
    cfg=paths(cfg)
    if args.settings:
        ev=cfg.setdefault('evcar',{})
        ev['enabled']=p['mode']!='neither'
        ev.setdefault('redistribution_control',{})['enabled']=p['mode'] in ['redistribution','both']
        ev.setdefault('service_control',{})['enabled']=p['mode'] in ['charging','both']
        if p.get('policy'):ev['nsga2_policy_path']=str(engine/'policies'/p['policy'])
        ev.setdefault('per_district_thresholds_path',str(engine/'runtime_inputs/controller_thresholds.json'))
        cfg.setdefault('evcar_v19',{}).setdefault('recovery',{}).setdefault('normal_lines_path',str(engine/'runtime_inputs/normal_reference_envelopes.json'))
    cfg['results_dir']=str(work/'results')
    cfg['scenario_id']=p['id']
    if args.sample:
        cfg['population_sample_size']=args.sample;cfg['run_mode']='smoke';cfg['allow_small_sample']=True
    if args.days:
        cfg.setdefault('simulation',{})['num_days']=args.days
    (work/'scenario.json').write_text(json.dumps(cfg,indent=2)+'\n')
    record={'example':p,'runtime_reconstruction':reconstruction,'data_check':check,'smoke_sample':args.sample,'days_override':args.days,'scientific_settings_changed':bool(args.settings or args.allow_custom_inputs or args.sample or args.days),'state':'prepared; no simulation started'}
    (work/'PREPARATION.json').write_text(json.dumps(record,indent=2)+'\n')
    (work/'run_engine.py').write_text("import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent/'engine/src'))\nfrom evcn.cli import run_scenario_main\nraise SystemExit(run_scenario_main())\n")
    print(json.dumps({'status':'prepared','work_dir':str(work),'mode':p['mode'],'example':p['id'],'simulation_started':False},indent=2))
    return 0

def invoke(args,validate=False):
    work=Path(args.work_dir).resolve()
    if not (work/'PREPARATION.json').is_file():raise ValueError('Prepare this work directory first.')
    preparation=json.loads((work/'PREPARATION.json').read_text())
    if preparation['data_check']['identity_checked']:
        path=work/'engine/data'/ROUTING_GROUP/ROUTING_FILE
        expected=json.loads((HERE/'_inputs/data_identity.json').read_text())[ROUTING_GROUP+'/'+ROUTING_FILE]
        if not path.is_file() or digest(path)!=expected:
            raise ValueError('The saved example routing table is missing or differs. Prepare a new work directory with the complete matching inputs.')
    env=os.environ.copy();env.update(CHILD_ENVIRONMENT)
    local_env={'PYTHONPATH':str(work/'engine/src'),'MPLCONFIGDIR':str(work/'cache/mpl'),
               'NUMBA_CACHE_DIR':str(work/'cache/numba'),'TMPDIR':str(work/'cache/tmp')}
    env.update(local_env)
    for key in ['MPLCONFIGDIR','NUMBA_CACHE_DIR','TMPDIR']:Path(env[key]).mkdir(parents=True,exist_ok=True)
    command=[sys.executable,'-B',str(work/'run_engine.py'),str(work/'scenario.json')]
    if validate:command.append('--validate-only')
    receipt={'started_utc':datetime.now(timezone.utc).isoformat(),'action':'validation' if validate else 'simulation',
             'command':command,'cwd':str(work/'engine'),'child_environment':dict(CHILD_ENVIRONMENT,**local_env),
             'input_check':preparation['data_check'],'runtime_reconstruction':preparation['runtime_reconstruction'],
             'state':'running'}
    receipt_path=work/('VALIDATION.json' if validate else 'EXECUTION.json')
    receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
    started=time.monotonic()
    try:
        result=subprocess.run(command,cwd=work/'engine',env=env)
    except BaseException as exc:
        receipt.update(state='interrupted or failed',error=type(exc).__name__,elapsed_seconds=time.monotonic()-started)
        receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
        raise
    receipt.update(state='completed' if result.returncode==0 else 'failed',returncode=result.returncode,
                   completed_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
    receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
    return result.returncode

def policy_example(args):
    mode=args.mode
    if mode=='neither':
        print(json.dumps({'mode':mode,'recovery_enabled':False,'simulation_started':False},indent=2));return 0
    runtime=runtime_for(mode,args.duration)
    with tempfile.TemporaryDirectory(prefix='evcar-policy-example-') as scratch:
        execution=Path(scratch)/'execution'
        reconstruction=reconstruct_runtime(runtime,execution)
        sys.path.insert(0,str(execution/'src'))
        from evcn.recovery.v2.full.nsga2_offline import NSGA2OfflineController
        from evcn.recovery.v2.agents import DistrictObservation
        pol=POLICIES[mode]
        if mode=='both' and args.duration<12:pol='selected_joint_short.json'
        dobs=DistrictObservation(1,0.,1.,0.,0.,0.,0.,False,0.)
        decisions=[]
        for excess in [0.,.2]:
            cfg={'role':'da','nsga2_policy_path':str(HERE/'_policies'/pol),'nsga2_allow_unvalidated_policy':True,'per_district_thresholds_path':str(HERE/'_inputs/controller_thresholds.json'),'evcar_nsga_relative_excess':excess}
            controller=NSGA2OfflineController(cfg)
            decisions.append({'relative_excess':excess,'allowances':list(controller.decide_DA(dobs,'medium').alpha_vector),'capacity_fraction':controller.district_opening_relative(dobs,{'excess':excess,'has_live':True})[0]})
        print(json.dumps({'mode':mode,'example':'saved-policy lookup on two illustrative district observations','district_control_enabled':mode in ['charging','both'],'redistribution_enabled':mode in ['redistribution','both'],'decisions':decisions,'execution_files_verified':reconstruction['files_verified'],'simulation_started':False},indent=2))
    return 0

def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "full-paper":
        from .full_paper import main as full_paper_main
        return full_paper_main(arguments[1:])
    parser=argparse.ArgumentParser(prog='evcar',description='Run EVCAR paper examples or use your own compatible inputs.')
    subs=parser.add_subparsers(dest='command',required=True)
    subs.add_parser('full-paper', help='Recalculate all paper results from the saved measurements and draw basic plots; supply --data-root and --output.')
    subs.add_parser('modes',help='Show the four recovery modes.')
    lp=subs.add_parser('examples',help='Show the four D4 outage examples and the normal operation reference.');lp.add_argument('--mode',choices=MODES)
    pp=subs.add_parser('prepare',help='Create an isolated working copy; starts no simulation.')
    choose=pp.add_mutually_exclusive_group(required=True);choose.add_argument('--example',choices=[x['id'] for x in examples()]);choose.add_argument('--settings',help='Advanced: your own compatible settings JSON, using a matching example as the template.')
    pp.add_argument('--mode',choices=MODES);pp.add_argument('--data-dir',required=True);pp.add_argument('--work-dir',required=True)
    pp.add_argument('--allow-custom-inputs',action='store_true',help='Skip the hash check of the study inputs but still require the input file names; marks the run as a custom experiment.')
    pp.add_argument('--sample',type=int,help=argparse.SUPPRESS);pp.add_argument('--days',type=int,help=argparse.SUPPRESS)
    for command in ['validate','run']:
        sp=subs.add_parser(command,help='Validate without simulation.' if command=='validate' else 'Run one prepared case.');sp.add_argument('--work-dir',required=True)
    pe=subs.add_parser('policy-example',help='Try the saved policy loader on two illustrative observations; no simulation or input dataset needed.');pe.add_argument('--mode',choices=MODES,default='both');pe.add_argument('--duration',type=float,default=24)
    subs.add_parser('doctor',help='Report installed dependencies without installing anything.')
    from . import dashboard_map
    dashboard_map.add_parser(subs)
    args=parser.parse_args(argv)
    try:
        if args.command=='modes':print(json.dumps(MODES,indent=2));return 0
        if args.command=='examples':
            rows=[p for p in examples() if not args.mode or p['mode']==args.mode]
            print(json.dumps([{k:r[k] for k in ['id','label','example_scope','days']} for r in rows],indent=2));return 0
        if args.command=='prepare':return prepare(args)
        if args.command=='validate':return invoke(args,True)
        if args.command=='run':return invoke(args)
        if args.command=='policy-example':return policy_example(args)
        if args.command=='dashboard-map':return dashboard_map.main(args)
        if args.command=='doctor':
            found={}
            for name in ['numpy','pandas','scipy','networkx','pandapower','PyYAML','pyproj','matplotlib','tqdm','pyarrow']:
                try:found[name]=importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:found[name]='not installed'
            print(json.dumps({'python':sys.version,'dependencies':found,'network_access':False},indent=2));return 0
    except (ValueError,FileNotFoundError,ImportError) as exc:
        parser.exit(2,'EVCAR: '+str(exc)+'\n')

if __name__=='__main__':raise SystemExit(main())
