"""Recalculate EVCAR recorded paper observations and draw basic plots of the calculated values."""
from __future__ import annotations
import argparse,datetime,hashlib,importlib.util,json,os,shutil,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(cmd,env,logbase,cwd=None):
 r=subprocess.run(cmd,env=env,cwd=cwd,capture_output=True,text=True)
 logbase.with_suffix('.stdout.txt').write_text(r.stdout);logbase.with_suffix('.stderr.txt').write_text(r.stderr)
 record={'command':cmd,'returncode':r.returncode,'cwd':str(cwd) if cwd else None};logbase.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
 if r.returncode:raise RuntimeError('Command failed; see '+str(logbase))
 return record

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True);p.add_argument('--output',required=True);p.add_argument('--software-root',help='Optional source checkout root containing src/evcar_recovery; otherwise use the installed package.');p.add_argument('--input-profile',choices=['recorded-exact-v1','source-acquired-tntp-v1'],default='recorded-exact-v1',help='Default exact recorded inputs, or the explicit known source-acquired display-geometry edition.');p.add_argument('--check-reference',action='store_true',help='Open independent expected fixtures only after all calculations finish.');args=p.parse_args()
 data=Path(args.data_root).expanduser().resolve();out=Path(args.output).expanduser().resolve()
 if out.exists():p.error('Choose a new output directory.')
 if out.is_relative_to(data) or data.is_relative_to(out) or out.is_relative_to(HERE):p.error('Keep outputs separate from input and software folders.')
 env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env['MPLBACKEND']='Agg'
 if args.software_root:
  software=Path(args.software_root).resolve();src=software/'src' if (software/'src/evcar_recovery').is_dir() else software
  env['PYTHONPATH']=str(src)+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
  package=src/'evcar_recovery'
 else:
  spec=importlib.util.find_spec('evcar_recovery')
  if spec is None:p.error('Install the matched EVCAR software or supply --software-root.')
  package=Path(spec.origin).parent
 for rel,expected in json.loads((HERE/'SOFTWARE_SOURCE_IDENTITIES.json').read_text()).items():
  if not (package/rel).is_file() or digest(package/rel)!=expected:raise ValueError('Matched EVCAR calculation source required: '+rel)
 manifest=json.loads((HERE/'CODE_DATA_SPLIT.json').read_text())
 scientific=[]
 overrides={}
 if args.input_profile=='source-acquired-tntp-v1':
  overrides=json.loads((HERE/'SOURCE_ACQUIRED_TNTP_V1_PROFILE.json').read_text())['allowed_sha256_overrides']
 for rec in manifest['files']:
  if rec['role'] in ['recorded_scientific_input','numeric_input_identity_descriptor']:
   rel=Path(rec['path']).relative_to('recorded_inputs');actual=data/rel
   expected=overrides.get(rel.as_posix(),rec['sha256'])
   if not actual.is_file() or digest(actual)!=expected:raise ValueError('Required historical input missing or altered: '+str(rel))
   scientific.append({'path':str(rel),'sha256':expected,'recorded_baseline_sha256':rec['sha256'],'explicit_acquired_geometry_override':rel.as_posix() in overrides})
 out.mkdir(parents=True);logs=out/'logs';logs.mkdir();env['MPLCONFIGDIR']=str(out/'mplcache');(out/'mplcache').mkdir()
 records=[]
 try:
  # Complete existing matched rc6 numeric route. Expected reference fixtures are absent from this input tree.
  records.append(run([sys.executable,'-B','-m','evcar_recovery.reported_results','all','--analysis-inputs',str(data/'numeric_inputs'),'--input-profile','portable-v1','--output',str(out/'numeric')],env,logs/'numeric'))
  # The original artwork builders are not part of this release. Table 3 is the TeX written by the numeric route.
  shutil.copyfile(out/'numeric/comparison/results_table.tex',out/'Table3_recalculated.tex')
  sys.path.insert(0,str(HERE));from plain_plots import draw;plots=draw(out)
  report={'status':'PASS_ORIGINAL_RECORDED_ANALYSIS','completed_at':datetime.datetime.now().astimezone().isoformat(),'stage':'Original recorded scientific observations -> complete numeric analysis -> Table 3 and basic plots','no_new_vehicle_simulation_or_optimiser_search':True,'expected_fixtures_used_in_calculation':False,'input_profile':args.input_profile,'geometry_profile':overrides,'scientific_inputs':scientific,'commands':records,'plain_plots':plots}
  (out/'ANALYSIS_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
  if args.check_reference:
   check=[sys.executable,'-B',str(HERE/'verify_evcar_paper.py'),'--output',str(out),'--assertions',str(HERE/'assertions')]
   records.append(run(check,env,logs/'reference_verification'))
  print(json.dumps({'status':report['status'],'plain_plots':plots,'output':str(out)}));return 0
 except Exception as exc:
  (out/'FAILED.json').write_text(json.dumps({'error':str(exc),'completed_commands':records},indent=2)+'\n');raise
if __name__=='__main__':raise SystemExit(main())
