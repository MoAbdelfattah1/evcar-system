"""Independent checks, opened only after the EVCAR full-paper calculation."""
import argparse,json,hashlib,sys
from pathlib import Path
import pandas as pd
import numpy as np
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--assertions',default=str(Path(__file__).resolve().parent/'assertions'));args=p.parse_args();out=Path(args.output);a=Path(args.assertions);checks=[];fail=[]
 def frame(name,actual,expected,drop=()):
  left=pd.read_csv(actual);right=pd.read_csv(expected)
  left=left.drop(columns=[x for x in drop if x in left]);right=right.drop(columns=[x for x in drop if x in right])
  try:pd.testing.assert_frame_equal(left,right,check_exact=True,check_dtype=True);match=True
  except AssertionError as exc:match=False;fail.append({'check':name,'detail':str(exc)[:1500]})
  checks.append({'check':name,'rows':len(left),'columns':len(left.columns),'matches':match})
 for name in ['EVCAR_TABLES_PER_RUN_C06I_185.csv','EVCAR_TABLE1_CELLS_C06I_185.csv','EVCAR_TABLE2_CELLS_C06I_185.csv']:
  frame('comparison/'+name,out/'numeric/comparison/data'/name,a/'numeric/expected/comparison'/name)
 frame('duration curve values',out/'numeric/comparison/duration_figure_values.csv',a/'numeric/expected/comparison/duration_figure_values.csv')
 expected=(a/'numeric/expected/comparison/results_table.tex').read_bytes()
 for file in [out/'numeric/comparison/results_table.tex',out/'Table3_recalculated.tex']:
  equal=file.read_bytes()==expected;checks.append({'check':str(file.relative_to(out)),'byte_equal':equal})
  if not equal:fail.append({'check':str(file),'detail':'Table3 TeX differs'})
 front=pd.read_csv(out/'numeric/calibration/calibration_pareto.csv');original=pd.read_csv(a/'numeric/expected/calibration/final_front.csv')
 policy=json.loads((out/'numeric/calibration/calibration_selected_policy.json').read_text());expected_policy=json.loads((a/'numeric/expected/calibration/AUTHOR_POLICY_c06.json').read_text())
 cal={'pareto_phenotype_set_equal':set(front.phenotype)==set(original.phenotype),'candidate_equal':policy['candidate_id']==expected_policy['provenance']['candidate_id'],'phenotype_equal':policy['phenotype_sha256']==expected_policy['phenotype_sha256'],'decoded_equal':policy['decoded']==expected_policy['decoded']}
 checks.append({'check':'calibration',**cal})
 if not all(cal.values()):fail.append({'check':'calibration','detail':cal})
 pairs={'actions_flows.csv':'flows_c06i_185.csv','actions_allowances.csv':'allowance_c06i_185.csv','actions_edges.csv':'fig_numbers_P3_FIGURE4_RA_MAP_C06IT_v7.csv','actions_moved_tables.csv':'fig_numbers_P3_FIGURE4_RA_MAP_C06IT_v7_table.csv','actions_allowance_maps.csv':'fig_numbers_P3_FIGURE5_DCA_MAP_C06IT_v7.csv'}
 for actual,expected_name in pairs.items():frame('actions/'+actual,out/'numeric/actions'/actual,a/'numeric/expected/actions'/expected_name,drop=['run_folder'])
 result={'status':'PASS' if not fail else 'FAIL','stage':'Reference assertions after all original-observation calculations finish','checks':checks,'failures':fail}
 (out/'REFERENCE_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));return 0 if not fail else 1
if __name__=='__main__':raise SystemExit(main())
