"""Original reported duration/location comparisons from recorded measurements."""
from __future__ import annotations
from ._reported_paths import guard_output
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import _reported_comparison_rules as rules
from . import _reported_table_aggregation as aggregation
from . import _reported_table_format as table_format
from . import _reported_duration_rules as duration


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _frame_comparison(actual, expected):
    left=pd.read_csv(actual)
    right=pd.read_csv(expected)
    try:
        pd.testing.assert_frame_equal(left,right,check_exact=True,check_dtype=True)
        return {"matches":True,"rows":len(left),"columns":len(left.columns),
                "csv_bytes_equal":Path(actual).read_bytes()==Path(expected).read_bytes()}
    except AssertionError as exc:
        return {"matches":False,"detail":str(exc)[:5000],"actual_rows":len(left),"expected_rows":len(right)}



def _validate_coverage(frame,method):
    expected=set()
    for location in rules.LOCS:
        for hours in rules.DURS:
            expected.add(("No EVCAR","No EVCAR",location,hours))
            expected.add((method,"Full",location,hours))
        for hours in (24,48,120):
            expected.add((method,"RA only",location,hours))
            expected.add((method,"DA only",location,hours))
    selected=frame[(frame.ctrl=="No EVCAR") | (frame.ctrl==method)]
    keys=[(str(r.ctrl),str(r.arm),str(r.loc),int(r.dur)) for r in selected.itertuples()]
    if len(frame)!=678 or len(keys)!=168 or len(set(keys))!=168 or set(keys)!=expected:
        raise ValueError("The original comparison requires its complete 678-row observation stage and 168 unique reported outage conditions.")
    return {"loaded_observation_rows":len(frame),"reported_outage_conditions":len(keys),"unique_case_keys":len(set(keys))}

def analyse(input_root, output, check_reference=False, reference_root=None):
    guard_output(output,input_root)
    input_root=Path(input_root).expanduser().resolve()
    output=Path(output).expanduser().resolve()
    if output.exists():
        raise ValueError("Choose a new comparison analysis output directory.")
    if output.is_relative_to(input_root) or input_root.is_relative_to(output):
        raise ValueError("Keep analysis output separate from the supplied observations.")
    data=input_root/"comparison"
    required=[data/"per_condition_measures.csv",data/"recovery_measures.csv",data/"selection.json"]
    for path in required:
        if not path.is_file():raise ValueError("Missing recorded comparison input: "+path.name)
    inputs={str(path.relative_to(input_root)):digest(path) for path in required}
    rules.bind(data)
    coverage=_validate_coverage(rules.load(),rules.NSGA)
    output.mkdir(parents=True)
    generated=output/"data"
    generated.mkdir()
    aggregation.DATA=generated
    aggregation.calculate()
    names=["EVCAR_TABLES_PER_RUN_C06I_185.csv","EVCAR_TABLE1_CELLS_C06I_185.csv","EVCAR_TABLE2_CELLS_C06I_185.csv"]
    # The original formatter reads the generated cell CSV, retaining its I/O stage.
    table_format.CELLS=generated/names[2]
    fragment,displayed=table_format.fragment()
    head=("% TABLE 1 (the EVCAR study), final recovery system (see BUILD_PARAMS.json of this build); 3,500 EVs, root 42. Built by\n"
          "% code/final_table1_185.py from data/EVCAR_TABLE2_CELLS_C06I_185.csv. Needs booktabs, float, setspace.\n")
    (output/"results_table.tex").write_text(head+fragment)
    frame=pd.read_csv(generated/names[0])
    duration.bind(frame,rules.NSGA)
    values=[]
    for mk in duration.ORDER:
        change=duration.kseries_v9(mk,rules.NSGA)
        for j,hours in enumerate(duration.DURS):
            values.append(dict(measure=duration.MAP[mk],dur=hours,nsga_change=float(change[j]),
                               printed=duration.fv(mk,float(change[j])),
                               no_recovery_mean=duration.no_mean(mk,hours)))
    figure_values=output/"duration_figure_values.csv"
    pd.DataFrame(values).to_csv(figure_values,index=False)
    # Numerical output is complete before any expected table/figure is opened.
    summary={"scope":"Original recorded observation analysis: six outage locations, eleven durations, original final four-arm table.",
             "calculation_stage":"Recorded per-condition measurements, not a new vehicle simulation or optimisation search.",
             "per_condition_rows":len(frame),"case_coverage":coverage,"duration_figure_points":len(values),
             "printed_table_data_cells":sum(len(row) for row in displayed.values()),
             "input_sha256":inputs,"expected_values_used_in_calculation":False,
             "duration_3h_recovery":"Original final figure uses the mean over all six location changes; its comparison table retains the original threshold-eligible mean.",
             "checks_requested":bool(check_reference)}
    if check_reference:
        reference_base=Path(reference_root).expanduser().resolve() if reference_root is not None else input_root
        expected=reference_base/"expected/comparison"
        checks={}
        for name in names:
            checks[name]=_frame_comparison(generated/name,expected/name)
        checks["duration_figure_values"]=_frame_comparison(figure_values,expected/"duration_figure_values.csv")
        checks["printed_table_tex"]={"matches":(output/"results_table.tex").read_bytes()==(expected/"results_table.tex").read_bytes()}
        summary["reference_sha256"]={str(path.relative_to(reference_base)):digest(path) for path in expected.iterdir() if path.is_file()}
        summary["checks"]=checks
        summary["all_checks_pass"]=all(item["matches"] for item in checks.values())
    (output/"analysis_manifest.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary
