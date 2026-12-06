"""Collect the selected paper observations from explicitly bound native outputs.

The registry distinguishes 168 outages and three different normal references.
Only selected rows are replaced; other original controller observations and
unused utilisation-recovery fields retain their documented observation stage.
No simulator, optimiser or historical script is executed.
"""
from __future__ import annotations
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import numpy as np
import pandas as pd
from .paper_metrics import p12, events, per_run, windows, recovery, recovery_rules, actions
from ._reported_paths import guard_output

_REMOVED = ["metadata", "run_provenance", "notes", "behaviour_switch_provenance"]
_run_meta = windows.run_meta


def _digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def _portable_config(config):
    def walk(value, key=""):
        if isinstance(value,dict):return {k:walk(v,key+"."+k if key else k) for k,v in value.items()}
        if isinstance(value,list):return [walk(v,key+"."+str(i)) for i,v in enumerate(value)]
        if isinstance(value,str) and value.startswith(("/","~/","data/","config/","docs/")):
            return "@binding:"+key
        return value
    return walk({k:v for k,v in config.items() if k not in _REMOVED})


def _config_hash(config):
    return hashlib.sha256(json.dumps(_portable_config(config),sort_keys=True,separators=(",",":"),allow_nan=True).encode()).hexdigest()


def run_meta_lean(run: Path):
    """s1_windows.run_meta, reading config_snapshot.json when input_config_at_start.json was not kept (lean)."""
    if (run / "input_config_at_start.json").is_file():
        return _run_meta(run)
    c = json.loads((run / "config_snapshot.json").read_text())
    o = c.get("outage") or {}
    cal = dict(warmup_days=int((c.get("simulation") or {}).get("warmup_days", 0)),
               production_start_weekday=int((c.get("day_type_calendar") or {}).get("production_start_weekday", 0)))
    days = int((c.get("simulation") or {}).get("num_days"))
    on = (int(o["injection_day"]) - 1) * 24.0 + float(o["outage_start_hour"])
    return dict(cal=cal, days=days, end=days * 24.0, onset=on, rs=on + float(o["outage_duration_h"]),
                out_districts=list(o.get("outage_districts") or []))



def _fresh_workspace(root, run, alias, spec, cfg, metadata):
    """Accept a newly produced matched setup by source/inputs, never outputs."""
    if not alias.get("workspace"):raise ValueError("Fresh native outputs require their producing workspace.")
    workspace=Path(alias["workspace"]).expanduser().resolve();engine=workspace/"engine"
    prep=json.loads((workspace/"PREPARATION.json").read_text());execution=json.loads((workspace/"EXECUTION.json").read_text())
    if execution.get("returncode")!=0 or execution.get("state")!="completed":
        raise ValueError("Fresh native workspace has no completed successful execution record.")
    if Path(execution["cwd"]).resolve()!=engine:raise ValueError("Fresh execution is not bound to its engine folder.")
    scenario=json.loads((workspace/"scenario.json").read_text())
    scenario_settings,result_settings=_portable_config(scenario),_portable_config(cfg)
    # master._write_outputs derives top-level /mode on a local snapshot copy.
    # It is distinct from every nested behavioural/activation mode selector.
    if cfg.get("mode")!=str(cfg.get("scenario_id"))+"_"+str(spec["days"])+"d":raise ValueError("Fresh output mode is not the original derived run label.")
    scenario_settings.pop("mode",None);result_settings.pop("mode",None)
    if scenario_settings!=result_settings:raise ValueError("Fresh executed scenario and result configuration differ.")
    if spec["mode"]!="neither" and (cfg.get("evcar")or{}).get("controller_id")!="nsga2_offline_v3":
        raise ValueError("Run-label normalization is established only for the preserved selected NSGA/reference family.")
    packaged=Path(__file__).resolve().parent
    runtime=json.loads((packaged/"_runtime/manifest.json").read_text())["setups"][spec["runtime_setup"]]
    if prep.get("runtime_reconstruction",{}).get("setup")!=spec["runtime_setup"]:
        raise ValueError("Fresh reconstructed runtime family differs.")
    verified={}
    for relative,identity in runtime["files"].items():
        path=engine/relative
        if not path.is_file() or _digest(path)!=identity["sha256"]:raise ValueError("Fresh scientific runtime file differs: "+relative)
        verified[relative]=identity["sha256"]
    expected_source={k:v for k,v in verified.items() if k.startswith("src/") and k.endswith(".py")}
    actual_source={str(q.relative_to(engine)):_digest(q) for q in (engine/"src").rglob("*.py") if "__pycache__" not in q.parts}
    if actual_source!=expected_source:raise ValueError("Fresh executable source file set differs.")
    if metadata.get("engine_source_manifest")!=expected_source:raise ValueError("Fresh producing source manifest differs from the preserved runtime.")
    inputs=json.loads((packaged/"_inputs/data_identity.json").read_text())
    for relative,sha in inputs.items():
        path=engine/"data"/relative
        if not path.is_file() or _digest(path)!=sha:raise ValueError("Fresh model input differs: "+relative)
    # Bind actual policy/threshold/normal-line paths rather than trusting a
    # rewritten location or an assertion that a policy has the same name.
    policy=None if spec["mode"]=="neither" else "selected_joint_short.json" if spec["mode"]=="both" and spec.get("duration_h",0)<12 else {"both":"selected_joint.json","redistribution":"selected_redistribution.json","charging":"selected_charging.json"}[spec["mode"]]
    policy_paths=[]
    if policy:policy_paths.append(((cfg.get("evcar")or{}).get("nsga2_policy_path"),packaged/"_policies"/policy))
    policy_paths.append(((cfg.get("evcar")or{}).get("per_district_thresholds_path"),packaged/"_inputs/controller_thresholds.json"))
    lines=((cfg.get("evcar_v19")or{}).get("recovery")or{}).get("normal_lines_path")
    if lines:
        line_file=packaged/"_inputs"/("normal_example_reference_envelopes.json" if spec["arm"] is None else "normal_reference_envelopes.json")
        policy_paths.append((lines,line_file))
    bound=[]
    for value,reference in policy_paths:
        if not value:raise ValueError("Fresh scientific rule/policy binding is missing.")
        path=Path(value);path=path if path.is_absolute() else engine/path
        if not path.is_file() or _digest(path)!=_digest(reference):raise ValueError("Fresh scientific rule/policy bytes differ: "+reference.name)
        bound.append({"field_file":reference.name,"sha256":_digest(reference)})
    expected=json.loads((root/spec["config_template"]).read_text());actual=_portable_config(cfg)
    for label in ("mode","scenario_id"):
        expected.pop(label,None);actual.pop(label,None)
    if expected!=actual:raise ValueError("Fresh scientific settings differ beyond the two declared run labels.")
    if metadata.get("scenario_id")!=cfg.get("scenario_id"):raise ValueError("Fresh producing run label is inconsistent.")
    required_env={"PYTHONHASHSEED":"0","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1","VECLIB_MAXIMUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"}
    for key,value in required_env.items():
        if execution.get("child_environment",{}).get(key)!=value:raise ValueError("Fresh original execution environment differs: "+key)
    return {"workspace":str(workspace),"runtime_files_verified":len(verified),"source_files_verified":len(expected_source),"model_input_files_verified":len(inputs),
            "policy_rule_files":bound,"declared_label_normalisation":["mode","scenario_id"],"all_other_scientific_settings_exact":True,
            "original_whole_source_sha256":spec["engine_source_sha256"],"fresh_whole_source_sha256":metadata.get("engine_source_sha256"),
            "preparation_sha256":_digest(workspace/"PREPARATION.json"),"execution_sha256":_digest(workspace/"EXECUTION.json")}

def preflight(input_root, native_results_map, check_content=True):
    """Validate all explicit bindings before any observation is calculated.

    Retained outputs require original configuration/file identities. Fresh
    outputs require the same normalized settings, source and recorded inputs;
    only documented path/provenance bindings may differ. No missing normal is
    inferred from a directory name or replaced by a different normal reference.
    """
    root=Path(input_root).expanduser().resolve()
    registry=json.loads((root/"native/NATIVE_RUN_REGISTRY.json").read_text())
    mapping=json.loads(Path(native_results_map).read_text()) if not isinstance(native_results_map,dict) else native_results_map
    required_runs={r["run_id"] for r in registry["runs"]}
    if set(mapping.get("normal_runs",{}))!=set(registry["normal_run_ids"]):raise ValueError("Bind all three distinct original normal IDs explicitly.")
    if set(mapping.get("runs",{}))!=required_runs:raise ValueError("Bind every selected native outage ID explicitly, without extra or inferred cases.")
    resolved={"normal_runs":{},"runs":{}};checks=[]
    specs=[("normal_runs",key,spec) for key,spec in registry["normal_run_ids"].items()]+[("runs",s["run_id"],s) for s in registry["runs"]]
    for index,(group,key,spec) in enumerate(specs):
        alias=mapping[group][key]
        if not alias.get("directory"):raise ValueError("Unbound native result: "+key)
        run=Path(alias["directory"]).expanduser().resolve();kind=alias.get("kind","retained")
        if kind not in ("retained","fresh"):raise ValueError("Native result kind must be retained or fresh: "+key)
        for name in ("config_snapshot.json","run_metadata.json","aggregated_metrics.csv","charging_events.csv"):
            if not (run/name).is_file():raise ValueError("Missing required native input "+key+":"+name+"; no published waiting-value fallback is established for this registered edition.")
        cfg=json.loads((run/"config_snapshot.json").read_text());md=json.loads((run/"run_metadata.json").read_text())
        if md.get("seed")!=42 or cfg.get("seed")!=42:raise ValueError("Native seed differs: "+key)
        fresh_proof=_fresh_workspace(root,run,alias,spec,cfg,md) if kind=="fresh" else None
        if kind=="retained":
            if md.get("engine_source_sha256")!=spec["engine_source_sha256"]:raise ValueError("Native source identity differs: "+key)
            if _config_hash(cfg)!=spec["portable_config_normalized_sha256"]:raise ValueError("Native scientific configuration differs: "+key)
        for input_key,sha in spec["recorded_input_hashes"].items():
            if (md.get("source_sha256") or {}).get(input_key)!=sha:raise ValueError("Native model-input identity differs: "+key+":"+input_key)
        if kind=="retained" and _digest(run/"config_snapshot.json")!=spec["original_config_sha256"]:raise ValueError("Retained configuration bytes differ: "+key)
        if group=="normal_runs":
            if (cfg.get("outage") or {}).get("enabled"):raise ValueError("A normal reference contains an enabled outage: "+key)
        else:
            if not(run/"recovery_activation_closed_bins.csv").is_file():raise ValueError("Missing native closed-bin recovery input: "+key)
            if not(run/"input_config_at_start.json").is_file() and not(kind=="retained" and spec["allow_original_snapshot_metadata"]):raise ValueError("Unproved snapshot-only recovery metadata: "+key)
            if not(run/"recovery_activation_manifest.json").is_file() and not(kind=="retained" and spec["allow_original_default_recovery_rule"]):raise ValueError("Unproved missing recovery manifest/default-rule fallback: "+key)
            wanted="N114" if spec["days"]<=9 else "N128_14" if spec["days"]<=14 else "N128_21"
            if spec["normal_id"]!=wanted:raise ValueError("Registry normal selection differs from original options_engine: "+key)
        hashes={}
        if check_content:
            for name,identity in spec["files"].items():
                path=run/name
                if not path.is_file():raise ValueError("Missing registered file "+key+":"+name)
                # Fresh output bytes are allowed to differ; their own producing
                # metadata still must authenticate each file used by calculation.
                expected=identity["sha256"] if kind=="retained" else ((md.get("output_sha256") or {}).get(name) or (alias.get("file_sha256") or {}).get(name))
                if expected is None:raise ValueError("Native producing metadata has no file identity: "+key+":"+name)
                actual=_digest(path)
                if actual!=expected:raise ValueError("Native file checksum differs: "+key+":"+name)
                hashes[name]=actual
        resolved[group][key]=run
        checks.append({"id":key,"kind":kind,"directory":str(run),"source_sha256":md.get("engine_source_sha256"),
                       "original_config_sha256":spec["original_config_sha256"],"supplied_config_sha256":_digest(run/"config_snapshot.json"),
                       "normalized_config_sha256":_config_hash(cfg),"verified_file_sha256":hashes,"fresh_source_binding":fresh_proof})
        if check_content and (index+1)%20==0:print(json.dumps({"stage":"native_integrity","checked":index+1,"total":len(specs)}),flush=True)
    return registry,resolved,{"all_checks_pass":True,"content_checked":bool(check_content),"outage_bindings":168,"distinct_normal_bindings":3,"bindings":checks}


def _project_intentions(source, destination):
    """Project required observation columns without parsing numeric text cells."""
    columns=["absolute_intention_h","origin_district","final_district","soc_class"]
    with source.open(newline="") as a,destination.open("w",newline="") as b:
        reader=csv.DictReader(a);writer=csv.DictWriter(b,fieldnames=columns);writer.writeheader()
        if not set(columns)<=set(reader.fieldnames):raise ValueError("Native intentions lack the original action columns.")
        for row in reader:writer.writerow({k:row[k] for k in columns})


def _native_actions(registry, resolved, root):
    cases=[];provenance=[]
    for case,run_id in sorted(registry["actions_cases"].items()):
        run=resolved["runs"][run_id]
        if not all((run/f).is_file() for f in ("recovery_actions.csv","recovery_public_intentions.csv")):
            return False,"Full native action/intentions records missing for "+run_id
    for case,run_id in sorted(registry["actions_cases"].items()):
        run=resolved["runs"][run_id];cfg=p12.outage_cfg(run);onset=(cfg["inj"]-1)*24.+cfg["start"];restoration=onset+cfg["duration"]
        agent=actions.agent_summary(run,onset,restoration)
        if agent is None:return False,"Native agent-decision extraction failed for "+run_id
        records=SimpleNamespace(it=pd.read_csv(run/"recovery_public_intentions.csv",low_memory=False))
        flows=actions.intention_flows(records,onset,restoration);folder=root/"actions/runs"/case;folder.mkdir(parents=True)
        key="C06I__"+run_id
        summary={"key":key,"case":case,"timing":{"onset_h":onset,"restoration_h":restoration,"run_end_h":cfg["days"]*24.},"agents":agent,"int_flows_outage":flows}
        (folder/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=True)+"\n")
        _project_intentions(run/"recovery_public_intentions.csv",folder/"recovery_public_intentions.csv")
        cases.append({"case":case,"key":key,"onset_h":onset,"restoration_h":restoration,"run_end_h":cfg["days"]*24.,"days":cfg["days"],
                      "run_dir":str(folder.relative_to(root)),"summary":str((folder/"summary.json").relative_to(root)),"intention_csv":str((folder/"recovery_public_intentions.csv").relative_to(root))})
        provenance.append({"run_id":run_id,"native_actions_sha256":_digest(run/"recovery_actions.csv"),"native_intentions_sha256":_digest(run/"recovery_public_intentions.csv"),
                           "projection":"Four required columns, original CSV text cells preserved; no float reserialization."})
    (root/"actions/cases.json").write_text(json.dumps({"schema":"evcar-recorded-actions-v1","root_seed":42,"arm":"FULL","failed_districts":[4],"cases":cases},indent=2)+"\n")
    (root/"actions/NATIVE_OBSERVATION_PROVENANCE.json").write_text(json.dumps(provenance,indent=2)+"\n")
    return True,None



def _splice_csv(source, destination, calculated, fields):
    """Replace selected calculated cells; retain every other original CSV cell."""
    with calculated.open(newline="") as f:
        replacements={row["run"]:row for row in csv.DictReader(f)}
    seen=set();count=0
    with source.open(newline="") as a,destination.open("w",newline="") as b:
        reader=csv.DictReader(a);writer=csv.DictWriter(b,fieldnames=reader.fieldnames,lineterminator="\n");writer.writeheader()
        for row in reader:
            key=row["run"]
            if key in replacements:
                if key in seen:raise ValueError("Original observation binding is not unique: "+key)
                seen.add(key)
                for field in fields:row[field]=replacements[key][field]
            writer.writerow(row);count+=1
    if seen!=set(replacements):raise ValueError("A selected native observation has no original metadata row.")
    return count

def collect(input_root, native_results_map, output):
    """Native outputs → selected original observations, with no model execution.

    All native aliases and scientific inputs are checked before calculation.
    Original day-dependent normals, closed windows, recovery criteria and
    original CSV observation stage are retained. Unrelated rows and rec_p2
    diagnostics remain original recorded observations, explicitly not recalculated.
    """
    input_root=Path(input_root).expanduser().resolve();output=guard_output(output,input_root)
    if output.exists():raise ValueError("Choose a new native-collection output directory.")
    registry,resolved,proof=preflight(input_root,native_results_map,True)
    for path in [input_root]+list(resolved["runs"].values())+list(resolved["normal_runs"].values()):
        if output.is_relative_to(path) or path.is_relative_to(output):raise ValueError("Keep native collection output separate from all inputs/results.")
    output.mkdir(parents=True);(output/"native_preflight.json").write_text(json.dumps(proof,indent=2)+"\n")
    root=output/"analysis_inputs";comp=root/"comparison";comp.mkdir(parents=True)
    original_meta=windows.run_meta;normal_class=p12.Normal;normal_pack=events.normal_pack;normal_cache={};event_cache={}
    allowed={resolved["runs"][s["run_id"]] for s in registry["runs"] if s["allow_original_snapshot_metadata"]}
    def bound_meta(run):
        run=Path(run).resolve()
        if (run/"input_config_at_start.json").is_file():return original_meta(run)
        if run not in allowed:raise ValueError("Unproved original snapshot fallback.")
        return run_meta_lean(run)
    def cached_normal(path,last_day=None,recv="p1"):
        key=(str(Path(path).resolve()),last_day,recv)
        if key not in normal_cache:normal_cache[key]=normal_class(path,last_day=last_day,recv=recv)
        return normal_cache[key]
    def cached_events(path):
        key=str(Path(path).resolve())
        if key not in event_cache:event_cache[key]=normal_pack(path)
        return event_cache[key]
    receipt=[]
    try:
        windows.run_meta=bound_meta;p12.Normal=cached_normal;events.normal_pack=cached_events
        recovery.bind_rules(recovery_rules.reference_rules())
        work=output/"derived_recovery_windows";work.mkdir();windows.DATA=work
        for index,spec in enumerate(registry["runs"]):
            name=spec["run_id"];run=resolved["runs"][name];normal=resolved["normal_runs"][spec["normal_id"]];events.bind_normal(normal)
            metrics=per_run.lean_core(run);metrics.update(per_run.lean_w6(run))
            summary=windows.evaluate(run,write=True,tag=name,normal_lines=Path(windows.LINES))
            frame=pd.read_parquet(work/"windows"/(name+".parquet"));hours,ok=recovery.recovery_time(frame,summary["rs"],spec["arm"]!="No EVCAR")
            receipt.append({"run_id":name,"normal_id":spec["normal_id"],"arm":spec["arm"],"indicators":{k:metrics[k] for k in ("BV1_uf_peak_pct","REL_erlb_min_outagewin_R1","WT_R1_pub_q_p95","WT_R1_pub_q_mean")},
                            "sysrec_h":float(hours),"sysrec_recovered":bool(ok),"paper_recovery_h":float(hours) if ok else summary["end"]-summary["rs"]})
            if (index+1)%6==0:print(json.dumps({"stage":"native_observations","calculated":index+1,"total":168}),flush=True)
    finally:
        windows.run_meta=original_meta;p12.Normal=normal_class;events.normal_pack=normal_pack
    # Original prep185 writes measurement CSVs, and combine185 reads them
    # before writing the combined observation edition. Preserve both stages.
    keys=("BV1_uf_peak_pct","REL_erlb_min_outagewin_R1","WT_R1_pub_q_p95","WT_R1_pub_q_mean")
    native=pd.DataFrame([{"run":r["run_id"],**r["indicators"]} for r in receipt])
    native_rec=pd.DataFrame([{"run":r["run_id"],"sysrec_h":r["sysrec_h"],"sysrec_recovered":r["sysrec_recovered"]} for r in receipt])
    native.to_csv(output/"native_measurements_original_prep_stage.csv",index=False)
    native_rec.to_csv(output/"native_recovery_original_prep_stage.csv",index=False)
    staged=pd.read_csv(output/"native_measurements_original_prep_stage.csv")
    staged_rec=pd.read_csv(output/"native_recovery_original_prep_stage.csv")
    # Serialize the combine185 output fields, then splice text cells only.
    # Unrelated rows/columns incur no additional floating-point parse/write.
    staged.to_csv(output/"native_measurements_original_combine_stage.csv",index=False)
    staged_rec.to_csv(output/"native_recovery_original_combine_stage.csv",index=False)
    observed_count=_splice_csv(input_root/"comparison/per_condition_measures.csv",comp/"per_condition_measures.csv",output/"native_measurements_original_combine_stage.csv",keys)
    recovery_count=_splice_csv(input_root/"comparison/recovery_measures.csv",comp/"recovery_measures.csv",output/"native_recovery_original_combine_stage.csv",("sysrec_h","sysrec_recovered"))
    shutil.copyfile(input_root/"comparison/selection.json",comp/"selection.json")
    action_ok,action_gap=_native_actions(registry,resolved,root)
    result={"all_checks_pass":True,"analysis_input_root":str(root),"actions_available":action_ok,"actions_gap":action_gap,
            "stage":"Native raw outputs to selected original measurements; no model runs.","native_outage_rows_recalculated":len(receipt),"normal_references":3,
            "source_observation_rows":observed_count,"source_recovery_rows":recovery_count,
            "retained_unrelated_observation_rows":observed_count-len(receipt),"retained_unrelated_recovery_rows":recovery_count-len(receipt),
            "retained_legacy_fields":["BV1_rec_p2_h","BV1_rec_p2_censored","all unrelated original columns"],
            "native_row_receipts":receipt,"normal_caching":"Original normal objects/event tables cached by explicit normal identity, as in original options_engine normal_pack.",
            "no_reference_targets_read":True,"recipe_registry_sha256":_digest(input_root/"native/NATIVE_RUN_REGISTRY.json")}
    (output/"native_collection_manifest.json").write_text(json.dumps(result,indent=2,default=float)+"\n")
    return result



def analyse_native_curves(input_root, native_results_map, output, check_reference=True):
    """Recreate the four D4/24h time-series arms after native collection.

    The unchanged original selected-case analyser supports each of these arms.
    Only its optional numerical target assertion is specific to the both-agent
    example; that optional assertion is disabled here. Four original rc5 export
    fixtures, already checked against the original paper builder, enter only
    after all four new native curve calculations finish.
    """
    from .paper_metrics.analysis import analyse
    input_root=Path(input_root).expanduser().resolve();output=guard_output(output,input_root)
    if output.exists():raise ValueError("Choose a new native time-series output directory.")
    registry,resolved,proof=preflight(input_root,native_results_map,False)
    selected=[s for s in registry["runs"] if s["configuration"]=="D4" and s["duration_h"]==24]
    names={"No EVCAR":"without-evcar","RA only":"redistribution","DA only":"charging","Full":"both"}
    if len(selected)!=4 or {s["arm"]for s in selected}!=set(names):raise ValueError("Four exact D4/24h native arms are required.")
    for spec in selected:
        if spec["normal_id"]!="N114":raise ValueError("The original D4/24h curve arms require N114.")
        for path in (resolved["runs"][spec["run_id"]],resolved["normal_runs"]["N114"]):
            if output.is_relative_to(path) or path.is_relative_to(output):raise ValueError("Keep curve outputs separate from all native inputs.")
    output.mkdir(parents=True);reports={};base_meta=windows.run_meta
    allowed={resolved["runs"][s["run_id"]] for s in selected if s["allow_original_snapshot_metadata"]}
    def bound_meta(run):
        run=Path(run).resolve()
        if (run/"input_config_at_start.json").is_file():return base_meta(run)
        if run not in allowed:raise ValueError("Unproved original snapshot fallback for curve analysis.")
        return run_meta_lean(run)
    try:
        windows.run_meta=bound_meta
        for spec in selected:
            arm=names[spec["arm"]]
            reports[arm]=analyse(resolved["runs"][spec["run_id"]],resolved["normal_runs"]["N114"],output/arm,check_selected_example=False)
    finally:windows.run_meta=base_meta
    result={"stage":"Four original D4/24h native time-series calculations; no model runs.","arms":list(reports),"native_source_ids":{names[s["arm"]]:s["run_id"] for s in selected},"checks_requested":bool(check_reference),"expected_targets_used_in_calculation":False}
    if check_reference:
        checks={};total=0;primary=0
        for arm in reports:
            actual=output/arm/"plotted_curves.csv";fixture=input_root/"expected/time_series"/arm/"plotted_curves.csv"
            left,right=pd.read_csv(actual),pd.read_csv(fixture)
            try:
                pd.testing.assert_frame_equal(left,right,check_exact=True)
                checks[arm]={"matches":True,"rows":len(left),"csv_bytes_equal":actual.read_bytes()==fixture.read_bytes(),"reference_sha256":_digest(fixture)}
            except AssertionError as exc:checks[arm]={"matches":False,"detail":str(exc)[:5000]}
            total+=len(left);primary+=int((left.measure!="wait_normal").sum())
        result.update(checks=checks,all_checks_pass=all(c["matches"]for c in checks.values()),total_curve_points=total,primary_curve_points=primary)
    (output/"native_time_series_manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    return result
