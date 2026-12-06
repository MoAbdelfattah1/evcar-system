"""Original EVCAR reported analyses, with explicit observations and native inputs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
from ._reported_paths import guard_output


def _digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def _profile(root,name):
    files={"original":"reported_input_identity.json","portable-v1":"reported_input_identity_portable_v1.json"}
    profile=json.loads((Path(__file__).with_name(files[name])).read_text())
    if name=="portable-v1":
        descriptor=root/profile["descriptor_file"]
        if not descriptor.is_file() or _digest(descriptor)!=profile["descriptor_sha256"]:
            raise ValueError("Portable-v1 descriptor is missing or differs.")
        declared=json.loads(descriptor.read_text()).get("files",{})
        selected={path:digest for group_name in ("comparison","calibration","actions") for role in ("scientific_inputs","assertion_fixtures") for path,digest in profile["groups"][group_name][role].items()}
        if set(declared)!=set(selected) or any(declared[path]!=digest for path,digest in selected.items()):
            raise ValueError("Portable-v1 descriptor does not match the selected input identity profile.")
    return profile


def _verify_group(root,group,assertions=False,profile_name="original"):
    profile=_profile(root,profile_name)
    if group not in profile["groups"]:raise ValueError("The matched analysis input profile is not bound: "+group)
    role="assertion_fixtures" if assertions else "scientific_inputs"
    result={}
    for name,expected in profile["groups"][group][role].items():
        relative=PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts:raise ValueError("Invalid analysis input identifier.")
        path=root.joinpath(*relative.parts)
        if not path.is_file():raise ValueError("Missing recorded analysis input: "+name)
        actual=_digest(path)
        if actual!=expected:raise ValueError("Recorded analysis input identity differs: "+name)
        result[name]=actual
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description="Original EVCAR reported analysis; no vehicle simulations or optimiser search.")
    parser.add_argument("scope",choices=["comparison","calibration","actions","all"])
    parser.add_argument("--analysis-inputs",required=True,help="Root of the separate recorded-analysis collection.")
    parser.add_argument("--output",required=True,help="New output directory outside the input collection.")
    parser.add_argument("--check-reference",action="store_true",help="Check original published-stage fixtures after calculation.")
    parser.add_argument("--input-profile",choices=["original","portable-v1"],default="original",help="Select the original exact identities or the explicit portable-v1 profile with three provenance-only normalized files.")
    parser.add_argument("--native-results-map",help="Optional explicit matched native-run and three-normal aliases JSON.")
    args=parser.parse_args(argv)
    root=Path(args.analysis_inputs).expanduser().resolve()
    output=Path(args.output).expanduser().resolve()
    try:guard_output(output,root)
    except ValueError as exc:parser.error(str(exc))
    if output.exists():parser.error("Choose a new output directory.")
    if output.is_relative_to(root) or root.is_relative_to(output):parser.error("Keep outputs outside the input collection.")
    scopes=["comparison","calibration","actions"] if args.scope=="all" else [args.scope]
    if args.native_results_map and args.scope=="calibration":parser.error("Calibration uses the recorded search archive, not the native evaluation-run map.")
    reports={};identities={};native=None
    output.mkdir(parents=True)
    try:
        for scope in scopes:
            if args.native_results_map and scope=="actions":continue
            identities[scope]=_verify_group(root,scope,profile_name=args.input_profile)
        numerical_root=root
        if args.native_results_map:
            identities["native"]=_verify_group(root,"native",profile_name=args.input_profile)
            from .reported_native import collect, analyse_native_curves
            native=collect(root,Path(args.native_results_map),output/"native_observations")
            if native.get("all_checks_pass") is False:raise ValueError("Matched native-output collection failed; see its preserved receipt.")
            numerical_root=Path(native["analysis_input_root"])
            if "comparison" in scopes:
                reports["time_series"]=analyse_native_curves(root,Path(args.native_results_map),output/"time_series",check_reference=args.check_reference)
        if "comparison" in scopes:
            from .reported_comparison import analyse
            reports["comparison"]=analyse(numerical_root,output/"comparison",args.check_reference,reference_root=root)
        if "calibration" in scopes:
            from .reported_calibration import analyse
            reports["calibration"]=analyse(root,output/"calibration",args.check_reference)
        if "actions" in scopes:
            from .reported_actions import analyse
            if native is not None:
                if not native.get("actions_available",False):raise ValueError("This native collection does not establish the four action cases; archived actions are not silently substituted.")
                action_root=Path(native.get("action_analysis_input_root",numerical_root))
            else:action_root=root
            reports["actions"]=analyse(action_root,output/"actions",args.check_reference,reference_root=root)
        # The expected fixture files are checked only after all calculations finish.
        reference_identities={}
        if args.check_reference:
            for scope in scopes:reference_identities[scope]=_verify_group(root,scope,assertions=True,profile_name=args.input_profile)
            if args.native_results_map and "comparison" in scopes:
                reference_identities["time_series"]=_verify_group(root,"time_series",assertions=True,profile_name=args.input_profile)
        passed=all(value.get("all_checks_pass") is True for value in reports.values()) if args.check_reference else True
        result={"scope":args.scope,"input_profile":args.input_profile,"calculation_mode":"matched_native_outputs" if native is not None else "recorded_observations",
                "no_vehicle_or_optimiser_runs":True,"input_identity":identities,"native_collection":native,
                "reports":reports,"late_reference_identity":reference_identities,"all_requested_checks_pass":passed}
        (output/"reported_analysis.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps({"output":str(output),"scope":args.scope,"all_requested_checks_pass":passed}))
        return 0 if passed else 1
    except (OSError,ValueError,KeyError,AssertionError) as exc:
        (output/"FAILED.json").write_text(json.dumps({"error":str(exc),"scope":args.scope,"calculations_completed":list(reports),"no_simulations":True},indent=2)+"\n")
        parser.exit(2,"EVCAR reported analysis: "+str(exc)+"\n")


if __name__=="__main__":raise SystemExit(main())
