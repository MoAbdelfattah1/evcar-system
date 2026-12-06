"""Calculate original paper indicators without rerunning a simulation."""
import argparse,json
from .analysis import analyse

def main():
    parser=argparse.ArgumentParser(description="Original EVCAR paper analysis for the selected D4/24h example.")
    parser.add_argument("--result",required=True,help="Completed outage run directory.")
    parser.add_argument("--normal",required=True,help="Matching fourteen-day normal run directory.")
    parser.add_argument("--output",required=True,help="New analysis output directory.")
    parser.add_argument("--check-selected-example",action="store_true",help="Compare completed calculations with selected BOTH reference values.")
    args=parser.parse_args()
    try:
        report=analyse(args.result,args.normal,args.output,args.check_selected_example)
    except (OSError,ValueError,KeyError) as exc:
        parser.exit(2,"EVCAR paper analysis: "+str(exc)+"\n")
    print(json.dumps({"output":args.output,"all_selected_checks_pass":report.get("all_selected_checks_pass"),"scope":report["scope"]},indent=2))
    return 0 if report.get("all_selected_checks_pass",True) else 1

if __name__=="__main__":raise SystemExit(main())
