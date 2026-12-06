"""Reproduce the EVCAR numerical paper exhibits with basic plots."""
from pathlib import Path
import subprocess,sys
def main(argv=None):
    script=Path(__file__).resolve().parent/"_full_paper"/"reproduce_evcar_paper.py"
    return subprocess.call([sys.executable,"-B",str(script),*(sys.argv[1:] if argv is None else argv)])
if __name__=="__main__":raise SystemExit(main())
