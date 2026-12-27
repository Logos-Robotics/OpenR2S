"""OpenR2S sealed-vessel experiments. Run with python -m rsi_fluid."""
from pathlib import Path
import argparse, json, sys
from .model import Case, EXAMPLES, write
import shutil
from .pipeline import archive, compare, describe, run, verify_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="cmd",required=True)
    new = subs.add_parser("new",help="Copy the starter profile and synthetic motions into a new directory")
    new.add_argument("folder",type=Path)
    for command,desc in [
        ("plan","Check the split, geometry, seed count and clock without loading Genesis"),
        ("run","Compute one variant or verify and reuse a complete matching result"),
        ("verify","Verify input and output checksums on a completed run"),
        ("compare","Rank complete runs on the fit split only"),
        ("archive06","Read archived round 06 particles without launching Genesis"),
        ("mesh","Export a closed water surface in the vessel frame from a verified run")]:
        sub = subs.add_parser(command,help=desc)
        if command!="archive06":
            sub.add_argument("case",help="case.json, column or pet596")
        if command in ("plan","run"):
            sub.add_argument("--clips",nargs="+",type=int,help="default is model and fit, excludes holdout")
        if command=="run":
            sub.add_argument("--variant",required=True)
            sub.add_argument("--backend",choices=["cpu","cuda"],required=True)
            sub.add_argument("--out",type=Path,required=True)
        if command in ("verify","mesh"):
            sub.add_argument("folder",type=Path)
        if command=="mesh":
            sub.add_argument("--clip",type=int,required=True)
            sub.add_argument("--frame",type=int,required=True)
            sub.add_argument("--out",type=Path,required=True)
        if command=="compare":
            sub.add_argument("folders",nargs="+",type=Path)
            sub.add_argument("--labels",required=True,type=Path)
        if command=="archive06":
            sub.add_argument("--root",type=Path,default=Path("records/real2sim06"))
            sub.add_argument("--final-only",action="store_true")
        if command in ("compare","archive06","plan"):
            sub.add_argument("--report",type=Path)
    a = parser.parse_args()
    if a.cmd=="new":
        a.folder.mkdir(parents=True,exist_ok=False)
        for name in ("case.json","motion.csv"):
            shutil.copyfile(EXAMPLES/"column"/name,a.folder/name)
        result = dict(case=str(a.folder/"case.json"),motion="synthetic starter: replace with your measurements")
    elif a.cmd=="archive06":
        result = archive(a.root,a.final_only)
    else:
        case = Case(a.case)
        if a.cmd in ("run","plan"):
            ids = a.clips or (case.split["model"]+case.split["fit"])
        if a.cmd=="plan":
            result = dict(split=case.split,plans=[describe(case,key,ids) for key in case.variants])
        elif a.cmd=="run":
            result = run(case,a.variant,ids,a.out,a.backend)
        elif a.cmd=="compare":
            result = compare(case,a.folders,a.labels)
        elif a.cmd=="verify":
            receipt = verify_run(case,a.folder)
            result = dict(state="verified",key=receipt["key"],plan=receipt["plan"])
        else:
            from .surface import export
            result = export(case,a.folder,a.clip,a.frame,a.out)
    if getattr(a,"report",None):
        write(a.report,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("checks","per_clip")},indent=2,allow_nan=False))


if __name__=="__main__":
    try:
        main()
    except (KeyError,ValueError,TypeError,OSError,RuntimeError,ImportError) as exc:
        sys.exit(f"fluid: {exc}")
