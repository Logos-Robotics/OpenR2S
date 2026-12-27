"""Command line entry points. All output directories are new and user-owned."""
import argparse
import json
from pathlib import Path
from .io import read, seal, verify


def main():
    parser = argparse.ArgumentParser(prog="openr2s")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for command, message in [
        ("demo", "Generate two synthetic videos, fit one and score the other"),
        ("fit", "Track a marked rolling object from a case JSON"),
        ("graph", "Execute a local operation plan"),
        ("car", "Generate MJCF meshes and run the incline benchmark"),
        ("fits", "Reproduce all four single-event fits from numeric observations"),
        ("semantic", "Classify user-provided modeling views using local ONNX weights"),
        ("piper", "Check PiPER tasks and optional replays using a local V100 URDF"),
        ("tissue", "Solve an extracted sheet and compare gravity controls"),
        ("assemble", "Join four ordered silent video chapters")]:
        p = sub.add_parser(command, help=message)
        if command in ("fit", "graph", "semantic", "piper"):
            p.add_argument("input", type=Path)
        if command == "graph":
            p.add_argument("--plugins",type=Path,help="Trusted local Python operation manifest")
            p.add_argument("--check",action="store_true",help="Preflight only, no operation executes")
            p.add_argument("--assets", type=Path, help="Trusted JSON map of host asset names to paths")
        if command == "piper":
            p.add_argument("--fits", type=Path, help="Also solve the four replays from a verified fits run")
        if command == "assemble":
            p.add_argument("chapters", nargs=4, type=Path, metavar="VIDEO")
        p.add_argument("--out", required=True, type=Path)
    sub.add_parser("verify", help="Check a sealed result directory").add_argument("folder", type=Path)
    cov = sub.add_parser("coverage",help="List scene requirements, tools, runtime gaps and limits")
    cov.add_argument("needs",nargs="*")
    cov.add_argument("--device",choices=["cpu","2","3"])
    sub.add_parser("engines", help="Probe optional interpreters and list supported tasks")
    cat=sub.add_parser("catalog", help="List the graph operations")
    cat.add_argument("--plugins",type=Path)
    cat.add_argument("--json",action="store_true")
    cat.add_argument("--probe",action="store_true")
    cat.add_argument("--op",help="Describe one registered operation")
    prompt = sub.add_parser("prompt", help="Print an editable task brief for a local agent")
    prompt.add_argument("--lang", choices=("zh", "en"), default="zh",
                        help="Template language (default: zh)")
    for name in ("fem", "render", "compare"):
        p = sub.add_parser(name, help={"fem": "Rebuild V2 plush with an external Genesis solver",
                                      "render": "Preview or production render from verified states",
                                      "compare": "Check a candidate against the approved render"}[name])
        p.add_argument("--out", required=True, type=Path)
        if name == "fem":
            p.add_argument("mesh", type=Path)
            p.add_argument("original", type=Path)
            p.add_argument("--device", choices=["2", "3"], required=True)
        elif name == "render":
            p.add_argument("obj", choices=["plush", "shark", "scene"])
            p.add_argument("source", type=Path)
            p.add_argument("--purpose", choices=["preview", "final"], default="final")
            p.add_argument("--renderer", choices=["auto", "cycles", "raster"], default="auto")
            p.add_argument("--device", choices=["cpu", "2", "3"], default="cpu")
            p.add_argument("--frames", type=int, nargs="+", required=True)
            p.add_argument("--size", type=int, nargs=2)
            p.add_argument("--samples", type=int, default=12)
        else:
            p.add_argument("baseline", type=Path)
            p.add_argument("candidate", type=Path)
            p.add_argument("--old-cache", type=Path)
            p.add_argument("--new-cache", type=Path)
            p.add_argument("--reference", type=Path, required=True)
    interaction=sub.add_parser("interactions",help="Prepare measured scenes and compare routed physics engines")
    interaction.add_argument("data",type=Path)
    interaction.add_argument("--objects",nargs="+",required=True,help="One or more object:strand or object:solid pairs")
    interaction.add_argument("--profiles",type=Path)
    interaction.add_argument("--jobs",type=int,choices=range(1,13),default=4)
    interaction.add_argument("--out",type=Path,required=True)
    gpu=sub.add_parser("gpu-study",help="Run an explicit GPU proposal and compare matched CPU controls")
    gpu.add_argument("prior",type=Path,help="Sealed interactions run")
    gpu.add_argument("--proposal",type=Path,required=True)
    gpu.add_argument("--out",type=Path,required=True)
    audit=sub.add_parser("engine-audit",help="Check native task coverage across all registered engine backends")
    audit.add_argument("--scene",type=Path)
    audit.add_argument("--out",type=Path,required=True)
    from . import lab
    lab.commands(sub.add_parser("lab",help="Explicit experiments, comparison and frozen versions"))
    args = parser.parse_args()
    if args.cmd=="lab":
        try:print(json.dumps(lab.dispatch(args),ensure_ascii=False,indent=2))
        except (ValueError,KeyError,OSError,TypeError,IndexError) as exc:parser.error(str(exc))
        return
    if args.cmd == "prompt":
        from importlib.resources import files
        template = files("openr2s").joinpath("prompts", f"{args.lang}.md")
        print(template.read_text(encoding="utf-8"), end="")
        return
    if args.cmd=="verify":
        print("Verified files:", verify(args.folder.resolve()))
        return
    if args.cmd == "coverage":
        from .coverage import route
        try:
            print(json.dumps(route(args.needs or None,args.device),ensure_ascii=False,indent=2))
        except ValueError as exc:
            parser.error(str(exc))
        return
    if args.cmd == "engines":
        from .engines import catalog
        print(json.dumps(catalog(), indent=2))
        return
    if args.cmd=="catalog":
        from .registry import build
        tools=build(args.plugins)
        if args.op:
            if args.op not in tools:parser.error("Unknown tool")
            print(json.dumps(tools[args.op].card(args.probe),ensure_ascii=False,indent=2))
        elif args.json or args.probe:
            print(json.dumps({k:t.card(args.probe) for k,t in tools.items()},ensure_ascii=False,indent=2))
        else:
            print("\n".join(sorted(tools)))
        return
    folder = args.out.resolve()
    import os
    v2 = os.getenv("OPENR2S_V2")
    if v2 and folder.is_relative_to(Path(v2).resolve()):
        parser.error("Keep outputs outside the V2 checkout")
    if folder.exists():
        parser.error("Use a fresh output directory")
    if args.cmd=="gpu-study":
        from .gpu_study import run as gpu_run
        gpu_run(args.prior.resolve(),read(args.proposal),folder)
        return
    if args.cmd=="engine-audit":
        from .engine_audit import audit
        audit(folder,args.scene)
        return
    if args.cmd=="interactions":
        from .interaction_study import study
        study(args.data.resolve(),folder,args.objects,read(args.profiles) if args.profiles else {},args.jobs)
        return
    if args.cmd=="graph":
        from .executor import Artifact, run
        assets = {}
        if args.assets:
            for key, name in read(args.assets).items():
                assets[key] = Artifact((args.assets.parent / name).resolve(strict=not args.check))
        from .registry import build
        from .preflight import check
        from .io import save
        tools=build(args.plugins)
        if args.check:
            info=check(read(args.input),tools,assets,probe=True)
            folder.mkdir(parents=True)
            save(folder/"preflight.json",info)
            seal(folder)
            print(json.dumps(info,ensure_ascii=False,indent=2))
            if not info["ok"]:raise SystemExit(2)
            return
        results = run(read(args.input), folder, assets,registry=tools)
        seal(folder)
        if any(r["state"] != "executed" for r in results.values()):
            raise SystemExit("Graph incomplete. Check results.json")
        return
    folder.mkdir(parents=True, exist_ok=False)
    if args.cmd in ("fem", "render", "compare"):
        if args.cmd == "fem":
            from .fem import rebuild
            result = rebuild(folder, args.mesh, args.original, args.device)
        elif args.cmd == "render":
            from .fidelity import render
            result = render(folder, args.source, obj=args.obj, frames=args.frames, size=args.size,
                            device=args.device, purpose=args.purpose, renderer=args.renderer,
                            samples=args.samples)
        else:
            from .fidelity import compare
            result = compare(folder, args.baseline, args.candidate, args.reference, args.old_cache, args.new_cache)
        seal(folder)
    elif args.cmd in ("demo", "fit"):
        from .roll import synthetic, fit_case
        case = synthetic(folder) if args.cmd=="demo" else args.input.resolve()
        result = fit_case(case, folder)
    else:
        from . import examples
        if args.cmd in ("fits", "semantic", "piper"):
            from . import recipes
            params = [] if args.cmd == "fits" else [args.input.resolve()]
            if args.cmd == "piper" and args.fits:
                params.append(args.fits.resolve())
            result = getattr(recipes, args.cmd)(folder, *params)
        elif args.cmd=="assemble":
            result = examples.assemble(args.chapters, folder)
        else:
            result = getattr(examples, args.cmd)(folder)
        seal(folder)
    print(json.dumps(result, indent=2, ensure_ascii=False))
