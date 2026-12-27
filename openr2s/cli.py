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
        if command == "piper":
            p.add_argument("--fits", type=Path, help="Also solve the four replays from a verified fits run")
        if command == "assemble":
            p.add_argument("chapters", nargs=4, type=Path, metavar="VIDEO")
        p.add_argument("--out", required=True, type=Path)
    sub.add_parser("verify", help="Check a sealed result directory").add_argument("folder", type=Path)
    sub.add_parser("catalog", help="List the graph operations")
    prompt = sub.add_parser("prompt", help="Print an editable task brief for a local agent")
    prompt.add_argument("--lang", choices=("zh", "en"), default="zh",
                        help="Template language (default: zh)")
    args = parser.parse_args()
    if args.cmd == "prompt":
        from importlib.resources import files
        template = files("openr2s").joinpath("prompts", f"{args.lang}.md")
        print(template.read_text(encoding="utf-8"), end="")
        return
    if args.cmd=="verify":
        print("Verified files:", verify(args.folder.resolve()))
        return
    if args.cmd=="catalog":
        from .native import OPS
        print("\n".join(sorted(OPS)))
        return
    folder = args.out.resolve()
    if folder.exists():
        parser.error("Use a fresh output directory")
    if args.cmd=="graph":
        from .executor import run
        results = run(read(args.input), folder)
        seal(folder)
        if any(r["state"] != "executed" for r in results.values()):
            raise SystemExit("Graph incomplete. Check results.json")
        return
    folder.mkdir(parents=True, exist_ok=False)
    if args.cmd in ("demo", "fit"):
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
