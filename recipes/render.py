"""Rebuild the four PiPER films with independently provisioned inputs. No downloads."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys


HERE = Path(__file__).resolve().parent / "objects"
ROBOT = HERE / "manipulation"
TISSUE = HERE / "tissue"


def compile_renderers(build):
    build.mkdir(parents=True, exist_ok=True)
    for src in [ROBOT/"draw.c", TISSUE/"sheet.c", TISSUE/"paper_draw.c"]:
        subprocess.run([os.environ.get("CC", "cc"), "-O3", "-std=c11", "-shared", "-fPIC",
                        str(src), "-lm", "-o", str(build/(src.stem+".so"))], check=True)


def requirements(data, assets, videos, robot, font):
    yield font
    yield robot/"piper_description_v100.urdf"
    for file in ["base_link.dae","gripper_base_100_v2.dae",*[f"link{k}.dae" for k in range(1,9)]]:
        yield robot/file
    for i, name in enumerate(["RX7", "Wahaha", "Tissue_recovery", "Shark_recovery"],1):
        base = assets/f"OBJ0{i}"/("v04" if i==1 else "v01")
        yield base/"assets"/(name+".blend")
        yield base/"evaluation/best_params.json"
        yield base/"evaluation/freeze.json"
        yield base/"manifest.json"
        if (base/"manifest.json").is_file():
            for row in json.loads((base/"manifest.json").read_text(encoding="utf-8-sig")):
                if Path(row["file"]).name != row["file"]:
                    raise ValueError("The input manifest must use plain video names")
                yield videos/row["file"]
        for file in [
             ["evaluation/mujoco_state.csv","simulation/rx7.xml","simulation/mesh"],
             ["simulation/fit/clip6.npz","assets/sleeve.png"],
             ["simulation/states.csv","assets/top.png","assets/wrap.png"],
             ["simulation/states.csv"]][i-1]:
            yield base/file
    for file in ["openPET.obj", "openPET.urdf", "glass.obj", "glass.urdf",*[f"open{i}.npz" for i in range(4)]]:
        yield data/file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["build","check","run"])
    p.add_argument("--work",type=Path,required=True)
    args = p.parse_args()
    root = args.work.resolve()
    build = root/"build"
    if args.mode == "build":
        compile_renderers(build)
        return
    if sys.flags.optimize:
        raise RuntimeError("Render with Python assertions enabled")
    for k in ("V6_VIDEOS","OPENR2S_PIPER","OPENR2S_FONT"):
        if not os.getenv(k):
            p.error(f"Set {k} first")
    data, assets = root/"records/objects/B", root/"delivery/objects"
    required = list(requirements(data, assets, *(Path(os.environ[k]).resolve() for k in
                                 ("V6_VIDEOS","OPENR2S_PIPER","OPENR2S_FONT"))))
    missing = [str(x) for x in required if not x.exists()]
    if missing:
        raise SystemExit("Missing inputs:\n"+"\n".join(missing))
    for i in range(1,5):
        base = assets/f"OBJ0{i}"/("v04" if i==1 else "v01")
        locks = json.loads((base/"evaluation/freeze.json").read_text())["sha256"]
        for file, h in locks.items():
            path=(base/file).resolve()
            if not path.is_relative_to(base) or hashlib.sha256(path.read_bytes()).hexdigest()!=h:
                raise ValueError(f"Changed stage A artifact: {file}")
    print("Files present and stage A seals checked")
    if args.mode == "check":
        return
    if (assets/"B").exists() or (assets/"tissue").exists():
        raise FileExistsError("Rebuild in a fresh work directory")
    compile_renderers(build)
    for path in (assets/"B", assets/"tissue", data.parent/"tissue"):
        path.mkdir(parents=True,exist_ok=False)
    env = dict(os.environ, OPENR2S_WORK=str(root), OPENR2S_BUILD=str(build), PYTHONDONTWRITEBYTECODE="1")
    def call(script, *args):
        subprocess.run([sys.executable, "-B", str(script), *args], env=env, check=True)
    call(ROBOT/"export.py","robot")
    for script in ("armdata","extract","slope","paper","surface","paths","export","verify"):
        call(ROBOT/(script+".py"))
    call(ROBOT/"movie.py", "10","20","30","40","14","24","34","44")
    call(ROBOT/"assemble.py")
    call(ROBOT/"workcell.py","1","2","4")
    call(TISSUE/"soft.py","arms")
    call(TISSUE/"soft.py","main","52000","9810","2.2","5.1","24","22","450")
    call(TISSUE/"film.py","render","assemble")
    call(TISSUE/"bake.py")


if __name__ == "__main__":
    main()
