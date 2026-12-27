"""Host adapter for the independently provisioned V2 geometry and FEM modules."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .fem import device_env
from .io import verify, read, save

RECIPES=Path(__file__).resolve().parents[1]/"recipes"


def environment(device):
    if not os.getenv("OPENR2S_V2"):
        raise ValueError("Set OPENR2S_V2 to the trusted legacy checkout")
    root=Path(os.environ["OPENR2S_V2"]).resolve(strict=True)
    py=os.getenv("OPENR2S_V2_PYTHON", sys.executable)
    env=device_env(device)
    env.update(PYTHONPATH=os.pathsep.join(str(root/p) for p in ("src","tools",".")),
               PATH=str(Path(py).parent)+os.pathsep+env["PATH"])
    blender=shutil.which(os.getenv("OPENR2S_BLENDER","blender"), path=env["PATH"])
    if not blender:
        raise ValueError("Need Blender 4.5")
    return root, py, env, [blender,"-b","--factory-startup","--disable-autoexec","-t","6"]


def invoke(folder, env, name, *cmd):
    with (folder/(name+".log")).open("x") as log:
        subprocess.run(list(map(str,cmd)),cwd=folder,env=env,stdout=log,
                       stderr=subprocess.STDOUT,check=True,timeout=3600)


def build(folder,pitch_mm=11):
    if type(pitch_mm) is not int or pitch_mm not in (11,12,13,14):
        raise ValueError("Validated pitch options in mm are 11, 12, 13 and 14")
    folder=folder.resolve()
    root,py,env,b=environment("cpu")
    fabric=folder/"asset"
    fabric.mkdir()
    save(fabric/"job.json",dict(object="shark_fabric",python=py,voxel_mm=2.5))
    invoke(folder,env,"panels",*b,"--python-exit-code","1","-P",RECIPES/"fidelity_blender.py",
           "--",fabric)
    invoke(folder,env,"union",*b,fabric/"rest.blend","--python-exit-code","1","-P",
           root/"src/softlab/fabric_blender.py","--",fabric/"parts.json",fabric)
    invoke(folder,env,"grid",py,"-B",RECIPES/"shark_mesh.py",fabric,pitch_mm)
    mesh=read(folder/f"grid{pitch_mm}/mesh.json")
    save(folder/"grid.json",dict(pitch_mm=pitch_mm,mesh=mesh))
    return mesh


def settle(folder, source, device, roll_deg=25., hz=1920, stiffness=18000., dashpot=550.,
           render="last"):
    import fcntl
    if device not in ("2","3") or render not in ("last","movie","none"):
        raise ValueError("Use GPU 2 or 3 and last, movie or none")
    if (not -60 <= roll_deg <= 60 or hz not in (1920,3840)
            or not 1000 <= stiffness <= 100000 or not 0 <= dashpot <= 3000):
        raise ValueError("Outside the supported test envelope")
    verify(source)
    folder=folder.resolve()
    source=source.resolve()
    pitch=read(source/"grid.json")["pitch_mm"]
    grid=source/f"grid{int(pitch)}"
    root,py,env,b=environment(device)
    result=folder/"solve"
    with (root/f"external/phase3/experiments/.gpu-{device}.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        invoke(folder,env,"gravity",py,"-B",RECIPES/"shark_support.py",grid,result,
               "--roll",roll_deg,"--hz",hz,"--stiffness",stiffness,"--dashpot",dashpot)
        report=read(result/"summary.json")
        if not report["bed"]["passed"]:
            raise ValueError("Bed settling failed. Inspect solve/summary.json")
        if render != "none":
            skin=folder/"skin"
            invoke(folder,env,"bind",py,"-B",RECIPES/"shark_bind.py",source/"asset",grid,
                   result,skin,"--stride",5 if render=="movie" else 120)
            first,last=(0,48) if render=="movie" else (2,2)
            frames=folder/"frames"
            frames.mkdir()
            invoke(folder,env,"cycles",*b,source/"asset/rest.blend","--python-exit-code","1",
                   "-P",RECIPES/"shark_view.py","--",skin,frames,first,last)
            if not (frames/"settled.blend").is_file():
                raise ValueError("Missing settled scene")
    return report
