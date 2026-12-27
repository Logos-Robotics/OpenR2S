"""Optional, read-only adapter for an independently installed V2 plush solver."""
import math
import os
from pathlib import Path
import subprocess
import sys

from .io import read, save, sha256_file

ACTIONS = ("C01", "C02", "C05", "C06", "C08")
CHECKS = ACTIONS + ("empty", "slip")


def digest_set(root, table, required):
    if set(table) != set(required):
        raise ValueError("Incomplete or unexpected files in " + str(root))
    for name, expected in table.items():
        if sha256_file(root / name) != expected:
            raise ValueError("Changed artifact " + str(root / name))


def device_env(device):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONNOUSERSITE="1")
    if device == "cpu":
        return env
    if device not in ("2", "3"):
        raise ValueError("Choose cpu or physical GPU 2 or 3")
    uuid = subprocess.check_output(["nvidia-smi", "--id=" + device, "--query-gpu=uuid",
                                    "--format=csv,noheader"], text=True).strip()
    if not uuid.startswith("GPU-") or len(uuid) != 40:
        raise RuntimeError("Expected one physical GPU UUID")
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", R2S_DEVICE=device, CUDA_VISIBLE_DEVICES=uuid)
    return env


def check_animation(folder):
    meta = read(folder / "plush_fem.json")
    skin = folder / "skin"
    binding = read(skin / "skin.json")
    digest_set(skin, read(skin / "seal.json"),
               ["skin.json", "lattice.npz", *[k + ".npz" for k in ACTIONS]])
    if (meta["binding"] != sha256_file(skin / "seal.json")
            or meta["animated"] != sha256_file(folder / "plush_fem.blend")
            or meta["source"] != binding["blend"]
            or (meta["fps"], meta["frames"]) != (24, 245)):
        raise ValueError("FEM animation disagrees with its binding or timing")
    rms = [float(binding["errors"][k]["rms_mm"]) for k in ACTIONS]
    if any(not math.isfinite(x) or x < 0 for x in rms):
        raise ValueError("Invalid binding residual")
    return dict(source=meta["source"], cache=binding["source"], animated=meta["animated"],
                max_transfer_rms_mm=max(rms), actions=list(ACTIONS))


def rebuild(folder, mesh, original, device):
    """Solve the five prescribed drives and two controls, rebind, then bake."""
    if device == "cpu":
        raise ValueError("Fresh V2 FEM requires Genesis CUDA on GPU 2 or 3")
    checkout = os.environ.get("OPENR2S_V2")
    if not checkout:
        raise ValueError("Set OPENR2S_V2 to a trusted local V2 checkout")
    v2 = Path(checkout).resolve(strict=True)
    folder, mesh, original = map(Path.resolve, (folder, mesh, original))
    if folder.is_relative_to(v2):
        raise ValueError("Write the new run outside V2")
    digest_set(mesh, read(mesh / "mesh.json")["hashes"], ["asset.json", "volume.npz", "surface.npz"])
    if read(mesh / "asset.json")["blend"] != sha256_file(original):
        raise ValueError("The FEM volume was built from a different model")
    py = os.environ.get("OPENR2S_V2_PYTHON", sys.executable)
    env = device_env(device)
    env.update(PYTHONPATH=os.pathsep.join(str(v2 / p) for p in ("src", "tools", ".")),
               PATH=str(Path(py).parent) + os.pathsep + env["PATH"])
    cache = folder / "final"
    skin = folder / "skin"

    def run(module, *args):
        with (folder / (module + ".log")).open("x") as log:
            subprocess.run([py, "-B", "-m", "softlab." + module, *map(str, args)],
                           cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=3600)

    import fcntl
    lock = v2 / "external/phase3/experiments" / (".gpu-" + device + ".lock")
    with lock.open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run("plush", mesh, cache, "--hz", 7680)
    digest_set(cache, read(cache / "seal.json")["files"],
               ["summary.json", *[k + ".npz" for k in CHECKS]])
    report = read(cache / "summary.json")
    if (report["asset"] != sha256_file(mesh / "mesh.json")
            or any(report["rows"][k]["passed"] is not True for k in CHECKS)):
        raise ValueError("V2 FEM mesh mismatch or failed response/control")
    env["CUDA_VISIBLE_DEVICES"] = ""
    run("skin", mesh, cache, skin)
    run("film", original, folder / "plush_fem.blend", "build", skin)
    result = check_animation(folder)
    if result["cache"] != sha256_file(cache / "seal.json"):
        raise ValueError("Binding does not point to this FEM solve")
    result.update(mesh=report["asset"], hz=report["hz"], controls=report["rows"], gpu=device)
    save(folder / "fem.json", result)
    return result
