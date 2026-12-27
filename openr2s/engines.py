"""Agent operations for optional physics runtimes in separate interpreters."""

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .fem import device_env
from .io import read, save, seal, sha256_file, verify
from .scenes import SPECIAL, check_outputs, prepare

GPU_DRIVES = ("newton","warp","taichi","rsi")
TASKS = {
    "rsi": ("driven_strand","driven_solid"),
    "sapien": ("hinge", "drawer", "pinch"),
    "coupled": ("impact",),
    "channel": ("channel",),
    "pybullet": ("drop", "slide", "push", "hinge", "drawer", "grains","driven_strand"),
    "sofa": ("fem","driven_solid"),
    "mujoco": ("cloth","driven_strand","driven_solid"),
    "pymunk": ("disks",),
    "elastica": ("rod",),
    "newton": ("drop", "slide", "push","driven_strand","driven_solid"),
    "warp": ("drop", "fit_gravity","driven_strand","driven_solid"),
    "taichi": ("drop", "mpm","driven_strand","driven_solid"),
    "physx": ("drop", "slide", "push"),
    "isaac": ("drop", "slide"),
    "usd": ("drop", "slide"),
}
ENGINE_OPS = {"sim_" + k for k in TASKS} | {"sim_compare", "sim_route", "sim_score","sim_blend","sim_cosim"}
PACKAGES = {
    "rsi":"torch",
    "coupled": "pybullet",
    "channel": "numpy",
    "sapien": "sapien",
    "pybullet": "pybullet",
    "sofa": "SofaPython3",
    "mujoco": "mujoco",
    "pymunk": "pymunk",
    "elastica": "pyelastica",
    "newton": "newton",
    "warp": "warp-lang",
    "taichi": "taichi",
    "physx": "sapien",
    "isaac": "isaacsim",
    "usd": "usd-core",
}
WORKER = Path(__file__).resolve().parent / "backends" / "worker.py"
PROBE = """
import importlib.metadata as md, importlib.util, json, sys
module, package = sys.argv[1:]
names=['numpy',module]
if module=="Sofa":
    names.append("SofaRuntime")
    if package=="pybullet":
        names.append("pybullet")
if any(importlib.util.find_spec(k) is None for k in names):
    sys.exit(1)
try:
    version = md.version(package)
except md.PackageNotFoundError:
    version = 'unknown'
print(json.dumps(version))
"""


def runtime(engine):
    key = f"OPENR2S_{engine.upper()}_PYTHON"
    fallback = {"sapien": "PHYSX", "coupled": "SOFA"}.get(engine)
    default = (
        os.getenv(f"OPENR2S_{fallback}_PYTHON", sys.executable) if fallback else sys.executable
    )
    py = os.getenv(key, "" if engine == "isaac" else default)
    module = {
        "rsi":"torch",
        "coupled": "Sofa",
        "channel": "numpy",
        "sofa": "Sofa",
        "physx": "sapien",
        "usd": "pxr",
        "isaac": "isaacsim",
    }.get(engine, engine)
    version = None
    if py and Path(py).is_absolute() and os.access(py, os.X_OK):
        try:
            out = subprocess.check_output(
                [py, "-B", "-c", PROBE, module, PACKAGES[engine]],
                env=device_env("cpu"),
                stderr=subprocess.DEVNULL,
                timeout=20,
                text=True,
            )
            version = json.loads(out.strip().splitlines()[-1])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
    requirement = "SofaPython3 + pybullet" if engine == "coupled" else PACKAGES[engine]
    devices = ["2", "3"] if engine in ("newton", "warp", "taichi", "isaac","rsi") else ["cpu"]
    if engine in ("warp", "taichi", "newton"):
        devices.insert(0, "cpu")
    return py, {
        "op": "sim_" + engine,
        "tasks": TASKS[engine],
        "devices": devices,
        "package": requirement,
        "detected": version is not None,
        "version": version,
        "env": key,
        "missing": [] if version else [key + " with " + requirement],
    }


def catalog():
    result = {k: runtime(k)[1] for k in TASKS}
    for engine, spec in result.items():
        spec["requires"] = {}
        spec["defaults"] = {k: SPECIAL[k] for k in spec["tasks"] if k in SPECIAL}
        for task in spec["tasks"]:
            if task.startswith("driven_"):
                spec["requires"][task] = {"scene":"sealed openr2s.interaction/1","route":"sim_route destination","device":["2","3"] if engine in GPU_DRIVES else ["cpu"]}
        if "hinge" in spec["tasks"]:
            spec["requires"].update(
                hinge={"drive": "[time_s, target_rad] pairs"},
                drawer={"drive": "[time_s, target_m] pairs"},
            )
        if engine == "pybullet":
            spec["capture"] = "optional final RGB, metric depth and mask for drop, slide or push"
        if engine == "sofa":
            spec["requires"]["fem"] = {"mesh": "optional verified volume, default synthetic beam"}
        if "push" in spec["tasks"]:
            spec["requires"]["push"] = {"drive": "ordered [time_s, x_m] pairs"}
        if "fit_gravity" in spec["tasks"]:
            spec["requires"]["fit_gravity"] = {"source": "sealed drop destination"}
        if "mpm" in spec["tasks"]:
            spec["requires"]["mpm"] = {
                "mesh": "optional tetrahedral volume, defaults to a synthetic block"
            }
        if engine == "isaac":
            spec["requires"]["device"] = "explicit GPU on a configured Isaac Sim host"
    from .cosim import CHOICES, REQUIRED
    result["cosim"] = {
        "op": "sim_cosim", "requires": REQUIRED, "choices": CHOICES,
        "route": "driven_solid without device filter", "default_mode": "two_way",
    }
    result["blend"] = {"op":"sim_blend","requires":"Matched driven runs and nonnegative weights summing to one"}
    result["compare"] = {"op": "sim_compare", "requires": "2-12 matched sealed runs, use metric=material_points for driven scenes"}
    result["route"] = {
        "op": "sim_route",
        "requires": "needs from openr2s coverage, optional device",
    }
    result["score"] = {"op": "sim_score", "requires": "runs and registered observations, use metric=material_points for driven scenes"}
    return result


@contextmanager
def reserve(device):
    v2 = os.getenv("OPENR2S_V2")
    if v2 and device != "cpu":
        import fcntl

        lock = Path(v2) / "external/phase3/experiments" / f".gpu-{device}.lock"
        with lock.open("rb") as file:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
    else:
        yield


def artifact(value):
    from .executor import Artifact

    if not isinstance(value, Artifact):
        raise TypeError("Use a registered asset or upstream destination")
    return Path(value).resolve(strict=True)


def particles(mesh, dest):
    mesh = artifact(mesh)
    if (mesh / "grid.json").exists():
        pitch = int(read(mesh / "grid.json")["pitch_mm"])
        mesh = mesh / f"grid{pitch}"
    meta = read(mesh / "mesh.json")
    volume = mesh / "volume.npz"
    digest = sha256_file(volume)
    if digest != meta["hashes"]["volume.npz"]:
        raise ValueError("Changed volume.npz")
    with np.load(volume, allow_pickle=False) as f:
        x, t, v = f["x"].astype(float), f["t"], f["vol"]
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or not 4 <= len(x) <= 200000
        or t.shape != (len(v), 4)
        or v.ndim != 1
        or t.dtype.kind not in "iu"
        or t.min() < 0
        or t.max() >= len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(v).all()
        or v.min() <= 0
    ):
        raise ValueError("Invalid tetrahedral mesh")
    weights = np.bincount(t.ravel(), np.repeat(v / 4, 4), minlength=len(x))
    if (
        np.any(np.diff(np.sort(t, axis=1), axis=1) == 0)
        or not np.isfinite(weights).all()
        or not np.isfinite(v.sum())
    ):
        raise ValueError("Invalid tetrahedral weights")
    if weights.min() <= 0 or not np.isclose(weights.sum(), meta["volume_m3"], rtol=1e-5):
        raise ValueError("Inconsistent nodal volumes")
    np.savez_compressed(dest / "particles.npz", points=x, volumes=weights, tetra=t)
    return digest, meta["density_kg_m3"]


def validate_states(c, rows):
    if rows.shape != (c["steps"] + 1, 6) or rows.dtype.kind != "f" or not np.isfinite(rows).all():
        raise ValueError("Expected finite xyz and velocity at each sample including t=0")
    if c["task"] in ("drop", "slide", "push"):
        first = [0.0, 0.0, c["height"], c["vx"], 0.0, c["vz"]]
        if not np.allclose(rows[0], first, atol=1e-5):
            raise ValueError("Unexpected initial conditions")


def read_run(value, tasks=("drop", "slide", "push")):
    path = artifact(value)
    verify(path)
    c = read(path / "request.json")
    if (
        c["task"] not in tasks
        or c["engine"] == "usd"
        or c["task"] not in TASKS.get(c["engine"], ())
    ):
        raise ValueError("Expected a sealed rigid simulation")
    rows = np.load(path / "states.npy", allow_pickle=False)
    validate_states(c, rows)
    return c, rows, sha256_file(path / "manifest.json")


def request(engine, inputs, dest):
    if str(inputs.get("task","")).startswith("driven_"):
        raise ValueError("Use a registered scene and the sim_route output through graph")
    params = dict(inputs)
    task = params.pop("task", TASKS[engine][0])
    if task not in TASKS[engine]:
        raise ValueError(f"{engine} supports {TASKS[engine]}")
    device = str(params.pop("device", "cpu"))
    c = {"engine": engine, "device": device, "task": task}
    if task in SPECIAL:
        return prepare(c, params, dest)
    if engine == "pybullet":
        c["capture"] = params.pop("capture", False)
        if type(c["capture"]) != bool:
            raise ValueError("capture must be boolean")
    if task == "fit_gravity":
        source, rows, digest = read_run(params.pop("source"))
        if source["task"] != "drop" or params:
            raise ValueError("fit_gravity takes only a drop source and device")
        c.update(
            hz=source["hz"], steps=source["steps"], radius=source["radius"], source_sha256=digest
        )
        np.save(dest / "observation.npy", rows, allow_pickle=False)
        return c
    if task == "mpm":
        rho = 80.0
        if "mesh" in params:
            c["mesh_sha256"], rho = particles(params.pop("mesh"), dest)
        defaults = {
            "hz": 120,
            "steps": 60,
            "height": 0.035,
            "young_pa": 7500.0,
            "density": rho,
            "friction": 0.48,
        }
    else:
        slide = task in ("slide", "push")
        defaults = {
            "hz": 240,
            "steps": 240,
            "radius": 0.05,
            "density": 500.0,
            "vx": 1.0 if task == "slide" else 0.0,
            "vz": 0.0,
            "height": 0.35,
            "friction": 0.35 if slide else 0.0,
        }
    if task == "push":
        drive = params.pop("drive")
        if not isinstance(drive, list) or not 2 <= len(drive) <= 3001:
            raise ValueError("Provide 2-3001 [time_s, x_m] waypoints")
        if any(
            not isinstance(row, list)
            or len(row) != 2
            or any(type(x) not in (int, float) or not -20 <= x <= 20 for x in row)
            for row in drive
        ):
            raise ValueError("Invalid push waypoint")
        c["drive"] = drive
    if set(params) - defaults.keys():
        raise ValueError("Unexpected inputs: " + str(sorted(set(params) - defaults.keys())))
    c.update(gravity=9.81, **{**defaults, **params})
    for k in defaults:
        if type(c[k]) not in (int, float) or not -1e9 < c[k] < 1e9:
            raise ValueError("Expected a finite number for " + k)
        c[k] = float(c[k]) if k not in ("hz", "steps") else c[k]
    if (
        type(c["hz"]) != int
        or not 30 <= c["hz"] <= 2000
        or type(c["steps"]) != int
        or not 1 <= c["steps"] <= min(3000, c["hz"] * 10)
        or not 1 <= c["density"] <= 30000
        or not 0 <= c["friction"] <= 2
        or not 0 <= c["height"] <= 10
    ):
        raise ValueError("Invalid timing, density, friction or height")
    if task == "mpm":
        if not 1 <= c["young_pa"] <= 1e7:
            raise ValueError("Invalid Young's modulus")
    else:
        if task == "push":
            t, x = np.asarray(c["drive"], dtype=float).T
            if (
                t[0] != 0
                or t[-1] > c["steps"] / c["hz"]
                or np.any(np.diff(t) <= 0)
                or x[0] > -c["radius"] - 0.01
                or np.any(np.abs(np.diff(x)) > 2 * np.diff(t))
                or c["vx"] != 0.0
            ):
                raise ValueError("Invalid push timing, initial gap or speed")
        if task in ("slide", "push"):
            if "height" not in params:
                c["height"] = c["radius"]
            if c["height"] != c["radius"] or c["vz"]:
                raise ValueError("Slide must start on the ground with vz=0")
        elif c["friction"]:
            raise ValueError("Drop is frictionless")
        if (
            not 0.005 <= c["radius"] <= 1
            or c["height"] < c["radius"]
            or abs(c["vx"]) * c["steps"] / c["hz"] > 18
            or abs(c["vz"]) > 10
        ):
            raise ValueError("Invalid rigid initial conditions")
    return c


def metrics(c, rows):
    result = {"end_xyz_m": rows[-1, :3].tolist(), "samples": len(rows)}
    if c["task"] in ("drop", "slide", "push"):
        result["max_center_depth_m"] = float(max(0.0, c["radius"] - rows[:, 2].min()))
    if c["task"] == "slide" and c["friction"] > 0:
        v = abs(c["vx"])
        a = c["gravity"] * c["friction"]
        duration = min(v / a, c["steps"] / c["hz"])
        result["ideal_travel_m"] = v * duration - 0.5 * a * duration**2
        result["travel_error_m"] = abs(float(rows[-1, 0])) - result["ideal_travel_m"]
    if c["task"] == "drop":
        t = np.arange(len(rows)) / c["hz"]
        exact = c["height"] + c["vz"] * t - 0.5 * c["gravity"] * t**2
        free = exact > c["radius"] + 0.003
        if free.any():
            result["flight_rmse_m"] = float(np.sqrt(np.mean((rows[free, 2] - exact[free]) ** 2)))
    return result


def compare(runs):
    if not isinstance(runs, list) or not 2 <= len(runs) <= 12:
        raise ValueError("Supply 2-12 sealed simulations")
    summary = []
    for i, run in enumerate(runs):
        c, rows, digest = read_run(run, ("drop", "slide", "push", "hinge", "drawer"))
        config = {k: v for k, v in c.items() if k not in ("engine", "device", "capture")}
        if i == 0:
            common, reference = config, rows
        if config != common:
            raise ValueError("Unmatched conditions")
        delta = rows[:, :3] - reference[:, :3]
        summary.append(
            dict(
                engine=c["engine"],
                device=c["device"],
                manifest=digest,
                position_rmse_m=float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
                **metrics(c, rows),
            )
        )
    return {"conditions": common, "reference": summary[0]["engine"], "runs": summary}


def execute(c, dest, python):
    env = device_env(c["device"])
    save(dest / "request.json", c)
    log = dest.parent / "worker.log"
    start = time.monotonic()
    with reserve(c["device"]), log.open("xb") as stream:
        job = subprocess.run(
            [python, "-B", str(WORKER)],
            env=env,
            cwd=dest,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=600,
            check=False,
        )
    if job.returncode:
        raise RuntimeError(
            log.read_bytes()[-500:].decode(errors="replace") or "Engine worker failed"
        )
    if c["engine"] in ("sofa", "coupled") and "[ERROR]" in log.read_text(errors="replace"):
        raise RuntimeError("SOFA reported an error. See worker.log")
    info = read(dest / "engine.json")
    if info["engine"] != c["engine"]:
        raise ValueError("Unexpected engine")
    info.update(
        elapsed_s=time.monotonic() - start,
        requested_device=c["device"],
        visible_gpu=env["CUDA_VISIBLE_DEVICES"],
    )
    if c["engine"] in ("isaac", "usd") and not (dest / "scene.usda").is_file():
        raise ValueError("Missing USD scene")
    if c["task"] == "mpm":
        with np.load(dest / "snapshots.npz", allow_pickle=False) as f:
            if (
                f["xyz"].shape != (3, info["particles"], 3)
                or not np.isfinite(f["xyz"]).all()
                or not info["min_J"] > 0
            ):
                raise ValueError("Invalid MPM snapshot")
    check_outputs(c, dest, info)
    if c["engine"] != "usd":
        rows = np.load(dest / "states.npy", allow_pickle=False)
        validate_states(c, rows)
        t = np.arange(len(rows)) / c["hz"]
        np.savetxt(
            dest / "trajectory.csv",
            np.column_stack([t, rows]),
            delimiter=",",
            header="t_s,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s",
            comments="",
        )
        info.update(metrics(c, rows))
    return info


def perform(op, folder, inputs, outputs, assets):
    from .executor import Artifact, resolve

    engine = op.removeprefix("sim_")
    required = []
    if not isinstance(inputs, dict):
        raise TypeError("Expected an inputs object")
    if engine == "cosim":
        from .cosim import REQUIRED
        required.extend(REQUIRED)
    elif engine == "route":
        required.append("needs")
    elif engine == "score":
        required.extend(["runs", "observations"])
    elif engine == "blend":
        required.extend(["runs","weights"])
    elif engine == "compare":
        required.append("runs")
    elif str(inputs.get("task","")).startswith("driven_"):
        required.extend(["scene","route"])
    elif engine == "sapien" and inputs.get("task") is None:
        required.append("task")
    elif engine == "warp" and inputs.get("task") == "fit_gravity":
        required.append("source")
    elif inputs.get("task") in ("hinge", "drawer", "push") and inputs.get("task") in TASKS[engine]:
        required.append("drive")
    elif engine == "isaac":
        required.append("device")
    missing = [k for k in required if inputs.get(k) is None]
    if missing:
        return {"state": "missing_inputs", "missing": missing}
    try:
        data = resolve(inputs, outputs, assets)
    except ValueError as exc:
        if str(exc).startswith("missing registered data"):
            return {"state": "missing_inputs", "missing": [str(exc)]}
        raise
    dest = (folder / "output").resolve()
    dest.mkdir()
    if engine == "cosim":
        from .cosim import perform as cosimulate
        result = cosimulate(data, dest)
    elif engine == "blend":
        from .physical_scene import blend
        result=blend(dest,**data)
    elif engine == "score" and data.get("metric")=="material_points":
        from .physical_scene import score as surface_score
        result=surface_score(**data)
    elif engine in TASKS and str(data.get("task","")).startswith("driven_"):
        from .physical_scene import perform as simulate_driven
        result=simulate_driven(engine,data,dest)
    elif engine in ("route", "score"):
        from .coverage import route, score

        result = (route if engine == "route" else score)(**data)
    elif engine == "compare" and data.get("metric")=="material_points":
        from .physical_scene import compare as compare_surfaces
        result=compare_surfaces(data["runs"])
    elif engine == "compare":
        result = compare(**data)
    else:
        c = request(engine, data, dest)
        py, spec = runtime(engine)
        if spec["missing"]:
            return {"state": "missing_inputs", "missing": spec["missing"], "requires": spec}
        if c["device"] not in spec["devices"]:
            raise ValueError("Choose a supported device from " + str(spec["devices"]))
        result = execute(c, dest, py)
    save(dest / "metrics.json", result)
    seal(dest)
    anchor = sha256_file(dest / "manifest.json")
    receipt = folder / "receipt.json"
    save(receipt, {"op": op, "manifest": anchor})
    value = {"dest": Artifact(dest), "metrics": result, "anchor": anchor}
    for k, name in {
        "prediction": "prediction.npz",
        "interface": "interface.npz",
        "states": "states.npy",
        "contact": "contact.csv",
        "channel": "channel.npz",
        "joint": "joint.csv",
        "depth": "depth.npy",
        "mask": "mask.npy",
        "rgb": "rgb.npy",
        "second": "second.npy",
        "trajectory": "trajectory.csv",
        "scene": "scene.usda",
        "snapshots": "snapshots.npz",
    }.items():
        if (dest / name).is_file():
            value[k] = Artifact(dest / name)
    if (dest / "poses.npy").is_file():
        value["world_from_body"] = np.load(dest / "poses.npy", allow_pickle=False).tolist()
    return {"state": "executed", "value": value, "receipt": sha256_file(receipt)}
