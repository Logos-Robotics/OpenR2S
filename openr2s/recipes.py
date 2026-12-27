"""Numerical reproductions and optional integrations with privately supplied inputs."""
import csv
import os
import shutil
from pathlib import Path
import subprocess
import sys

import numpy as np

from .io import read, save, verify
from .native import call

OBJECTS = Path(__file__).resolve().parents[1] / "recipes/objects"


def fit_car(folder, *, simulate=False):
    """Recompute the longitudinal fit from the same projected wheel observations."""
    stage = folder / "evaluation"
    stage.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(OBJECTS / "car/rim.csv", stage / "rim.csv")
    env = dict(os.environ, OPENR2S_CAR_DIR=str(folder.resolve()))
    for job in (["identify", "simulate"] if simulate else ["identify"]):
        cmd = [sys.executable, "-B", str(OBJECTS / f"car/{job}.py")]
        with (stage / f"{job}.log").open("w") as log:
            subprocess.run(cmd, env=env, stdout=log, check=True)
    with (stage / "metrics_per_clip.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fits(folder):
    """Fit the packaged sparse measurements; no robot, raw recordings or GPU."""
    results = {"OBJ01": fit_car(folder / "delivery/objects/OBJ01/v04")}
    env = dict(os.environ, OPENR2S_WORK=str(folder), PYTHONDONTWRITEBYTECODE="1")
    env.pop("V6_RUN", None)
    for i, jobs in [(2, ["liquid"]), (3, ["response","mode"]), (4, ["response","mode"])]:
        for module in jobs:
            cmd = [sys.executable, "-B", str(OBJECTS/f"shared/{module}.py"), str(i)]
            with (folder/f"{i}-{module}.log").open("w") as stream:
                subprocess.run(cmd, env=env, stdout=stream, check=True)
        stage = folder/f"delivery/objects/OBJ0{i}/v01"
        with (stage/"evaluation/metrics_per_clip.csv").open(encoding="utf-8-sig") as f:
            results[f"OBJ0{i}"] = list(csv.DictReader(f))
        if i == 2:
            from rsi_fluid.model import Case
            from rsi_fluid.pipeline import describe
            case = Case(stage/"simulation/flip/case.json")
            n,d = case.resolution("fit")
            water = case.vessel.seeds(n,d)
            np.savez(folder/"seed.npz", p=water, d=d)
            results["water"] = describe(case, "fit", case.ids)
    save(folder/"summary.json", results)
    return results


def piper(folder, car, fits_dir=None):
    verify(car)
    base = os.getenv("OPENR2S_PIPER")
    if not base or not (Path(base)/"piper_description_v100.urdf").is_file():
        raise ValueError("Point OPENR2S_PIPER at the directory containing piper_description_v100.urdf")
    cmd = [sys.executable, "-B", str(OBJECTS/"manipulation/reach.py"), str(folder), str(car)]
    if fits_dir is not None:
        verify(fits_dir)
        if read(car / "evaluation/best_params.json") != read(fits_dir / "delivery/objects/OBJ01/v04/evaluation/best_params.json"):
            raise ValueError("Car and fits runs disagree. Recompute both in the same environment.")
        cmd.append(str(fits_dir))
    subprocess.run(cmd, check=True)
    return read(folder/"kinematics.json")


def semantic(folder, source):
    cfg = read(source)
    if not isinstance(cfg.get("network"), bool):
        raise ValueError("Declare the network setting explicitly")
    dest = folder/"evidence"
    job = {"schema":"r2s/1", "op":"semantic_prepare",
           "args":{"source":str(source), "dest":str(dest)}}
    path = folder/"job.json"
    save(path, job)
    receipt = call(path)
    save(folder/"receipt.json", receipt)
    if receipt.get("status") != "ok":
        raise RuntimeError(receipt.get("reason", "Semantic preparation failed"))
    return read(dest/"plan.json")
