"""Check replay and novel tasks against a locally provided PiPER V100 URDF."""
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import paths
from kin import urdf
from common import dump

folder = Path(sys.argv[1]).resolve()
car = Path(sys.argv[2]).resolve()
rows = np.loadtxt(car / "trajectory.csv", delimiter=",", skiprows=1)
if rows.shape != (181, 17) or not np.isfinite(rows).all():
    raise ValueError("Expected the 181-sample incline rollout")
inputs = {1: (None, rows)}
replay = len(sys.argv) == 4


def table(path, n):
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    if a.ndim != 2 or len(a) != n or not np.isfinite(a).all():
        raise ValueError(f"Unexpected replay state in {path.name}")
    return a


if replay:
    objs = Path(sys.argv[3]).resolve() / "delivery/objects"
    roll = table(car / "evaluation/mujoco_state.csv", 1521)
    tilt = table(objs / "OBJ02/v01/simulation/flip/motion.csv", 151)
    if not np.allclose(roll[:, 0], np.arange(1521) / 1200) or not np.allclose(tilt[:, 1], np.arange(151) / 30):
        raise ValueError("Replay clock mismatch")
    inputs[1] = (roll[::40], rows)
    inputs[2] = tilt[:, 2:5]
    for i, frames in [(3, 16), (4, 22)]:
        states = table(objs / f"OBJ0{i}/v01/simulation/states.csv", frames)
        if not np.allclose(states[:, 1], np.arange(frames) / 30):
            raise ValueError("Recovery clock mismatch")
        inputs[i] = states[:, 2]

paths.load = inputs.__getitem__
paths.R = folder


def output(i):
    d = folder / f"task-{i}"
    d.mkdir(exist_ok=True)
    return d


paths.out = output
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tissue"))
import soft
soft.plan0 = paths.plan
report = {"robot_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(), "tasks": {}}
if replay:
    report["replay"] = {}
for i, label in enumerate(("ramp", "unscrew_pour", "interfold", "carry"), 1):
    for new in ([False, True] if replay else [True]):
        paths.plan = soft.plan if i == 3 and new else soft.plan0
        paths.bake(i, new)
        name = "new" if new else "same"
        meta = json.loads((output(i) / f"{name}_ik.json").read_text())
        if not all(arm["valid"] for arm in meta["arms"]):
            raise RuntimeError(f"Joint range or speed exceeded: {label} ({name})")
        err, rot = meta["max_fk_mm_and_rotation_matrix"]
        if not np.isfinite([err, rot]).all() or err > .01 or rot > 1e-5:
            raise RuntimeError(f"FK consistency failed: {label} ({name})")
        key = label if new else ("roll", "invert", "press", "bend")[i-1]
        report["tasks" if new else "replay"][key] = dict(
            frames=meta["n"], arms=len(meta["arms"]), max_fk_mm=err, max_rotation_matrix_error=rot)
dump(folder / "kinematics.json", report)
