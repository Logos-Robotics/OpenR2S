"""Physical scene contracts. Parameters are SI, with Z up."""

import numpy as np

SPECIAL = {
    "pinch": {"hz": 240, "steps": 240, "mass": 0.1, "gap": 0.0499, "lift": 0.1, "friction": 1.0},
    "impact": {
        "hz": 2000,
        "steps": 300,
        "gap": 0.008,
        "density": 350.0,
        "young_pa": 40000.0,
        "poisson": 0.3,
        "stiffness": 20000.0,
        "damping": 20.0,
        "mass": 0.08,
    },
    "channel": {"hz": 120, "steps": 180, "length": 1.0, "left_depth": 0.08, "right_depth": 0.025},
    "hinge": {"hz": 240, "steps": 240, "mass": 1.0, "max_effort": 10.0, "resistance": 0.0},
    "drawer": {"hz": 240, "steps": 240, "mass": 1.0, "max_effort": 10.0, "resistance": 0.0},
    "fem": {
        "hz": 240,
        "steps": 60,
        "young_pa": 250000.0,
        "density": 500.0,
        "poisson": 0.3,
        "clamp_fraction": 0.05,
    },
    "rod": {
        "hz": 120,
        "steps": 48,
        "length": 0.3,
        "radius": 0.005,
        "density": 900.0,
        "young_pa": 500000.0,
    },
    "cloth": {"hz": 480, "steps": 240, "mass": 0.04},
    "disks": {
        "hz": 240,
        "steps": 240,
        "mass": 0.2,
        "radius": 0.03,
        "restitution": 0.8,
        "offset": 0.0,
        "vx": 0.5,
    },
    "grains": {
        "hz": 240,
        "steps": 240,
        "density": 1200.0,
        "radius": 0.012,
        "height": 0.12,
        "friction": 0.5,
    },
}
BOUNDS = {
    "gap": (0.0, 0.09),
    "lift": (0.03, 0.2),
    "stiffness": (100.0, 50000.0),
    "damping": (0.0, 50.0),
    "left_depth": (0.005, 0.2),
    "right_depth": (0.005, 0.2),
    "young_pa": (100, 1e8),
    "density": (1, 30000),
    "poisson": (0, 0.48),
    "clamp_fraction": (0.001, 0.4),
    "length": (0.08, 1.0),
    "radius": (0.002, 0.06),
    "mass": (0.005, 50.0),
    "max_effort": (0.01, 100.0),
    "resistance": (0, 10.0),
    "friction": (0, 2.0),
    "height": (0.01, 0.5),
    "offset": (-0.2, 0.2),
    "vx": (0.01, 2.0),
    "restitution": (0, 1.0),
}


def prepare(c, params, dest):
    from .engines import particles

    task = c["task"]
    if task == "fem" and "mesh" in params:
        c["mesh_sha256"], rho = particles(params.pop("mesh"), dest)
        params.setdefault("density", rho)
    drive = params.pop("drive", None) if task in ("hinge", "drawer") else None
    if set(params) - SPECIAL[task].keys():
        raise ValueError("Unknown inputs for " + task)
    c.update(SPECIAL[task])
    c.update(params)
    c["gravity"] = 0.0 if task == "disks" else 9.81
    if (
        type(c["hz"]) != int
        or type(c["steps"]) != int
        or not 60 <= c["hz"] <= 2000
        or not 2 <= c["steps"] <= min(c["hz"] * 5, 1200)
    ):
        raise ValueError("Expected 60-2000 Hz and 2-1200 steps over at most 5 s")
    for key in BOUNDS.keys() & c.keys():
        a, b = BOUNDS[key]
        if type(c[key]) not in (int, float) or not a <= c[key] <= b:
            raise ValueError(f"Expected {key} in [{a},{b}]")
        c[key] = float(c[key])
    if task in ("hinge", "drawer"):
        bound = 1.4 if task == "hinge" else 0.25
        if (
            not isinstance(drive, list)
            or not 2 <= len(drive) <= 1201
            or any(
                not isinstance(row, list)
                or len(row) != 2
                or any(type(v) not in (float, int) or not -10 <= v <= 10 for v in row)
                for row in drive
            )
        ):
            raise ValueError("Supply [time_s, joint_target] pairs")
        t, q = np.array(drive).T
        if (
            t[0] != 0
            or t[-1] > c["steps"] / c["hz"]
            or np.any(np.diff(t) <= 0)
            or abs(q).max() > bound
        ):
            raise ValueError("Invalid joint target times or range")
        c["drive"] = drive
    if task in ("hinge", "drawer") and c["resistance"] > 0:
        inertia = c["mass"] * (0.030075 if task == "hinge" else 1.0)
        if c["resistance"] / inertia + 40 >= c["hz"]:
            raise ValueError("Increase joint sampling rate for this resistance")
    if task == "impact" and (
        c["hz"] < 1000
        or c["mass"] < 0.02
        or c["gap"] > 0.03
        or (c["stiffness"] / c["hz"] + c["damping"]) / (c["mass"] * c["hz"]) > 1
    ):
        raise ValueError("Use smaller contact steps, lower stiffness or greater plate mass")
    if task == "pinch" and (not 0.048 <= c["gap"] <= 0.09 or c["steps"] < c["hz"] * 0.5):
        raise ValueError("Use a 48-90 mm opening and at least 0.5 s")
    if task == "channel" and max(c["left_depth"], c["right_depth"]) > 0.15 * c["length"]:
        raise ValueError("Channel requires shallow water")
    if task == "rod" and c["radius"] * 10 > c["length"]:
        raise ValueError("Rod aspect ratio too low")
    if task == "grains" and c["height"] < c["radius"]:
        raise ValueError("Grains intersect the floor")
    if task == "disks" and c["vx"] / (4 * c["hz"]) > c["radius"] * 0.5:
        raise ValueError("Increase sampling rate to resolve collisions")
    return c


def check_outputs(c, dest, info):
    if c["task"] in ("hinge", "drawer"):
        poses = np.load(dest / "poses.npy", allow_pickle=False)
        if poses.shape != (c["steps"] + 1, 4, 4) or not np.isfinite(poses).all():
            raise ValueError("Invalid joint transforms")
        if not (dest / "joint.csv").is_file():
            raise ValueError("Missing joint history")
    if c["task"] in ("fem", "rod", "cloth", "grains", "impact"):
        with np.load(dest / "snapshots.npz", allow_pickle=False) as f:
            q = f["xyz"]
            if q.ndim != 3 or q.shape[0] != 3 or q.shape[2] != 3 or not np.isfinite(q).all():
                raise ValueError("Invalid deformation samples")
        if c["task"] == "fem" and not info["min_J"] > 0:
            raise ValueError("Invalid FEM determinant")
    if c.get("capture"):
        for name, shape in (("rgb", (120, 160, 3)), ("depth", (120, 160)), ("mask", (120, 160))):
            a = np.load(dest / (name + ".npy"), allow_pickle=False)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError("Invalid virtual camera frame")
