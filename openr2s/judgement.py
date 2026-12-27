"""Re-score two development predictions under one evaluator, including across solver revisions."""

import statistics
from pathlib import Path
import numpy as np
from .io import read, sha256_file, verify


def trajectory(x, y, hz=None, floor=None):
    x, y = (np.asarray(z, dtype=np.float64) for z in (x, y))
    if (
        x.shape != y.shape
        or x.ndim != 3
        or x.shape[-1] != 3
        or len(x) < 2
        or not x.shape[1]
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.allclose(x[0], y[0], rtol=0, atol=1e-6)
    ):
        raise ValueError("Require finite matching xyz tracks with a shared initial state")

    def norm(a):
        return np.linalg.norm(a, axis=-1)

    delta = (x - y) * 1000
    err = delta[1:]
    center = err.mean(1, keepdims=True)
    point = norm(err)
    movement = 1000 * norm(y[1:] - y[0]).mean()
    out = dict(
        epe_mm=point.mean(),
        center_mm=norm(center).mean(),
        centered_mm=norm(err - center).mean(),
        p95_mm=np.percentile(point, 95),
        final_mm=point[-1].mean(),
        step_mm=norm(np.diff(delta, axis=0)).mean(),
        static_mm=movement,
    )
    if hz is not None:
        if not np.isfinite(hz) or hz <= 0:
            raise ValueError("Invalid sample frequency")
        out["velocity_mm_s"] = hz * out["step_mm"]
    if floor is not None:
        if not np.isfinite(floor):
            raise ValueError("Invalid support plane")
        # Do not penalize a pre-existing floor offset in the measured point cloud.
        out["excess_floor_mm"] = (
            1000 * np.maximum(0, np.minimum(floor, y[1:, :, 2]) - x[1:, :, 2]).max()
        )
    if not all(np.isfinite(v) for v in out.values()):
        raise ValueError("Nonfinite metric")
    return {k: float(v) for k, v in out.items()}


# Absolute tolerances in the units of each metric. Relative tolerances are fractions.
LIMITS = {
    "epe_mm": (0.50, 0.10),
    "centered_mm": (0.50, 0.10),
    "center_mm": (0.50, 0.10),
    "p95_mm": (1.0, 0.10),
    "final_mm": (1.0, 0.15),
    "step_mm": (0.15, 0.15),
    "excess_floor_mm": (0.5, 0.10),
}


def decide(pairs):
    if not pairs:
        raise ValueError("No validation events")
    mean = lambda role, k: statistics.mean(row[role][k] for row in pairs.values())
    reasons = []
    for key, row in pairs.items():
        old, new = row["parent"], row["candidate"]
        for k, (absolute, relative) in LIMITS.items():
            if not (0 <= old[k] < float("inf") and 0 <= new[k] < float("inf")):
                raise ValueError("Invalid loss")
            if new[k] - old[k] > max(absolute, old[k] * relative):
                reasons.append(f"{key}: regression in {k}")
    means = {
        role: {k: mean(role, k) for k in next(iter(pairs.values()))[role]}
        for role in ("parent", "candidate")
    }
    a, b = means["parent"], means["candidate"]
    gain = a["epe_mm"] - b["epe_mm"]
    if gain < max(0.05, 0.01 * a["epe_mm"]):
        reasons.append("Mean EPE gain below 0.05 mm or 1 percent")
    if b["epe_mm"] >= b["static_mm"]:
        reasons.append("Does not beat stationary prediction on average")
    return dict(
        recommendation="retain" if reasons else "promote",
        reasons=reasons,
        mean=means,
        gain_mm=gain,
        validation=pairs,
        limits=LIMITS,
    )


def judge(baseline, candidate, cases, node="predict"):
    from .lab import inputs, fingerprints, verify_round, guard
    from .executor import ID

    if not ID.fullmatch(node):
        raise ValueError("Invalid prediction node")
    table = inputs(cases, read(cases), False)
    hashes = fingerprints(table)
    guard(hashes)
    roots = {"parent": baseline, "candidate": candidate}
    for p in roots.values():
        r = verify_round(p)
        if (
            r["phase"] != "development"
            or read(p / "cases.json") != hashes
            or set(r["scores"]) != set(table)
        ):
            raise ValueError("Require matched, complete development cases")
    result = {}
    events = set()
    for key, (phase, assets, targets) in table.items():
        scene = assets["scene"]
        meta = read(scene / "scene.json")
        if (
            meta["schema"] != "openr2s.interaction/1"
            or meta["event"] in events
            or meta["qc"] != "ok"
        ):
            raise ValueError("Duplicate event or invalid physical scene")
        events.add(meta["event"])
        if phase != "validation":
            continue
        if meta["split"] != "B1":
            raise ValueError("Only B1 validation may guide selection")
        row = result[key] = {}
        with np.load(targets["observed"], allow_pickle=False) as ref, np.load(
            scene / "initial.npz", allow_pickle=False
        ) as initial:
            if str(ref["scene"]) != hashes[key]["assets"]["scene"] or not np.allclose(
                ref["xyz"][0], initial["x"], atol=1e-6, rtol=0
            ):
                raise ValueError("Wrong reference scene")
            for role, root in roots.items():
                folder = root / "cases" / key / node / "output"
                verify(folder)
                req = read(folder / "request.json")
                if (
                    req["scene_sha256"] != str(ref["scene"])
                    or req["event"] != meta["event"]
                    or req["split"] != "B1"
                ):
                    raise ValueError("Prediction provenance mismatch")
                with np.load(folder / "prediction.npz", allow_pickle=False) as pred:
                    if any(
                        not np.array_equal(f[k], ref[k])
                        for f in (pred, initial)
                        for k in ("frames", "ids")
                    ):
                        raise ValueError("Frame or point identity mismatch")
                    row[role] = trajectory(pred["xyz"], ref["xyz"], meta["hz"], meta["floor"])
    return dict(
        **decide(result),
        evaluator=sha256_file(Path(__file__)),
        runs={k: sha256_file(p / "manifest.json") for k, p in roots.items()},
    )
