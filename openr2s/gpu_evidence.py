"""Independent, read-only verification of a GPU study's saved trajectories and scores."""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from .io import read, verify, sha256_file
from .gpu_study import choose


def check(root, trial):
    verify(root)
    files = verify(trial)
    lock = read(trial / "frozen.json")
    report = read(trial / "report.json")
    proposal = read(trial / "proposal.json")
    if any(
        x != sha256_file(path)
        for x, path in [
            (lock["source"], root / "manifest.json"),
            (lock["development"], trial / "development.json"),
            (lock["route"], trial / "routing/route/output/manifest.json"),
            (lock["proposal"], trial / "proposal.json"),
            (report["frozen"], trial / "frozen.json"),
        ]
    ):
        raise ValueError("Inconsistent study digests")
    devices = Counter()
    calls = Counter()
    scores = 0
    mixes = 0
    rows = read(trial / "development.json")
    test = read(trial / "test.json")
    for obj, choice in lock["choices"].items():
        dev = rows[obj]
        if (
            choose(
                [v for i, v in dev.items() if int(i) < 5],
                [v for i, v in dev.items() if int(i) >= 5],
            )
            != choice
        ):
            raise ValueError("Inconsistent validation choice")
        if set(test[obj]) != {"7", "8", "9"}:
            raise ValueError("Incomplete test")
        for e, values in {**dev, **test[obj]}.items():
            label = "A" if int(e) < 5 else "B1" if int(e) < 7 else "B2"
            case = trial / label / obj / e
            prev = root / "study" / label / obj / e
            scene = root / "inputs" / obj / e
            with np.load(prev / "observations.npz") as f:
                truth, ids, frames = f["xyz"], f["ids"], f["frames"]
            sources = {}
            for name, spec in proposal["candidates"].items():
                path = case / name / "solve/output"
                req = read(path / "request.json")
                info = read(path / "metrics.json")
                device = info["physical_device"]
                rod = (
                    spec["engine"] == "rsi"
                    and req["action"] == "push"
                    and req["body"] == "strand"
                    and req["profile"]["push"] == "rod"
                )
                if (
                    device != ("cpu" if rod else spec["device"])
                    or req["engine"] != spec["engine"]
                    or info["engine"] != spec["engine"]
                ):
                    raise ValueError("Device or engine changed")
                if (
                    req["worker_sha256"] != lock["code"]["gpu_drive.py"]
                    or req["route_sha256"] != lock["route"]
                    or any(lock["code"][m + ".py"] != h for m, h in req["modules"].items())
                    or any(
                        req["profile"][k] != v
                        for k, v in {
                            **spec.get("params", {}),
                            **spec.get("per_object", {}).get(obj, {}),
                        }.items()
                    )
                ):
                    raise ValueError("Configuration changed")
                devices[device] += 1
                calls[req["engine"]] += 1
                sources[name] = path
            for i, tag in enumerate(lock["cpu"][obj]):
                sources["cpu" + str(i)] = prev / tag / "simulation/solve/output"
            raw = {}
            for name, path in sources.items():
                if read(path / "request.json")["scene_sha256"] != sha256_file(
                    scene / "manifest.json"
                ):
                    raise ValueError("Unmatched scene")
                with np.load(path / "prediction.npz") as f:
                    if (
                        not np.array_equal(ids, f["ids"])
                        or not np.array_equal(frames, f["frames"])
                        or not np.allclose(f["xyz"][0], truth[0], atol=1e-6)
                    ):
                        raise ValueError("Mismatched geometry or time")
                    raw[name] = f["xyz"]
            for name in list(sources):
                if name == "parent":
                    continue
                for i, w in enumerate(proposal["weights"]):
                    k = "mix" + str(i) + "x" + name
                    with np.load(case / "analysis" / k / "output/prediction.npz") as f:
                        if not np.allclose(
                            f["xyz"], (1 - w) * raw["parent"] + w * raw[name], atol=1e-7
                        ):
                            raise ValueError("Invalid ensemble")
                        raw[k] = f["xyz"]
                    mixes += 1
            if set(raw) != set(values):
                raise ValueError("Incomplete results")
            for name, x in raw.items():
                err = float(np.linalg.norm((x - truth)[1:], axis=-1).mean() * 1000)
                if abs(err - values[name]) > 1e-6 or not np.isfinite(err):
                    raise ValueError("Score mismatch")
                scores += 1
        row = report["objects"][obj]
        means = {n: float(np.mean([s[n] for s in test[obj].values()])) for n in test[obj]["7"]}
        if (
            row["selected"] != choice["selected"]
            or row["controls_mm"] != means
            or means[row["selected"]] != row["test_mm"]
            or means["parent"] != row["parent_mm"]
        ):
            raise ValueError("Report mismatch")
    for k in ("test_mm", "parent_mm"):
        if float(np.mean([v[k] for v in report["objects"].values()])) != report["macro"][k]:
            raise ValueError("Macro average mismatch")
    return dict(
        files=files,
        devices=dict(devices),
        solves=dict(calls),
        blends=mixes,
        scores=scores,
        study=sha256_file(trial / "manifest.json"),
        report=report,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["prior", "study"]:
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    import json

    print(json.dumps(check(a.prior, a.study), indent=2))
