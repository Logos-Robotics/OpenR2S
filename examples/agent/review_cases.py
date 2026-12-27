"""Prepare one object's fit, validation and regression splits from verified Deform360 inputs."""

from pathlib import Path
import argparse
from openr2s.deform360 import build, observation
from openr2s.io import read, save
from openr2s.registry import NAME


def prepare(data, obj, body, out):
    if not NAME.fullmatch("obj_" + obj.replace("-", "_")):
        raise ValueError("Invalid object ID")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for e in (0, 5, 6, 7, 8, 9):
        scene = out / "inputs" / str(e)
        scene.parent.mkdir(exist_ok=True)
        target = out / "targets" / str(e) / "observations.npz"
        target.parent.mkdir(parents=True)
        build(data, scene, obj, body, e)
        meta = read(scene / "scene.json")
        if meta["qc"] != "ok":
            raise ValueError(f"Unusable event {e}: {meta['qc']}")
        observation(data, scene, target)
        rows.append(
            dict(
                id="obj" + obj.split("-")[0] + "_" + str(e),
                split={"A": "fit", "B1": "validation", "B2": "test"}[meta["split"]],
                assets=dict(scene=str(scene)),
                targets=dict(observed=str(target)),
            )
        )
    save(out / "dev.json", rows[:3])
    save(out / "test.json", rows[3:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("obj")
    ap.add_argument("body", choices=("solid", "strand"))
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    prepare(a.data, a.obj, a.body, a.out)
