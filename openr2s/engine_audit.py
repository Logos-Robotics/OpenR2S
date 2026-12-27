"""One native capability test per registered backend. An export is not a solver."""

from .engines import TASKS
from .physical_scene import load
from .executor import Artifact
from .executor import run
from .io import save, seal
import argparse
from pathlib import Path


def audit(out, scene=None):
    out.mkdir(parents=True, exist_ok=False)
    extra = {"sapien": dict(task="pinch"), "taichi": dict(task="mpm"), "mujoco": dict(task="cloth")}
    plan = []
    assets = {}
    if scene is not None:
        m, _ = load(scene)
        task = "driven_" + m["body"]
        assets["scene"] = Artifact(str(scene.resolve()))
        plan.append(dict(id="route", op="sim_route", inputs=dict(needs=[task], device="2")))
        extra["rsi"] = dict(task=task, scene={"$data": "scene"}, route={"$ref": "route/dest"})
    for name, tasks in TASKS.items():
        device = {"rsi": "2", "newton": "2", "warp": "3", "taichi": "2", "isaac": "3"}.get(
            name, "cpu"
        )
        plan.append(
            dict(
                id=name,
                op="sim_" + name,
                inputs=dict(device=device, **extra.get(name, dict(task=tasks[0]))),
            )
        )
    save(out / "plan.json", plan)
    rows = run(plan, out / "probes", assets)
    matrix = {}
    for node in plan:
        k = node["id"]
        if k == "route":
            continue
        row = rows[k]
        matrix[k] = dict(
            state=row["state"],
            inputs=node["inputs"],
            supported=list(TASKS[k]),
            scope="export" if k == "usd" else "test",
            missing=row.get("missing", []),
            reason=row.get("reason", ""),
            metrics=row.get("value", {}).get("metrics", {}),
        )
    save(out / "matrix.json", matrix)
    seal(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--scene", type=Path, help="Provide a sealed initial scene for the in-house solver"
    )
    args = parser.parse_args()
    audit(args.out.resolve(), args.scene)
