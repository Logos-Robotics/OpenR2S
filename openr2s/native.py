"""Run the bundled toolbox as a subprocess of the current Python interpreter."""
import os
import subprocess
import sys
import json
from pathlib import Path

TOOLBOX = Path(__file__).resolve().parents[1] / "toolbox"
OPS = json.loads((TOOLBOX / "docs/toolbox_capabilities.json").read_text())["operations"]


def call(job):
    env = os.environ.copy()
    env.update(PYTHONPATH=os.pathsep.join(str(TOOLBOX/p) for p in ("src", "tools")),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
               PYTHONNOUSERSITE="1")
    proc = subprocess.run([sys.executable, "-B", "-m", "rigid_toolbox", str(job.resolve())],
                          env=env, cwd=job.parent, capture_output=True, text=True, timeout=240)
    try:
        return json.loads(proc.stdout)
    except ValueError as exc:
        raise RuntimeError(proc.stderr[-1000:] or proc.stdout[-1000:]) from exc
