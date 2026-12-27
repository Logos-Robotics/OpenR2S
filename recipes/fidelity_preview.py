"""V6 native preview using the same shark geometry and pose samples as Cycles."""
from pathlib import Path
import json
import sys

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "objects/manipulation"))
from raster import draw

root = Path(sys.argv[1])
job = json.loads((root / "job.json").read_text())
parts = json.loads((root / "parts.json").read_text())
transform = np.diag([1., -1., -1., 1.])
transform[2, 3] = 220.
# Shark parts have no atlas-sampled materials.
atlas = np.zeros(3, dtype="uint8")
with np.load(root / "mesh.npz") as arrays:
    models = [(arrays[f"{i}p"], arrays[f"{i}f"], kind, rgb)
              for i, (kind, rgb) in enumerate(parts)]
for frame, key, (k, w) in zip(job["frames"], job["cameras"], job["weights"], strict=True):
    groups = []
    for states, faces, kind, rgb in models:
        points = states[k] * (1-w) + states[k+1] * w
        a, b, c = points[faces].transpose(1, 0, 2)
        normal = np.cross(b-a, c-a)
        v = np.zeros((len(points), 8), dtype="f")
        v[:, :3] = points
        for axis in range(3):
            v[:, 3+axis] = np.bincount(faces.ravel(), np.repeat(normal[:, axis], 3),
                                       minlength=len(points))
        v[:, 3:6] /= np.maximum(np.linalg.norm(v[:, 3:6], axis=1, keepdims=True), 1e-8)
        groups.append((v, faces, rgb, kind, transform))
    img = draw(groups, key, *job["size"], 4, 1.32, atlas)
    if not cv.imwrite(str(root / f"{frame:04d}.png"), img[:, :, ::-1]):
        raise IOError("Could not write preview")
(root / "engine.json").write_text(json.dumps(dict(engine="V6 raster", fibres=0, device="CPU")))
