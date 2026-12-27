"""Hand a final point cloud to a generic geometry algorithm."""

import json
from pathlib import Path
import numpy as np

request = json.loads(Path("input.json").read_text())
with np.load(request["track"], allow_pickle=False) as data:
    points = data["xyz"][-1]
if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
    raise ValueError("Invalid track")
np.save("output/points.npy", points, allow_pickle=False)
Path("result.json").write_text(json.dumps(dict(cloud="points.npy")))
