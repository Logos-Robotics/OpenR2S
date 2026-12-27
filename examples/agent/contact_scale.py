"""Host-registered geometry tool. No future measurements."""

import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

request = json.loads(Path("input.json").read_text())
scene = Path(request["scene"])
meta = json.loads((scene / "scene.json").read_text())
if meta["units"] != "SI" or meta["qc"] != "ok":
    raise ValueError("Uncalibrated scene")
with np.load(scene / "initial.npz", allow_pickle=False) as f:
    x = f["x"]
distance = cKDTree(x).query(x, k=2)[0][:, 1]
spacing = float(np.median(distance))
factor = float(request.get("factor", 2.5))
if not 0 < spacing < 1 or not 0.1 <= factor <= 10:
    raise ValueError("Invalid contact scale")
radius = float(np.clip(factor * spacing, 0.003, 0.09))
Path("result.json").write_text(json.dumps(dict(radius=radius, spacing_m=spacing)))
