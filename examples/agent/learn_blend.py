"""Fit the bounded least-squares coefficient for two aligned prediction streams."""
from pathlib import Path
import json
import numpy as np

data=json.loads(Path("input.json").read_text())
runs=[]
for tag in ["first","second"]:
    folder=Path(data[tag])
    req=json.loads((folder/"request.json").read_text())
    if req["split"]!="A":raise ValueError("Use fit events only")
    with np.load(folder/"prediction.npz",allow_pickle=False) as f:
        runs.append((req["scene_sha256"],f["frames"],f["ids"],f["xyz"]))
with np.load(data["target"],allow_pickle=False) as f:
    for scene,frames,ids,y in runs:
        if scene!=str(f["scene"]) or not np.array_equal(frames,f["frames"]) or not np.array_equal(ids,f["ids"]) or y.shape!=f['xyz'].shape:
            raise ValueError("Incompatible samples")
    residual=(f["xyz"]-runs[0][-1])[1:]
delta=(runs[1][-1]-runs[0][-1])[1:]
norm=float((delta*delta).sum())
if not norm>1.e-12:raise ValueError("Indistinguishable predictions")
w=float(np.clip((delta*residual).sum()/norm,.05,.95))
Path("result.json").write_text(json.dumps({"weight":w,"scene":scene},allow_nan=False))
