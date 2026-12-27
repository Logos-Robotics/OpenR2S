"""Interpolate the contribution of the second solver between two fitted scales."""
import json
from pathlib import Path

p=json.loads(Path("input.json").read_text())
(a,x),(b,y)=sorted(p["anchors"])
if not 0<a<b or not (0<x<1 and 0<y<1):raise ValueError("Invalid fit")
t=min(1.,max(0.,(p["spacing"]-a)/(b-a)))
w=x+(y-x)*t
Path("result.json").write_text(json.dumps({"weights":[1-w,w]},allow_nan=False))
