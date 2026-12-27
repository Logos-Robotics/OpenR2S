from pathlib import Path
import json,hashlib
import numpy as np

def read(p):
    return Path(p).read_bytes()

def load(p):
    return json.loads(read(p))

def write(p,x):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2,
                            default=lambda a:a.tolist() if isinstance(a,np.ndarray) else a.item()),encoding="utf-8")

def digest(path):
    return hashlib.sha256(read(path)).hexdigest()

def hashes(root):
    return {str(p.relative_to(root)):digest(p) for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
