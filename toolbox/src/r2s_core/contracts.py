"""Shared contracts. Physical states use SI. Observation space is defined per study."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

VERSION = "r2s/1"
IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,64}")
SHA = re.compile(r"[0-9a-f]{64}")
TRAIN = tuple("R%02d" % i for i in range(1, 6))
DEV = tuple("V%02d" % i for i in range(1, 6))
HORIZONS = (15, 30, 60)
FIELDS = ["x_L", "y_L", "yaw_rad", "maxdef_L", "pad_contact"]
METHODS = ("still", "cv", "seven", "ridge", "brake", "turn")
COLUMNS = "s cx cy cz yaw pitch topx topy topz dent squeeze maxdef pad0_N pad1_N board_N".split()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def encode(obj):
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(type(value).__name__)

    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      default=convert, indent=2).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(file):
    return sha(Path(file).read_bytes())


def read(file):
    def reject(value):
        raise ValueError("non-finite JSON: " + value)
    return json.loads(Path(file).read_bytes(), parse_constant=reject)


def save(file, obj):
    data = encode(obj)
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("xb") as f:
        f.write(data)
    return sha(data)


def fields(obj, required, optional=()):
    need(isinstance(obj, dict), "expected JSON object")
    missing = set(required) - obj.keys()
    extra = obj.keys() - set(required) - set(optional)
    need(not missing and not extra, f"missing {sorted(missing)}, unknown {sorted(extra)}")


def filemap(folder):
    root = Path(folder)
    need(root.is_dir(), "missing folder")
    result = {}
    for file in sorted(root.rglob("*")):
        need(not file.is_symlink(), "links not allowed in a frozen run")
        if file.is_file():
            result[file.relative_to(root).as_posix()] = digest(file)
    return result


def seal(folder, meta):
    folder = Path(folder)
    return save(folder / "lock.json", dict(schema=VERSION, files=filemap(folder), meta=meta))


def verify(folder, anchor):
    folder = Path(folder)
    files = filemap(folder)
    need(SHA.fullmatch(anchor) and files.pop("lock.json", None) == anchor, "wrong freeze anchor")
    obj = read(folder / "lock.json")
    need(obj["schema"] == VERSION and obj["files"] == files, "frozen files changed")
    return obj["meta"]


def checked(root, names):
    """Verify the subset being consumed from an existing solver run."""
    root = Path(root)
    seal_file = root / "seal.json"
    manifest = read(seal_file)["files"]
    for name in names:
        need(name in manifest and Path(name).name == name and
             digest(root / name) == manifest[name], "changed solver file " + name)
    return digest(seal_file)


def valid_steps(c, hz, trace):
    need(hz in (480, 960, 1920, 3840) and c.ndim == 2 and c.shape[1] == 11 and len(c) > 1,
         "missing FEM steps")
    need(trace.shape == (1 + (len(c) - 1) // (hz // 120), 15) and
         np.isfinite(trace).all() and np.isfinite(c).all() and
         np.allclose(trace[:, 0], np.arange(len(trace)) / 120), "invalid FEM trajectory")
    return bool(c[1:, 0].min() > 0 and c[:, 1].min() > -1e-4 and c[:, 2:4].max() < 1e-3)


def source_hashes():
    base = Path(__file__).resolve().parents[1]
    files = list((base / "r2s_core").glob("*.py"))
    files += [f for f in (base / "r2s_lab").glob("*") if f.suffix in (".py",".json")]
    files += [base / s for s in ("wide/forecast.py", "wide/robot.py", "ego2sim/robot.py",
                                  "adaptive/forecast.py", "softlab/mesh.py")]
    return {p.relative_to(base).as_posix(): digest(p) for p in files if p.exists()}
