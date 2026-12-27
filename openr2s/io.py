"""Small, explicit artifact contracts shared by CLI and graph execution."""
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                               default=lambda v: v.tolist()) + "\n", encoding="utf-8")
    temp.replace(path)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seal(folder):
    table = {p.relative_to(folder).as_posix(): sha256_file(p)
             for p in sorted(folder.rglob("*")) if p.is_file() and p != folder/"manifest.json"}
    save(folder/"manifest.json", {"sha256": table})


def verify(folder):
    expected = read(folder/"manifest.json")["sha256"]
    actual = {p.relative_to(folder).as_posix(): sha256_file(p)
              for p in folder.rglob("*") if p.is_file() and p != folder/"manifest.json"}
    if not expected or actual != expected:
        raise ValueError("Missing, changed or unexpected run files")
    return len(actual)
