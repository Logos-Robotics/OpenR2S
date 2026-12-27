"""High-fidelity graph operations. Only host-registered handles may supply paths."""
import subprocess
from pathlib import Path
from .io import seal, save, sha256_file

REQUIRED = {
    "shark_mesh": (),
    "shark_support": ("source","device"),
    "plush_fem": ("mesh", "original", "device"),
    "fidelity_render": ("source", "obj", "frames"),
    "fidelity_compare": ("baseline", "candidate", "reference"),
    "fidelity_trial": ("baseline", "reference", "source", "obj", "frames"),
}

FILES = {"mesh", "original", "source", "baseline", "candidate", "reference", "old_cache", "new_cache"}


def perform(op, folder, inputs, outputs, assets):
    from .executor import Artifact, resolve
    from .fem import rebuild
    from .fidelity import render, compare
    missing = [k for k in REQUIRED[op] if inputs.get(k) is None]
    for k in FILES.intersection(inputs):
        x = inputs[k]
        if isinstance(x, dict) and "$data" in x and x["$data"] not in assets:
            missing.append(k)
    if missing:
        return dict(state="missing_inputs", missing=sorted(set(missing)))
    data = resolve(inputs, outputs, assets)
    for key in FILES.intersection(data):
        if not isinstance(data[key], Artifact):
            raise ValueError(key + " requires registered data or an upstream artifact")
        data[key] = Path(data[key]).resolve(strict=True)
    dest = folder / "output"
    dest.mkdir()
    selected = dest
    if op == "plush_fem":
        result = rebuild(dest, **data)
    elif op in ("shark_mesh","shark_support"):
        from .shark import build, settle
        result = (build if op=="shark_mesh" else settle)(dest, **data)
    elif op == "fidelity_render":
        result = render(dest, **data)
    else:
        args = {k: data.pop(k) for k in ("baseline", "reference", "old_cache", "new_cache")
                if k in data}
        if op == "fidelity_trial":
            candidate = folder / "trial"
            candidate.mkdir()
            try:
                render(candidate, **data)
                seal(candidate)
            except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
                save(folder / "failure.json", {"error": str(exc)})
        else:
            candidate = data.pop("candidate")
            if data:
                raise ValueError("Unrecognized comparison arguments")
        result = compare(dest, candidate=candidate, **args)
        selected = dest / "selected"
    seal(dest)
    manifest = sha256_file(dest / "manifest.json")
    save(folder / "receipt.json", dict(op=op, manifest=manifest, selected=result.get("selected")))
    value = dict(dest=Artifact(dest), selected_dir=Artifact(selected), result=result)
    if op == "plush_fem":
        value["cache_dir"] = Artifact(dest / "final")
    if op=="shark_support" and (dest/"frames/settled.blend").exists():
        value["scene"] = Artifact(dest/"frames/settled.blend")
    return dict(state="executed", value=value, receipt=sha256_file(folder / "receipt.json"))
