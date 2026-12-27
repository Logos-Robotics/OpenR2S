"""Route and verify matched renders without modifying inputs or prior results."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import time
from zipfile import BadZipFile

import cv2 as cv
import numpy as np

from .fem import check_animation, device_env
from .io import read, save, sha256_file, verify

RECIPES = Path(__file__).resolve().parents[1] / "recipes"
KNOTS = np.array([-.10, 0., .125, .25, .375, .50, .625, .75, .875, 1.])


def route(obj, purpose, renderer="auto"):
    if obj not in ("shark", "plush", "scene") or purpose not in ("preview", "final"):
        raise ValueError("Choose shark, plush or scene and preview or final")
    if renderer == "auto":
        renderer = "raster" if purpose == "preview" and obj == "shark" else "cycles"
    if renderer != "cycles" and not (renderer == "raster" and obj == "shark" and purpose == "preview"):
        raise ValueError("Native raster is a shark preview only. Final output requires Cycles")
    return renderer


def shark_pose(source, frames):
    verify(source)
    csv = source / "delivery/objects/OBJ04/v01/simulation/states.csv"
    rows = np.loadtxt(csv, delimiter=",", skiprows=1)
    if (rows.shape != (22, 5) or not np.isfinite(rows).all()
            or not np.array_equal(rows[:, 0], np.arange(120, 142))):
        raise ValueError("Expected the complete OBJ04 recovery fit")
    q = []
    for j in frames:
        t = np.clip((j / 30 - 1.15) / (2.38 - 1.15), 0., 1.)
        q.append(float(t**3 * (10 + t*(-15 + 6*t)) if j < 120 else rows[min(21, j-120), 2]))
    if min(q) < KNOTS[0] or max(q) > KNOTS[-1]:
        raise ValueError("State outside the fitted shape keys")
    weights = []
    for x in q:
        k = max(0, int(np.searchsorted(KNOTS, x))-1)
        weights.append([k, float((x-KNOTS[k])/(KNOTS[k+1]-KNOTS[k]))])
    cameras = [[-8 + 13*(j/160 - .46), 37, [0, 0, 170], 671*1.08] for j in frames]
    return dict(physics="single_mode", q=q, weights=weights, cameras=cameras,
                source=sha256_file(csv))


def prepare(obj, source, frames, purpose="final", renderer="auto", device="cpu",
            size=None, samples=12):
    renderer = route(obj, purpose, renderer)
    if not frames or any(type(j) is not int or j < 0 for j in frames) or frames != sorted(set(frames)):
        raise ValueError("Provide increasing, unique zero-based frame numbers")
    if type(samples) is not int or not 1 <= samples <= 4096 or (purpose == "final" and samples < 12):
        raise ValueError("Final renders require at least 12 samples")
    if device not in ("cpu", "2", "3") or (renderer == "raster" and device != "cpu"):
        raise ValueError("Raster runs on cpu. Cycles accepts cpu, 2 or 3")
    if size is None:
        size = [704, 544] if obj == "plush" else [1280, 820]
    if len(size) != 2 or any(type(x) is not int or x % 2 or not 64 <= x <= 8192 for x in size):
        raise ValueError("Use two even dimensions between 64 and 8192")
    job = dict(object=obj, renderer=renderer, purpose=purpose, frames=frames, device=device,
               size=size, samples=samples, python=sys.executable)
    blend = None
    if obj == "shark":
        if frames[-1] >= 160:
            raise ValueError("OBJ04 has frames 0..159")
        job.update(shark_pose(source, frames), fps=30)
    elif obj == "plush":
        if frames[-1] >= 245:
            raise ValueError("V2 has frames 0..244")
        job.update(check_animation(source), physics="genesis_fem_replay", fps=24)
        blend = source / "plush_fem.blend"
    else:
        if source.suffix.lower() != ".blend":
            raise ValueError("Supply a trusted, self-contained .blend")
        job.update(physics="provided_scene", source=sha256_file(source))
        blend = source
    return job, blend


def render(folder, source, **options):
    start = time.monotonic()
    job, blend = prepare(source=source, **options)
    exe = shutil.which(os.environ.get("OPENR2S_BLENDER", "blender"))
    if not exe:
        raise ValueError("Set OPENR2S_BLENDER to a Blender 4.5 executable")
    env = device_env(job["device"])
    save(folder / "job.json", {k:v for k,v in job.items() if k != "python"})
    with tempfile.TemporaryDirectory() as tmp, (folder / "render.log").open("x") as log:
        work = Path(tmp)
        save(work / "job.json", job)

        def call(cmd):
            subprocess.run(cmd, env=env, cwd=work, stdout=log, stderr=subprocess.STDOUT,
                           timeout=7200, check=True)

        cmd = [exe, "-b", "--factory-startup", "--disable-autoexec", "-t", "8"]
        if blend:
            cmd.append(str(blend.resolve()))
        call(cmd + ["--python-exit-code", "1", "-P", str(RECIPES / "fidelity_blender.py"),
                    "--", str(work)])
        if job["renderer"] == "raster":
            env["OPENR2S_BUILD"] = tmp
            call([os.getenv("CC", "cc"), "-O3", "-std=c11", "-shared", "-fPIC",
                  str(RECIPES / "objects/manipulation/draw.c"), "-lm", "-o", "draw.so"])
            call([sys.executable, "-B", str(RECIPES / "fidelity_preview.py"), str(work)])
        engine = read(work / "engine.json")
        if job["renderer"] == "cycles" and (engine["engine"] != "CYCLES"
                or engine["samples"] != job["samples"]
                or (job["object"] == "shark" and engine["fibres"] < 6)):
            raise ValueError("Incomplete production renderer")
        for frame in job["frames"]:
            path = work / f"{frame:04d}.png"
            image = cv.imread(str(path))
            if image is None or list(image.shape[1::-1]) != job["size"] or image.std() < 1:
                raise ValueError("Bad image at frame " + str(frame))
            shutil.copyfile(path, folder / path.name)
    result = dict(engine=engine, elapsed_s=time.monotonic()-start, frames=job["frames"],
                  purpose=job["purpose"], physics=job["physics"])
    save(folder / "result.json", result)
    return result


def check_cache(folder, digest):
    if sha256_file(folder / "seal.json") != digest:
        raise ValueError("Wrong physics cache for this animation")
    from .fem import CHECKS, digest_set
    digest_set(folder, read(folder / "seal.json")["files"],
               ["summary.json", *[k + ".npz" for k in CHECKS]])
    summary = read(folder / "summary.json")
    if any(summary["rows"][k]["passed"] is not True for k in CHECKS):
        raise ValueError("FEM responses or negative controls failed")
    return summary


def physics_delta(old, new, old_cache=None, new_cache=None):
    if old["physics"] != new["physics"]:
        raise ValueError("Different physics models require a new validation protocol")
    if old["object"] == "plush":
        if new["max_transfer_rms_mm"] > old["max_transfer_rms_mm"] + .01:
            raise ValueError("Lattice binding error increased by more than 0.01 mm")
        if old["cache"] == new["cache"]:
            return {"max_node_delta_mm": 0.}
        if old_cache is None or new_cache is None:
            raise ValueError("Supply both solver caches for a changed FEM result")
        a = check_cache(old_cache, old["cache"])
        b = check_cache(new_cache, new["cache"])
        if any(a[k] != b[k] for k in ("asset", "fps", "hz", "profile", "volume_floor")):
            raise ValueError("Different FEM mesh, drive clock or material assumptions")
        from .fem import CHECKS
        errors = {}
        for k in CHECKS:
            with np.load(old_cache / (k+".npz")) as left, np.load(new_cache / (k+".npz")) as right:
                for key in ("pads", "rot", "half"):
                    if not np.array_equal(left[key], right[key]):
                        raise ValueError("Unmatched prescribed motion")
                x, y = left["nodes"], right["nodes"]
                if x.shape != y.shape or x.shape != (241, 3570, 3):
                    raise ValueError("Expected the V2 node sequence")
                error = float(np.linalg.norm(x-y, axis=2).max()*1000)
                if not np.isfinite(error):
                    raise ValueError("Non-finite trajectory")
                errors[k] = error
        return {"max_node_delta_mm": max(errors.values()), "by_action_mm": errors}
    if old.get("q") != new.get("q"):
        raise ValueError("Unmatched drive states")
    return {"state": "identical input"}


def image_metrics(path, ref, size):
    img = cv.imread(str(path))
    target = cv.imread(str(ref))
    if (img is None or target is None or list(img.shape[1::-1]) != size or
            img.shape != target.shape or img.std() < 1 or target.std() < 1):
        raise ValueError("Invalid or unmatched image " + path.name)
    def edges(image):
        grey = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        return cv.Sobel(grey, cv.CV_32F, 1, 0), cv.Sobel(grey, cv.CV_32F, 0, 1)
    edge = sum(float(np.abs(x-y).mean()) for x, y in zip(edges(img), edges(target)))/2
    return dict(mae=float(cv.absdiff(img, target).mean()), edge_mae=edge)


def compare(folder, baseline, candidate, reference, old_cache=None, new_cache=None):
    """Fail closed on unverified baselines and emit a usable selected artifact on fallback."""
    verify(baseline)
    old = read(baseline / "job.json")
    incumbent = read(baseline / "result.json")
    if (old["purpose"] != "final" or old["renderer"] != "cycles" or old["samples"] < 12
            or incumbent["engine"]["engine"] != "CYCLES"
            or (old["object"] == "shark" and incumbent["engine"]["fibres"] < 6)):
        raise ValueError("Require an approved production baseline")
    verify(reference)
    ref = read(reference / "job.json")
    keys = ("object", "source", "frames", "size", "cameras", "fps")
    if any(old.get(k) != ref.get(k) for k in keys):
        raise ValueError("Unmatched reference conditions")
    if candidate.resolve() == reference.resolve():
        raise ValueError("Do not use the candidate as its own reference")
    metrics = {}
    reasons = []
    for frame in old["frames"]:
        name = f"{frame:04d}.png"
        metrics[name] = {"baseline": image_metrics(baseline/name, reference/name, old["size"])}
    report = dict(visual=metrics, reasons=reasons, reference=sha256_file(reference/"manifest.json"),
                  elapsed_s={"baseline": incumbent["elapsed_s"]},
                  limits=dict(mae_increase=.25, edge_mae_increase=1., node_mm=.05))
    try:
        verify(candidate)
        new = read(candidate / "job.json")
        if any(old.get(k) != new.get(k) for k in keys):
            raise ValueError("Unmatched object, input, frames, camera or size")
        stats = read(candidate / "result.json")
        report["elapsed_s"]["candidate"] = stats["elapsed_s"]
        if (new["purpose"] != "final" or new["renderer"] != "cycles"
                or stats["engine"]["engine"] != "CYCLES"
                or new["samples"] < old["samples"]
                or (old["object"] == "shark" and stats["engine"]["fibres"] < 6)):
            reasons.append("production quality reduced")
        physics = physics_delta(old, new, old_cache, new_cache)
        report["physics"] = physics
        if physics.get("max_node_delta_mm", 0) > report["limits"]["node_mm"]:
            reasons.append("FEM node drift")
        for name, pair in metrics.items():
            pair["candidate"] = image_metrics(candidate/name, reference/name, old["size"])
            for key in ("mae", "edge_mae"):
                if pair["candidate"][key] > pair["baseline"][key] + report["limits"][key+"_increase"]:
                    reasons.append(name + " " + key)
    except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, BadZipFile) as exc:
        reasons.append(str(exc))
    report["selected"] = "baseline" if reasons else "candidate"
    selected = baseline if reasons else candidate
    report["selected_sha256"] = sha256_file(selected / "manifest.json")
    # Do not persist a mutable pointer to the candidate. Stage a verified copy.
    shutil.copytree(selected, folder / "selected")
    verify(folder / "selected")
    if sha256_file(folder / "selected/manifest.json") != report["selected_sha256"]:
        raise RuntimeError("Selected result changed during staging")
    save(folder / "decision.json", report)
    return report
