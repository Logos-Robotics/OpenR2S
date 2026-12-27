"""PhysicalScene v1. SI units, right handed, Z up. No observations after t=0."""

import itertools
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.ndimage import gaussian_filter1d, binary_fill_holes
from scipy.spatial.transform import Rotation
from .io import save, read, sha256_file, seal, verify

from .engines import GPU_DRIVES
MODELS = {"strand": ("mujoco", "pybullet",*GPU_DRIVES), "solid": ("mujoco", "sofa",*GPU_DRIVES)}
SCHEMA = "openr2s.interaction/1"


def line(x):
    # Order a bent strand by geodesic distance, not one Cartesian coordinate.
    tree = minimum_spanning_tree(np.linalg.norm(x[:, None] - x[None, :], axis=-1))
    dist = shortest_path(tree, directed=False)
    u = dist[dist[0].argmax()]
    if not np.isfinite(u).all() or u.max() < 0.04:
        raise ValueError("Degenerate centerline")
    a = np.linspace(0, u.max(), 24)
    w = np.exp(-0.5 * ((a[:, None] - u) / (0.038 * u.max())) ** 2)
    q = gaussian_filter1d((w / w.sum(1, keepdims=True)) @ x, 1, axis=0)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=-1))]
    if s[-1] < 0.04:
        raise ValueError("Zero length")
    pts = np.stack([np.interp(np.linspace(0, s[-1], 19), s, col) for col in q.T], axis=-1)
    ids = np.argmin(
        np.linalg.norm(x[:, None] - (pts[None, 1:] + pts[None, :-1]) / 2, axis=2), axis=1
    )
    return dict(nodes=pts, owner=ids)


def volume(x):
    # Coarse filled voxel volume, conforming six-tet split per cell.
    lo, hi = np.percentile(x, [1, 99], axis=0)
    h = (hi - lo).max() / 4
    if h < 0.001:
        raise ValueError("Degenerate soft volume")
    shape = np.maximum(2, np.ceil((hi - lo) / h).astype(int))
    mid = (lo + hi) / 2
    start = mid - shape * h / 2
    xyz = np.indices(shape).reshape(3, -1).T
    d = cKDTree(x).query(start + (xyz + 0.5) * h)[0]
    keep = binary_fill_holes((d < 0.98 * h).reshape(shape))
    from scipy.ndimage import label

    labels, n = label(keep)
    if n < 1:
        raise ValueError("No occupied cells")
    cells = np.argwhere(labels == np.argmax(np.bincount(labels.ravel())[1:]) + 1)
    offsets = np.array(
        [
            np.vstack([np.zeros(3, int), np.eye(3, dtype=int)[list(p)]]).cumsum(0)
            for p in itertools.permutations(range(3))
        ]
    )
    nodes, inv = np.unique(
        (cells[:, None, None, :] + offsets).reshape(-1, 3), axis=0, return_inverse=True
    )
    t = inv.reshape(-1, 4)
    q = start + h * nodes
    # Pull boundary nodes partway towards the initial surface.
    _, ii = cKDTree(x).query(q)
    boundary = np.unique(t.ravel(), return_counts=True)[1] < 24
    diff = x[ii] - q
    q[boundary] += (
        diff
        * np.minimum(
            0.53, 0.24 * h / np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-10)
        )
    )[boundary]
    det = np.linalg.det(q[t[:, 1:]] - q[t[:, :1]])
    if np.min(abs(det)) < h**3 * 0.03:
        raise ValueError("Unusable tetrahedra")
    t[det < 0] = t[det < 0][:, [0, 2, 1, 3]]
    dd, ii = cKDTree(q).query(x, k=4)
    w = 1 / (dd + 0.05 * h) ** 2
    return dict(nodes=q, tetra=t, near=ii, weights=w / w.sum(1, keepdims=True))


def prepare(path, kind, event, split, x, poses, gaps, hz, action, frame_ids, point_ids, plane=None):
    x, poses, gaps = map(lambda a: np.asarray(a, dtype=float), (x, poses, gaps))
    if kind not in MODELS or split not in ("A", "B1", "B2") or action not in ("push", "grasp"):
        raise ValueError("Unknown body, split or action")
    if not isinstance(event, str) or not event or not 2 <= hz <= 240 or not np.isfinite(hz):
        raise ValueError("Invalid identity or frequency")
    if x.ndim != 2 or x.shape[1] != 3 or not 16 <= len(x) <= 1024:
        raise ValueError("Expected 16..1024 initial surface samples")
    if (
        gaps.ndim != 2
        or not 1 <= gaps.shape[1] <= 2
        or not 3 <= len(gaps) <= 1500
        or poses.shape != gaps.shape + (4, 4)
    ):
        raise ValueError("Expected T by 1 or 2 poses and openings")
    if (
        not all(np.isfinite(a).all() for a in (x, poses, gaps))
        or (gaps < 0).any()
        or (gaps > 0.2).any()
    ):
        raise ValueError("Invalid scene data")
    if (
        not np.allclose(poses[..., 3, :], [0, 0, 0, 1])
        or not np.allclose(np.linalg.det(poses[..., :3, :3]), 1, atol=0.002)
        or not np.allclose(
            poses[..., :3, :3].swapaxes(-1, -2) @ poses[..., :3, :3], np.eye(3), atol=0.002
        )
    ):
        raise ValueError("Expected SE(3) poses")
    if (
        len(frame_ids) != len(gaps)
        or np.any(np.diff(frame_ids) != 1)
        or len(np.unique(point_ids)) != len(x)
        or len(point_ids) != len(x)
    ):
        raise ValueError("Unmatched frames or point identities")
    body = (line if kind == "strand" else volume)(x)
    floor = float(np.percentile(x[:, 2], 1)) if plane is None else float(plane)
    if not np.isfinite(floor):
        raise ValueError("Bad support plane")
    # Deform360 UMI conversion. Map measured handle openings to calibrated pad positions.
    half = np.maximum(0, 0.03546242 - 0.038 + (np.clip(gaps, 0.04, 0.112) - 0.04) * 0.033 / 0.072)
    rot = poses[..., :3, :3]
    base = poses[..., :3, 3]
    pad = np.array([0.0045, 0.031, 0.0125])
    offs = np.zeros((*half.shape, 2, 3))
    offs[..., 0] = (half[..., None] + pad[0]) * [-1, 1]
    offs[..., 1] = 0.1705
    offs[..., 2] = -0.0023
    centers = (base[:, :, None, :] + offs @ rot.swapaxes(-2, -1)).reshape(len(gaps), -1, 3)
    rotations = np.repeat(rot, 2, axis=1)
    quats = np.roll(Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_quat(), 1, axis=1).reshape(
        *centers.shape[:2], 4
    )
    # Same calibrated jaw geometry for all engines. For a pinch select only nearby
    # initial material nodes. No future target motion is consulted.
    n = body["nodes"]
    coords = (n[None] - centers[0, :, None, :]) @ rotations[0]
    distance = np.linalg.norm(np.maximum(abs(coords) - pad, 0), axis=-1)
    movement = np.linalg.norm(np.ptp(centers, axis=0), axis=1)
    bindings = []
    if action == "grasp":
        for g in range(gaps.shape[1]):
            d = distance[2 * g : 2 * g + 2].min(0)
            ids = np.argsort(d)
            for i in ids[: (2 if kind == "strand" else 5)]:
                if (
                    d[i] > 0.022
                    or i in [a[0] for a in bindings]
                    or movement[2 * g : 2 * g + 2].max() < 0.0005
                ):
                    continue
                j = 2 * g + int(distance[2 * g : 2 * g + 2, i].argmin())
                bindings.append([int(i), j])
    path.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        path / "initial.npz",
        x=x,
        poses=poses,
        openings=gaps,
        pad=pad,
        centers=centers,
        quats=quats,
        half=half,
        bind=np.array(bindings, int).reshape(-1, 2),
        frames=frame_ids,
        ids=point_ids,
        **body
    )
    meta = dict(
        schema=SCHEMA,
        body=kind,
        event=event,
        split=split,
        hz=hz,
        action=action,
        frames=len(gaps),
        tools=gaps.shape[1],
        points=len(x),
        floor=floor,
        bindings=len(bindings),
        up="Z",
        units="SI",
        drive_mm=float(movement.max() * 1e3),
        qc=(
            "static_drive"
            if movement.max() < 0.0005
            else ("no_initial_patch" if action == "grasp" and not bindings else "ok")
        ),
    )
    save(path / "scene.json", meta)
    seal(path)
    return meta


def load(path):
    verify(path)
    meta = read(path / "scene.json")
    if (
        meta["schema"] != SCHEMA
        or meta["body"] not in MODELS
        or meta["up"] != "Z"
        or meta["units"] != "SI"
    ):
        raise ValueError("Invalid scene")
    return meta, sha256_file(path / "manifest.json")


def perform(engine, data, dest):
    import subprocess, time, shutil
    from .engines import artifact, runtime, device_env

    path = artifact(data.pop("scene"))
    meta, key = load(path)
    if data.pop("task") != "driven_" + meta["body"] or engine not in MODELS[meta["body"]]:
        raise ValueError("Scene and solver do not match")
    from .engines import reserve
    gpu=engine in GPU_DRIVES
    device=str(data.pop("device","cpu"))
    if device not in (("2","3") if gpu else ("cpu",)):
        raise ValueError("Select a compatible device from sim_route")
    route_dir = artifact(data.pop("route"))
    verify(route_dir)
    routing = read(route_dir / "metrics.json")["driven_" + meta["body"]]
    if not any(z["op"] == "sim_" + engine and device in z["devices"] and z["detected"] and not z["missing"] for z in routing["solvers"]):
        raise ValueError("Engine was not eligible in the route")
    if meta["qc"] != "ok":
        raise ValueError("Drive requires review: " + meta["qc"])
    py, spec = runtime(engine)
    if not spec["detected"]:
        raise ValueError("Missing runtime " + spec["env"])
    limits = {"density": (10, 1800, 230.0), "friction": (0.01, 4.0, 1.2)}
    if meta["body"] == "solid":
        limits["young"] = (300, 80000, 19000.0)
        if engine == "mujoco":
            limits["grip_s"] = (0.005, 0.04, 0.010)
    elif engine == "mujoco":
        limits["bend"] = (0.0, 0.1, 0.003)
    flags={}
    if gpu:
        limits={"k":(3,40,14),"stiffness":(.01,.95,.50),"radius":(.003,.09,.018),"retention":(.1,.99,.85)}
        if engine=="rsi":
            limits.update(blend=(0,1,0),r=(.002,.15,.035),opening=(0,1,0),regularity=(0,1,0),decay=(.01,5,.35))
            flags['push']=data.pop('push','particle')
            if flags['push'] not in ('rod','particle'):raise ValueError('Unknown push mode')
        else:
            limits.update(samples=(16,1024,192),friction=(0,1,.45),grip=(.01,1,.68))
        flags.update(material=data.pop("material","linear"),contact=data.pop("contact","gaussian"))
        if flags['contact'] not in ("gaussian","compact") or flags['material'] not in ("linear","hardening"):
            raise ValueError("Unknown constitutive or pad law")
        if engine=="newton" and flags['material']!="linear":raise ValueError("Newton uses linear XPBD springs")
        if any(type(data.get(key,0)) is not int for key in ("k","samples")):raise ValueError("Integer discretization required")
    if set(data) - limits.keys():
        raise ValueError("Unknown parameters " + str(sorted(set(data) - limits.keys())))
    params = {}
    for k, (lo, hi, default) in limits.items():
        v = data.get(k, default)
        if type(v) not in (float, int) or not lo <= v <= hi:
            raise ValueError("Invalid " + k)
        params[k] = v
    params.update(flags)
    if gpu and params["k"]>=min(params.get("samples",meta["points"]),meta["points"]):
        raise ValueError("Too few nodes for requested neighborhood")
    worker = Path(__file__).parent / "backends" / ("gpu_drive.py" if gpu else "manipulation.py")
    modules={"rsi":["legacy_surface","legacy_rod"],"warp":["wp_drive"],"newton":["wp_drive"],"taichi":["ti_drive"]}.get(engine,[])
    request = dict(
        **meta,
        **params,
        task="driven_" + meta["body"],
        engine=engine,
        scene_sha256=key,
        route_sha256=sha256_file(route_dir / "manifest.json"),
        worker_sha256=sha256_file(worker),
        modules={k:sha256_file(worker.with_name(k+".py")) for k in modules},
        profile=params,
        device=device
    )
    shutil.copyfile(path / "initial.npz", dest / "initial.npz")
    save(dest / "request.json", request)
    start = time.monotonic()
    log = dest.parent / "worker.log"
    with reserve(device),log.open("xb") as out:
        job = subprocess.run(
            [py, "-B", str(worker)],
            env=device_env(device),
            cwd=dest,
            stdout=out,
            stderr=subprocess.STDOUT,
            timeout=300,
            check=False,
        )
    if job.returncode or "[ERROR]" in log.read_text(errors="replace"):
        raise RuntimeError(
            "Solver failed. See worker.log. " + log.read_text(errors="replace")[-300:]
        )
    info = read(dest / "engine.json")
    if info["engine"] != engine or info["steps"] < meta["frames"] - 1:
        raise ValueError("Invalid engine receipt")
    if gpu:
        rod=engine=="rsi" and params["push"]=="rod" and meta["action"]=="push" and meta["body"]=="strand"
        if info["device"]!=("cpu" if rod else "cuda:0") or info["visible_gpu"]!=device_env(device)["CUDA_VISIBLE_DEVICES"]:
            raise ValueError("Device receipt mismatch")
        info["physical_device"]="cpu" if rod else device
    if info.get("min_J", 1) <= 0:
        raise ValueError("Inverted tetrahedron, rejected")
    with np.load(dest / "prediction.npz") as p, np.load(dest / "initial.npz") as a:
        x = p["xyz"]
        if (
            x.shape != (meta["frames"], meta["points"], 3)
            or not np.isfinite(x).all()
            or not np.array_equal(x[0], a["x"])
            or not np.array_equal(p["frames"], a["frames"])
            or not np.array_equal(p["ids"], a["ids"])
            or np.max(abs(x - x[0])) > 2
        ):
            raise ValueError("Invalid predicted surface")
        info["max_displacement_m"] = float(np.linalg.norm(x - x[0], axis=-1).max())
    return dict(
        **info,
        scene_sha256=key,
        profile=params,
        elapsed_s=time.monotonic() - start,
        event=meta["event"],
        tracked="material points",
        controls=meta["tools"]
    )


def score(runs, observations, metric):
    from .engines import artifact

    if metric != "material_points" or not isinstance(runs, list) or not 1 <= len(runs) <= 12:
        raise ValueError("Expected material_points and 1..12 runs")
    source = artifact(observations)
    rows = []
    split = None
    with np.load(source, allow_pickle=False) as ref:
        y = ref["xyz"]
        for run in runs:
            p = artifact(run)
            verify(p)
            c = read(p / "request.json")
            if c["scene_sha256"] != str(ref["scene"]):
                raise ValueError("Mismatched reference scene")
            if c["split"] == "B2" and len(runs) != 1:
                raise ValueError("No test ranking")
            split = c["split"]
            with np.load(p / "prediction.npz", allow_pickle=False) as pred:
                x = pred["xyz"]
                if (
                    not np.array_equal(ref["frames"], pred["frames"])
                    or not np.array_equal(ref["ids"], pred["ids"])
                    or x.shape != y.shape
                    or not np.isfinite(y).all()
                    or not np.allclose(x[0], y[0], atol=1e-6)
                ):
                    raise ValueError("Unmatched samples")
                from .judgement import trajectory
                losses = trajectory(x, y, c.get("hz"), c.get("floor"))
                rows.append(
                    dict(
                        engine=c["engine"],
                        profile=c["profile"],
                        event=c["event"],
                        **losses,
                        manifest=sha256_file(p / "manifest.json"),
                    )
                )
    return dict(
        split=split,
        metric=metric,
        ref_sha256=sha256_file(source),
        scores=rows,
        best_index=(
            None if split == "B2" else min(range(len(rows)), key=lambda i: rows[i]["epe_mm"])
        ),
    )


def compare(runs):
    """Pairwise disagreement on an identical initial condition, never a test ranking."""
    from .engines import artifact

    if not isinstance(runs, list) or not 2 <= len(runs) <= 12:
        raise ValueError("Expected two to twelve predictions")
    rows = []
    for i, run in enumerate(runs):
        folder = artifact(run)
        verify(folder)
        req = read(folder / "request.json")
        with np.load(folder / "prediction.npz") as f:
            if i == 0:
                key = req["scene_sha256"]
                frames, ids, x = f["frames"], f["ids"], f["xyz"]
            if (
                key != req["scene_sha256"]
                or not np.array_equal(frames, f["frames"])
                or not np.array_equal(ids, f["ids"])
            ):
                raise ValueError("Cannot compare different scenes")
            diff = f["xyz"][1:] - x[1:]
            rows.append(
                dict(
                    engine=req["engine"],
                    manifest=sha256_file(folder / "manifest.json"),
                    mean_difference_mm=float(np.linalg.norm(diff, axis=-1).mean() * 1000),
                )
            )
    return dict(scene_sha256=key, relative_to=rows[0]["engine"], runs=rows)

def blend(dest,runs,weights):
    """An explicit point-trajectory ensemble. Never represented as a coupled physical solve."""
    from .engines import artifact
    if not isinstance(weights,list) or len(weights)!=len(runs) or any(type(x) not in (float,int) or not 0<x<1 for x in weights) or abs(sum(weights)-1)>1e-7:
        raise ValueError("Use positive weights with sum one")
    compared=compare(runs)
    parts=[]
    for i,r in enumerate(runs):
        folder=artifact(r)
        req=read(folder/"request.json")
        with np.load(folder/"prediction.npz") as f:
            if i==0:
                x=f["xyz"]
                frames,ids=f["frames"],f["ids"]
                origin=x[0].copy()
                target=np.zeros_like(x,dtype=float)
                ref={k:req[k] for k in ("scene_sha256","event","split")}
            if any(req[k]!=v for k,v in ref.items()) or f["xyz"].shape!=target.shape or not np.array_equal(origin,f["xyz"][0]) or not np.isfinite(f["xyz"]).all():
                raise ValueError("Mismatched initial conditions")
            target+=weights[i]*f["xyz"]
        parts.append(dict(engine=req["engine"],weight=weights[i],sha256=sha256_file(folder/"manifest.json")))
    target[0]=origin
    np.savez_compressed(dest/"prediction.npz",xyz=target,frames=frames,ids=ids)
    receipt=dict(**ref,engine="blend",profile={"parts":parts})
    save(dest/"request.json",receipt)
    return receipt
