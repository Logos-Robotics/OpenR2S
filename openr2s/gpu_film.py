"""Bind verified GPU study predictions to Deform360 episode 7 display assets."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess, argparse, os
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
import numpy as np
from .io import read, save, sha256_file, verify, seal
from .fem import device_env
from .engines import reserve
from .deform360 import ROT


def locate(prior, trial, obj, tag):
    case = trial / "B2" / obj / "7"
    if tag.startswith("mix"):
        return case / "analysis" / tag / "output"
    if tag.startswith("cpu"):
        name = read(trial / "frozen.json")["cpu"][obj][int(tag[3:])]
        return prior / "study/B2" / obj / "7" / name / "simulation/solve/output"
    return case / tag / "solve/output"


def prepare(prior, trial, assets, out, selected=False):
    verify(prior)
    verify(trial)
    report = read(trial / "report.json")
    lock = read(trial / "frozen.json")
    if lock["source"] != sha256_file(prior / "manifest.json") or report["frozen"] != sha256_file(
        trial / "frozen.json"
    ):
        raise ValueError("Study mismatch")
    out.mkdir(exist_ok=False, parents=True)
    records = {}
    for o, row in report["objects"].items():
        stem = o + "-7-001_cam0"
        tag = lock["choices"][o]["selected"]
        if tag != row["selected"]:
            raise ValueError("Changed selection")
        if not selected:
            b = lock["choices"][o]["B1"]
            pool = [
                k
                for k, v in read(trial / "proposal.json")["candidates"].items()
                if v["engine"] in ("warp", "newton", "taichi")
            ]
            tag = min(pool, key=lambda k: (b[k], k))
        result = locate(prior, trial, o, tag)
        scene = prior / "inputs" / o / "7"
        verify(result)
        req = read(result / "request.json")
        if req["scene_sha256"] != sha256_file(scene / "manifest.json"):
            raise ValueError("Scene mismatch")
        with np.load(result / "prediction.npz") as pred, np.load(
            scene / "initial.npz"
        ) as init, np.load(assets / (stem + ".npz")) as f:
            if not (
                np.array_equal(f["frames"], pred["frames"])
                and np.allclose(ROT @ f["poses"][..., :3, :], init["poses"][..., :3, :])
                and np.allclose(f["gap"], init["openings"])
            ):
                raise ValueError("Camera or drive mismatch")
            x = pred["xyz"] @ ROT
            data = {
                k: f[k]
                for k in (
                    "frames",
                    "gap",
                    "poses",
                    "box",
                    "K",
                    "cam",
                    "hz",
                    "colors",
                    "mat",
                    "faces",
                    "floor",
                )
            }
            if o == "001-rope":
                v, faces, mat = rope(x)
                if not (np.array_equal(faces, f["faces"]) and np.array_equal(mat, data["mat"])):
                    raise ValueError("Topology changed")
            else:
                v = rebind(f["vertices"][0], x)
            if not np.allclose(v[0], f["vertices"][0], atol=1e-5):
                raise ValueError("Initial mesh changed")
        data.update(
            vertices=v,
            epe=read(trial / "test.json")[o]["7"][tag],
            digest=sha256_file(result / "prediction.npz"),
        )
        np.savez(out / (stem + ".npz"), **data)
        records[o] = dict(
            tag=tag,
            engine=req["engine"],
            profile=req["profile"],
            frames=len(v),
            sha=data["digest"],
            epe=data["epe"],
        )
    save(out / "clips.json", records)
    return records


def render(out, records, device):
    script = Path(__file__).with_name("cycles_driven.py")
    env = device_env(device)
    with reserve(device):
        for o, r in records.items():
            stem = o + "-7-001_cam0"
            cut = r["frames"] // 2
            ids = range(cut) if device == "2" else range(cut, r["frames"])
            with (out / (o + "-" + device + ".log")).open("x") as log:
                subprocess.run(
                    [
                        os.getenv("OPENR2S_BLENDER", "blender"),
                        "-t",
                        "8",
                        "-b",
                        "--factory-startup",
                        "--disable-autoexec",
                        "--python-exit-code",
                        "1",
                        "-P",
                        str(script),
                        "--",
                        str(out / (stem + ".npz")),
                        *map(str, ids),
                    ],
                    check=True,
                    env=env,
                    cwd=out,
                    timeout=900,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if not all((out / (stem + "-release") / f"{i:04d}.png").is_file() for i in ids):
                raise RuntimeError("Render incomplete")
    return env["CUDA_VISIBLE_DEVICES"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("prior", "trial", "assets", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--show-selected",
        action="store_true",
        help="Display the retained model instead of the best B1 CUDA control",
    )
    a = p.parse_args()
    out = a.out.resolve()
    records = prepare(a.prior, a.trial, a.assets, out, a.show_selected)
    with ThreadPoolExecutor(2) as pool:
        devices = list(pool.map(lambda k: render(out, records, k), ["2", "3"]))
    save(out / "devices.json", dict(zip(["2", "3"], devices)))
    seal(out)


def rebind(template, xyz):
    d, ii = cKDTree(xyz[0]).query(template, k=15)
    w = np.exp(-2 * (d / np.maximum(d[:, -1:], 0.001)) ** 2)
    w /= w.sum(1, keepdims=True)
    return np.stack([template + np.einsum("ijk,ij->ik", (a - xyz[0])[ii], w) for a in xyz]).astype(
        "f"
    )


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-9)


def rope(p):
    # Initial long axis labels material slices. Every later centreline is obtained
    # from the corresponding predicted cross-sections, never fitted to a future image.
    x = p[0]
    u = (x - x.mean(0)) @ np.linalg.svd(x - x.mean(0), full_matrices=False)[2][0]
    if np.corrcoef(u, x[:, 0])[0, 1] < 0:
        u = -u
    q = np.linspace(u.min(), u.max(), 225)
    wt = np.exp(-0.5 * ((u[None] - q[:, None]) / 0.010) ** 2)
    wt /= wt.sum(1, keepdims=True)
    center = wt @ p
    center = gaussian_filter1d(center, 3, axis=1)
    tangent = norm(np.gradient(center, axis=1))
    side = norm(np.cross(tangent, [0, 1, 0]))
    up = norm(np.cross(side, tangent))
    theta = (q - q[0]) * 2 * np.pi / 0.076
    phi = np.arange(12) * np.pi / 6
    verts = []
    faces = []
    mat = []
    for s in range(4):
        ang = theta + s * np.pi / 2
        normal = up * np.cos(ang)[None, :, None] + side * np.sin(ang)[None, :, None]
        line = center + 0.0067 * normal
        bi = norm(np.cross(norm(np.gradient(line, axis=1)), normal))
        v = line[:, :, None, :] + 0.0063 * (
            normal[:, :, None, :] * np.cos(phi)[None, None, :, None]
            + bi[:, :, None, :] * np.sin(phi)[None, None, :, None]
        )
        verts.append(v.reshape(len(p), -1, 3))
        offset = s * len(q) * 12
        for l in range(len(q) - 1):
            for j in range(12):
                i = offset + l * 12 + j
                k = offset + l * 12 + (j + 1) % 12
                faces.extend([(i, k, i + 12), (k, k + 12, i + 12)])
                mat.extend([([1, 0, 2, 0][s] if 9 < l < len(q) - 12 else 0)] * 2)
        for j in range(1, 11):
            e = offset + (len(q) - 1) * 12
            faces.extend([(offset, offset + j + 1, offset + j), (e, e + j, e + j + 1)])
            mat.extend([0, 0])
    return np.concatenate(verts, 1).astype("f"), np.array(faces), np.array(mat)


if __name__ == "__main__":
    main()
