"""Translate Deform360 episodes to input-only PhysicalScene artifacts."""

import argparse, hashlib, io, pickle, tarfile
from pathlib import Path
import numpy as np
from .io import read, save, sha256_file, seal, verify
from .physical_scene import prepare

ROT = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)


class Numeric(pickle.Unpickler):
    def find_class(self, m, k):
        if m in ("numpy.core.multiarray", "numpy._core.multiarray") and k == "_reconstruct":
            return np.core.multiarray._reconstruct
        if m == "numpy" and k in ("ndarray", "dtype"):
            return getattr(np, k)
        raise ValueError("Non-numeric payload")


def checked(path):
    digest = path.with_name(path.name + ".ok").read_text().strip()
    if len(digest) == 64:
        actual = sha256_file(path)
    else:
        actual = hashlib.sha1(
            f"blob {path.stat().st_size}\0".encode() + path.read_bytes()
        ).hexdigest()
    if digest != actual:
        raise ValueError("Source digest mismatch " + path.name)
    return path


def robot(path):
    with checked(path).open("rb") as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError("Expected npy v1")
        shape, order, dtype = np.lib.format.read_array_header_1_0(f)
        if shape != () or not dtype.hasobject:
            raise ValueError("Invalid robot container")
        return Numeric(f).load().item()


def sample(x):
    valid = np.flatnonzero(x[:, 1] >= -0.055)
    if len(valid) < 192 or len(valid) < 0.8 * len(x):
        raise ValueError("Insufficient initial surface")
    v = x[valid]
    ids = []
    d = np.full(len(v), np.inf)
    i = np.argmax(np.linalg.norm(v - v.mean(0), axis=1))
    for _ in range(192):
        ids.append(i)
        d = np.minimum(d, ((v - v[i]) ** 2).sum(1))
        i = d.argmax()
    return valid[ids]


def build(data, out, obj, kind, ep):
    import trimesh

    d = data / "downloads/processed" / obj / f"episode_{ep}"
    a = read(data / "meta" / (obj + ".json"))["sequences"][str(ep)]
    meta = read(checked(d / "metadata.json"))
    r = robot(d / "robot/robot.npy")
    x = trimesh.load(checked(d / "start_obj_pcd.ply"), process=False).vertices.astype("f")
    ids = sample(x)
    n = meta["frame_num"]
    frames = np.arange(meta["start_frame"], meta["start_frame"] + n)
    if frames.min() < 0 or frames.max() >= len(r["T_worlds"]):
        raise ValueError("Invalid frame range")
    T = np.asarray(r["T_worlds"])[frames].reshape(n, -1, 4, 4).astype(float)
    T[..., :3, :] = ROT @ T[..., :3, :]
    gaps = np.asarray(r["openings"])[frames].reshape(n, -1)
    if gaps.shape[1] != (2 if a["bimanual"] == "yes" else 1):
        raise ValueError("Wrong gripper count")
    split = "A" if ep < 5 else "B1" if ep < 7 else "B2"
    action = "push" if a["nonprehensile"] == "yes" else "grasp"
    return prepare(
        out,
        kind,
        f"{obj}/{ep}",
        split,
        x[ids] @ ROT.T,
        T,
        gaps,
        float(meta["fps"]),
        action,
        frames,
        ids,
    )


def observation(data, scene, out):
    verify(scene)
    event = read(scene / "scene.json")["event"]
    obj, ep = event.split("/")
    with np.load(scene / "initial.npz") as f:
        ids = f["ids"]
        frames = f["frames"]
        init = f["x"]
    p = data / "downloads/processed" / obj / ("episode_" + ep) / "pcd_clean.tar"
    samples = []
    with tarfile.open(checked(p), "r:") as t:
        for i in frames:
            member = t.getmember(f"pcd_clean/{i:06d}.npz")
            if member.size > 50000000 or not member.isfile():
                raise ValueError("Invalid track")
            with np.load(io.BytesIO(t.extractfile(member).read()), allow_pickle=False) as f:
                samples.append(f["pts"][ids] @ ROT.T)
    if not np.allclose(samples[0], init, atol=1e-6):
        raise ValueError("Different first frame")
    np.savez_compressed(
        out,
        xyz=np.stack(samples),
        frames=frames,
        ids=ids,
        scene=sha256_file(scene / "manifest.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--objects",
        nargs="+",
        default=["001-rope:strand", "102-stress-ball:solid", "096-octopus:solid"],
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for label in args.objects:
        obj, kind = label.split(":")
        if not obj or Path(obj).name != obj or obj in (".", ".."):
            raise ValueError("Invalid object ID")
        for e in range(10):
            print(build(args.data, args.out / obj / str(e), obj, kind, e), flush=True)
