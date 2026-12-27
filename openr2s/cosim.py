"""Synchronous partitioned mechanics. Each port advances once per accepted time step."""

from contextlib import ExitStack, contextmanager
from pathlib import Path
import shutil, socket, subprocess, time
import numpy as np
from .backends.cosim_port import receive
from .backends.manipulation import blend, mat, measure
from .io import verify, save, read, sha256_file
from .fem import device_env

CHOICES = {
    "core": ("sofa", "mujoco"),
    "skin": ("warp", "newton"),
    "device": ("2", "3"),
    "mode": ("two_way", "one_way"),
}
LIMITS = {
    "substeps": (4, 96, 24),
    "density": (10, 1800, 230.0),
    "young": (300, 80000, 19000.0),
    "skin_fraction": (0.03, 0.45, 0.20),
    "link_hz": (5, 120, 36.0),
    "damping_ratio": (0.05, 2.0, 0.8),
    "surface_hz": (5, 100, 35.0),
    "neighbors": (2, 15, 6),
    "friction": (0.01, 4, 1.2),
}
REQUIRED = ("scene", "route", "core", "skin", "device")


def options(data):
    bad = set(data) - set(REQUIRED) - set(CHOICES) - set(LIMITS)
    if bad:
        raise ValueError("Unknown cosimulation inputs " + str(sorted(bad)))
    p = {"mode": "two_way"}
    for k, allowed in CHOICES.items():
        if k in data:
            if data[k] not in allowed:
                raise ValueError("Choose " + k + " from " + str(allowed))
            p[k] = data[k]
    for k, (lo, hi, default) in LIMITS.items():
        v = data.get(k, default)
        if (
            type(v) not in (int, float)
            or not lo <= v <= hi
            or (k in ("substeps", "neighbors") and type(v) != int)
        ):
            raise ValueError("Invalid " + k)
        p[k] = v
    return p


def mapping(q, x):
    """Local affine coordinates preserve translations and rigid rotations at rest."""
    from scipy.spatial import cKDTree

    _, ids = cKDTree(q).query(x, k=min(16, len(q)))
    a = q[ids] - x[:, None]
    scale = np.linalg.norm(a, axis=-1).max(1)
    a = np.concatenate((np.ones((*ids.shape, 1)), a / scale[:, None, None]), axis=2)
    weights = (0.03 + np.sum(a[:, :, 1:] ** 2, axis=-1)) ** -2
    wa = a * weights[:, :, None]
    coeff = wa @ np.linalg.pinv(a.swapaxes(1, 2) @ wa)[:, :, 0:1]
    H = np.zeros((len(x), len(q)))
    H[np.arange(len(x))[:, None], ids] = coeff[:, :, 0]
    if not np.allclose(H.sum(1), 1, atol=1e-9, rtol=0) or not np.allclose(
        H @ q, x, atol=1e-8, rtol=0
    ):
        raise ValueError("Rank deficient coupling map")
    return H


class Interface:
    """Backward Euler link with lumped port mobility and adjoint force transfer."""

    def __init__(self, H, mc, ms, dt, hz, damping, feedback=True):
        self.H = H
        self.feedback = feedback
        self.k = ms * (2 * np.pi * hz) ** 2
        self.b = 2 * damping * ms * 2 * np.pi * hz + dt * self.k
        eye = np.eye(len(H))
        mobility = eye / ms + (H @ H.T) / mc
        self.response = np.linalg.solve(eye + dt * self.b * mobility, eye)

    def loads(self, core, skin):
        x, v = core
        y, w = skin
        gap = self.H @ x - y
        f = self.response @ (self.k * gap + self.b * (self.H @ v - w))
        return -(self.H.T @ f) if self.feedback else np.zeros_like(x), f, gap


class Coordinator:
    """Barrier-synchronized ports. A link maps two state arrays to paired nodal loads and diagnostics."""

    def __init__(self, ports, links):
        self.ports = dict(ports)
        self.links = list(links)
        if any(a == b or a not in ports or b not in ports for a, b, _ in self.links):
            raise ValueError("Unknown port or self link")
        self.state = {k: p.state(0) for k, p in self.ports.items()}
        self.index = 0

    def advance(self, external):
        if external.keys() != self.ports.keys():
            raise ValueError("Specify external loads for every port")
        internal = {k: np.zeros_like(z[0]) for k, z in self.state.items()}
        diagnostics = []
        for a, b, link in self.links:
            f, g, d = link.loads(self.state[a], self.state[b])
            if f.shape != internal[a].shape or g.shape != internal[b].shape:
                raise ValueError("Wrong interface load shape")
            internal[a] += f
            internal[b] += g
            diagnostics.append(d)
        loads = {k: f + external[k] for k, f in internal.items()}
        if any(
            external[k].shape != internal[k].shape or not np.isfinite(f).all()
            for k, f in loads.items()
        ):
            raise ValueError("Wrong external load shape or nonfinite load")
        for k, p in self.ports.items():
            p.send(self.index, loads[k])
        self.index += 1
        self.state = {k: p.state(self.index) for k, p in self.ports.items()}
        return internal, diagnostics


class Port:
    def __init__(self, sock, n):
        self.sock = sock
        self.n = n

    def state(self, i):
        a = receive(self.sock, 1 + 6 * self.n)
        if a[0] != i:
            raise ValueError("Out of order state")
        return a[1:].reshape(2, self.n, 3)

    def send(self, i, f):
        if f.shape != (self.n, 3) or not np.isfinite(f).all():
            raise ValueError("Invalid interface load")
        self.sock.sendall(np.r_[float(i), f.ravel()])


@contextmanager
def worker(dest, py, role, n, device):
    script = Path(__file__).parent / "backends/cosim_port.py"
    log = dest.parent / (role + ".log")
    a, b = socket.socketpair()
    with a, b, log.open("xb") as out:
        a.settimeout(120)
        fd = b.fileno()
        proc = subprocess.Popen(
            [py, "-B", str(script), role, str(fd)],
            cwd=dest,
            pass_fds=(fd,),
            env=device_env(device),
            stdout=out,
            stderr=subprocess.STDOUT,
        )
        b.close()
        try:
            yield Port(a, n)
            if proc.wait(timeout=30):
                raise RuntimeError("Solver failed, see " + str(log))
        except (EOFError, OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError("Step exchange failed, inspect " + str(log)) from exc
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def external(x, v, c):
    """Gravity, compliant floor and regularized Coulomb slip, in acceleration units."""
    a = np.zeros_like(x)
    depth = c["floor"] - x[:, 2]
    normal = np.where(depth > 0, np.maximum(0, 38000 * depth - 210 * v[:, 2]), 0)
    a[:, 2] = normal - 9.81
    a[:, :2] = (
        -v[:, :2]
        * np.minimum(150, 0.52 * normal / np.maximum(np.linalg.norm(v[:, :2], axis=1), 1e-7))[
            :, None
        ]
    )
    return a


class Drive:
    def __init__(self, s):
        self.s = s
        self.i, self.j = s["bind"].T
        self.offset = np.array(
            [(s["nodes"][i] - s["centers"][0, j]) @ mat(s["quats"][0, j]) for i, j in s["bind"]]
        )

    def apply(self, c, t, u, x, v):
        s = self.s
        p, r = blend(s["centers"], s["quats"], t, u)
        R = np.array([mat(z) for z in r])
        a = external(x, v, c)
        i, j = self.i, self.j
        if len(i):
            target = p[j] + np.einsum("ijk,ik->ij", R[j], self.offset)
            opening = (1 - u) * s["half"][t - 1] + u * s["half"][t]
            active = (opening - s["half"][0])[j // 2] < 0.009
            a[i] += active[:, None] * (47000 * (target - x[i]) - 170 * v[i])
        local = (x[None] - p[:, None]) @ R
        depth = s["pad"] + 0.001 - abs(local)
        h, k = np.where(depth.min(2) > 0)
        if len(k):
            axis = depth[h, k].argmin(1)
            normal = R[h, :, axis] * np.sign(local[h, k, axis])[:, None]
            rel = (s["centers"][t, h] - s["centers"][t - 1, h]) * c["hz"] - v[k]
            vn = (rel * normal).sum(1)
            force = np.maximum(0, 30000 * depth[h, k, axis] + 150 * vn)
            tan = rel - vn[:, None] * normal
            slip = np.minimum(
                140, c["friction"] * force / np.maximum(1e-6, np.linalg.norm(tan, axis=1))
            )
            np.add.at(a, k, force[:, None] * normal + slip[:, None] * tan)
        return a


def simulate(c, s, core, skin, dest):
    h = c["dt"]
    mc = c["core_mass"] / len(s["nodes"])
    ms = c["skin_mass"] / len(s["x"])
    H = mapping(s["nodes"], s["x"])
    link = Interface(H, mc, ms, h, c["link_hz"], c["damping_ratio"], c["mode"] == "two_way")
    drive = Drive(s)
    tet = s["tetra"]

    def jac(q):
        return np.linalg.det(q[tet[:, 1:]] - q[tet[:, :1]])

    rest = jac(s["nodes"])
    system = Coordinator({"core": core, "skin": skin}, [("core", "skin", link)])
    a, b = system.state["core"], system.state["skin"]
    if any(
        not np.allclose(z[0], x, rtol=0, atol=1e-6) or np.max(abs(z[1])) > 1e-6
        for z, x in [(a, s["nodes"]), (b, s["x"])]
    ):
        raise ValueError("Mismatched initial state")
    nodes = [s["nodes"]]
    track = [s["x"]]
    rows = []
    start = time.monotonic()
    for i in range(c["steps"]):
        if time.monotonic() - start > 600:
            raise TimeoutError("Cosimulation time limit")
        frame, it = divmod(i, c["substeps"])
        ec = mc * drive.apply(c, frame + 1, (it + 1) / c["substeps"], *a)
        es = ms * external(*b, c)
        forces, (gap,) = system.advance({"core": ec, "skin": es})
        fc, fs = forces["core"], forces["skin"]
        aa, bb = system.state["core"], system.state["skin"]
        # Independently measured impulse change. Includes integration and float errors.
        dc = mc * (aa[1] - a[1]).sum(0)
        ds = ms * (bb[1] - b[1]).sum(0)
        a, b = aa, bb
        J = (jac(a[0]) / rest).min()
        if J <= 0 or max(abs(a[1]).max(), abs(b[1]).max()) > 50:
            raise ValueError(f"Unstable step {i}, min J={J}")
        rows.append(
            np.r_[
                fc.sum(0),
                fs.sum(0),
                ec.sum(0),
                es.sum(0),
                dc,
                ds,
                np.linalg.norm(gap, axis=1).max(),
                J,
                np.linalg.norm(fs),
                a[0].mean(0),
                b[0].mean(0),
            ]
        )
        if it + 1 == c["substeps"]:
            nodes.append(a[0])
            track.append(b[0])
    r = np.array(rows)
    error = r[:, 12:18] - h * (r[:, :6] + r[:, 6:12])
    residual = h * np.linalg.norm(r[:, :3] + r[:, 3:6], axis=1)
    np.savez_compressed(
        dest / "interface.npz",
        H=H,
        dt=h,
        core_xyz=nodes,
        core_N=r[:, :3],
        skin_N=r[:, 3:6],
        external_N=r[:, 6:12].reshape(-1, 2, 3),
        delta_p=r[:, 12:18].reshape(-1, 2, 3),
        gap_m=r[:, 18],
        min_J=r[:, 19],
        force_norm_N=r[:, 20],
        centroids_m=r[:, 21:].reshape(-1, 2, 3),
    )
    np.savez_compressed(dest / "prediction.npz", xyz=track, ids=s["ids"], frames=s["frames"])
    return dict(
        engine="cosim",
        mode=c["mode"],
        steps=len(rows),
        min_J=r[:, 19].min(),
        peak_gap_mm=1000 * r[:, 18].max(),
        peak_force_norm_N=r[:, 20].max(),
        peak_unbalanced_impulse_Ns=residual.max(),
        rms_momentum_error_Ns=np.sqrt((error.reshape(-1, 2, 3) ** 2).sum(2).mean(0)).tolist(),
    )


def perform(data, dest):
    from .engines import artifact, reserve, runtime
    from .physical_scene import load

    p = options(data)
    scene = artifact(data["scene"])
    meta, key = load(scene)
    if meta["body"] != "solid" or meta["qc"] != "ok":
        raise ValueError("Requires a QC-passed driven_solid scene")
    route = artifact(data["route"])
    verify(route)
    candidates = read(route / "metrics.json").get("driven_solid", {}).get("solvers", [])
    py = {}
    for role, device in [("core", "cpu"), ("skin", p["device"])]:
        name = p[role]
        if not any(
            z["op"] == "sim_" + name
            and device in z["devices"]
            and z["detected"]
            and not z["missing"]
            for z in candidates
        ):
            raise ValueError(
                "Missing eligible "
                + role
                + " "
                + name
                + " in driven_solid route. Omit route device filter"
            )
        py[role], spec = runtime(name)
        if not spec["detected"]:
            raise ValueError("Missing runtime " + spec["env"])
    with np.load(scene / "initial.npz", allow_pickle=False) as raw:
        s = dict(raw)
    mass = float(measure(s) * p["density"])
    dt = 1 / meta["hz"] / p["substeps"]
    if not mass > 0 or dt > 0.002 or 2 * np.pi * dt * p["surface_hz"] > 0.8:
        raise ValueError("Check mass or increase substeps for explicit contact and surface springs")
    steps = (meta["frames"] - 1) * p["substeps"]
    base = Path(__file__).parent
    modules = {
        k: sha256_file(base / k)
        for k in [
            "cosim.py",
            "backends/cosim_port.py",
            "backends/cosim_warp.py",
            "backends/manipulation.py",
        ]
    }
    c = dict(
        **meta,
        **p,
        profile=p,
        engine="cosim",
        task="driven_solid",
        dt=dt,
        steps=steps,
        core_mass=mass * (1 - p["skin_fraction"]),
        skin_mass=mass * p["skin_fraction"],
        scene_sha256=key,
        route_sha256=sha256_file(route / "manifest.json"),
        modules=modules,
    )
    shutil.copyfile(scene / "initial.npz", dest / "initial.npz")
    save(dest / "request.json", c)
    with reserve(p["device"]), ExitStack() as stack:
        ports = [
            stack.enter_context(worker(dest, py[role], role, len(s[k]), device))
            for role, k, device in [("core", "nodes", "cpu"), ("skin", "x", p["device"])]
        ]
        result = simulate(c, s, *ports, dest)
    info = {role: read(dest / (role + ".json")) for role in py}
    if any(z["steps"] != steps for z in info.values()):
        raise ValueError("Step count mismatch")
    save(dest / "engine.json", info)
    return dict(result, ports=info)
