"""Taichi CPU/CUDA kernels. Explicit elastic MLS-MPM on a one-metre grid."""

import numpy as np
import taichi as ti


def ballistic(c):
    n = c["steps"]
    a = ti.Vector.field(6, ti.f32, shape=n + 1)
    dt = 1 / c["hz"]

    @ti.kernel
    def step():
        z = float(c["height"])
        v = float(c["vz"])
        ti.loop_config(serialize=True)
        for i in range(n + 1):
            a[i] = ti.Vector([i * dt * c["vx"], 0.0, z, c["vx"], 0.0, v])
            v -= c["gravity"] * dt
            z += dt * v
            if z < c["radius"]:
                z = c["radius"]
                v = 0.0

    step()
    return a.to_numpy(), {"solver": "Taichi semi-implicit contact"}


def mpm(c):
    if c.get("mesh_sha256"):
        with np.load("particles.npz") as f:
            points, volumes = f["points"], f["volumes"]
    else:
        # Eight material points in each of 4^3 cells.
        points = (np.indices((8, 8, 8)).reshape(3, -1).T - 3.5) / 96.0
        volumes = np.full(len(points), (1 / 96.0) ** 3)
    n = len(points)
    grid = 48
    floor = 3 / grid
    offset = np.array([0.5, 0.5, floor])
    start = points.copy().astype(float)
    start[:, :2] -= 0.5 * (start[:, :2].min(0) + start[:, :2].max(0))
    start[:, 2] += c["height"] - start[:, 2].min()
    start += offset
    if start.min() < 2 / grid or start.max() > 1 - 3 / grid:
        raise ValueError("Particles outside grid")
    rho = c["density"]
    young = c["young_pa"]
    nu = 0.25
    mu = young / (2 * (1 + nu))
    lam = young * nu / ((1 + nu) * (1 - 2 * nu))
    sub = max(1, int(np.ceil(4 * grid * np.sqrt((lam + 2 * mu) / rho) / c["hz"])))
    if sub * c["steps"] > 12000:
        raise ValueError("MPM substep budget exceeded")
    dt = 1 / (c["hz"] * sub)
    x, v = [ti.Vector.field(3, ti.f32, shape=n) for _ in range(2)]
    F, C = [ti.Matrix.field(3, 3, ti.f32, shape=n) for _ in range(2)]
    volume = ti.field(ti.f32, shape=n)
    mass = ti.field(ti.f32, shape=(grid,) * 3)
    momentum = ti.Vector.field(3, ti.f32, shape=(grid,) * 3)
    valid = ti.field(ti.i32, shape=())
    jmin = ti.field(ti.f32, shape=())
    jmin[None] = 1.0
    x.from_numpy(start.astype("f"))
    volume.from_numpy(volumes.astype("f"))
    F.from_numpy(np.repeat(np.eye(3, dtype="f")[None], n, 0))

    @ti.kernel
    def step():
        for I in ti.grouped(mass):
            mass[I] = 0.0
            momentum[I] = ti.Vector.zero(ti.f32, 3)
        for p in x:
            base = ti.floor(x[p] * grid - 0.5).cast(ti.i32)
            local = x[p] * grid - base
            w = [0.5 * (1.5 - local) ** 2, 0.75 - (local - 1.0) ** 2, 0.5 * (local - 0.5) ** 2]
            eye = ti.Matrix.identity(ti.f32, 3)
            F[p] = (eye + dt * C[p]) @ F[p]
            J = F[p].determinant()
            ti.atomic_min(jmin[None], J)
            if not (J > 0.0 and J < 10.0):
                valid[None] = 1
            tau = mu * (F[p] @ F[p].transpose() - eye) + lam * ti.log(ti.max(J, 1.0e-6)) * eye
            m = volume[p] * rho
            affine = m * C[p] - 4 * dt * volume[p] * grid * grid * tau
            for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
                d = ti.Vector([i, j, k])
                wgt = w[i][0] * w[j][1] * w[k][2]
                momentum[base + d] += wgt * (m * v[p] + affine @ ((d - local) / grid))
                mass[base + d] += wgt * m
        for I in ti.grouped(mass):
            if mass[I] > 0.0:
                u = momentum[I] / mass[I]
                u[2] -= dt * c["gravity"]
                if I[2] <= 3 and u[2] < 0.0:
                    tang = ti.sqrt(u[0] ** 2 + u[1] ** 2)
                    factor = ti.max(0.0, 1.0 + c["friction"] * u[2] / ti.max(tang, 1.0e-8))
                    u = ti.Vector([factor * u[0], factor * u[1], 0.0])
                momentum[I] = u
        for p in x:
            base = ti.floor(x[p] * grid - 0.5).cast(ti.i32)
            local = x[p] * grid - base
            w = [0.5 * (1.5 - local) ** 2, 0.75 - (local - 1.0) ** 2, 0.5 * (local - 0.5) ** 2]
            u = ti.Vector.zero(ti.f32, 3)
            A = ti.Matrix.zero(ti.f32, 3, 3)
            for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
                d = ti.Vector([i, j, k])
                val = w[i][0] * w[j][1] * w[k][2] * momentum[base + d]
                u += val
                A += 4 * grid * val.outer_product(d - local)
            v[p], C[p] = u, A
            nxt = x[p] + dt * u
            if not (nxt.min() > 1.5 / grid and nxt.max() < 1 - 2 / grid):
                valid[None] = 1
            else:
                x[p] = nxt

    weights = volumes / volumes.sum()
    rows, snapshots = [], []
    for i in range(c["steps"] + 1):
        if i:
            for _ in range(sub):
                step()
        if valid[None]:
            raise ValueError("Inverted element or grid exit during MPM")
        pos = x.to_numpy() - offset
        rows.append([*(weights @ pos), *(weights @ v.to_numpy())])
        for _ in range((0, c["steps"] // 2, c["steps"]).count(i)):
            snapshots.append(pos.astype("f"))
    np.savez_compressed("snapshots.npz", xyz=snapshots, volumes=volumes)
    return rows, {
        "solver": "elastic MLS-MPM",
        "particles": n,
        "min_J": float(jmin[None]),
        "substeps": sub,
        "mass_kg": float(rho * volumes.sum()),
        "min_z": float(pos[:, 2].min()),
    }


def solve(c):
    arch = ti.cpu if c["device"] == "cpu" else ti.cuda
    ti.init(arch=arch, default_fp=ti.f32, enable_fallback=False, cpu_max_num_threads=4)
    if ti.lang.impl.current_cfg().arch != arch:
        raise RuntimeError("Taichi device mismatch")
    rows, stats = mpm(c) if c["task"] == "mpm" else ballistic(c)
    return rows, dict(version=".".join(map(str, ti.__version__)), device=str(arch), **stats)
