"""Native Warp stepping and inverse free-flight fit via reverse-mode differentiation."""

import numpy as np
import warp as wp


@wp.kernel
def drop(
    rows: wp.array2d(dtype=float),
    hz: float,
    steps: int,
    r: float,
    g: float,
    height: float,
    vx: float,
    vz: float,
):
    z = float(height)
    v = float(vz)
    for i in range(steps + 1):
        rows[i, 0] = float(i) * vx / hz
        rows[i, 2] = z
        rows[i, 3] = vx
        rows[i, 5] = v
        v = v - g / hz
        z = z + v / hz
        if z < r:
            z = r
            v = 0.0


@wp.kernel
def loss_kernel(
    g: wp.array(dtype=float),
    obs: wp.array(dtype=float),
    v0: float,
    dt: float,
    loss: wp.array(dtype=float),
):
    i = wp.tid()
    t = float(i) * dt
    z = obs[0] + v0 * t - 0.5 * g[0] * t * (t + dt)
    wp.atomic_add(loss, 0, (z - obs[i]) * (z - obs[i]))


def fit(c, device):
    data = np.load("observation.npy", allow_pickle=False)
    z = data[:, 2]
    flight = np.flatnonzero(z <= c["radius"] + 0.003)
    n = int(flight[0]) if len(flight) else len(z)
    if n < 6:
        raise ValueError("Need six pre-contact samples")
    obs = wp.array(z[:n].astype(np.float32), dtype=float, device=device)
    dt = 1 / c["hz"]
    init = 5.0
    g = wp.array([init], dtype=float, device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(loss_kernel, n, inputs=[g, obs, float(data[0, 5]), dt, loss], device=device)
    tape.backward(loss)
    gradient = float(g.grad.numpy()[0])
    t = np.arange(n) * dt
    jac = -0.5 * t * (t + dt)
    hessian = 2 * float(jac @ jac)
    estimate = init - gradient / hessian
    if not np.isfinite(estimate) or estimate <= 0:
        raise ValueError("Nonphysical fitted gravity")
    c.update(gravity=estimate, height=float(z[0]), vx=float(data[0, 3]), vz=float(data[0, 5]))
    return {
        "estimated_g": estimate,
        "gradient": gradient,
        "initial_g": init,
        "fit_frames": n,
        "initial_loss": float(loss.numpy()[0]),
    }


def solve(c):
    wp.init()
    device = "cpu" if c["device"] == "cpu" else "cuda:0"
    wp.set_device(device)
    if str(wp.get_device()) != device:
        raise RuntimeError("Warp device mismatch")
    extra = fit(c, device) if c["task"] == "fit_gravity" else {}
    rows = wp.zeros((c["steps"] + 1, 6), dtype=float, device=device)
    wp.launch(
        drop,
        dim=1,
        inputs=[
            rows,
            float(c["hz"]),
            c["steps"],
            float(c["radius"]),
            float(c["gravity"]),
            float(c["height"]),
            float(c["vx"]),
            float(c["vz"]),
        ],
        device=device,
    )
    return rows.numpy(), dict(
        version=wp.__version__, solver="Warp semi-implicit contact", device=device, **extra
    )
