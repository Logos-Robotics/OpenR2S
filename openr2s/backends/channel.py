"""Hydrostatic long waves in an open, flat, unit-width channel with reflecting ends."""

import numpy as np


def channel(c):
    n = 160
    dx = c["length"] / n
    x = (np.arange(n) + 0.5) * dx
    g = c["gravity"]
    u = np.zeros((n, 2))
    u[:, 0] = np.where(x < c["length"] * 0.4, c["left_depth"], c["right_depth"])
    mass = u[:, 0].sum() * dx
    history, rows = [], []
    substeps = 0
    for i in range(c["steps"] + 1):
        history.append(u.copy())
        h, hu = u.T
        rows.append(
            [
                float(h @ x / h.sum()),
                0.0,
                float(0.5 * h @ h / h.sum()),
                float(hu.sum() / h.sum()),
                0.0,
                0.0,
            ]
        )
        if i == c["steps"]:
            break
        remaining = 1 / c["hz"]
        while remaining > 1e-12:
            a = np.vstack((u[0] * [1, -1], u, u[-1] * [1, -1]))
            h, m = a.T
            speed = np.abs(m / h) + np.sqrt(g * h)
            dt = min(0.42 * dx / speed.max(), remaining)
            flux = np.column_stack((m, m * m / h + 0.5 * g * h * h))
            alpha = np.maximum(speed[:-1], speed[1:])
            flux = 0.5 * (flux[:-1] + flux[1:] - alpha[:, None] * np.diff(a, axis=0))
            u -= dt / dx * np.diff(flux, axis=0)
            remaining -= dt
            substeps += 1
            if not np.isfinite(u).all() or u[:, 0].min() <= 0 or substeps > 30000:
                raise ValueError("Invalid depth or channel CFL budget exceeded")
    a = np.array(history)
    drift = float(np.max(abs(a[:, :, 0].sum(1) * dx - mass)) / mass)
    if drift > 1e-9:
        raise ValueError("Channel volume drift")
    rows = np.array(rows)
    rows[:, 5] = np.gradient(rows[:, 2], 1 / c["hz"])
    np.savez_compressed("channel.npz", x_m=x, depth_m=a[:, :, 0], discharge_m2_s=a[:, :, 1])
    return rows, {
        "device": "cpu",
        "version": np.__version__,
        "solver": "Saint-Venant finite volume Rusanov",
        "tracked": "water centroid",
        "volume_drift": drift,
        "substeps": substeps,
        "right_gauge_peak_m": float(a[:, int(n * 0.8), 0].max()),
    }
