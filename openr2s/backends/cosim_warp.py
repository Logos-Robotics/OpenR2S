"""Internal central forces and symplectic Euler for a GPU particle layer."""

import warp as wp


@wp.kernel
def stretch(
    x: wp.array(dtype=wp.vec3),
    edges: wp.array(dtype=wp.vec2i),
    rest: wp.array(dtype=float),
    k: float,
    f: wp.array(dtype=wp.vec3),
):
    e = wp.tid()
    i = edges[e][0]
    j = edges[e][1]
    delta = x[j] - x[i]
    load = k * (wp.length(delta) - rest[e]) * wp.normalize(delta)
    wp.atomic_add(f, i, load)
    wp.atomic_sub(f, j, load)


@wp.kernel
def advance(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    f: wp.array(dtype=wp.vec3),
    inv: float,
    h: float,
):
    i = wp.tid()
    v[i] = v[i] + h * inv * f[i]
    x[i] = x[i] + h * v[i]
