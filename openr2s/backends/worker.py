"""Isolated engine workers. No renderer, external assets or downloads at runtime."""

import json
from pathlib import Path

import numpy as np


def pusher(c):
    if c["task"] != "push":
        return None
    t, x = np.asarray(c["drive"]).T
    return np.interp(np.arange(c["steps"] + 1) / c["hz"], t, x)


def newton(c):
    import newton as nt
    import warp as wp

    device = "cpu" if c["device"] == "cpu" else "cuda:0"
    wp.init()
    wp.set_device(device)
    if str(wp.get_device()) != device:
        raise RuntimeError("Newton device mismatch")
    b = nt.ModelBuilder(gravity=(0.0, 0.0, -c["gravity"]))
    cfg = b.ShapeConfig(
        mu=c["friction"],
        restitution=0.0,
        density=c["density"],
        mu_torsional=0.0,
        mu_rolling=0.0,
        gap=0.0,
    )
    b.add_ground_plane(cfg=cfg)
    body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, c["height"]), wp.quat_identity()))
    r = c["radius"]
    if c["task"] in ("slide", "push"):
        b.add_shape_box(body, hx=r, hy=r, hz=r, cfg=cfg)
    else:
        b.add_shape_sphere(body, radius=r, cfg=cfg)
    drive = pusher(c)
    if drive is not None:
        tool = b.add_body(
            xform=wp.transform(wp.vec3(float(drive[0]), 0.0, r), wp.quat_identity()),
            is_kinematic=True,
        )
        b.add_shape_box(tool, hx=0.01, hy=0.8 * r, hz=0.7 * r, cfg=cfg)
    model = b.finalize(device=device)
    engine = nt.solvers.SolverXPBD(model, iterations=8)
    a, z = model.state(), model.state()
    vel = a.body_qd.numpy().copy()
    vel[0, :3] = (c["vx"], 0.0, c["vz"])
    a.body_qd.assign(vel)
    ctrl = model.control()
    pipeline = nt.CollisionPipeline(model)
    contacts = pipeline.contacts()
    rows = []
    for i in range(c["steps"] + 1):
        rows.append([*a.body_q.numpy()[0, :3], *a.body_qd.numpy()[0, :3]])
        if i == c["steps"]:
            break
        if drive is not None:
            q, qd = a.body_q.numpy().copy(), a.body_qd.numpy().copy()
            q[tool, 0] = drive[i]
            qd[tool, 0] = (drive[i + 1] - drive[i]) * c["hz"]
            a.body_q.assign(q)
            a.body_qd.assign(qd)
        a.clear_forces()
        pipeline.collide(a, contacts)
        engine.step(a, z, ctrl, contacts, 1 / c["hz"])
        a, z = z, a
    return rows, {
        "version": nt.__version__,
        "runtime": wp.__version__,
        "solver": "SolverXPBD",
        "device": device,
    }


def physx(c):
    from importlib.metadata import version

    import sapien
    import sapien.physx as px

    system = px.PhysxCpuSystem()
    scene = sapien.Scene([system])
    scene.set_timestep(1 / c["hz"])
    material = px.PhysxMaterial(c["friction"], c["friction"], 0.0)
    scene.add_ground(altitude=0.0, render=False, material=material)
    builder = scene.create_actor_builder()
    r = c["radius"]
    if c["task"] in ("slide", "push"):
        builder.add_box_collision(half_size=[r] * 3, material=material, density=c["density"])
    else:
        builder.add_sphere_collision(radius=r, material=material, density=c["density"])
    builder.initial_pose = sapien.Pose([0.0, 0.0, c["height"]])
    obj = builder.build(name="object")
    body = obj.find_component_by_type(px.PhysxRigidDynamicComponent)
    body.linear_damping = body.angular_damping = 0.0
    body.linear_velocity = [c["vx"], 0.0, c["vz"]]
    drive = pusher(c)
    if drive is not None:
        tool = scene.create_actor_builder()
        tool.add_box_collision(half_size=[0.01, 0.8 * r, 0.7 * r], material=material)
        tool.initial_pose = sapien.Pose([drive[0], 0.0, r])
        arm = tool.build_kinematic(name="pusher")
        tip = arm.find_component_by_type(px.PhysxRigidDynamicComponent)
    rows = []
    for i in range(c["steps"] + 1):
        rows.append([*obj.pose.p, *body.linear_velocity])
        if i < c["steps"]:
            if drive is not None:
                tip.kinematic_target = sapien.Pose([drive[i + 1], 0.0, r])
            scene.step()
    return rows, {"version": version("sapien"), "solver": "PhysX via SAPIEN", "device": "cpu"}


def write_result(engine, rows, info):
    series = np.asarray(rows, dtype=np.float64)
    np.save("states.npy", series, allow_pickle=False)
    Path("engine.json").write_text(json.dumps(dict(engine=engine, **info), allow_nan=False))


def run():
    c = json.loads(Path("request.json").read_text())
    engine = c["engine"]
    if engine == "channel":
        from channel import channel

        rows, info = channel(c)
    elif engine == "coupled":
        from flexible import impact

        rows, info = impact(c)
    elif engine in ("sapien", "pybullet", "pymunk"):
        import interactions

        rows, info = {
            "sapien": interactions.sapien,
            "pybullet": interactions.pybullet,
            "pymunk": interactions.planar,
        }[engine](c)
    elif engine in ("sofa", "elastica", "mujoco"):
        import flexible

        rows, info = {
            "sofa": flexible.sofa,
            "elastica": flexible.elastica,
            "mujoco": flexible.cloth,
        }[engine](c)
    elif engine in ("newton", "physx"):
        rows, info = {"newton": newton, "physx": physx}[engine](c)
    elif engine == "warp":
        from warp_backend import solve

        rows, info = solve(c)
    elif engine == "taichi":
        from taichi_backend import solve

        rows, info = solve(c)
    elif engine == "usd":
        from isaac_backend import export

        info = export(c)
        Path("engine.json").write_text(json.dumps(dict(engine=engine, **info)))
        return
    elif engine == "isaac":
        from isaac_backend import solve

        solve(c, write_result)
        return
    else:
        raise ValueError(engine)
    write_result(engine, rows, info)


if __name__ == "__main__":
    run()
