"""Small, controlled interaction scenes. Positions and rates in SI."""

from importlib.metadata import version

import numpy as np


def joints(c, b=None):
    door = c["task"] == "hinge"
    mass = c["mass"]
    # Both engines use the same joint origin, link inertia and force law.
    half = np.array([0.15, 0.015, 0.1] if door else [0.1, 0.12, 0.04])
    anchor = [0.0, 0.0, 0.2]
    local = [0.15, 0.0, 0.0] if door else [0.0, 0.0, 0.0]
    if b is None:
        import sapien as s

        scene = s.Scene([s.physx.PhysxCpuSystem()])
        scene.set_timestep(1 / c["hz"])
        ab = scene.create_articulation_builder()
        root = ab.create_link_builder()
        child = ab.create_link_builder(root)
        child.add_box_collision(half_size=half.tolist(), density=mass / np.prod(2 * half))
        quat = [2**-0.5, 0.0, -(2**-0.5), 0.0] if door else [1.0, 0.0, 0.0, 0.0]
        child.set_joint_properties(
            "revolute" if door else "prismatic",
            [[-1.55, 1.55] if door else [-0.3, 0.3]],
            s.Pose(anchor, quat),
            s.Pose([-v for v in local], quat),
        )
        link = ab.build(fix_root_link=True)
        link.set_sleep_threshold(0.0)
        tip = link.get_links()[-1]
        tip.linear_damping = tip.angular_damping = 0.0
        # PhysX sets joint friction to 0.05 even with a zero builder default.
        tip.joint.friction = 0.0

        def observe():
            return float(link.get_qpos()[0]), float(link.get_qvel()[0])

        def advance(force):
            link.set_qf([force])
            scene.step()
    else:
        shape = b.createCollisionShape(
            b.GEOM_BOX, halfExtents=half.tolist(), collisionFramePosition=local
        )
        uid = b.createMultiBody(
            baseMass=0,
            linkMasses=[mass],
            linkCollisionShapeIndices=[shape],
            linkVisualShapeIndices=[-1],
            linkPositions=[anchor],
            linkOrientations=[[0, 0, 0, 1]],
            linkInertialFramePositions=[local],
            linkInertialFrameOrientations=[[0, 0, 0, 1]],
            linkParentIndices=[0],
            linkJointTypes=[b.JOINT_REVOLUTE if door else b.JOINT_PRISMATIC],
            linkJointAxis=[[0, 0, 1] if door else [1, 0, 0]],
        )
        b.changeDynamics(uid, 0, linearDamping=0, angularDamping=0)
        b.setJointMotorControl2(uid, 0, b.VELOCITY_CONTROL, force=0)

        def observe():
            return b.getJointState(uid, 0)[:2]

        def advance(force):
            b.setJointMotorControl2(uid, 0, b.TORQUE_CONTROL, force=force)
            b.stepSimulation()

    poses, rows, channels = [], [], []
    I = mass * (0.15**2 + (0.15**2 + 0.015**2) / 3) if door else mass
    t, target = np.asarray(c["drive"]).T
    for i in range(c["steps"] + 1):
        q, v = observe()
        goal = float(np.interp(i / c["hz"], t, target))
        force = float(np.clip(I * (400 * (goal - q) - 40 * v), -c["max_effort"], c["max_effort"]))
        channels.append([i / c["hz"], q, v, goal, force])
        a = q if door else 0.0
        A, B = np.cos(a), np.sin(a)
        pose = np.eye(4)
        pose[:2, :2] = [[A, -B], [B, A]]
        pose[:3, 3] = [0.15 * A if door else q, 0.15 * B if door else 0.0, 0.2]
        poses.append(pose)
        vel = [-0.15 * B * v, 0.15 * A * v, 0.0] if door else [v, 0.0, 0.0]
        rows.append([*pose[:3, 3], *vel])
        if i < c["steps"]:
            advance(force - c["resistance"] * v)
    np.save("poses.npy", poses)
    np.savetxt("joint.csv", channels, delimiter=",", header="t_s,q,qdot,target,effort", comments="")
    return rows, {
        "q_final": q,
        "tracking_error": abs(q - goal),
        "unit": "rad" if door else "m",
        "tracked": "link center",
        "peak_effort": float(np.max(np.abs(np.array(channels)[:, 4]))),
    }


def pinch(c):
    import sapien as s

    px = s.physx
    scene = s.Scene([px.PhysxCpuSystem()])
    scene.set_timestep(1 / c["hz"])
    scene.add_ground(altitude=0.0, render=False)
    mat = px.PhysxMaterial(c["friction"], c["friction"], 0.0)
    base = scene.create_actor_builder()
    base.add_box_collision(half_size=[0.025] * 3, density=c["mass"] / 0.05**3, material=mat)
    base.initial_pose = s.Pose([0.0, 0.0, 0.025])
    obj = base.build(name="cube")
    body = obj.find_component_by_type(px.PhysxRigidDynamicComponent)
    body.linear_damping = body.angular_damping = 0.0
    fingers = []

    def pose(side, t):
        gap = np.interp(t, [0, 0.2, 0.35, 1], [0.045, c["gap"] / 2, c["gap"] / 2, c["gap"] / 2])
        z = np.interp(t, [0, 0.3, 0.75, 1], [0.0, 0.0, c["lift"], c["lift"]])
        return s.Pose([0.0, side * (gap + 0.008), 0.027 + z])

    for side in (-1, 1):
        f = scene.create_actor_builder()
        f.add_box_collision(half_size=[0.026, 0.008, 0.021], material=mat)
        f.initial_pose = pose(side, 0.0)
        hand = f.build_kinematic(name=str(side))
        fingers.append((side, hand.find_component_by_type(px.PhysxRigidDynamicComponent)))
    rows = []
    for i in range(c["steps"] + 1):
        rows.append([*obj.pose.p, *body.linear_velocity])
        if i < c["steps"]:
            for side, tip in fingers:
                tip.kinematic_target = pose(side, (i + 1) / c["steps"])
            scene.step()
    return rows, {
        "tracked": "cube center",
        "rise_m": float(rows[-1][2] - rows[0][2]),
        "target_lift_m": c["lift"],
        "held": bool(abs(rows[-1][2] - 0.025 - c["lift"]) < 0.01 and abs(rows[-1][5]) < 0.05),
    }


def sapien(c):
    rows, info = pinch(c) if c["task"] == "pinch" else joints(c)
    return rows, dict(
        solver="SAPIEN PhysX pinch" if c["task"] == "pinch" else "SAPIEN PhysX articulation",
        device="cpu",
        version=version("sapien"),
        **info,
    )


def camera(b, body):
    w, h = 160, 120
    near, far = 0.01, 4.0
    view = b.computeViewMatrix([0.45, -0.65, 0.46], [0.08, 0, 0.12], [0, 0, 1])
    proj = b.computeProjectionMatrixFOV(50, w / h, near, far)
    _, _, rgba, buf, ids = b.getCameraImage(w, h, view, proj, renderer=b.ER_TINY_RENDERER)
    z = far * near / (far - (far - near) * np.asarray(buf, dtype=float).reshape(h, w))
    mask = (np.asarray(ids).reshape(h, w) == body).astype(np.uint8)
    if not mask.any():
        raise ValueError("Target outside the virtual camera")
    np.save("rgb.npy", np.asarray(rgba, dtype=np.uint8).reshape(h, w, 4)[:, :, :3])
    np.save("depth.npy", z)
    np.save("mask.npy", mask)
    mat = np.linalg.inv(np.reshape(view, (4, 4), order="F")) @ np.diag([1, -1, -1, 1])
    return {
        "fx": proj[0] * w / 2,
        "fy": proj[5] * h / 2,
        "cx": w / 2,
        "cy": h / 2 - 1,
        "world_from_camera": mat.tolist(),
        "mask_pixels": int(mask.sum()),
        "to_m": 1.0,
    }


def bullets(b, c):
    floor = b.createMultiBody(0, b.createCollisionShape(b.GEOM_PLANE))
    mu = c["friction"] ** 0.5
    b.changeDynamics(floor, -1, lateralFriction=mu, restitution=0.0)
    r = c["radius"]
    if c["task"] == "grains":
        sphere = b.createCollisionShape(b.GEOM_SPHERE, radius=r)
        ids = []
        for i, j, k in np.ndindex(4, 4, 5):
            pos = [
                (i - 1.5) * 2.1 * r + 0.2 * r * (k % 2),
                (j - 1.5) * 2.1 * r,
                c["height"] + k * 2.1 * r,
            ]
            obj = b.createMultiBody(c["density"] * 4 * np.pi * r**3 / 3, sphere, basePosition=pos)
            b.changeDynamics(obj, -1, lateralFriction=mu, rollingFriction=0.002, restitution=0.0)
            ids.append(obj)
        rows, snaps = [], []
        for i in range(c["steps"] + 1):
            xyz = np.array([b.getBasePositionAndOrientation(o)[0] for o in ids])
            vel = np.array([b.getBaseVelocity(o)[0] for o in ids])
            rows.append([*xyz.mean(0), *vel.mean(0)])
            if i in (0, c["steps"] // 2, c["steps"]):
                snaps.append(xyz)
            if i < c["steps"]:
                b.stepSimulation()
        np.savez_compressed("snapshots.npz", xyz=snaps)
        return rows, {
            "tracked": "grain centroid",
            "particles": len(ids),
            "min_z_m": float(xyz[:, 2].min()),
            "spread_rms_m": float(np.sqrt(np.mean(np.sum(xyz[:, :2] ** 2, axis=1)))),
        }
    ball = c["task"] == "drop"
    geom = b.GEOM_SPHERE if ball else b.GEOM_BOX
    spec = {"radius": r} if ball else {"halfExtents": [r] * 3}
    mass = c["density"] * (4 * np.pi * r**3 / 3 if ball else (2 * r) ** 3)
    shape = b.createCollisionShape(geom, **spec)
    visual = b.createVisualShape(geom, rgbaColor=[0.1, 0.6, 0.9, 1], **spec)
    obj = b.createMultiBody(mass, shape, visual, [0, 0, c["height"]])
    b.changeDynamics(
        obj, -1, lateralFriction=mu, restitution=0.0, linearDamping=0.0, angularDamping=0.0
    )
    b.resetBaseVelocity(obj, [c["vx"], 0, c["vz"]])
    if c["task"] == "push":
        t, x = np.array(c["drive"]).T
        drive = np.interp(np.arange(c["steps"] + 1) / c["hz"], t, x)
        tool = b.createMultiBody(
            0,
            b.createCollisionShape(b.GEOM_BOX, halfExtents=[0.01, 0.8 * r, 0.7 * r]),
            basePosition=[drive[0], 0, r],
        )
        b.changeDynamics(tool, -1, lateralFriction=mu)
    rows = []
    for i in range(c["steps"] + 1):
        rows.append([*b.getBasePositionAndOrientation(obj)[0], *b.getBaseVelocity(obj)[0]])
        if i == c["steps"]:
            break
        if c["task"] == "push":
            b.resetBasePositionAndOrientation(tool, [drive[i], 0, r], [0, 0, 0, 1])
            b.resetBaseVelocity(tool, [(drive[i + 1] - drive[i]) * c["hz"], 0, 0])
        b.stepSimulation()
    info = {"camera": camera(b, obj)} if c["capture"] else {}
    return rows, info


def pybullet(c):
    import pybullet as b

    uid = b.connect(b.DIRECT)
    try:
        b.setTimeStep(1 / c["hz"])
        b.setGravity(0, 0, -c["gravity"])
        b.setPhysicsEngineParameter(numSolverIterations=75)
        rows, stats = joints(c, b) if c["task"] in ("hinge", "drawer") else bullets(b, c)
        return rows, dict(
            solver="PyBullet DIRECT", device="cpu", version=version("pybullet"), **stats
        )
    finally:
        b.disconnect(uid)


def planar(c):
    import pymunk as pm

    world = pm.Space()
    r = c["radius"]
    bodies = []
    for i in range(2):
        m = c["mass"]
        body = pm.Body(m, pm.moment_for_circle(m, 0, r))
        body.position = (0.15 * i, c["offset"] * i)
        body.velocity = (0 if i else c["vx"], 0)
        disk = pm.Circle(body, r)
        disk.elasticity = np.sqrt(c["restitution"])
        world.add(body, disk)
        bodies.append(body)
    a, b = bodies
    rows, other = [], []
    for i in range(c["steps"] + 1):
        rows.append([*a.position, 0.0, *a.velocity, 0.0])
        other.append([*b.position, 0.0, *b.velocity, 0.0])
        if i < c["steps"]:
            for _ in range(4):
                world.step(0.25 / c["hz"])
    np.save("second.npy", other)
    return rows, {
        "solver": "Pymunk planar disks",
        "device": "cpu",
        "version": pm.version,
        "tracked": "incident disk",
        "second_vx": b.velocity.x,
        "momentum_error": float(c["mass"] * (a.velocity + b.velocity - (c["vx"], 0)).length),
    }
