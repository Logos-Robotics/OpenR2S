"""Isolated physics worker. Input is a scene with no post-initial observations."""

import json
from pathlib import Path
import numpy as np


def mat(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def blend(p, q, t, u):
    a, b = q[t - 1], q[t]
    c = (1 - u) * a + u * b * np.where((a * b).sum(-1, keepdims=True) < 0, -1, 1)
    return p[t - 1] + u * (p[t] - p[t - 1]), c / np.linalg.norm(c, axis=1, keepdims=True)


def text(x):
    return " ".join(str(i) for i in np.ravel(x))


def surface(s, q):
    return s["x"] + np.einsum("ij,ijk->ik", s["weights"], (q - s["nodes"])[s["near"]])


def strand(s, centers, rot):
    i = s["owner"]
    mid = (s["nodes"][1:] + s["nodes"][:-1]) / 2
    return centers[i] + np.einsum("ijk,ik->ij", rot[i], s["x"] - mid[i])


def measure(s):
    q = s["nodes"]
    if "tetra" in s:
        a = q[s["tetra"]]
        return np.linalg.det(a[:, 1:] - a[:, :1]).sum() / 6
    return float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum() * np.pi * radius(s) ** 2)


def radius(s):
    return float(np.clip(np.ptp(s["x"][:, 2]) * 0.46, 0.004, 0.016))


def mj(c, s):
    import mujoco as m

    q = s["nodes"]
    pc = s["centers"]
    quat = s["quats"]
    solid = c["body"] == "solid"
    sub = 40 if solid else 20
    dt = 1 / c["hz"] / sub
    mass = measure(s) * c["density"]
    method = "discrete" if solid else "implicitfast"
    xml = [
        '<mujoco><compiler angle="radian" inertiafromgeom="auto"/>',
        f'<option timestep="{dt}" integrator="{method}" iterations="22" tolerance="1e-7" cone="elliptic" jacobian="sparse"/>',
        '<default><geom solref=".006 1" friction=".52 .003 .0001" condim="3"/></default><worldbody>',
        f'<geom name="floor" type="plane" pos="0 0 {c["floor"]}" size="1 1 .01" contype="2" conaffinity="1"/>',
    ]
    # When the initial frame is already pinched there is no unloaded configuration.
    # A measured patch attachment replaces a second, penetrating collision constraint.
    mask = 0 if solid and len(s["bind"]) else 2
    for j, (v, r) in enumerate(zip(pc[0], quat[0])):
        xml.append(
            f'<body name="pad{j}" mocap="true" pos="{text(v)}" quat="{text(r)}"><geom type="box" size="{text(s["pad"])}" contype="{mask}" conaffinity="{int(mask>0)}" friction="{c["friction"]} .002 .0001"/></body>'
        )
    if solid:
        xml.append(
            f'<flexcomp name="soft" type="direct" dim="3" point="{text(q)}" element="{text(s["tetra"])}" radius=".0008" mass="{mass}"><contact selfcollide="none" contype="1" conaffinity="2" solref=".007 1" friction=".52 .001 .0001"/><elasticity young="{c["young"]}" poisson=".32" damping=".002"/></flexcomp>'
        )
    else:
        for j, (a, b) in enumerate(zip(q, q[1:])):
            delta = a if j == 0 else a - q[j - 1]
            xml.append(f'<body name="link{j}" pos="{text(delta)}">')
            xml.append(
                "<freejoint/>"
                if not j
                else f'<joint type="ball" damping=".00009" stiffness="{c["bend"]}" armature=".0000004"/>'
            )
            xml.append(
                f'<geom type="capsule" fromto="0 0 0 {text(b-a)}" size="{radius(s)}" mass="{mass/(len(q)-1)}" contype="1" conaffinity="2"/>'
            )
        xml.append("</body>" * (len(q) - 1))
    xml.append("</worldbody><equality>")
    # Use a compliant grip for tetrahedra; tolerates measured pad offsets
    # without forcing multiple neighbouring tetrahedra into a rigid jaw frame.
    response = 'solref=".015 1"'
    if solid:
        # Scale contact compliance with object extent. A small foam object
        # requires a shorter relaxation time than a large deforming body.
        extent = np.ptp(q, axis=0).max()
        tau = np.clip(c["grip_s"] * extent / 0.05, 0.007, 0.027)
        impedance = np.clip(0.96 - 3.0 * extent, 0.48, 0.88)
        response = f'solref="{tau} 1" solimp="{impedance} .90 .009"'
    for i, j in s["bind"]:
        link = min(i, len(q) - 2)
        name = f"soft_{i}" if solid else f"link{link}"
        anchor = np.zeros(3) if solid else q[i] - q[link]
        xml.append(f'<connect body1="{name}" body2="pad{j}" anchor="{text(anchor)}" {response}/>')
    xml.append("</equality></mujoco>")
    Path("model.xml").write_text("".join(xml))
    model = m.MjModel.from_xml_string("".join(xml))
    data = m.MjData(model)
    if not solid:
        ids = [model.body("link" + str(i)).id for i in range(len(q) - 1)]
    m.mj_forward(model, data)
    if solid and not np.allclose(data.flexvert_xpos, q, atol=1e-7):
        raise ValueError("Flex index mismatch")
    tracks = [s["x"]]
    nodes = [q]
    nc = 0
    for t in range(1, len(pc)):
        for it in range(sub):
            p, r = blend(pc, quat, t, (it + 1) / sub)
            data.mocap_pos[:] = p
            data.mocap_quat[:] = r
            if len(s["bind"]):
                j = s["bind"][:, 1] // 2
                data.eq_active[:] = (s["half"][t, j] - s["half"][0, j]) < 0.009
            m.mj_step(model, data)
            nc += data.ncon
        if data.warning.number.any() or abs(data.time - t / c["hz"]) > 1.0e-5:
            raise ValueError("MuJoCo unstable or time reset")
        m.mj_forward(model, data)
        if solid:
            a = data.flexvert_xpos.copy()
            tracks.append(surface(s, a))
            nodes.append(a)
        else:
            rot = data.xmat[ids].reshape(-1, 3, 3)
            start = data.xpos[ids]
            end = start + np.einsum("ijk,ik->ij", rot, np.diff(q, axis=0))
            tracks.append(strand(s, 0.5 * (start + end), rot))
            nodes.append(np.vstack([start, end[-1]]))
    return (
        tracks,
        nodes,
        dict(
            version=m.__version__,
            solver="MuJoCo flex FEM" if solid else "MuJoCo ball-joint chain",
            steps=(len(pc) - 1) * sub,
            contact_samples=int(nc),
            mass=float(mass),
        ),
    )


def bullet(c, s):
    import pybullet as b
    from importlib.metadata import version

    b.connect(b.DIRECT)
    q = s["nodes"]
    pc = s["centers"]
    quat = s["quats"]
    sub = 16
    dt = 1 / c["hz"] / sub
    b.setTimeStep(dt)
    b.setGravity(0, 0, -9.81)
    b.setPhysicsEngineParameter(numSolverIterations=40)
    b.createMultiBody(0, b.createCollisionShape(b.GEOM_PLANE), basePosition=[0, 0, c["floor"]])

    def xyzw(r):
        return np.roll(r, -1).tolist()

    pad = b.createCollisionShape(b.GEOM_BOX, halfExtents=s["pad"].tolist())
    hands = [
        b.createMultiBody(0, pad, basePosition=p.tolist(), baseOrientation=xyzw(r))
        for p, r in zip(pc[0], quat[0])
    ]
    for hand in hands:
        b.changeDynamics(hand, -1, lateralFriction=c["friction"])
    mass = measure(s) * c["density"]
    segments = []
    mid = (q[1:] + q[:-1]) / 2
    for k, (a, l) in enumerate(zip(mid, np.diff(q, axis=0))):
        u = l / np.linalg.norm(l)
        quat0 = np.r_[-u[1], u[0], 0.0, 1.0 + u[2]]
        quat0 /= np.linalg.norm(quat0)
        shape = b.createCollisionShape(
            b.GEOM_CAPSULE,
            radius=radius(s),
            height=float(np.linalg.norm(l)),
            collisionFrameOrientation=quat0.tolist(),
        )
        body = b.createMultiBody(mass / len(mid), shape, basePosition=a.tolist())
        b.changeDynamics(body, -1, lateralFriction=0.58, linearDamping=0.15, angularDamping=0.35)
        for prev in segments:
            b.setCollisionFilterPair(prev, body, -1, -1, 0)
        if k:
            b.createConstraint(
                segments[-1],
                -1,
                body,
                -1,
                b.JOINT_POINT2POINT,
                [0, 0, 0],
                (q[k] - mid[k - 1]).tolist(),
                (q[k] - a).tolist(),
            )
        segments.append(body)
    fixed = []
    for i, j in s["bind"]:
        k = min(i, len(segments) - 1)
        offset = (q[i] - pc[0, j]) @ mat(quat[0, j])
        cid = b.createConstraint(
            segments[k],
            -1,
            hands[j],
            -1,
            b.JOINT_POINT2POINT,
            [0, 0, 0],
            (q[i] - mid[k]).tolist(),
            offset.tolist(),
        )
        fixed.append((cid, j // 2))
    tracks = [s["x"]]
    nodes = [q]
    nc = 0
    for t in range(1, len(pc)):
        for cid, j in fixed:
            b.changeConstraint(
                cid, maxForce=0.0 if s["half"][t, j] - s["half"][0, j] > 0.009 else 0.8
            )
        for it in range(sub):
            p, r = blend(pc, quat, t, (it + 1) / sub)
            for j, hand in enumerate(hands):
                b.resetBasePositionAndOrientation(hand, p[j].tolist(), xyzw(r[j]))
                b.resetBaseVelocity(
                    hand, linearVelocity=((pc[t, j] - pc[t - 1, j]) * c["hz"]).tolist()
                )
            b.stepSimulation()
        nc += len(b.getContactPoints())
        bodies = [b.getBasePositionAndOrientation(z) for z in segments]
        centers = np.array([w[0] for w in bodies])
        rot = np.array([b.getMatrixFromQuaternion(w[1]) for w in bodies]).reshape(-1, 3, 3)
        edge = np.einsum("ijk,ik->ij", rot, np.diff(q, axis=0))
        nodes.append(np.vstack((centers - edge / 2, (centers + edge / 2)[-1])))
        tracks.append(strand(s, centers, rot))
    b.disconnect()
    return (
        tracks,
        nodes,
        dict(
            version=version("pybullet"),
            solver="PyBullet capsule chain",
            steps=(len(pc) - 1) * sub,
            contact_samples=int(nc),
            mass=float(mass),
        ),
    )


def sofa(c, s):
    import Sofa
    import Sofa.Simulation
    import SofaRuntime

    SofaRuntime.importPlugin("Sofa.Component")
    q = s["nodes"]
    tet = s["tetra"]
    pc = s["centers"]
    quat = s["quats"]
    sub = 18
    dt = 1 / c["hz"] / sub
    mass = measure(s) * c["density"]
    unit = mass / len(q)
    root = Sofa.Core.Node("scene")
    root.dt.value = dt
    root.gravity.value = [0.0, 0.0, -9.81]
    root.addObject("DefaultAnimationLoop")
    root.addObject("EulerImplicitSolver", rayleighMass=4.0, rayleighStiffness=0.003)
    root.addObject("CGLinearSolver", iterations=55, tolerance=1e-10, threshold=1e-14)
    root.addObject("TetrahedronSetTopologyContainer", position=q.tolist(), tetrahedra=tet.tolist())
    dofs = root.addObject("MechanicalObject", template="Vec3d", position=q.tolist())
    root.addObject("UniformMass", totalMass=mass)
    root.addObject(
        "TetrahedronFEMForceField", method="large", youngModulus=c["young"], poissonRatio=0.32
    )
    applied = root.addObject(
        "ConstantForceField", indices=list(range(len(q))), forces=np.zeros_like(q).tolist()
    )
    Sofa.Simulation.init(root)
    ii, jj = s["bind"].T
    offsets = np.array([(q[i] - pc[0, j]) @ mat(quat[0, j]) for i, j in s["bind"]]).reshape(-1, 3)
    tracks = [s["x"]]
    nodes = [q]
    nc = 0
    low = 1.0
    rest = np.linalg.det(q[tet[:, 1:]] - q[tet[:, :1]])
    # Host supplies regularised contact forces only. SOFA integrates mass,
    # gravity, internal FEM forces and damping, including the free nodes.
    for t in range(1, len(pc)):
        for it in range(sub):
            p, r = blend(pc, quat, t, (it + 1) / sub)
            rot = np.array([mat(z) for z in r])
            x = dofs.position.array()
            v = dofs.velocity.array()
            acc = np.zeros_like(q)
            dep = c["floor"] - x[:, 2]
            normal = np.where(dep > 0, np.maximum(0, 38000 * dep - 210 * v[:, 2]), 0)
            acc[:, 2] = normal
            acc[:, :2] = (
                -v[:, :2]
                * np.minimum(
                    150, 0.52 * normal / np.maximum(np.linalg.norm(v[:, :2], axis=1), 1e-7)
                )[:, None]
            )
            local = (x[None] - p[:, None]) @ rot
            depths = s["pad"] + 0.001 - abs(local)
            h, k = np.where(depths.min(2) > 0)
            if len(k):
                nc += len(k)
                axis = depths[h, k].argmin(1)
                direction = rot[h, :, axis] * np.sign(local[h, k, axis])[:, None]
                vel = (pc[t, h] - pc[t - 1, h]) * c["hz"] - v[k]
                vn = (vel * direction).sum(1)
                amount = np.maximum(0, 30000 * depths[h, k, axis] + 150 * vn)
                tan = vel - vn[:, None] * direction
                slip = np.minimum(
                    140, c["friction"] * amount / np.maximum(np.linalg.norm(tan, axis=1), 1e-6)
                )
                np.add.at(acc, k, amount[:, None] * direction + slip[:, None] * tan)
            if len(ii):
                targets = p[jj] + np.einsum("ijk,ik->ij", rot[jj], offsets)
                active = (s["half"][t, jj // 2] - s["half"][0, jj // 2]) < 0.009
                acc[ii] += active[:, None] * (47000 * (targets - x[ii]) - 170 * v[ii])
            applied.forces.value = (unit * np.clip(acc, -640, 640)).tolist()
            Sofa.Simulation.animate(root, dt)
        q2 = dofs.position.array().copy()
        ratio = np.linalg.det(q2[tet[:, 1:]] - q2[tet[:, :1]]) / rest
        if not np.isfinite(q2).all():
            raise ValueError("Diverged FEM")
        low = min(low, float(ratio.min()))
        nodes.append(q2)
        tracks.append(surface(s, q2))
    Sofa.Simulation.unload(root)
    return (
        tracks,
        nodes,
        dict(
            version=str(Sofa.GetVersion()),
            solver="SOFA corotational tetrahedral FEM",
            steps=(len(pc) - 1) * sub,
            contact_samples=int(nc),
            mass=float(mass),
            min_J=low,
        ),
    )


def main():
    c = json.loads(Path("request.json").read_text())
    with np.load("initial.npz", allow_pickle=False) as file:
        s = {k: file[k] for k in file.files}
    tracks, nodes, info = {"mujoco": mj, "pybullet": bullet, "sofa": sofa}[c["engine"]](c, s)
    nodes = np.asarray(nodes)
    if "tetra" in s:
        ids = s["tetra"]
        det = np.linalg.det(nodes[:, ids[:, 1:]] - nodes[:, ids[:, :1]])
        info["min_J"] = float((det / det[:1]).min())
    np.savez_compressed(
        "prediction.npz", xyz=np.asarray(tracks), nodes=nodes, frames=s["frames"], ids=s["ids"]
    )
    Path("engine.json").write_text(json.dumps(dict(engine=c["engine"], **info), allow_nan=False))


if __name__ == "__main__":
    main()
