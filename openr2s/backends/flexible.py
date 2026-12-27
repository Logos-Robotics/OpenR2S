"""Headless deformable backends. All inputs in SI and Z up."""

import itertools
from importlib.metadata import version

import numpy as np


def beam():
    shape = (13, 4, 4)
    x = np.indices(shape).reshape(3, -1).T * 0.01
    t = []
    for cell in np.ndindex(12, 3, 3):
        for perm in itertools.permutations(range(3)):
            walk = np.vstack([np.zeros(3, int), np.eye(3, dtype=int)[list(perm)]]).cumsum(0)
            t.append(np.ravel_multi_index((cell + walk).T, shape))
    return x, np.array(t)


def det(x, t):
    a = x[t]
    return np.linalg.det(a[:, 1:] - a[:, :1])


def make_fem(c, pad=False):
    import Sofa
    import Sofa.Simulation
    import SofaRuntime

    SofaRuntime.importPlugin("Sofa.Component")
    if "mesh_sha256" in c:
        with np.load("particles.npz") as f:
            x, t = f["points"], f["tetra"].astype(int)
    else:
        x, t = beam()
    d = det(x, t)
    if np.min(np.abs(d)) < 1.0e-16:
        raise ValueError("Degenerate FEM volume")
    t[d < 0] = t[d < 0][:, [0, 2, 1, 3]]
    span = np.ptp(x[:, 0])
    clamp = (
        np.flatnonzero(x[:, 2] == 0.0)
        if pad
        else np.flatnonzero(x[:, 0] <= x[:, 0].min() + c["clamp_fraction"] * span)
    )
    if len(clamp) < 3 or not span:
        raise ValueError("Insufficient fixed nodes")
    root = Sofa.Core.Node("fem")
    root.dt.value = 1 / c["hz"]
    root.gravity.value = [0.0, 0.0, -c["gravity"]]
    root.addObject("DefaultAnimationLoop")
    root.addObject("EulerImplicitSolver", rayleighMass=3.0, rayleighStiffness=0.001)
    root.addObject("CGLinearSolver", iterations=100, tolerance=1e-10, threshold=1e-14)
    root.addObject("TetrahedronSetTopologyContainer", position=x.tolist(), tetrahedra=t.tolist())
    dofs = root.addObject("MechanicalObject", template="Vec3d", position=x.tolist())
    mass = root.addObject("MeshMatrixMass", massDensity=c["density"], lumping=True)
    root.addObject(
        "TetrahedronFEMForceField",
        method="large",
        youngModulus=c["young_pa"],
        poissonRatio=c["poisson"],
    )
    root.addObject("FixedProjectiveConstraint", indices=clamp.tolist())
    return root, dofs, mass, x, t, clamp


def sofa(c):
    import Sofa.Simulation

    root, dofs, mass, x, t, clamp = make_fem(c)
    d = det(x, t)
    tip = np.flatnonzero(x[:, 0] >= x[:, 0].max() - 0.025 * np.ptp(x[:, 0]))
    Sofa.Simulation.init(root)
    try:
        target_mass = float(np.abs(d).sum() / 6 * c["density"])
        total = float(mass.totalMass.value)
        if not np.isclose(total, target_mass, rtol=0.002):
            raise ValueError(f"Mass disagreement {total} vs {target_mass}")
        rows, snaps = [], []
        low = 1.0
        for i in range(c["steps"] + 1):
            if i:
                Sofa.Simulation.animate(root, 1 / c["hz"])
            q = dofs.position.array()
            if np.max(np.abs(q[clamp] - x[clamp])) > 1e-7:
                raise ValueError("Failed clamp")
            ratio = det(q, t) / np.abs(d)
            if not np.isfinite(ratio).all() or ratio.min() <= 0:
                raise ValueError(f"Inverted FEM tetrahedron at sample {i}")
            low = min(low, float(ratio.min()))
            rows.append([*q[tip].mean(0), *dofs.velocity.array()[tip].mean(0)])
            if i in (0, c["steps"] // 2, c["steps"]):
                snaps.append(q.copy())
        np.savez_compressed("snapshots.npz", xyz=snaps, tetra=t, clamped=clamp)
        return rows, {
            "solver": "SOFA corotational tetrahedral FEM",
            "version": str(Sofa.GetVersion()),
            "device": "cpu",
            "vertices": len(x),
            "tets": len(t),
            "fixed_nodes": len(clamp),
            "mass_kg": total,
            "min_J": low,
            "tracked": "free end centroid",
            "tip_sag_m": rows[0][2] - rows[-1][2],
        }
    finally:
        Sofa.Simulation.unload(root)


def elastica(c):
    import elastica as e

    class System(e.BaseSystemCollection, e.Constraints, e.Forcing, e.Damping):
        pass

    sim = System()
    n = 20
    length = c["length"]
    rod = e.CosseratRod.straight_rod(
        n,
        np.zeros(3),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        length,
        c["radius"],
        c["density"],
        youngs_modulus=c["young_pa"],
        shear_modulus=c["young_pa"] / 2.6,
    )
    sub = max(1, int(np.ceil(8 * np.sqrt(c["young_pa"] / c["density"]) * n / (c["hz"] * length))))
    if sub * c["steps"] > 50000:
        raise ValueError("Rod CFL budget exceeded")
    dt = 1 / (sub * c["hz"])
    sim.append(rod)
    sim.constrain(rod).using(
        e.OneEndFixedBC, constrained_position_idx=(0,), constrained_director_idx=(0,)
    )
    sim.add_forcing_to(rod).using(e.GravityForces, acc_gravity=np.array([0.0, 0.0, -c["gravity"]]))
    sim.dampen(rod).using(e.AnalyticalLinearDamper, uniform_damping_constant=3.0, time_step=dt)
    sim.finalize()
    stepper = e.PositionVerlet()
    time = 0.0
    rows, snaps = [], []
    for i in range(c["steps"] + 1):
        if i:
            for _ in range(sub):
                time = stepper.step(sim, time, dt)
        q = rod.position_collection.T
        if (
            not np.isfinite(q).all()
            or np.linalg.norm(q[0]) > 1e-7
            or np.linalg.norm(q[-1]) > 2 * length
        ):
            raise ValueError("Unstable rod")
        rows.append([*q[-1], *rod.velocity_collection[:, -1]])
        if i in (0, c["steps"] // 2, c["steps"]):
            snaps.append(q.copy())
    np.savez_compressed("snapshots.npz", xyz=snaps)
    return rows, {
        "solver": "Cosserat rod Verlet",
        "version": version("pyelastica"),
        "device": "cpu",
        "tracked": "free end",
        "substeps": sub,
        "tip_sag_m": -rows[-1][2],
        "length_m": float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()),
    }


def cloth(c):
    import mujoco as mj

    xml = f"""<mujoco><option timestep="{1 / c["hz"]}" gravity="0 0 -9.81"/>
    <worldbody><flexcomp name="sheet" type="grid" dim="2" count="9 9 1"
    spacing="0.025 0.025 0.025" radius=".002" mass="{c["mass"]}" pos="0 0 .25">
    <contact selfcollide="none"/>
    <edge equality="true" damping=".02"/>
    <pin id="0 8"/>
    </flexcomp></worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    rows, snaps = [], []
    for i in range(c["steps"] + 1):
        if i:
            mj.mj_step(model, data)
        mj.mj_forward(model, data)
        q = data.flexvert_xpos.reshape(-1, 3)
        if not i:
            start = q.copy()
        if np.max(abs(q[[0, 8]] - start[[0, 8]])) > 1e-6 or np.any(data.warning.number):
            raise ValueError("Invalid cloth constraints")
        pos = q.mean(0)
        vel = (pos - np.asarray(rows[-1][:3])) * c["hz"] if i else np.zeros(3)
        rows.append([*pos, *vel])
        if i in (0, c["steps"] // 2, c["steps"]):
            snaps.append(q.copy())
    np.savez_compressed("snapshots.npz", xyz=snaps)
    return rows, {
        "solver": "MuJoCo flex grid",
        "version": mj.__version__,
        "device": "cpu",
        "tracked": "vertex centroid",
        "vertices": len(q),
        "sag_m": float(start[:, 2].mean() - q[:, 2].mean()),
    }


def impact(c):
    """Explicit staggered normal contact between a guided rigid plate and a fixed-base pad."""
    import pybullet as b
    import Sofa
    import Sofa.Simulation

    root, dofs, _mass, x, t, clamp = make_fem(c, True)
    top = np.flatnonzero(x[:, 2] == x[:, 2].max())
    weights = np.ones(len(top))
    for dim in (0, 1):
        edges = np.isin(x[top, dim], [x[:, dim].min(), x[:, dim].max()])
        weights[edges] *= 0.5
    weights /= weights.sum()
    load = root.addObject(
        "ConstantForceField", indices=top.tolist(), forces=np.zeros((len(top), 3)).tolist()
    )
    Sofa.Simulation.init(root)
    uid = b.connect(b.DIRECT)
    try:
        dt = 1 / c["hz"]
        b.setTimeStep(dt)
        b.setGravity(0, 0, -c["gravity"])
        shape = b.createCollisionShape(b.GEOM_BOX, halfExtents=[0.07, 0.025, 0.005])
        plate = b.createMultiBody(c["mass"], shape, basePosition=[0.06, 0.015, 0.035 + c["gap"]])
        b.changeDynamics(plate, -1, linearDamping=0, angularDamping=0)
        rows, snaps, interface = [], [], []
        low = 1.0
        base_det = det(x, t)
        for i in range(c["steps"] + 1):
            pos = b.getBasePositionAndOrientation(plate)[0]
            v = b.getBaseVelocity(plate)[0]
            q = dofs.position.array()
            rows.append([*pos, *v])
            ratio = det(q, t) / base_det
            if (
                not np.isfinite(ratio).all()
                or ratio.min() <= 0
                or np.max(abs(q[clamp] - x[clamp])) > 1e-7
            ):
                raise ValueError("Inverted pad or failed support")
            low = min(low, float(ratio.min()))
            if i in (0, c["steps"] // 2, c["steps"]):
                snaps.append(q.copy())
            if i == c["steps"]:
                break
            overlap = q[top, 2] - (pos[2] - 0.005)
            speed = dofs.velocity.array()[top, 2] - v[2]
            nodal = weights * np.where(
                overlap > 0, np.maximum(0, c["stiffness"] * overlap + c["damping"] * speed), 0
            )
            force = float(nodal.sum())
            interface.append(
                [i * dt, force, max(0.0, float(overlap.max())), 0.03 - weights @ q[top, 2]]
            )
            f = np.zeros((len(top), 3))
            f[:, 2] = -nodal
            load.forces.value = f.tolist()
            b.applyExternalForce(plate, -1, [0, 0, force], pos, b.WORLD_FRAME)
            b.stepSimulation()
            Sofa.Simulation.animate(root, dt)
        interface = np.array(interface)
        impulse = float(interface[:, 1].sum() * dt)
        error = abs(c["mass"] * (rows[-1][5] + c["gravity"] * c["steps"] * dt) - impulse)
        if error > 1e-6 or interface[:, 2].max() > 0.01:
            raise ValueError("Check contact step and penetration")
        np.savetxt(
            "contact.csv",
            interface,
            delimiter=",",
            header="time_s,normal_N,max_overlap_m,pad_compression_m",
            comments="",
        )
        np.savez_compressed("snapshots.npz", xyz=snaps, tetra=t, clamped=clamp)
        return rows, {
            "solver": "PyBullet + SOFA staggered normal contact",
            "device": "cpu",
            "version": version("pybullet") + " / " + str(Sofa.GetVersion()),
            "tracked": "plate center",
            "min_J": low,
            "normal_impulse_Ns": impulse,
            "impulse_error_Ns": error,
            "peak_force_N": float(interface[:, 1].max()),
            "max_overlap_m": float(interface[:, 2].max()),
            "max_compression_m": float(interface[:, 3].max()),
        }
    finally:
        b.disconnect(uid)
        Sofa.Simulation.unload(root)
