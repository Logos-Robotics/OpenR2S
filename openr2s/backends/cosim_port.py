"""Isolated step adapters. No file paths or commands from the simulation plan."""

import json, os, socket, sys
from pathlib import Path
import numpy as np


def receive(sock, shape):
    array = np.empty(shape, dtype=np.float64)
    view = memoryview(array).cast("B")
    while view:
        n = sock.recv_into(view)
        if not n:
            raise EOFError("Peer closed before completing a coupling step")
        view = view[n:]
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite step payload")
    return array


class SofaCore:
    def __init__(self, c, s):
        import Sofa, Sofa.Simulation, SofaRuntime

        SofaRuntime.importPlugin("Sofa.Component")
        self.api = Sofa.Simulation
        self.version = str(Sofa.GetVersion())
        r = self.root = Sofa.Core.Node("core")
        r.dt.value = c["dt"]
        r.gravity.value = [0.0, 0.0, 0.0]
        q = s["nodes"].tolist()
        r.addObject("DefaultAnimationLoop")
        r.addObject("EulerImplicitSolver", rayleighMass=0.0, rayleighStiffness=0.003)
        r.addObject("CGLinearSolver", iterations=150, tolerance=1e-12, threshold=1e-28)
        r.addObject("TetrahedronSetTopologyContainer", position=q, tetrahedra=s["tetra"].tolist())
        self.obj = r.addObject("MechanicalObject", template="Vec3d", position=q)
        r.addObject("UniformMass", totalMass=c["core_mass"])
        r.addObject(
            "TetrahedronFEMForceField", method="large", youngModulus=c["young"], poissonRatio=0.32
        )
        self.force = r.addObject(
            "ConstantForceField", indices=list(range(len(q))), forces=np.zeros_like(q).tolist()
        )
        self.api.init(r)

    def state(self):
        return self.obj.position.array(), self.obj.velocity.array()

    def step(self, f, h):
        self.force.forces.value = f.tolist()
        self.api.animate(self.root, h)

    def close(self):
        self.api.unload(self.root)


class MujocoCore:
    def __init__(self, c, s):
        import mujoco as mj

        self.mj = mj
        self.version = mj.__version__

        def text(a):
            return " ".join(map(str, a.ravel()))

        xml = f"""<mujoco><option timestep="{c['dt']}" integrator="discrete" gravity="0 0 0" jacobian="sparse"/>
        <worldbody><flexcomp name="vol" type="direct" dim="3" point="{text(s['nodes'])}" element="{text(s['tetra'])}" radius=".0008" mass="{c['core_mass']}">
        <contact selfcollide="none" contype="0" conaffinity="0"/>
        <elasticity young="{c['young']}" poisson=".32" damping=".003"/>
        </flexcomp></worldbody></mujoco>"""
        self.m = mj.MjModel.from_xml_string(xml)
        self.d = mj.MjData(self.m)
        self.ids = self.m.flex_vertbodyid.copy()
        mj.mj_forward(self.m, self.d)
        if len(np.unique(self.ids)) != len(s["nodes"]) or not np.allclose(
            self.m.body_mass[self.ids], c["core_mass"] / len(self.ids)
        ):
            raise ValueError("Expected one equal-mass body per flex node")

    def state(self):
        return self.d.xpos[self.ids], self.d.cvel[self.ids, 3:]

    def step(self, f, h):
        self.d.xfrc_applied[self.ids, :3] = f
        self.mj.mj_step(self.m, self.d)
        self.mj.mj_forward(self.m, self.d)

    def close(self):
        pass


class Skin:
    def __init__(self, c, s):
        import warp as wp

        wp.init()
        wp.set_device("cuda:0")
        self.wp = wp
        self.version = wp.__version__
        x = s["x"]
        n = len(x)
        self.mass = c["skin_mass"] / n
        dist = np.linalg.norm(x[:, None] - x[None, :], axis=2)
        adj = dist.argsort(axis=1)[:, : c["neighbors"] + 1]
        edges = sorted(
            {
                tuple(sorted((i, int(j))))
                for i, row in enumerate(adj)
                for j in row
                if dist[i, j] > 1e-8
            }
        )
        degree = np.bincount(np.ravel(edges)).max()
        k = self.mass * (2 * np.pi * c["surface_hz"]) ** 2 / degree
        self.f = wp.zeros(n, dtype=wp.vec3)
        self.newton = c["skin"] == "newton"
        if self.newton:
            import newton as nt

            self.version = nt.__version__
            b = nt.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            for point in x:
                b.add_particle(
                    tuple(point.tolist()), (0.0, 0.0, 0.0), float(self.mass), radius=0.0005
                )
            for i, j in edges:
                b.add_spring(i, j, float(k), 0.0, 0.0)
            self.m = b.finalize(device="cuda:0")
            self.solver = nt.solvers.SolverXPBD(self.m, iterations=4)
            self.a, self.b = self.m.state(), self.m.state()
            self.ctrl = self.m.control()
        else:
            from cosim_warp import stretch, advance

            self.stretch, self.advance = stretch, advance
            self.x = wp.array(x.astype("f"), dtype=wp.vec3)
            self.v = wp.zeros(n, dtype=wp.vec3)
            self.edge = wp.array(np.array(edges, dtype=np.int32), dtype=wp.vec2i)
            self.rest = wp.array(np.array([dist[i, j] for i, j in edges], dtype="f"), dtype=float)
            self.k = float(k)

    def state(self):
        if self.newton:
            return self.a.particle_q.numpy(), self.a.particle_qd.numpy()
        return self.x.numpy(), self.v.numpy()

    def step(self, f, h):
        if self.newton:
            self.a.clear_forces()
            self.a.particle_f.assign(f.astype("f"))
            self.solver.step(self.a, self.b, self.ctrl, None, h)
            self.a, self.b = self.b, self.a
        else:
            self.f.assign(f.astype("f"))
            self.wp.launch(
                self.stretch, len(self.edge), [self.x, self.edge, self.rest, self.k, self.f]
            )
            self.wp.launch(
                self.advance, len(self.x), [self.x, self.v, self.f, float(1 / self.mass), h]
            )

    def close(self):
        self.wp.synchronize()


PORTS = {"sofa": SofaCore, "mujoco": MujocoCore, "warp": Skin, "newton": Skin}


def run(role, sock):
    c = json.loads(Path("request.json").read_text())
    with np.load("initial.npz", allow_pickle=False) as raw:
        s = dict(raw)
    port = PORTS[c[role]](c, s)
    try:
        n = len(s["nodes" if role == "core" else "x"])
        for step in range(c["steps"] + 1):
            x, v = port.state()
            sock.sendall(np.r_[float(step), x.ravel(), v.ravel()].astype(np.float64))
            if step == c["steps"]:
                break
            f = receive(sock, 1 + 3 * n)
            if f[0] != step:
                raise ValueError("Out of order force")
            port.step(f[1:].reshape(n, 3), c["dt"])
        Path(role + ".json").write_text(
            json.dumps(
                dict(
                    engine=c[role],
                    version=port.version,
                    steps=step,
                    device=os.environ["CUDA_VISIBLE_DEVICES"] or "cpu",
                )
            )
        )
    finally:
        port.close()


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[2])) as sock:
        sock.settimeout(120)
        run(sys.argv[1], sock)
