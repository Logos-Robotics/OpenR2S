"""Analytic and real-engine checks for the step coupling contract."""

import os, socket
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
import numpy as np
from openr2s.cosim import mapping, Interface, Coordinator, Port, options
from openr2s.registry import build
from openr2s.preflight import check
from openr2s.io import read, verify
from openr2s.executor import run, Artifact
from openr2s.physical_scene import prepare


class Particle:
    def __init__(self, x, dt):
        self.x = np.zeros((2, 1, 3))
        self.x[0, 0, 0] = x
        self.i = 0
        self.dt = dt

    def state(self, i):
        assert i == self.i
        return self.x.copy()

    def send(self, i, f):
        assert self.i == i
        self.x[1] += self.dt * f
        self.x[0] += self.dt * self.x[1]
        self.i += 1


class Cosimulation(TestCase):
    def test_transfer(self):
        rng = np.random.default_rng(13)
        x = rng.normal(size=(25, 3))
        y = rng.normal(size=(50, 3))
        H = mapping(x, y)
        u, v = rng.normal(size=x.shape), rng.normal(size=y.shape)
        np.testing.assert_allclose(H @ x, y, atol=1e-10)
        link = Interface(H, 2, 1, 0.001, 35, 0.6)
        f, g, _ = link.loads((x, u), (y, v))
        np.testing.assert_allclose(f.sum(0) + g.sum(0), 0, atol=1e-8)
        self.assertAlmostEqual(np.sum(f * u) + np.sum(g * v), np.sum((v - H @ u) * g), places=8)
        self.assertLess(np.sum(f * u) + np.sum(g * v), 0)
        f, g, _ = link.loads((x + 2, np.ones_like(x)), (y + 2, np.ones_like(y)))
        self.assertLess(max(abs(f).max(), abs(g).max()), 1e-6)

    def test_network(self):
        dt = 0.0005
        ports = {k: Particle(x, dt) for k, x in zip("abc", [0.0, 0.01, 0.0])}
        link = Interface(np.eye(1), 1, 1, dt, 10, 0.2)
        system = Coordinator(ports, [("a", "b", link), ("b", "c", link)])
        old = np.inf
        for _ in range(100):
            system.advance({k: np.zeros((1, 3)) for k in ports})
            x, v = np.stack(list(system.state.values()), 1)[:, :, 0, 0]
            self.assertAlmostEqual(v.sum(), 0)
            self.assertAlmostEqual(x.sum(), 0.01)
            energy = (v @ v + link.k * np.sum(np.diff(x) ** 2)) * 0.5
            self.assertLess(energy, old)
            old = energy
        self.assertGreater(x[0], 0)
        self.assertAlmostEqual(x[0], x[2])

    def test_refinement(self):
        def solve(n):
            h = 0.012 / n
            ports = {k: Particle(x, h) for k, x in zip("ab", [0.0, 0.01])}
            link = Interface(np.eye(1), 1, 1, h, 10, 0.2)
            system = Coordinator(ports, [("a", "b", link)])
            for _ in range(n):
                system.advance({k: np.zeros((1, 3)) for k in ports})
            return system.state["a"][0, 0, 0]

        a, b, c = map(solve, (12, 24, 48))
        self.assertLess(abs(c - b), 0.6 * abs(a - b))

    def test_protocol(self):
        a, b = socket.socketpair()
        with a, b:
            port = Port(a, 1)
            b.sendall(np.zeros(7))
            with self.assertRaises(ValueError):
                port.state(1)
            bad = np.zeros(7)
            bad[1] = np.nan
            b.sendall(bad)
            with self.assertRaises(ValueError):
                port.state(0)
            b.close()
            with self.assertRaises(EOFError):
                port.state(0)

    def test_gate(self):
        for args in [
            dict(core="warp"),
            dict(skin="sofa"),
            dict(device="0"),
            dict(mode="blend"),
            dict(substeps=True),
            dict(link_hz=np.nan),
            dict(weights=[1]),
        ]:
            with self.assertRaises(ValueError):
                options(args)
        plan = read(Path("examples/agent/cosim.json"))["steps"][:2]
        reg = build()
        self.assertTrue(check(plan, reg, dict(scene="."))["ok"])
        with patch.dict(os.environ, {"OPENR2S_SOFA_PYTHON": "/missing"}):
            report = check(plan, reg, dict(scene="."), probe=True)
            self.assertEqual(report["nodes"]["predict"]["state"], "missing_inputs")
        plan[0]["inputs"]["device"] = "2"
        self.assertFalse(check(plan, reg, dict(scene="."))["ok"])
        del plan[1]["inputs"]["skin"]
        self.assertIn("skin", check(plan, reg, dict(scene="."))["nodes"]["predict"]["missing"])

    @skipUnless(os.getenv("OPENR2S_COSIM_TESTS") == "1", "Requires CPU/GPU pairs")
    def test_real_graph(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            x = np.indices((4, 4, 4)).reshape(3, -1).T * 0.012 - 0.018
            poses = np.tile(np.eye(4), (7, 1, 1, 1))
            poses[:, 0, 1, 3] = np.linspace(-0.1705, -0.16, 7)
            prepare(
                root / "scene",
                "solid",
                "toy",
                "B1",
                x,
                poses,
                np.full((7, 1), 0.08),
                30.0,
                "grasp",
                np.arange(7),
                np.arange(len(x)),
            )
            plan = read(Path("examples/agent/cosim.json"))["steps"][:2]
            for core in ("sofa", "mujoco"):
                for skin in ("warp", "newton"):
                    with self.subTest(core=core, skin=skin):
                        plan[1]["inputs"].update(core=core, skin=skin)
                        results = run(
                            plan, root / (core + skin), dict(scene=Artifact(str(root / "scene")))
                        )
                        pred = results["predict"]
                        self.assertEqual(pred["state"], "executed", pred)
                        z = pred["value"]
                        verify(Path(z["dest"]))
                        self.assertEqual(z["metrics"]["steps"], 144)
                        self.assertLess(max(z["metrics"]["rms_momentum_error_Ns"]), 1e-6)
                        with np.load(z["interface"]) as f:
                            self.assertGreater(np.linalg.norm(f["skin_N"]), 1e-6)
                            np.testing.assert_allclose(f["core_N"], -f["skin_N"], atol=1e-9)
                            self.assertGreater(f["min_J"].min(), 0)
