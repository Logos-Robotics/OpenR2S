"""Device routing, proposal and selection invariants."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np
from openr2s.executor import run, Artifact
from openr2s.io import save, read, seal, verify
from openr2s.gpu_study import validate, choose
from openr2s.physical_scene import blend
from openr2s.backends.gpu_drive import fields
from openr2s.fem import device_env


class GPUStudy(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def source(self, name, gain, scene="same"):
        folder = self.root / name
        folder.mkdir()
        save(
            folder / "request.json",
            dict(scene_sha256=scene, engine=name, profile={}, split="B2", event="test/7"),
        )
        xyz = np.zeros((3, 5, 3))
        xyz[1:, :, 0] = gain
        np.savez(folder / "prediction.npz", xyz=xyz, ids=np.arange(5), frames=np.arange(3))
        seal(folder)
        return Artifact(str(folder))

    def test_blend_graph(self):
        a, b = self.source("one", 1), self.source("two", 3)
        r = run(
            [
                dict(
                    id="mix",
                    op="sim_blend",
                    inputs=dict(runs=[{"$data": "a"}, {"$data": "b"}], weights=[0.75, 0.25]),
                )
            ],
            self.root / "g",
            dict(a=a, b=b),
        )
        self.assertEqual(r["mix"]["state"], "executed")
        folder = Path(r["mix"]["value"]["dest"])
        verify(folder)
        with np.load(folder / "prediction.npz") as f:
            self.assertTrue(np.all(f["xyz"][1:, :, 0] == 1.5))
        self.assertEqual(read(folder / "request.json")["engine"], "blend")

    def test_incompatible(self):
        a, b = self.source("one", 1), self.source("two", 3, "different")
        with self.assertRaisesRegex(ValueError, "different scenes"):
            blend(self.root, [a, b], [0.5, 0.5])
        with self.assertRaisesRegex(ValueError, "weights"):
            blend(self.root, [a, b], [-0.5, 1.5])

    def test_gate(self):
        a = [dict(parent=5.0, better=4.0)]
        self.assertEqual(choose(a, a)["selected"], "better")
        self.assertEqual(
            choose(a, [dict(parent=5.0, better=5.6), dict(parent=5.0, better=1.0)])["selected"],
            "parent",
        )
        self.assertEqual(choose(a, [dict(parent=5.0, better=4.99)])["selected"], "parent")
        with self.assertRaises(ValueError):
            choose(a, [dict(parent=5.0)])

    def test_profile_contract(self):
        c = read(Path(__file__).parents[1] / "examples/gpu_proposal.json")
        validate(c)
        c["candidates"]["parent"]["params"]["task"] = "drop"
        with self.assertRaises(ValueError):
            validate(c)
        for device in ("0", "1", "4", "cuda:0"):
            with self.assertRaises(ValueError):
                device_env(device)

    def test_fields(self):
        x = np.random.default_rng(1).uniform(-0.04, 0.04, (48, 3))
        s = dict(
            x=x,
            poses=np.tile(np.eye(4), (3, 1, 1, 1)),
            centers=np.zeros((3, 2, 3)),
            pad=np.ones(3) * 0.008,
            half=np.zeros((3, 1)),
        )
        p = dict(k=5, samples=32, radius=0.01, contact="compact", grip=0.6)
        c = dict(profile=p, floor=0, action="grasp")
        q, w, adj, rest, goal, g, floor = fields(c, s)
        self.assertEqual(adj.shape, (32, 5))
        np.testing.assert_allclose(w.sum(1), 1.0)
        self.assertTrue((rest > 0).all())
        p["contact"] = "gaussian"
        self.assertFalse(np.allclose(g, fields(c, s)[5]))
        c["action"] = "push"
        self.assertTrue((fields(c, s)[5] == 0).all())
