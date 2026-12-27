"""Validation-only grading, independent of the proposal's metric report."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np
from openr2s.io import save, seal, sha256_file
from openr2s.judgement import trajectory, decide, judge
from openr2s.lab import inputs, fingerprints


class Judgement(TestCase):
    def setUp(self):
        self.y = np.zeros((3, 2, 3))
        self.y[1:, :, 0] = 0.02

    def test_translation_and_deformation(self):
        x = self.y.copy()
        x[1:, :, 0] += 0.003
        a = trajectory(x, self.y, 30, 0.0)
        for k in ("epe_mm", "center_mm", "p95_mm", "final_mm"):
            self.assertAlmostEqual(a[k], 3)
        self.assertAlmostEqual(a["centered_mm"], 0)
        self.assertAlmostEqual(a["velocity_mm_s"], 45)
        self.assertAlmostEqual(a["static_mm"], 20)
        x[1:, 1, 0] -= 0.006
        b = trajectory(x, self.y)
        self.assertAlmostEqual(b["centered_mm"], 3)
        self.assertAlmostEqual(b["center_mm"], 0)

    def test_floor_and_tail(self):
        y = np.zeros((2, 10, 3))
        y[:, :, 2] = -0.001
        x = y.copy()
        x[1, 0, 2] -= 0.01
        a = trajectory(x, y, floor=0)
        self.assertAlmostEqual(a["excess_floor_mm"], 10)
        self.assertGreater(a["p95_mm"], a["epe_mm"])
        self.assertEqual(trajectory(y, y, floor=0)["excess_floor_mm"], 0)

    def test_bad_inputs(self):
        for x in (self.y[:1], self.y + 1, self.y * np.nan, self.y[:, 0], self.y[:, :0]):
            with self.assertRaises(ValueError):
                trajectory(x, self.y)
        for kw in (dict(hz=0), dict(floor=np.inf)):
            with self.assertRaises(ValueError):
                trajectory(self.y, self.y, **kw)

    def test_single_regression_and_static_gate(self):
        a = trajectory(self.y * 0, self.y, 30, 0.0)
        b = trajectory(self.y, self.y, 30, 0.0)
        good = dict(parent=a, candidate=b)
        self.assertEqual(decide(dict(first=good))["recommendation"], "promote")
        bad = dict(parent=a, candidate=dict(b, final_mm=25))
        r = decide(dict(first=good, second=bad))
        self.assertEqual(r["recommendation"], "retain")
        self.assertIn("second: regression in final_mm", r["reasons"])
        self.assertIn(
            "Does not beat stationary prediction on average",
            decide(dict(first=dict(parent=dict(a, epe_mm=25), candidate=a)))["reasons"],
        )
        self.assertEqual(
            decide(dict(first=dict(parent=dict(b, epe_mm=0.02), candidate=b)))["recommendation"],
            "retain",
        )
        with self.assertRaises(ValueError):
            decide({})

    def fixture(self, wrong_ids=False):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = Path(tmp.name)
        scene = p / "scene"
        scene.mkdir()
        save(
            scene / "scene.json",
            dict(
                schema="openr2s.interaction/1",
                event="solid/5",
                split="B1",
                qc="ok",
                hz=30,
                floor=0.0,
            ),
        )
        axes = dict(frames=np.arange(3), ids=np.arange(2))
        np.savez(scene / "initial.npz", x=self.y[0], **axes)
        seal(scene)
        digest = sha256_file(scene / "manifest.json")
        np.savez(p / "target.npz", scene=digest, xyz=self.y, **axes)
        path = p / "dev.json"
        cases = [
            dict(
                id="one",
                split="validation",
                assets=dict(scene="scene"),
                targets=dict(observed="target.npz"),
            )
        ]
        save(path, cases)
        for i, folder in enumerate([p / "a", p / "b"]):
            out = folder / "cases/one/predict/output"
            out.mkdir(parents=True)
            save(out / "request.json", dict(scene_sha256=digest, event="solid/5", split="B1"))
            if i and wrong_ids:
                axes["ids"] = axes["ids"][::-1]
            np.savez(out / "prediction.npz", xyz=self.y * i, **axes)
            seal(out)
            spec = folder / "spec"
            spec.mkdir()
            save(spec / "implementation.json", str(i))
            seal(spec)
            save(
                folder / "report.json",
                dict(
                    phase="development",
                    spec=sha256_file(spec / "manifest.json"),
                    scores=dict(one={"bogus": i * 100}),
                ),
            )
            save(folder / "cases.json", fingerprints(inputs(path, cases, False)))
            seal(folder)
        return p / "a", p / "b", path

    def test_rescore_and_tamper(self):
        a, b, dev = self.fixture()
        self.assertEqual(judge(a, b, dev)["gain_mm"], 20)
        (b / "cases/one/predict/output/prediction.npz").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            judge(a, b, dev)

    def test_identity_and_split(self):
        a, b, dev = self.fixture(True)
        with self.assertRaisesRegex(ValueError, "identity"):
            judge(a, b, dev)
        save(dev, [dict(id="one", split="test")])
        with self.assertRaisesRegex(ValueError, "split"):
            judge(a, b, dev)
