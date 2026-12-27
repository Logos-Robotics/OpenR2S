"""Engine contract tests run without installing vendor SDKs."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from openr2s import engines as eng
from openr2s.executor import Artifact, run
from openr2s.io import read, save, seal, sha256_file, verify


class TestEngines(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def sample(self, name, **kwargs):
        p = self.root / name
        p.mkdir()
        c = eng.request("newton", kwargs, p)
        rows = np.zeros((c["steps"] + 1, 6))
        rows[:, 2] = c["height"]
        save(p / "request.json", c)
        np.save(p / "states.npy", rows)
        seal(p)
        return Artifact(p)

    def test_missing_and_blocked(self):
        with patch.dict(os.environ, {"OPENR2S_ISAAC_PYTHON": ""}):
            results = run(
                [
                    {"id": "kit", "op": "sim_isaac", "inputs": {"device": "2"}},
                    {
                        "id": "next",
                        "op": "sim_warp",
                        "inputs": {"task": "fit_gravity", "source": {"$ref": "kit/dest"}},
                    },
                    {
                        "id": "mpm",
                        "op": "sim_taichi",
                        "inputs": {"task": "mpm", "mesh": {"$data": "absent"}},
                    },
                    {"id": "fit", "op": "sim_warp", "inputs": {"task": "fit_gravity"}},
                    {"id": "push", "op": "sim_physx", "inputs": {"task": "push"}},
                ],
                self.root / "run",
            )
        self.assertEqual(results["kit"]["state"], "missing_inputs")
        self.assertIn("OPENR2S_ISAAC_PYTHON", str(results["kit"]["missing"]))
        self.assertEqual(results["next"]["state"], "blocked")
        self.assertEqual(results["mpm"]["state"], "missing_inputs")
        self.assertEqual(results["fit"]["missing"], ["source"])
        self.assertEqual(results["push"]["missing"], ["drive"])

    def test_untrusted_input(self):
        for data in [
            {"task": "mpm", "mesh": "/tmp/raw"},
            {"height": float("nan")},
            {"steps": 3.1},
            {"hz": True},
            {"friction": 0.3},
            {"gravity": 10},
            {"python": "untrusted"},
            {"task": "slide"},
        ]:
            with self.subTest(data=data), self.assertRaises((TypeError, ValueError)):
                eng.request("taichi", data, self.root)

    def test_drive(self):
        valid = [[0, -0.1], [0.5, 0.06]]
        self.assertEqual(
            eng.request("newton", {"task": "push", "drive": valid}, self.root)["drive"], valid
        )
        for drive in [[[0, 0], [1, 1]], [[0, -0.2], [0, 0.1]], [[0, -0.1], [0.01, 1]], []]:
            with self.assertRaises(ValueError):
                eng.request("physx", {"task": "push", "drive": drive}, self.root)

    def test_fit_uses_observations_only(self):
        source = self.sample("raw")
        request = eng.request("warp", {"task": "fit_gravity", "source": source}, self.root)
        self.assertNotIn("gravity", request)
        self.assertEqual(request["source_sha256"], sha256_file(Path(source) / "manifest.json"))
        np.testing.assert_array_equal(
            np.load(self.root / "observation.npy"), np.load(Path(source) / "states.npy")
        )

    def test_integrity_and_alignment(self):
        a, b = self.sample("a"), self.sample("b")
        result = eng.compare([a, b])
        self.assertEqual(result["runs"][1]["position_rmse_m"], 0)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            eng.compare([a, self.sample("different", height=1.0)])
        (Path(a) / "states.npy").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "changed"):
            eng.compare([a, b])

    def test_compare_graph(self):
        a, b = self.sample("a"), self.sample("b")
        plan = [
            {
                "id": "compare",
                "op": "sim_compare",
                "inputs": {"runs": [{"$data": "a"}, {"$data": "b"}]},
            }
        ]
        result = run(plan, self.root / "r", {"a": a, "b": b})["compare"]
        self.assertEqual(result["state"], "executed")
        folder = Path(result["value"]["dest"])
        self.assertEqual(verify(folder), 1)
        self.assertEqual(result["value"]["anchor"], sha256_file(folder / "manifest.json"))

    def test_state_checks(self):
        c = eng.request("warp", {"steps": 6}, self.root)
        for a in [np.zeros((6, 6)), np.full((7, 6), np.nan), np.zeros((7, 6))]:
            with self.assertRaises(ValueError):
                eng.validate_states(c, a)

    def test_volume_conservation(self):
        grid = self.root / "grid11"
        grid.mkdir()
        save(self.root / "grid.json", {"pitch_mm": 11})
        np.savez(grid / "volume.npz", x=np.eye(4, 3) * 0.1, t=[[0, 1, 2, 3]], vol=[1 / 6000])
        save(
            grid / "mesh.json",
            {
                "density_kg_m3": 80,
                "volume_m3": 1 / 6000,
                "hashes": {"volume.npz": sha256_file(grid / "volume.npz")},
            },
        )
        eng.particles(Artifact(self.root), self.root)
        with np.load(self.root / "particles.npz") as f:
            np.testing.assert_allclose(f["volumes"], np.full(4, 1 / 24000))
        (grid / "volume.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed"):
            eng.particles(Artifact(self.root), self.root)

    @skipUnless(os.getenv("OPENR2S_ENGINE_TESTS") == "1", "optional engine interpreters")
    def test_installed_runtimes(self):
        plan = read(Path(__file__).resolve().parents[1] / "examples/engines.json")
        results = run(plan, self.root / "integration")
        self.assertTrue(all(v["state"] == "executed" for v in results.values()), results)
        m = {k: v["value"]["metrics"] for k, v in results.items()}
        self.assertAlmostEqual(m["gravity"]["estimated_g"], 9.81, places=3)
        for k in ("xpbd", "physx", "warp", "taichi"):
            self.assertAlmostEqual(m[k]["end_xyz_m"][2], 0.05, places=4)
        for k in ("boxA", "boxB"):
            self.assertLess(abs(m[k]["travel_error_m"]), 0.004)
        for k in ("pushA", "pushB"):
            self.assertTrue(0.1 < m[k]["end_xyz_m"][0] < 0.14)
        self.assertLess(m["pushErrors"]["runs"][1]["position_rmse_m"], 0.004)
        self.assertGreater(m["elastic"]["min_J"], 0)
        self.assertEqual(m["scene"]["camera"], "/World/Camera")
        self.assertTrue(Path(results["scene"]["value"]["scene"]).exists())
