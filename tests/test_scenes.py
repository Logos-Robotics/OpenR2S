"""Scenario contracts, low-cost controls and optional solver integration."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from openr2s.coverage import NEEDS, route, score
from openr2s.engines import ENGINE_OPS, request
from openr2s.executor import Artifact, run
from openr2s.fidelity_graph import REQUIRED
from openr2s.io import read, save, seal, verify
from openr2s.native import OPS


class Scenes(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def test_inventory(self):
        available = set(OPS) | set(REQUIRED) | ENGINE_OPS
        for _, _, ops, _, _ in NEEDS.values():
            self.assertFalse(set(ops.split()) - available)
        self.assertEqual(route(["pour"])["pour"]["status"], "gap")
        with self.assertRaises(ValueError):
            route(["unknown"])

    def test_device_and_missing(self):
        with patch.dict(
            os.environ,
            {"OPENR2S_SOFA_PYTHON": "/no/python", "OPENR2S_COUPLED_PYTHON": "/no/python"},
        ):
            self.assertEqual(route(["coupling"])["coupling"]["status"], "missing_runtime")
            results = run(
                [
                    {"id": "a", "op": "sim_sofa", "inputs": {"task": "fem"}},
                    {"id": "b", "op": "sim_sapien", "inputs": {"task": "drawer"}},
                    {"id": "c", "op": "sim_score", "inputs": {"runs": [{"$ref": "a/dest"}]}},
                ],
                self.root / "g",
            )
            self.assertEqual(results["a"]["state"], "missing_inputs")
            self.assertEqual(results["b"]["missing"], ["drive"])
            self.assertEqual(results["c"]["state"], "blocked")
        self.assertEqual(route(["water"], "2")["water"]["status"], "missing_runtime")

    def test_invalid_contracts(self):
        for engine, kwargs in [
            ("sofa", {"young_pa": float("nan")}),
            ("sofa", {"mesh": "raw/path"}),
            ("coupled", {"hz": 100}),
            ("mujoco", {"mass": 0}),
            ("elastica", {"radius": 0.06}),
            ("pybullet", {"task": "grains", "height": 0.01, "radius": 0.05}),
            ("pybullet", {"capture": 1}),
            ("channel", {"left_depth": 0}),
            ("sapien", {"task": "pinch", "gap": 0}),
            ("sapien", {"task": "hinge", "drive": [[0, 0], [0.5, 2]]}),
            ("pymunk", {"vx": 2, "hz": 60, "radius": 0.002}),
        ]:
            with (
                self.subTest(engine=engine, kwargs=kwargs),
                self.assertRaises((ValueError, TypeError)),
            ):
                request(engine, kwargs, self.root)

    def test_water_control(self):
        with patch.dict(os.environ, {"OPENR2S_CHANNEL_PYTHON": sys.executable}):
            r = run(
                [
                    {"id": "flat", "op": "sim_channel", "inputs": {"right_depth": 0.08}},
                    {"id": "wave", "op": "sim_channel"},
                ],
                self.root / "water",
            )
        for v in r.values():
            self.assertEqual(v["state"], "executed", v)
            self.assertLess(v["value"]["metrics"]["volume_drift"], 1e-10)
            verify(Path(v["value"]["dest"]))
        self.assertAlmostEqual(r["flat"]["value"]["metrics"]["right_gauge_peak_m"], 0.08)
        self.assertGreater(r["wave"]["value"]["metrics"]["right_gauge_peak_m"], 0.04)

    def test_score_and_split(self):
        obs = self.root / "obs.json"
        trace = {
            "time_s": [0, 0.25, 1],
            "xyz_m": [[0, 0, 0.35], [0, 0, 0.1], [0, 0, 0.05]],
            "tracked": "rigid center",
            "task": "drop",
            "split": "validation",
            "event": "B",
        }
        save(obs, trace)
        paths = []
        for i in range(2):
            p = self.root / str(i)
            p.mkdir()
            save(p / "request.json", request("pybullet", {}, p))
            save(p / "metrics.json", {})
            a = np.zeros((241, 6))
            a[:, 2] = np.interp(np.arange(241) / 240, trace["time_s"], [0.35, 0.1 + i * 0.1, 0.05])
            np.save(p / "states.npy", a)
            seal(p)
            paths.append(Artifact(p))
        result = score(paths, Artifact(obs))
        self.assertEqual(result["best_index"], 0)
        self.assertEqual(result["scores"][0]["rmse_m"], 0)
        trace["split"] = "test"
        save(obs, trace)
        with self.assertRaises(ValueError):
            score(paths, Artifact(obs))
        self.assertIsNone(score(paths[:1], Artifact(obs))["best_index"])
        trace["time_s"][-1] = 1.1
        save(obs, trace)
        with self.assertRaises(ValueError):
            score(paths[:1], Artifact(obs))

    @skipUnless(os.getenv("OPENR2S_SCENE_TESTS") == "1", "optional scene interpreters")
    def test_new_solvers(self):
        plan = read(Path(__file__).resolve().parents[1] / "examples/scenes.json")
        results = run(plan, self.root / "full")
        for k, v in results.items():
            self.assertEqual(v["state"], "executed", (k, v.get("reason", v.get("missing"))))
        validate_scenes(self, results)


def validate_scenes(test, results):
    v = {k: r["value"] for k, r in results.items()}
    m = {k: r.get("metrics", {}) for k, r in v.items()}
    for k in ("hinge", "drawer"):
        for engine in ("sapien", "pybullet"):
            test.assertLess(m[engine + k]["tracking_error"], 0.002)
        test.assertLess(m["cmp" + k]["runs"][1]["position_rmse_m"], 0.001)
    np.testing.assert_allclose(v["fithinge"]["axis_world"], [0, 0, 1], atol=1e-5)
    np.testing.assert_allclose(v["fitdrawer"]["axis_world"], [1, 0, 0], atol=1e-5)
    test.assertGreater(v["cloud"]["count"], 100)
    test.assertTrue(m["grip"]["held"])
    test.assertFalse(m["slip"]["held"])
    test.assertFalse(m["open"]["held"])
    test.assertGreater(m["soft"]["max_compression_m"], m["hard"]["max_compression_m"])
    for k in ("soft", "hard"):
        test.assertLess(m[k]["impulse_error_Ns"], 1e-6)
        test.assertLess(m[k]["max_overlap_m"], 0.001)
        test.assertGreater(m[k]["peak_force_N"], 0.0)
    test.assertGreater(m["fem"]["min_J"], 0)
    test.assertTrue(0.001 < m["fem"]["tip_sag_m"] < 0.012)
    test.assertAlmostEqual(m["disks"]["second_vx"], 0.45, places=4)
    test.assertTrue(0.29 < m["rod"]["length_m"] < 0.31)
    test.assertGreater(m["rod"]["tip_sag_m"], 0.05)
    test.assertGreater(m["cloth"]["sag_m"], 0.01)
    test.assertGreater(m["grains"]["min_z_m"], 0.009)
    test.assertLess(abs(m["slide"]["travel_error_m"]), 0.006)
    test.assertAlmostEqual(m["drop"]["end_xyz_m"][2], 0.05, places=3)
    test.assertLess(m["water"]["volume_drift"], 1e-10)
