import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np
from openr2s.executor import run, Artifact
from openr2s.io import save, seal, verify
from openr2s.physical_scene import load, prepare, score, compare, volume
from openr2s.interaction_study import shortlist, fit_choices


class InteractionTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.frames = np.arange(6)
        self.ids = np.arange(48)
        x = np.linspace(-0.15, 0.15, 48)
        self.x = np.column_stack([x, 0.003 * np.sin(10 * x), 0.008 + 0.004 * np.cos(22 * x)])
        self.T = np.tile(np.eye(4), (6, 2, 1, 1))
        self.T[:, :, 0, 3] = [-0.14, 0.14]
        self.T[:, :, 1, 3] = -0.17 + np.linspace(0, 0.02, 6)[:, None]
        self.T[:, :, 2, 3] = 0.012
        self.gaps = np.full((6, 2), 0.045)

    def scene(self):
        p = self.root / "scene"
        prepare(
            p,
            "strand",
            "strand/7",
            "B2",
            self.x,
            self.T,
            self.gaps,
            30.0,
            "push",
            self.frames,
            self.ids,
        )
        return p

    def test_missing_drive_and_dependencies(self):
        r = run(
            [
                {"id": "model", "op": "sim_mujoco", "inputs": {"task": "driven_strand"}},
                {"id": "rank", "op": "sim_score", "inputs": {"runs": [{"$ref": "model/dest"}]}},
            ],
            self.root / "a",
        )
        self.assertEqual(r["model"]["missing"], ["scene", "route"])
        self.assertEqual(r["rank"]["state"], "blocked")

    def test_route_describes_inputs(self):
        from openr2s.coverage import route

        for key in ("driven_strand", "driven_solid"):
            solvers = route([key], device="cpu")[key]["solvers"]
            cpu = [s for s in solvers if s["devices"] == ["cpu"]]
            self.assertEqual(len(cpu), 2)
            for entry in cpu:
                self.assertEqual(entry["inputs"], {"task": key, "device": "cpu"})
                self.assertEqual(entry["required_artifacts"], ["scene", "route"])
            gpu = route([key], device="3")[key]["solvers"]
            self.assertEqual(
                {s["op"] for s in gpu if "3" in s["devices"]},
                {"sim_rsi", "sim_taichi", "sim_warp", "sim_newton"},
            )
            for entry in gpu:
                if "3" in entry["devices"]:
                    self.assertEqual(entry["inputs"], {"task": key, "device": "3"})
                else:
                    self.assertIn("Unsupported device 3", entry["missing"])

    def test_input_only_and_tamper(self):
        p = self.scene()
        self.assertEqual(load(p)[0]["tools"], 2)
        with np.load(p / "initial.npz") as f:
            self.assertEqual(f["centers"].shape, (6, 4, 3))
            self.assertNotIn("xyz", f)
            self.assertEqual(len(f["bind"]), 0)
        save(p / "scene.json", {})
        with self.assertRaises(ValueError):
            load(p)

    def test_invalid_pose(self):
        self.T[0, 0, 2, 2] = -1
        with self.assertRaisesRegex(ValueError, "SE"):
            self.scene()

    def test_volume(self):
        p = volume(np.random.default_rng(2).uniform(0, 0.09, (192, 3)))
        q = p["nodes"][p["tetra"]]
        self.assertTrue((np.linalg.det(q[:, 1:] - q[:, :1]) > 0).all())
        np.testing.assert_allclose(p["weights"].sum(1), 1.0)

    def test_no_implicit_fallback(self):
        with self.assertRaisesRegex(ValueError, "No eligible"):
            shortlist({"a": {"solvers": []}}, "a", {})
        options = {"bad": {"op": "sim_mujoco"}, "good": {"op": "sim_sofa"}}
        rows = {
            "0": {"bad": dict(status="ok", epe_mm=0.0), "good": dict(status="ok", epe_mm=2.0)},
            "1": {"bad": dict(status="rejected"), "good": dict(status="ok", epe_mm=1.0)},
        }
        self.assertEqual(fit_choices(options, rows, [0, 1]), ({"good": 1.5}, ["good"]))
        with self.assertRaises(ValueError):
            fit_choices({"bad": options["bad"]}, rows, [1])

    def test_misaligned_and_test_target(self):
        d = self.root / "pred"
        d.mkdir()
        x = np.broadcast_to(self.x, (6, 48, 3))
        save(
            d / "request.json",
            dict(engine="mock", profile={}, scene_sha256="ref", split="B2", event="a"),
        )
        np.savez(d / "prediction.npz", xyz=x, ids=self.ids, frames=self.frames)
        seal(d)
        path = self.root / "obs.npz"
        np.savez(path, scene="ref", xyz=x, ids=self.ids, frames=self.frames)
        self.assertIsNone(score([Artifact(d)], Artifact(path), "material_points")["best_index"])
        with self.assertRaises(ValueError):
            score([Artifact(d), Artifact(d)], Artifact(path), "material_points")
        np.savez(path, scene="ref", xyz=x, ids=self.ids, frames=self.frames + 1)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            score([Artifact(d)], Artifact(path), "material_points")

    @skipUnless(os.getenv("OPENR2S_ENGINE_TESTS") == "1", "Requires real MuJoCo and PyBullet")
    def test_two_engines(self):
        p = self.scene()
        steps = [dict(id="choose", op="sim_route", inputs={"needs": ["driven_strand"]})]
        for key in ["mujoco", "pybullet"]:
            steps.append(
                dict(
                    id=key,
                    op="sim_" + key,
                    inputs=dict(
                        scene={"$data": "s"}, task="driven_strand", route={"$ref": "choose/dest"}
                    ),
                )
            )
        steps.append(
            dict(
                id="compare",
                op="sim_compare",
                inputs=dict(
                    metric="material_points",
                    runs=[{"$ref": "mujoco/dest"}, {"$ref": "pybullet/dest"}],
                ),
            )
        )
        r = run(steps, self.root / "g", {"s": Artifact(p)})
        self.assertEqual(r["compare"]["state"], "executed", str(r))
        for k in ("mujoco", "pybullet"):
            v = r[k]["value"]
            self.assertEqual(v["metrics"]["engine"], k)
            self.assertGreater(v["metrics"]["steps"], 0)
            verify(Path(v["dest"]))
