"""No GPU, private footage, external solver or Blender required."""
from pathlib import Path
import tempfile
import unittest

import cv2 as cv
import numpy as np

from openr2s.io import read, save, seal, verify, sha256_file
from openr2s.executor import Artifact, run
from openr2s.fem import check_animation, device_env
from openr2s.fidelity import compare, prepare, route


class Fidelity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def product(self, name, delta=0, **options):
        folder = self.root / name
        folder.mkdir()
        job = dict(object="shark", purpose="final", renderer="cycles", samples=12,
                   source="fixture", frames=[0, 1], cameras=[0, 1], fps=30,
                   size=[80, 64], q=[0., 1.], physics="single_mode")
        job.update(options)
        save(folder / "job.json", job)
        save(folder / "result.json", dict(engine=dict(engine="CYCLES", fibres=6), elapsed_s=3))
        for frame in range(2):
            image = np.full((64, 80, 3), 90 + delta*frame, dtype=np.uint8)
            image[7:21] = 207
            self.assertTrue(cv.imwrite(str(folder / f"{frame:04d}.png"), image))
        seal(folder)
        return folder

    def gate(self, baseline, candidate):
        dest = self.root / "verdict"
        dest.mkdir()
        result = compare(dest, baseline, candidate, baseline)
        selected = dest / "selected"
        verify(selected)
        self.assertEqual(result["selected_sha256"], sha256_file(selected / "manifest.json"))
        return result

    def test_final_never_uses_preview(self):
        self.assertEqual(route("shark", "preview"), "raster")
        for obj in ("shark", "plush", "scene"):
            self.assertEqual(route(obj, "final"), "cycles")
            with self.assertRaises(ValueError):
                route(obj, "final", "raster")
        with self.assertRaises(ValueError):
            device_env("0")

    def test_inputs(self):
        for frames in ([160], [0, 0], [-1], [True], []):
            with self.assertRaises(ValueError):
                prepare("shark", self.root, frames)
        with self.assertRaises(ValueError):
            prepare("scene", self.root, [1], samples=1)
        with self.assertRaises(FileNotFoundError):
            check_animation(self.root)

    def test_unchanged_passes(self):
        a, b = self.product("old"), self.product("new")
        self.assertEqual(self.gate(a, b)["selected"], "candidate")

    def test_single_bad_frame_rolls_back(self):
        a, b = self.product("a"), self.product("b", 20)
        verdict = self.gate(a, b)
        self.assertEqual(verdict["selected"], "baseline")
        self.assertIn("0001.png mae", verdict["reasons"])
        verify(a)
        verify(b)

    def test_camera_mismatch(self):
        a, b = self.product("a"), self.product("b", cameras=[0, 2])
        self.assertEqual(self.gate(a, b)["selected"], "baseline")

    def test_state_mismatch(self):
        a, b = self.product("a"), self.product("b", q=[0, .5])
        self.assertEqual(self.gate(a, b)["selected"], "baseline")

    def test_preview_does_not_replace_final(self):
        a, b = self.product("a"), self.product("b", purpose="preview")
        self.assertIn("production quality reduced", self.gate(a, b)["reasons"])

    def test_damaged_candidate(self):
        a, b = self.product("a"), self.product("b")
        (b / "0000.png").write_bytes(b"invalid")
        self.assertEqual(self.gate(a, b)["selected"], "baseline")

    def test_bad_baseline_fails_closed(self):
        a, b = self.product("a"), self.product("b")
        (a / "0001.png").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            self.gate(a, b)

    def test_graph_guard_and_downstream_handle(self):
        approved = self.product("approved")
        data = {"$data": "approved"}
        trial = dict(baseline=data, reference=data, source=data, obj="shark",
                     frames=[0, 1], renderer="raster", purpose="final")
        nodes = [dict(id="trial", op="fidelity_trial", inputs=trial),
                 dict(id="next", op="fidelity_compare",
                      inputs=dict(baseline=data, reference=data,
                                  candidate={"$ref": "trial/selected_dir"}))]
        result = run(nodes, self.root/"graph", {"approved": Artifact(approved)})
        self.assertEqual(result["trial"]["value"]["result"]["selected"], "baseline")
        self.assertEqual(result["next"]["state"], "executed")

    def test_missing_versus_unregistered(self):
        plan = [dict(id="need", op="plush_fem", inputs={}),
                dict(id="bad", op="fidelity_render", inputs=dict(
                    obj="scene", frames=[0], source="scene.blend")),
                dict(id="dep", op="fidelity_render", inputs=dict(
                    obj="plush", frames=[0], source={"$ref": "need/dest"}))]
        result = run(plan, self.root/"graph")
        self.assertEqual([result[k]["state"] for k in ("need", "bad", "dep")],
                         ["missing_inputs", "error", "blocked"])


    def test_cannot_retime_rollout(self):
        from recipes.fidelity_movie import assemble
        a = self.product("a", frames=[0])
        b = self.product("b", frames=[2])
        with self.assertRaisesRegex(ValueError, "adjacent"):
            assemble([a,b], self.root / "video")

    def test_actor_requires_matched_cache(self):
        from openr2s.fidelity import physics_delta
        a = {"object": "plush", "physics": "genesis_fem_replay", "cache": "a",
             "max_transfer_rms_mm": .03}
        with self.assertRaisesRegex(ValueError, "both solver caches"):
            physics_delta(a, dict(a, cache="b"))
        with self.assertRaisesRegex(ValueError, "binding"):
            physics_delta(a, dict(a, max_transfer_rms_mm=.1))
