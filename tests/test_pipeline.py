import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
from openr2s.executor import run
from openr2s.io import read, save, verify, seal
from openr2s.roll import synthetic, fit_case, prediction
from openr2s.native import OPS
from openr2s.recipes import fits

ROOT = Path(__file__).resolve().parents[1]


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_prompt_is_offline_template(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8")

        def invoke(*args):
            return subprocess.run(
                [sys.executable, "-m", "openr2s", "prompt", *args],
                cwd=self.folder, env=env, capture_output=True, encoding="utf-8",
            )

        templates = {}
        for lang in ("zh", "en"):
            expected = (ROOT / "openr2s/prompts" / f"{lang}.md").read_text(encoding="utf-8")
            result = invoke("--lang", lang)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(expected.strip())
            self.assertEqual(result.stdout, expected)
            templates[lang] = expected
        self.assertNotEqual(templates["zh"], templates["en"])
        self.assertEqual(invoke().stdout, templates["zh"])
        self.assertNotEqual(invoke("--lang", "../en").returncode, 0)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_fit_uses_no_holdout_pixels(self):
        config = synthetic(self.folder)
        report = fit_case(config, self.folder)
        self.assertLess(report["scores"][1]["rmse_mm"], 1.0)
        self.assertGreater(report["scores"][1]["constant_speed_rmse_mm"], 10.)
        self.assertGreater(verify(self.folder), 0)
        params = read(self.folder/"parameters.json")
        case = read(config)
        case["trials"][1]["v0_m_s"] = .01
        save(config,case)
        alt = self.folder/"alt"
        alt.mkdir()
        result = fit_case(config,alt)
        self.assertEqual(params, read(alt/"parameters.json"))
        self.assertGreater(result["scores"][1]["rmse_mm"], 50)

    def test_duplicate_fails(self):
        path = synthetic(self.folder)
        case = read(path)
        case["trials"][1]["video"] = case["trials"][0]["video"]
        save(path,case)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            fit_case(path, self.folder)

    def test_inventory(self):
        f = self.folder/"input.txt"
        f.write_text("a")
        seal(self.folder)
        self.assertEqual(verify(self.folder),1)
        f.write_text("b")
        with self.assertRaises(ValueError):
            verify(self.folder)

    def test_no_drive(self):
        self.assertTrue(np.all(prediction(0.,np.arange(10)/30,0.,0.)==0))

    def test_graph(self):
        self.assertEqual(len(OPS),66)
        plan = read(ROOT/"examples/mass.json")
        result = run(plan,self.folder/"good")
        self.assertEqual(result["mass"]["state"],"executed")
        self.assertAlmostEqual(result["mass"]["value"]["mass_kg"],.06)
        with self.assertRaises(FileExistsError):
            run(plan,self.folder/"good")

    def test_dependencies(self):
        plan = [{"op":"mass_integrate","id":"need","inputs":{}},
                {"op":"mass_integrate","id":"next","inputs":{"v":{"$ref":"need/value"}}},
                {"op":"mass_integrate","id":"loop","inputs":{"v":{"$ref":"loop/value"}}}]
        r = run(plan,self.folder/"blocked")
        self.assertEqual(r["need"]["state"], "missing_inputs")
        self.assertEqual(r["next"]["state"], "blocked")
        self.assertEqual(r["loop"]["state"], "blocked")

    def test_sparse_fits(self):
        r = fits(self.folder)
        errors = {row["model"]:float(row["rmse_proj_px"]) for row in r["OBJ01"]}
        self.assertAlmostEqual(errors["decreasing_fit"], 1.23125, places=3)
        self.assertLess(errors["decreasing_fit"], errors["constant_fit"])
        self.assertEqual(r["water"]["particles"],1400)
        self.assertAlmostEqual(r["water"]["water_ml"],272.,places=2)
        for name in ("OBJ03","OBJ04"):
            row = r[name][0]
            self.assertLess(float(row["fit"]),float(row["default"]))


if __name__ == "__main__":
    unittest.main()
