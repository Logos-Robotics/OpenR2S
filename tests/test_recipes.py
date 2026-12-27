import os
from pathlib import Path
import tempfile
import unittest
from openr2s import examples


@unittest.skipUnless(os.getenv("OPENR2S_EXTENDED") == "1", "requires a C compiler and MuJoCo 4.2")
class Recipes(unittest.TestCase):
    def test_slope(self):
        with tempfile.TemporaryDirectory() as name:
            r = examples.car(Path(name))
            self.assertLess(r["pullback"]["rmse_proj_px"], 2.)
            self.assertGreater(r["pullback"]["nominal"]["travel_m"], r["pullback"]["coast"]["travel_m"])
            self.assertIsNotNone(r["nominal"]["endstop"])
            self.assertIsNone(r["no_push"]["endstop"])
            self.assertLess(r["max_pre_stop_difference_mm"],5.)

    def test_sheet(self):
        with tempfile.TemporaryDirectory() as name:
            r = examples.tissue(Path(name))
            self.assertGreater(r["final_sag_mm"],r["zero_g_sag_mm"]+5.)
            self.assertGreater(r["next_sheet_mm"],50.)
            self.assertAlmostEqual(r["no_overlap_mm"],0.)
