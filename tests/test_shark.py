"""The registered operations must refuse invalid input before invoking Blender or CUDA."""
from pathlib import Path
import tempfile
import unittest
from openr2s.executor import run
from openr2s.shark import build, settle


class Shark(unittest.TestCase):
    def test_unsuitable_pitch(self):
        with self.assertRaises(ValueError):
            build(Path("."), pitch_mm=10)

    def test_dependency(self):
        with tempfile.TemporaryDirectory() as tmp:
            status = run([
                {"id":"a","op":"shark_mesh","inputs":{"pitch_mm":15}},
                {"id":"b","op":"shark_support","inputs":{"device":"3","source":{"$ref":"a/dest"}}},
                {"id":"c","op":"shark_support","inputs":{}}
            ],Path(tmp)/"test")
            self.assertEqual([status[k]["state"] for k in "abc"],["error","blocked","missing_inputs"])

    def test_protect_devices_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kw in [dict(device="0"),dict(device="3",stiffness=-1),
                       dict(device="2",hz=1),dict(device="2",roll_deg=90)]:
                with self.assertRaises(ValueError):
                    settle(Path(tmp),Path(tmp),**kw)
            with self.assertRaises(FileNotFoundError):
                settle(Path(tmp),Path(tmp),device="2")
            self.assertFalse(list(Path(tmp).iterdir()))
