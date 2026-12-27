"""Exercise the generic API without optional engine installations."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from openr2s import lab
from openr2s.registry import build
from openr2s.executor import run
from openr2s.preflight import check
from openr2s.engines import ENGINE_OPS
from openr2s.native import OPS
from openr2s.fidelity_graph import REQUIRED
from openr2s.io import save, read, verify


class AgentLab(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = p = Path(tmp.name)
        self.py = p / "tool.py"
        self.py.write_text(
            "from pathlib import Path\nimport json\nx=json.loads(Path('input.json').read_text())\nPath('result.json').write_text(json.dumps({'value':2*x['arg']}))\n"
        )
        self.plugins = p / "plugins.json"
        save(
            self.plugins,
            [
                dict(
                    op="twice",
                    required={"arg": "number"},
                    outputs={"value": "number"},
                    source="tool.py",
                    units="m",
                    description="test operation",
                )
            ],
        )
        self.plan = p / "plan.json"
        self.cases = p / "cases.json"
        self.test = p / "test.json"
        save(
            self.plan,
            dict(
                hypothesis="Synthetic test of data flow",
                steps=[
                    dict(id="first", op="twice", inputs={"arg": 2}),
                    dict(
                        id="score",
                        op="twice",
                        stage="score",
                        inputs={"arg": {"$ref": "first/value"}},
                    ),
                ],
                metrics={"result": dict(ref="score/value", unit="m", direction="min")},
            ),
        )
        save(self.cases, [dict(id="one", split="validation")])
        save(self.test, [dict(id="two", split="test")])

    def test_registry(self):
        t = build(self.plugins)
        self.assertEqual(set(t), set(OPS) | set(REQUIRED) | ENGINE_OPS | {"twice"})
        for s in t.values():
            self.assertTrue(s.card()["outputs"])
        self.assertEqual(t["sim_warp"].card()["tasks"]["driven_solid"]["devices"], ["2", "3"])
        self.assertIn("time_s", t["free_slide_friction"].card()["required"])

    def test_duplicates_and_hash(self):
        rows = read(self.plugins)
        save(self.plugins, rows * 2)
        with self.assertRaises(ValueError):
            build(self.plugins)
        save(self.plugins, [dict(rows[0], op="mass_integrate")])
        with self.assertRaises(ValueError):
            build(self.plugins)
        save(self.plugins, [dict(rows[0], sha256="deadbeef")])
        with self.assertRaises(ValueError):
            build(self.plugins)

    def test_missing_and_blocked(self):
        t = build()
        plan = [
            dict(id="a", op="sim_newton", inputs=dict(task="driven_solid", device="cpu")),
            dict(id="b", op="sim_compare", inputs=dict(runs=[{"$ref": "a/dest"}])),
            dict(id="c", op="sim_warp", inputs=dict(task="push")),
        ]
        pre = check(plan, t, {})
        self.assertFalse(pre["ok"])
        self.assertEqual(pre["nodes"]["a"]["missing"], ["route", "scene"])
        self.assertEqual(pre["nodes"]["b"]["state"], "blocked")
        self.assertEqual(pre["nodes"]["c"]["state"], "invalid")

    def test_target_leak(self):
        t = build(self.plugins)
        nodes = read(self.plan)["steps"]
        nodes[0]["inputs"]["arg"] = {"$data": "target"}
        report = check(nodes, t, dict(target=self.py), ["target"])
        self.assertEqual(report["nodes"]["first"]["state"], "invalid")
        nodes[0]["inputs"]["arg"] = {"$ref": "score/value"}
        nodes[1]["inputs"]["arg"] = 1
        self.assertFalse(check(nodes, t, {})["ok"])

    def test_split_guards(self):
        p = self.root
        with self.assertRaises(ValueError):
            lab.inputs(self.test, read(self.test), False)
        with self.assertRaises(ValueError):
            lab.guard({"a": dict(assets={"x": "v"}, targets={"y": "v"})})
        with self.assertRaises(ValueError):
            lab.guard(
                {"a": dict(assets={}, targets={"x": "v"})},
                {"b": dict(assets={}, targets={"x": "v"})},
            )
        save(p / "scene.json", dict(schema="openr2s.interaction/1", split="B2"))
        with self.assertRaises(ValueError):
            lab.fingerprints({"a": ("validation", dict(scene=p), {})})

    def test_extension_failure_isolated(self):
        t = build(self.plugins)
        self.py.write_text("raise ValueError('changed version')")
        r = run(read(self.plan)["steps"], self.root / "bad", registry=t)
        self.assertEqual(r["first"]["state"], "error")
        self.assertEqual(r["score"]["state"], "blocked")
        verify_path = self.root / "bad/first/worker.log"
        self.assertFalse(verify_path.exists())

    def test_version_control(self):
        p = self.root

        def trial(k):
            return lab.trial(self.plan, self.cases, p / k, self.plugins)

        self.assertEqual(trial("a")["means"]["validation"]["result"], 8)
        spec = read(self.plan)
        spec["steps"][0]["inputs"]["arg"] = 1
        save(self.plan, spec)
        trial("b")
        self.assertEqual(lab.compare(p / "a", p / "b")["validation"]["result"]["improvement"], 4)
        for k in ("a", "b"):
            lab.freeze(p / k, p / ("f" + k))
            lab.select(p / "history", p / ("f" + k))
        self.assertEqual(lab.select(p / "history", rollback=True)["path"], str(p / "fa"))
        self.py.write_text("raise RuntimeError('Should not execute modified plugin')")
        r = lab.test(p / "fa", self.test, p / "holdout")
        self.assertEqual(r["means"]["test"]["result"], 8)
        verify(p / "holdout")
        with self.assertRaises(ValueError):
            lab.compare(p / "a", p / "holdout")
        (p / "fa/spec/twice.py").write_text("pass")
        with self.assertRaises(ValueError):
            lab.test(p / "fa", self.test, p / "changed")

    def test_changed_scoring(self):
        p = self.root
        lab.trial(self.plan, self.cases, p / "a", self.plugins)
        self.py.write_text(self.py.read_text().replace("2*x", "3*x"))
        lab.trial(self.plan, self.cases, p / "b", self.plugins)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            lab.compare(p / "a", p / "b")
