"""The Monte-Carlo harness itself: requirement evaluation, reports and metric/requirement consistency."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import common  # noqa: F401
from fiberlens import validate as V


class Evaluation(unittest.TestCase):
    def test_comparators(self):
        self.assertTrue(V._compare(0.5, "<=", 0.5))
        self.assertFalse(V._compare(0.51, "<=", 0.5))
        self.assertTrue(V._compare(0.9, ">=", 0.9))
        self.assertTrue(V._compare(0.7, "between", [0.6, 0.8]))
        self.assertFalse(V._compare(0.9, "between", [0.6, 0.8]))
        self.assertTrue(V._compare(-0.005, "abs<=", 0.01))
        with self.assertRaises(ValueError):
            V._compare(1.0, "!=", 1.0)

    def test_report_marks_pass_fail_and_not_run(self):
        reqs = [
            {"id": "A", "experiment": "x", "metric": "m", "op": "<=", "value": 1.0, "text": "a"},
            {"id": "B", "experiment": "x", "metric": "n", "op": ">=", "value": 5.0, "text": "b"},
            {"id": "C", "experiment": "y", "metric": "k", "op": ">=", "value": 0.1, "text": "c"},
        ]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "x.json").write_text(json.dumps({"experiment": "x", "trials": 3, "metrics": {"m": 0.5, "n": 4.0}}))
            rows = V.evaluate(out, reqs)
        self.assertEqual([r["status"] for r in rows], ["PASS", "FAIL", "NOT RUN"])

    def test_overall_verdict_needs_every_requirement(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            ok, text = V.build_report(out, plots=False)  # nothing has been run
        self.assertFalse(ok)
        self.assertIn("NOT RUN", text)


class RequirementsFile(unittest.TestCase):
    def test_requirements_are_well_formed_and_reference_real_experiments(self):
        reqs = V.load_requirements()
        ids = [r["id"] for r in reqs]
        self.assertEqual(len(ids), len(set(ids)), "duplicate requirement ids")
        for r in reqs:
            self.assertIn(r["experiment"], V.EXPERIMENTS, r["id"])
            self.assertIn(r["op"], ("<=", ">=", "between", "abs<="), r["id"])
            self.assertTrue(r["text"], r["id"])

    def test_every_required_metric_is_produced_by_its_experiment(self):
        """Run every experiment with a tiny trial count and check the metric names line up."""
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            V.run_experiments(list(V.EXPERIMENTS), quick=True, outdir=out, seed=7, trials=2)
            for r in V.load_requirements():
                data = json.loads((out / f"{r['experiment']}.json").read_text())
                self.assertIn(r["metric"], data["metrics"], f"{r['id']}: metric '{r['metric']}' is not produced")
            ok, text = V.build_report(out, plots=False)
            self.assertNotIn("NOT RUN", text)


class ScenarioGenerators(unittest.TestCase):
    def test_rand_positions_respects_bounds_and_spacing(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            pos = V.rand_positions(rng, 5, 300.0, 9000.0, 800.0)
            self.assertTrue(all(b - a >= 800.0 - 1e-9 for a, b in zip(pos, pos[1:])))
            self.assertGreaterEqual(pos[0], 300.0)
            self.assertLessEqual(pos[-1], 9000.0)
        with self.assertRaises(ValueError):
            V.rand_positions(rng, 20, 0.0, 1000.0, 800.0)

    def test_pick_acquisition_hits_the_requested_margin(self):
        rng = np.random.default_rng(1)
        link, ns = V.random_link(rng, length_m=30000.0, n_events=4)
        acq = V.pick_acquisition(rng, link, 15.0, pulse_ns=ns)
        tr = __import__("fiberlens.synth", fromlist=["synthesize"]).synthesize(link, acq, rng)
        self.assertAlmostEqual(tr.truth["end"]["snr_margin_db"], 15.0, delta=1.5)

    def test_matching_is_one_to_one_and_gated(self):
        class E:  # minimal stand-in for an event
            def __init__(self, p):
                self.position_m, self.members_m = p, []

        m = V.match_events([100.0, 120.0], [E(110.0)], tol=50.0)
        self.assertEqual(len(m), 1)  # one reported event cannot explain two truth events
        self.assertEqual(V.match_events([100.0], [E(500.0)], tol=50.0), {})


if __name__ == "__main__":
    unittest.main()
