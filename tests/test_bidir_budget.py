"""Bidirectional averaging and the acceptance-verification decision logic."""
import unittest

import numpy as np

import common  # noqa: F401
from common import EXAMPLES, make_link, make_trace
from fiberlens.analyze import analyze
from fiberlens.bidir import combine
from fiberlens.budget import (
    FAIL, MARGINAL, PASS, UNVERIFIED,
    design_from_dict, judge_upper, load_design, verify,
)
from fiberlens.model import ModelError, load_link
from fiberlens.synth import synthesize
from fiberlens.model import Acquisition

METRO_ACQ = dict(pulse_width_ns=300.0, sample_spacing_m=2.0, averaging_s=15.0, range_m=30000.0)


def metro(name):
    return load_link(EXAMPLES / f"{name}.yaml")


def both_directions(link, seed=11):
    acq = Acquisition(**METRO_ACQ)
    fwd = synthesize(link, acq, np.random.default_rng(seed))
    rev = synthesize(link.reversed(), acq, np.random.default_rng(seed + 1), direction="B->A")
    return analyze(fwd), analyze(rev), fwd, rev


class Bidirectional(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.link = metro("metro_24km")
        cls.fwd, cls.rev, cls.tf, cls.tr = both_directions(cls.link)
        cls.out = combine(cls.fwd, cls.rev)

    def test_every_event_gets_a_bidirectional_loss_that_matches_truth(self):
        truth = {e.label: e for e in self.link.events}
        self.assertEqual(len(self.out.events), len(truth))
        for be in self.out.events:
            t = min(truth.values(), key=lambda e: abs(e.position_m - be.position_m))
            self.assertLess(abs(be.position_m - t.position_m), 30.0, t.label)
            self.assertAlmostEqual(be.loss_db, t.loss_db, delta=0.012, msg=t.label)
            self.assertIsNotNone(be.loss_sigma_db)

    def test_backscatter_step_is_recovered(self):
        truth = {round(e.position_m): e for e in self.link.events if e.kind == "splice"}
        for be in self.out.events:
            if be.kind == "non-reflective":
                t = min(truth.values(), key=lambda e: abs(e.position_m - be.position_m))
                self.assertAlmostEqual(be.backscatter_step_db, t.bsc_step_db, delta=0.015, msg=t.label)

    def test_unidirectional_values_are_biased_but_the_average_is_not(self):
        biased = 0
        for be in self.out.events:
            if be.kind != "non-reflective":
                continue
            t = min(self.link.events, key=lambda e: abs(e.position_m - be.position_m))
            if abs(be.loss_ab_db - t.loss_db) > 0.02:
                biased += 1
            self.assertAlmostEqual(be.loss_db, t.loss_db, delta=0.012)
        self.assertGreaterEqual(biased, 3)

    def test_events_detected_in_one_direction_are_measured_by_guided_lsa(self):
        guided = [e for e in self.out.events if "other_direction_by_guided_LSA" in e.flags]
        self.assertGreaterEqual(len(guided), 3)
        for e in guided:
            self.assertIsNotNone(e.loss_ab_db)
            self.assertIsNotNone(e.loss_ba_db)

    def test_bias_free_span_loss(self):
        expected = (
            0.28 + (24350.0 - 150.0) * 0.205 / 1000.0 + sum(e.loss_db for e in self.link.events if e.label != "ODF-A")
        )
        self.assertAlmostEqual(self.out.span_loss_db, expected, delta=0.06)
        # the unidirectional span contains the sum of all back-scatter steps
        self.assertGreater(abs(self.fwd.span_loss_db - expected), 0.05)

    def test_combining_needs_the_far_end(self):
        link = make_link(end={"position_m": 120000.0}, attenuation_db_km=0.25)
        tr, _ = make_trace(link, seed=2, pulse_width_ns=1000.0, sample_spacing_m=16.0, range_m=100000.0)
        res = analyze(tr)
        with self.assertRaises(ValueError):
            combine(res, res)


class JudgeUpper(unittest.TestCase):
    def test_truth_table(self):
        self.assertEqual(judge_upper(0.05, 0.01, 0.10, 2.0), PASS)
        self.assertEqual(judge_upper(0.09, 0.01, 0.10, 2.0), MARGINAL)
        self.assertEqual(judge_upper(0.10, 0.01, 0.10, 2.0), MARGINAL)
        self.assertEqual(judge_upper(0.15, 0.01, 0.10, 2.0), FAIL)
        self.assertEqual(judge_upper(-0.5, 0.0, 0.10, 2.0), PASS)
        self.assertEqual(judge_upper(0.1000001, 0.0, 0.10, 2.0), FAIL)


class Verification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = load_design(EXAMPLES / "design_metro_24km.yaml")
        cls.healthy = both_directions(metro("metro_24km"), seed=11)
        cls.faulty = both_directions(metro("metro_24km_faulty"), seed=13)

    def status(self, rep, check_id):
        return next(c.status for c in rep.checks if c.id == check_id)

    def test_healthy_link_passes_bidirectionally(self):
        rep = verify(self.design, self.healthy[0], self.healthy[1])
        self.assertEqual(rep.verdict, "PASS", [c for c in rep.checks if c.status != PASS])
        self.assertEqual(rep.exit_code, 0)

    def test_healthy_link_is_only_inconclusive_with_one_direction(self):
        rep = verify(self.design, self.healthy[0])
        self.assertEqual(rep.verdict, "INCONCLUSIVE")
        self.assertEqual(rep.count(FAIL), 0)
        self.assertEqual(rep.exit_code, 2)

    def test_faulty_link_fails_with_the_right_findings(self):
        rep = verify(self.design, self.faulty[0], self.faulty[1])
        self.assertEqual(rep.verdict, "FAIL")
        self.assertEqual(rep.exit_code, 1)
        self.assertEqual(self.status(rep, "FS-04 loss"), FAIL)
        self.assertEqual(self.status(rep, "ODF-MID loss"), FAIL)
        self.assertEqual(self.status(rep, "ODF-MID reflectance"), FAIL)
        unexpected = [c for c in rep.checks if c.category == "unexpected" and c.status == FAIL]
        self.assertTrue(any(abs(float(c.id.split(" at ")[1].split(" m")[0]) - 16200.0) < 40 for c in unexpected), [c.id for c in unexpected])
        self.assertEqual(self.status(rep, "FS-01 loss"), PASS)

    def test_fibre_cut_is_reported_and_missing_events_are_unverified_not_failed(self):
        link = metro("metro_24km_cut")
        acq = Acquisition(**METRO_ACQ)
        res = analyze(synthesize(link, acq, np.random.default_rng(15)))
        rep = verify(self.design, res)
        self.assertEqual(rep.verdict, "FAIL")
        self.assertEqual(self.status(rep, "link length"), FAIL)
        beyond = [c for c in rep.checks if c.id in ("FS-07 presence", "FS-08 presence")]
        self.assertEqual(len(beyond), 2)
        for c in beyond:
            self.assertEqual(c.status, UNVERIFIED)
            self.assertIn("beyond the measured far end", c.message)

    def test_missing_connector_fails_and_tiny_missing_splice_passes(self):
        res = self.healthy[0]
        d = {
            "name": "extra events", "length_m": 24350.0,
            "criteria": {"position_tolerance_m": 40.0, "max_splice_loss_db": 0.10},
            "events": [
                {"id": "GHOST-CONN", "kind": "connector", "position_m": 3500.0},
                {"id": "TINY-SPLICE", "kind": "splice", "position_m": 4825.0},
                {"id": "LAUNCH", "kind": "connector", "position_m": 20.0},
            ],
        }
        rep = verify(design_from_dict(d), res)
        self.assertEqual(self.status(rep, "GHOST-CONN presence"), FAIL)
        self.assertEqual(self.status(rep, "TINY-SPLICE loss"), PASS)
        self.assertEqual(self.status(rep, "LAUNCH presence"), UNVERIFIED)
        self.assertIn("launch dead zone", next(c.message for c in rep.checks if c.id == "LAUNCH presence"))

    def test_unidirectional_splice_uncertainty_prevents_false_fails(self):
        res = self.healthy[0]
        rep = verify(self.design, res)  # FS-04 apparent loss 0.11 dB > 0.10 limit, true loss 0.06
        self.assertEqual(self.status(rep, "FS-04 loss"), MARGINAL)

    def test_report_serialises(self):
        rep = verify(self.design, self.healthy[0], self.healthy[1])
        d = rep.to_dict()
        self.assertEqual(d["verdict"], "PASS")
        self.assertEqual(sum(d["counts"].values()), len(d["checks"]))


class DesignLoading(unittest.TestCase):
    def test_duplicate_ids_and_unknown_criteria_are_rejected(self):
        with self.assertRaises(ModelError):
            design_from_dict({"events": [{"id": "A", "kind": "splice", "position_m": 1}, {"id": "A", "kind": "splice", "position_m": 2}]})
        with self.assertRaises(ModelError):
            design_from_dict({"criteria": {"max_splice_loss": 0.1}})

    def test_defaults_and_ordering(self):
        d = design_from_dict({"criteria": {"position_tolerance_m": 25.0},
                              "events": [{"kind": "splice", "position_m": 900}, {"kind": "connector", "position_m": 100}]})
        self.assertEqual([e.position_m for e in d.events], [100.0, 900.0])
        self.assertTrue(d.events[0].expect_reflective)
        self.assertEqual(d.events[0].tolerance_m, 25.0)

    def test_example_files_load(self):
        for name in ("design_metro_24km", "design_longhaul_80km"):
            self.assertGreater(len(load_design(EXAMPLES / f"{name}.yaml").events), 5)
        with self.assertRaises(ModelError):
            load_design(EXAMPLES / "metro_24km.yaml")  # a link file, not a design


if __name__ == "__main__":
    unittest.main()
