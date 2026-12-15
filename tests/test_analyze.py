"""End-to-end behaviour of the analysis engine on synthetic scenarios with known truth."""
import json
import unittest

import numpy as np

import common  # noqa: F401
from common import make_link, make_trace
from fiberlens import validate as V
from fiberlens.analyze import AnalysisConfig, AnalysisError, analyze, forced_loss
from fiberlens.cli import _json_safe
from fiberlens.model import Link
from fiberlens.traceio import Trace

SIX_EVENT_LINK = {
    "name": "six events",
    "attenuation_db_km": 0.21,
    "end": {"position_m": 18000.0},
    "events": [
        {"kind": "connector", "position_m": 200, "loss_db": 0.30, "reflectance_db": -52},
        {"kind": "splice", "position_m": 3000, "loss_db": 0.25, "bsc_step_db": 0.08},
        {"kind": "splice", "position_m": 6500, "loss_db": 0.06},
        {"kind": "bend", "position_m": 9000, "loss_db": 0.8},
        {"kind": "connector", "position_m": 12000, "loss_db": 0.4, "reflectance_db": -48},
        {"kind": "splice", "position_m": 15000, "loss_db": 0.12, "bsc_step_db": -0.05},
    ],
}


def match_all(res, truth_events, tol):
    assign = V.match_events([t["position_m"] for t in truth_events], res.mid_events, tol)
    return assign


class SixEventLink(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        link = Link.from_dict(SIX_EVENT_LINK)
        cls.tr, cls.acq = make_trace(link, seed=3, pulse_width_ns=200.0, sample_spacing_m=2.0, range_m=22000.0)
        cls.res = analyze(cls.tr)

    def test_all_events_found_with_accurate_loss_position_and_reflectance(self):
        res, truth = self.res, self.tr.truth["events"]
        assign = match_all(res, truth, 0.5 * res.pulse_width_m)
        self.assertEqual(len(assign), 6, [e.position_m for e in res.events])
        for i, t in enumerate(truth):
            e = res.mid_events[assign[i]]
            self.assertAlmostEqual(e.loss_db, t["apparent_loss_db"], delta=0.015, msg=t["label"])
            self.assertLess(abs(e.position_m - t["position_m"]), 0.5 * res.pulse_width_m, t["label"])
            if t["reflectance_db"] is not None:
                self.assertEqual(e.kind, "reflective")
                self.assertAlmostEqual(e.reflectance_db, t["reflectance_db"], delta=1.0)
            else:
                self.assertEqual(e.kind, "non-reflective")

    def test_no_false_events_and_far_end_found(self):
        self.assertEqual(len(self.res.mid_events), 6)
        end = self.res.end_event
        self.assertIsNotNone(end)
        self.assertTrue(self.res.end_found)
        self.assertLess(abs(end.position_m - 18000.0), 0.5 * self.res.pulse_width_m)

    def test_span_loss_and_attenuation(self):
        truth = self.tr.truth
        expected = sum(t["apparent_loss_db"] for t in truth["events"]) + 0.21 * (18000.0 - 200.0) / 1000.0
        self.assertAlmostEqual(self.res.span_loss_db, expected, delta=0.03)
        self.assertAlmostEqual(self.res.mean_attenuation_db_km, 0.21, delta=0.004)

    def test_uncertainties_are_reported_and_small_on_a_clean_trace(self):
        for e in self.res.mid_events:
            self.assertIsNotNone(e.loss_sigma_db)
            self.assertLess(e.loss_sigma_db, 0.01)

    def test_minimum_detectable_loss_curve(self):
        mdl = self.res.mdl_at(9000.0)
        self.assertIsNotNone(mdl)
        self.assertLess(mdl, 0.05)
        self.assertIsNone(self.res.mdl_at(30000.0))

    def test_result_is_deterministic_and_json_serialisable(self):
        again = analyze(self.tr)
        a, b = json.dumps(_json_safe(self.res.to_dict())), json.dumps(_json_safe(again.to_dict()))
        self.assertEqual(a, b)
        self.assertNotIn("_ctx", json.loads(a))

    def test_guided_loss_at_an_undetected_position_is_near_zero(self):
        out = forced_loss(self.res, 4500.0)
        self.assertIsNotNone(out)
        self.assertLess(abs(out[0]), 4 * out[1] + 0.005)
        # ... and at an existing event position the guided measurement is refused
        self.assertIsNone(forced_loss(self.res, 9000.0))


class EndsAndRange(unittest.TestCase):
    def test_non_reflective_end_is_located(self):
        link = make_link(end={"position_m": 20000.0, "reflectance_db": None},
                         events=[{"kind": "splice", "position_m": 8000.0, "loss_db": 0.3}])
        tr, acq = make_trace(link, seed=2, pulse_width_ns=300.0, sample_spacing_m=2.0, range_m=26000.0)
        res = analyze(tr)
        self.assertTrue(res.end_found)
        self.assertLess(abs(res.end_event.position_m - 20000.0), 0.75 * res.pulse_width_m)
        self.assertIsNone(res.end_event.reflectance_db)
        self.assertEqual(len(res.mid_events), 1)

    def test_end_beyond_dynamic_range_is_not_claimed(self):
        link = make_link(end={"position_m": 120000.0}, attenuation_db_km=0.25,
                         events=[{"kind": "splice", "position_m": 20000.0, "loss_db": 0.2}])
        tr, _ = make_trace(link, seed=2, pulse_width_ns=1000.0, sample_spacing_m=16.0, range_m=100000.0)
        res = analyze(tr)
        self.assertFalse(res.end_found)
        self.assertTrue(any("end of fibre not found" in w for w in res.warnings))
        self.assertTrue(any("no flat noise floor" in w for w in res.warnings))
        self.assertEqual(len(res.mid_events), 1)

    def test_far_end_with_strong_reflection_and_ghosts_beyond_it(self):
        link = make_link(end={"position_m": 6000.0},
                         events=[{"kind": "connector", "position_m": 5600.0, "loss_db": 0.3, "reflectance_db": -45.0}])
        tr, _ = make_trace(link, seed=4, pulse_width_ns=100.0, sample_spacing_m=1.0, range_m=7500.0)
        res = analyze(tr)
        self.assertTrue(res.end_found)
        self.assertLess(abs(res.end_event.position_m - 6000.0), 15.0)
        self.assertEqual(len(res.mid_events), 1)  # the connector 400 m before the end is still reported

    def test_index_setting_error_scales_the_distance_axis(self):
        link = make_link(events=[{"kind": "splice", "position_m": 5000.0, "loss_db": 0.5}])
        tr, _ = make_trace(link, seed=1, group_index_set=1.4682 * 1.003)
        res = analyze(tr)
        self.assertLess(abs(res.end_event.position_m - tr.truth["end"]["position_m"]), 0.5 * res.pulse_width_m)
        self.assertLess(abs(res.mid_events[0].position_m - tr.truth["events"][0]["position_m"]), 0.5 * res.pulse_width_m)


class ResolutionAndFlags(unittest.TestCase):
    def test_close_splices_are_resolved_with_fixed_slope_fit(self):
        link = make_link(end={"position_m": 8000.0},
                         events=[{"kind": "splice", "position_m": 2000.0, "loss_db": 0.30},
                                 {"kind": "splice", "position_m": 2060.0, "loss_db": 0.25}])
        tr, _ = make_trace(link, seed=4, pulse_width_ns=100.0, sample_spacing_m=2.0, range_m=10000.0)
        res = analyze(tr)
        self.assertEqual(len(res.mid_events), 2)
        self.assertAlmostEqual(res.mid_events[0].loss_db, 0.30, delta=0.03)
        self.assertAlmostEqual(res.mid_events[1].loss_db, 0.25, delta=0.03)
        self.assertIn("fixed_slope", res.mid_events[0].flags + res.mid_events[1].flags)

    def test_unresolvable_neighbours_are_never_silent(self):
        link = make_link(end={"position_m": 8000.0},
                         events=[{"kind": "splice", "position_m": 2000.0, "loss_db": 0.30},
                                 {"kind": "splice", "position_m": 2015.0, "loss_db": 0.30}])
        tr, _ = make_trace(link, seed=4, pulse_width_ns=100.0, sample_spacing_m=2.0, range_m=10000.0)
        res = analyze(tr)
        flags = [f for e in res.mid_events for f in e.flags] + [e.kind for e in res.mid_events]
        merged = len(res.mid_events) < 2
        if merged:
            self.assertTrue(any("poor_step_fit" in f or f == "cluster" or "unresolved" in f for f in flags), flags)
            self.assertAlmostEqual(sum(e.loss_db or 0.0 for e in res.mid_events), 0.6, delta=0.1)

    def test_event_inside_the_launch_dead_zone_is_not_reported(self):
        link = make_link(events=[{"kind": "connector", "position_m": 30.0, "loss_db": 0.5, "reflectance_db": -50.0}])
        tr, _ = make_trace(link, seed=1, pulse_width_ns=1000.0, sample_spacing_m=4.0)
        res = analyze(tr)
        self.assertGreater(res.launch_dead_zone_m, 100.0)
        self.assertEqual(len(res.mid_events), 0)

    def test_saturated_reflection_is_flagged_as_lower_bound(self):
        link = make_link(events=[{"kind": "connector", "position_m": 4000.0, "loss_db": 0.2, "reflectance_db": -25.0}])
        tr, _ = make_trace(link, seed=1, pulse_width_ns=100.0)
        res = analyze(tr)
        ev = res.mid_events[0]
        self.assertTrue(any(f.startswith("reflectance_saturated") for f in ev.flags))
        self.assertLess(ev.reflectance_db, -25.0)  # clipped, so the true value is higher (lower bound)

    def test_ghosts_inside_the_fibre_are_flagged_not_reported_as_events(self):
        link = make_link(end={"position_m": 8000.0},
                         events=[{"kind": "connector", "position_m": 1500.0, "loss_db": 0.5, "reflectance_db": -18.0},
                                 {"kind": "connector", "position_m": 2500.0, "loss_db": 0.5, "reflectance_db": -18.0}])
        tr, acq = make_trace(link, seed=2, pulse_width_ns=300.0, sample_spacing_m=2.0, range_m=10000.0, averaging_s=300.0)
        res = analyze(tr)
        ghosts = [g for g in tr.truth["ghosts"] if g["visible"] and g["position_m"] < 7900.0]
        self.assertTrue(ghosts, "scenario must contain an in-fibre ghost")
        tol = 1.5 * res.pulse_width_m + 10.0
        real = [t["position_m"] for t in tr.truth["events"]]
        for g in ghosts:
            if min(abs(g["position_m"] - r) for r in real) <= tol:
                continue
            hits = [e for e in res.mid_events if abs(e.position_m - g["position_m"]) <= tol]
            for e in hits:
                self.assertTrue(any(f.startswith("ghost_suspected") for f in e.flags), (g, e.flags))


class FalseAlarms(unittest.TestCase):
    def test_event_free_links_produce_no_events(self):
        link = make_link(end={"position_m": 25000.0, "reflectance_db": None})
        total = 0
        for seed in range(25):
            tr, _ = make_trace(link, seed=seed, pulse_width_ns=300.0, sample_spacing_m=2.0, range_m=30000.0, averaging_s=20.0)
            res = analyze(tr)
            total += len(res.mid_events)
            self.assertTrue(res.end_found, seed)
        self.assertEqual(total, 0)


class RobustnessAndErrors(unittest.TestCase):
    def setUp(self):
        link = make_link(events=[{"kind": "splice", "position_m": 5000.0, "loss_db": 0.4}])
        self.tr, _ = make_trace(link, seed=1, sample_spacing_m=2.0, range_m=12500.0)

    def test_a_few_missing_samples_are_tolerated(self):
        y = self.tr.y_db.copy()
        rng = np.random.default_rng(0)
        y[rng.choice(len(y), size=len(y) // 100, replace=False)] = np.nan
        res = analyze(Trace(y, self.tr.spacing_m, dict(self.tr.meta)))
        self.assertEqual(len(res.mid_events), 1)
        self.assertAlmostEqual(res.mid_events[0].loss_db, 0.4, delta=0.03)

    def test_too_many_missing_samples_is_an_error(self):
        y = self.tr.y_db.copy()
        y[: len(y) // 5] = np.nan
        with self.assertRaises(AnalysisError):
            analyze(Trace(y, self.tr.spacing_m, dict(self.tr.meta)))

    def test_missing_pulse_width_is_an_error_but_can_be_supplied(self):
        meta = {k: v for k, v in self.tr.meta.items() if k != "pulse_width_ns"}
        tr = Trace(self.tr.y_db, self.tr.spacing_m, meta)
        with self.assertRaises(AnalysisError):
            analyze(tr)
        res = analyze(tr, pulse_width_ns=100.0)
        self.assertEqual(len(res.mid_events), 1)

    def test_coarse_sampling_warns(self):
        link = make_link(events=[{"kind": "splice", "position_m": 5000.0, "loss_db": 0.4}])
        tr, _ = make_trace(link, seed=1, pulse_width_ns=10.0, sample_spacing_m=4.0, range_m=12500.0)
        res = analyze(tr)
        self.assertTrue(any("coarser than half the pulse width" in w for w in res.warnings))

    def test_pure_noise_has_no_usable_signal(self):
        rng = np.random.default_rng(0)
        y = 5.0 * np.log10(np.abs(rng.standard_normal(4000)) * 1e-9 + 1e-12)
        with self.assertRaises(AnalysisError):
            analyze(Trace(y, 2.0, {"pulse_width_ns": 100.0}))

    def test_spike_at_the_very_edge_of_the_trace_does_not_crash(self):
        link = make_link(events=[{"kind": "splice", "position_m": 5000.0, "loss_db": 0.4}])
        tr, _ = make_trace(link, seed=1, sample_spacing_m=2.0, range_m=12500.0)
        for width in (3, 8, 20):
            y = tr.y_db.copy()
            y[-width:] += 15.0  # e.g. a ghost that lands on the last samples of the range
            res = analyze(Trace(y, tr.spacing_m, dict(tr.meta)))
            self.assertGreaterEqual(len(res.events), 1)
        # the same for a trace without a visible noise floor (the whole trace is "usable")
        link = make_link(end={"position_m": 120000.0}, attenuation_db_km=0.25)
        tr2, _ = make_trace(link, seed=2, pulse_width_ns=1000.0, sample_spacing_m=16.0, range_m=60000.0)
        y = tr2.y_db.copy()
        y[-6:] += 12.0
        analyze(Trace(y, tr2.spacing_m, dict(tr2.meta)))

    def test_thresholds_are_configurable(self):
        link = make_link(events=[{"kind": "splice", "position_m": 5000.0, "loss_db": 0.03}])
        tr, _ = make_trace(link, seed=1, averaging_s=600.0)
        self.assertEqual(len(analyze(tr, AnalysisConfig(min_loss_db=0.1)).mid_events), 0)


if __name__ == "__main__":
    unittest.main()
