"""Forward-model physics: the synthesiser is checked against closed-form expectations."""
import math
import unittest

import numpy as np

import common  # noqa: F401  (sets up sys.path)
from common import make_link, make_trace
from fiberlens.constants import fresnel_reflectance_db, pulse_width_m
from fiberlens.model import Acquisition, FiberEnd, Link, LinkEvent, ModelError
from fiberlens.synth import noise_sigma


def line_fit(y, i0, i1):
    x = np.arange(i0, i1, dtype=float)
    slope, icpt = np.polyfit(x, y[i0:i1], 1)
    return slope, icpt


class PlateauPhysics(unittest.TestCase):
    def test_attenuation_is_the_slope_in_5log_display(self):
        link = make_link(attenuation_db_km=0.20)
        tr, acq = make_trace(link, noise=False)
        slope, _ = line_fit(tr.y_db, 100, 9800)
        self.assertAlmostEqual(slope * 1000.0, -0.20, places=6)

    def test_piecewise_attenuation_segments(self):
        link = make_link(segments=[{"start_m": 5000.0, "attenuation_db_km": 0.4}])
        tr, _ = make_trace(link, noise=False)
        s1, _ = line_fit(tr.y_db, 100, 4800)
        s2, _ = line_fit(tr.y_db, 5200, 9800)
        self.assertAlmostEqual(s1 * 1000.0, -0.20, places=5)
        self.assertAlmostEqual(s2 * 1000.0, -0.40, places=5)

    def test_splice_step_is_loss_plus_backscatter_step(self):
        link = make_link(events=[{"kind": "splice", "position_m": 5000.0, "loss_db": 0.5, "bsc_step_db": 0.1}])
        tr, _ = make_trace(link, noise=False)
        sl, il = line_fit(tr.y_db, 4000, 4980)
        sr, ir = line_fit(tr.y_db, 5030, 6000)
        step = (sl * 5000 + il) - (sr * 5000 + ir)
        self.assertAlmostEqual(step, 0.6, places=5)

    def test_reverse_link_flips_the_backscatter_step(self):
        link = make_link(events=[{"kind": "splice", "position_m": 3000.0, "loss_db": 0.2, "bsc_step_db": 0.07}])
        rev = link.reversed()
        self.assertAlmostEqual(rev.events[0].position_m, 7000.0)
        self.assertAlmostEqual(rev.events[0].bsc_step_db, -0.07)
        tr, _ = make_trace(rev, noise=False)
        sl, il = line_fit(tr.y_db, 6000, 6980)
        sr, ir = line_fit(tr.y_db, 7030, 8000)
        self.assertAlmostEqual((sl * 7000 + il) - (sr * 7000 + ir), 0.2 - 0.07, places=5)

    def test_reversal_is_an_involution_for_events_and_segments(self):
        link = make_link(
            events=[{"kind": "splice", "position_m": 3000.0, "loss_db": 0.2, "bsc_step_db": 0.07}],
            segments=[{"start_m": 4000.0, "attenuation_db_km": 0.3}],
        )
        twice = link.reversed().reversed()
        self.assertAlmostEqual(twice.events[0].position_m, 3000.0)
        self.assertAlmostEqual(twice.events[0].bsc_step_db, 0.07)
        self.assertEqual(
            [tuple(round(v, 6) for v in part) for part in twice.partition()],
            [tuple(round(v, 6) for v in part) for part in link.partition()],
        )

    def test_backscatter_level_scales_with_pulse_width(self):
        link = make_link()
        lv = {}
        for tau in (100.0, 1000.0):
            tr, _ = make_trace(link, noise=False, pulse_width_ns=tau, sample_spacing_m=2.0)
            lv[tau] = tr.y_db[1000]
        self.assertAlmostEqual(lv[1000.0] - lv[100.0], 5.0 * math.log10(10.0), delta=0.03)

    def test_absolute_backscatter_level_matches_coefficient(self):
        link = make_link(bsc_1ns_db=-82.0)
        tr, acq = make_trace(link, noise=False, pulse_width_ns=100.0)
        _s, icpt = line_fit(tr.y_db, 100, 9800)
        # 5*log10(BSC(100 ns)) with BSC = -82 dB + 20 dB = -62 dB  ->  -31 dB display at z = 0
        self.assertAlmostEqual(icpt, 5.0 * (-62.0 / 10.0), delta=0.05)

    def test_reflection_height_is_reflectance_times_round_trip_transmission(self):
        link = make_link(events=[{"kind": "connector", "position_m": 4000.0, "loss_db": 0.0, "reflectance_db": -50.0}])
        tr, acq = make_trace(link, noise=False, pulse_width_ns=300.0, sample_spacing_m=1.0)
        w_s = pulse_width_m(300.0, 1.4682)
        p = 10.0 ** (tr.y_db / 5.0)
        base = 10.0 ** (np.polyval(np.polyfit(np.arange(3000, 3950), tr.y_db[3000:3950], 1), 4000 + w_s / 2) / 5.0)
        peak = p[4000 + int(w_s / 2)] - base
        expected = 10.0 ** (-50.0 / 10.0) * 10.0 ** (-2.0 * 0.2 * 4.0 / 10.0)
        self.assertAlmostEqual(peak / expected, 1.0, delta=0.02)

    def test_fresnel_reflectance_of_open_end(self):
        self.assertAlmostEqual(fresnel_reflectance_db(1.4682), -14.43, delta=0.05)
        link = make_link()
        self.assertAlmostEqual(link.end.reflectance_db, fresnel_reflectance_db(1.4682), places=9)

    def test_group_index_mismatch_scales_positions(self):
        link = make_link(events=[{"kind": "splice", "position_m": 5000.0, "loss_db": 0.5}])
        tr, _ = make_trace(link, noise=False, group_index_set=1.4682 * 1.002)
        self.assertAlmostEqual(tr.truth["events"][0]["position_m"], 5000.0 / 1.002, delta=1e-6)
        self.assertAlmostEqual(tr.truth["end"]["position_m"], 10000.0 / 1.002, delta=1e-6)


class NoiseModel(unittest.TestCase):
    def test_dynamic_range_formula(self):
        acq = Acquisition(pulse_width_ns=1000.0, averaging_s=180.0, dr_ref_db=34.0, dr_ref_pulse_ns=10000.0, dr_ref_averaging_s=180.0)
        self.assertAlmostEqual(acq.dynamic_range_db, 34.0 - 5.0, places=9)
        acq2 = Acquisition(pulse_width_ns=10000.0, averaging_s=720.0)
        self.assertAlmostEqual(acq2.dynamic_range_db, 34.0 + 2.5 * math.log10(4.0), places=9)

    def test_noise_sigma_scales_with_averaging(self):
        link = make_link()
        s1 = noise_sigma(link, Acquisition(averaging_s=30.0))
        s4 = noise_sigma(link, Acquisition(averaging_s=120.0))
        self.assertAlmostEqual(s1 / s4, 2.0, places=9)

    def test_tail_noise_matches_specified_sigma_and_baseline(self):
        link = make_link(end={"position_m": 10000.0, "reflectance_db": None})
        tr, acq = make_trace(link, seed=3, averaging_s=1.0)
        sigma = noise_sigma(link, acq)
        tail = 10.0 ** (tr.y_db[-1500:] / 5.0)
        self.assertAlmostEqual(tail.mean() / (acq.baseline_sigma * sigma), 1.0, delta=0.05)
        self.assertAlmostEqual(tail.std() / sigma, 1.0, delta=0.12)

    def test_noise_is_reproducible_and_depends_on_seed(self):
        link = make_link()
        a, _ = make_trace(link, seed=7)
        b, _ = make_trace(link, seed=7)
        c, _ = make_trace(link, seed=8)
        self.assertTrue(np.array_equal(a.y_db, b.y_db))
        self.assertFalse(np.array_equal(a.y_db, c.y_db))


class GhostsAndSaturation(unittest.TestCase):
    def test_ghost_position_and_amplitude(self):
        link = make_link(
            end={"position_m": 6000.0},
            events=[
                {"kind": "connector", "position_m": 1000.0, "loss_db": 0.0, "reflectance_db": -20.0, "label": "A"},
                {"kind": "connector", "position_m": 2000.0, "loss_db": 0.0, "reflectance_db": -20.0, "label": "B"},
            ],
        )
        tr, acq = make_trace(link, noise=False, pulse_width_ns=300.0, saturation_reflectance_db=-5.0)
        ghosts = {round(g["position_m"]): g for g in tr.truth["ghosts"]}
        self.assertIn(3000, ghosts)  # 2*2000 - 1000: mirror of B about A
        g = ghosts[3000]
        tb_b = -0.2 * 2.0  # one-way dB up to B
        expected_db = 2 * -20.0 + -20.0 + 2 * tb_b + 2 * (tb_b - (-0.2 * 1.0))
        self.assertAlmostEqual(g["amplitude_db"], expected_db, places=6)
        self.assertEqual(g["parents"], ["A", "B"])

    def test_no_ghosts_when_disabled(self):
        link = make_link(events=[{"kind": "connector", "position_m": 1000.0, "reflectance_db": -20.0}])
        tr, _ = make_trace(link, noise=False, ghosts=False)
        self.assertEqual(tr.truth["ghosts"], [])

    def test_saturation_clips_and_leaves_a_recovery_tail(self):
        link = make_link(events=[{"kind": "connector", "position_m": 4000.0, "loss_db": 0.0, "reflectance_db": -20.0}])
        tr, _ = make_trace(link, noise=False, pulse_width_ns=300.0, saturation_reflectance_db=-35.0, recovery_fraction=0.01)
        peak = tr.y_db[4000:4060].max()
        self.assertLess(peak, 5.0 * (-35.0 / 10.0) + 2.0)  # clipped near the saturation level (+tail)
        base = np.polyval(np.polyfit(np.arange(3000, 3900), tr.y_db[3000:3900], 1), 4150)
        self.assertGreater(tr.y_db[4150], base + 0.01)  # recovery tail still above the line


class ModelValidation(unittest.TestCase):
    def test_rejects_unknown_event_kind(self):
        with self.assertRaises(ModelError):
            LinkEvent("laser", 10.0)

    def test_rejects_positive_reflectance_and_negative_loss(self):
        with self.assertRaises(ModelError):
            LinkEvent("connector", 10.0, reflectance_db=3.0)
        with self.assertRaises(ModelError):
            LinkEvent("splice", 10.0, loss_db=-0.1)

    def test_rejects_event_beyond_end_and_unsorted(self):
        with self.assertRaises(ModelError):
            Link("x", 1.4682, 0.2, -82.0, (LinkEvent("splice", 11000.0),), FiberEnd(10000.0, None))
        with self.assertRaises(ModelError):
            Link("x", 1.4682, 0.2, -82.0, (LinkEvent("splice", 5000.0), LinkEvent("splice", 4000.0)), FiberEnd(10000.0, None))

    def test_rejects_implausible_index_and_acquisition(self):
        with self.assertRaises(ModelError):
            make_link(group_index=2.5)
        with self.assertRaises(ModelError):
            Acquisition(pulse_width_ns=-5.0)
        with self.assertRaises(ModelError):
            Acquisition.from_dict({"pulse_width_ns": 100, "bogus_key": 1})

    def test_missing_end_is_an_error(self):
        with self.assertRaises(ModelError):
            Link.from_dict({"name": "x", "events": []})


if __name__ == "__main__":
    unittest.main()
