"""Numerical building blocks: kernels, regression helpers and noise estimators."""
import math
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter1d

import common  # noqa: F401
from fiberlens.stats import (
    PrefixRegression,
    estimate_local_noise,
    estimate_noise_floor,
    fit_line,
    robust_mean_sigma,
    spike_response,
    step_response,
)


class Kernels(unittest.TestCase):
    def test_step_response_limits_symmetry_and_monotonicity(self):
        u = np.linspace(-20, 40, 2001)
        c = step_response(u, 10.0, 1.5)
        self.assertAlmostEqual(float(c[0]), 0.0, places=9)
        self.assertAlmostEqual(float(c[-1]), 1.0, places=9)
        self.assertTrue(np.all(np.diff(c) >= -1e-12))
        self.assertAlmostEqual(float(step_response(5.0, 10.0, 1.5)), 0.5, places=9)  # centre of the ramp

    def test_spike_is_the_derivative_of_the_step(self):
        u = np.linspace(-5, 20, 41)
        h = 1e-4
        numeric = (step_response(u + h, 10.0, 1.5) - step_response(u - h, 10.0, 1.5)) / (2 * h)
        np.testing.assert_allclose(numeric, spike_response(u, 10.0, 1.5) / 10.0, atol=1e-6)

    def test_spike_shape_has_unit_plateau_and_area_w(self):
        u = np.linspace(-30, 60, 9001)
        s = spike_response(u, 12.0, 1.0)
        self.assertAlmostEqual(float(s.max()), 1.0, places=6)
        self.assertAlmostEqual(float(s.sum() * (u[1] - u[0])), 12.0, places=2)


class Regression(unittest.TestCase):
    def test_fit_line_matches_numpy(self):
        rng = np.random.default_rng(0)
        x = np.arange(50.0)
        y = 3.0 - 0.07 * x + 0.1 * rng.standard_normal(50)
        f = fit_line(x, y)
        slope, icpt = np.polyfit(x, y, 1)
        self.assertAlmostEqual(f.slope, slope, places=10)
        self.assertAlmostEqual(float(f.predict(0.0)), icpt, places=9)
        res = y - (icpt + slope * x)
        self.assertAlmostEqual(f.rms, math.sqrt((res**2).sum() / 48), places=9)

    def test_fit_line_needs_three_points(self):
        self.assertIsNone(fit_line(np.array([1.0, 2.0]), np.array([1.0, 2.0])))
        self.assertIsNone(fit_line(np.array([1.0, np.nan, 3.0]), np.array([1.0, 2.0, np.nan])))

    def test_prefix_regression_matches_direct_ols_with_masked_samples(self):
        rng = np.random.default_rng(1)
        n = 400
        idx = np.arange(n, dtype=float)
        y = -30.0 - 0.003 * idx + 0.01 * rng.standard_normal(n)
        valid = rng.random(n) > 0.15
        pre = PrefixRegression(y, valid)
        yd = pre.y_detrended
        for i0, i1 in ((10, 60), (100, 220), (300, 399)):
            nn, xbar, ybar, cxx, cxy, cyy = pre.window(np.array([i0]), np.array([i1]))
            sel = valid[i0:i1]
            x, v = idx[i0:i1][sel], yd[i0:i1][sel]
            self.assertEqual(int(nn[0]), int(sel.sum()))
            self.assertAlmostEqual(float(xbar[0]), x.mean(), places=8)
            self.assertAlmostEqual(float(ybar[0]), v.mean(), places=8)
            self.assertAlmostEqual(float(cxx[0]), ((x - x.mean()) ** 2).sum(), places=5)
            self.assertAlmostEqual(float(cxy[0]), ((x - x.mean()) * (v - v.mean())).sum(), places=6)
            self.assertAlmostEqual(float(cyy[0]), ((v - v.mean()) ** 2).sum(), places=6)

    def test_robust_mean_sigma_ignores_outliers(self):
        rng = np.random.default_rng(2)
        v = 5.0 + 0.5 * rng.standard_normal(2000)
        v[:20] += 200.0
        mean, sigma = robust_mean_sigma(v)
        self.assertAlmostEqual(mean, 5.0, delta=0.05)
        self.assertAlmostEqual(sigma, 0.5, delta=0.05)


class NoiseEstimators(unittest.TestCase):
    def test_noise_floor_found_on_flat_tail(self):
        rng = np.random.default_rng(3)
        p = np.concatenate([np.linspace(1e-3, 5e-6, 4000), 3e-9 + 1e-9 * rng.standard_normal(1000)])
        nf = estimate_noise_floor(p)
        self.assertTrue(nf.found)
        self.assertAlmostEqual(nf.mean / 3e-9, 1.0, delta=0.05)
        self.assertAlmostEqual(nf.sigma / 1e-9, 1.0, delta=0.1)

    def test_noise_floor_flatness_test_tolerates_strongly_correlated_noise(self):
        """Regression: long pulses make the receiver noise correlated over ~10 samples; the flatness
        test used to reject about 1 % of perfectly flat tails and the whole analysis then failed."""
        rng = np.random.default_rng(11)
        misses = 0
        for _ in range(1500):
            u = gaussian_filter1d(rng.standard_normal(295 + 80), 2.9)[40:-40]
            p = 3e-9 + 1e-9 * u / u.std()
            p = np.concatenate([np.linspace(1e-4, 5e-9, 400), p])
            misses += 0 if estimate_noise_floor(p, tail_frac=295 / p.size).found else 1
        self.assertLessEqual(misses, 3, f"{misses} of 1500 flat tails were rejected")

    def test_noise_floor_not_found_on_decaying_tail(self):
        p = np.linspace(1e-3, 1e-4, 5000) + 1e-7 * np.random.default_rng(4).standard_normal(5000)
        self.assertFalse(estimate_noise_floor(p).found)

    def test_local_noise_recovers_sigma_correlation_and_vif(self):
        rng = np.random.default_rng(5)
        n, s_r, sigma = 20000, 1.5, 0.01
        k = np.exp(-0.5 * (np.arange(-8, 9) / s_r) ** 2)
        u = gaussian_filter1d(rng.standard_normal(n), s_r)
        u /= u.std()
        y = -30.0 - 0.002 * np.arange(n) + sigma * u
        for pos in range(500, n - 500, 700):  # dense events: steps and spikes
            y[pos:] -= 0.05
            y[pos : pos + 12] += 3.0
        valid = np.ones(n, bool)
        ln = estimate_local_noise(y, valid, lag_k=int(math.ceil(4 * s_r)) + 1, foot=50)
        self.assertAlmostEqual(float(np.median(ln.sigma)) / sigma, 1.0, delta=0.15)
        true_rho = [math.exp(-m * m / (4 * s_r * s_r)) for m in range(1, 5)]
        for m, tr in enumerate(true_rho, start=1):
            self.assertAlmostEqual(float(ln.rho[m]), tr, delta=0.08)
        true_vif = 1 + 2 * sum(math.exp(-m * m / (4 * s_r * s_r)) for m in range(1, 60))
        self.assertAlmostEqual(ln.vif / true_vif, 1.0, delta=0.2)

    def test_local_noise_tracks_a_noise_level_that_grows_along_the_trace(self):
        rng = np.random.default_rng(6)
        n = 12000
        sig = np.linspace(0.005, 0.05, n)
        y = -30.0 - 0.001 * np.arange(n) + sig * rng.standard_normal(n)
        ln = estimate_local_noise(y, np.ones(n, bool), lag_k=3, foot=40)
        self.assertAlmostEqual(float(ln.sigma[1000]) / sig[1000], 1.0, delta=0.2)
        self.assertAlmostEqual(float(ln.sigma[11000]) / sig[11000], 1.0, delta=0.2)

    def test_local_noise_rejects_short_traces(self):
        with self.assertRaises(ValueError):
            estimate_local_noise(np.zeros(50), np.ones(50, bool), lag_k=5, foot=10)


if __name__ == "__main__":
    unittest.main()
