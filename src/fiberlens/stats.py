"""Numerical building blocks for the analysis engine.

Everything here works in *sample-index* units.  The functions are pure and are
unit-tested independently of the event-detection pipeline.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.special import ndtr

_SQRT_2PI = math.sqrt(2.0 * math.pi)


# --------------------------------------------------------------------------
# Pulse-response kernels (rectangular pulse of width w, Gaussian receiver sigma)
# --------------------------------------------------------------------------
def _psi(t: np.ndarray) -> np.ndarray:
    """E[max(t + N, 0)] for a standard normal N."""
    return t * ndtr(t) + np.exp(-0.5 * t * t) / _SQRT_2PI


def step_response(u, w: float, sigma: float) -> np.ndarray:
    """Output for a unit input step at ``u = 0``: box(w) followed by Gaussian(sigma).

    The value rises from 0 to 1; its leading edge starts at ``u = 0``.
    """
    s = max(float(sigma), 1e-3)
    u = np.asarray(u, dtype=float)
    return (s / w) * (_psi(u / s) - _psi((u - w) / s))


def spike_response(u, w: float, sigma: float) -> np.ndarray:
    """Output for a reflection (unit-height box of width ``w``) smoothed by Gaussian(sigma)."""
    s = max(float(sigma), 1e-3)
    u = np.asarray(u, dtype=float)
    return ndtr(u / s) - ndtr((u - w) / s)


# --------------------------------------------------------------------------
# Noise floor
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class NoiseFloor:
    """Receiver noise floor in linear power (same arbitrary unit as the trace)."""

    found: bool
    mean: float
    sigma: float


def robust_mean_sigma(values: np.ndarray) -> tuple[float, float]:
    """Mean/std after rejecting >3.5 MAD outliers (ghost spikes, recovery tails)."""
    v = values[np.isfinite(values)]
    med = float(np.median(v))
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    if mad <= 0.0:
        return med, float(np.std(v))
    kept = v[np.abs(v - med) < 3.5 * mad]
    return float(kept.mean()), float(kept.std(ddof=1))


def estimate_noise_floor(p: np.ndarray, tail_frac: float = 0.08, min_tail: int = 64) -> NoiseFloor:
    """Estimate the noise floor from the end of the trace.

    The tail is accepted only if it is statistically flat (no back-scatter decay),
    otherwise ``found=False`` and the caller must treat the SNR as unknown.
    """
    n = p.size
    tail_n = min(int(max(min_tail, tail_frac * n)), n // 3)
    tail = p[-tail_n:]
    tail = tail[np.isfinite(tail)]
    if tail.size < 16:
        return NoiseFloor(False, 0.0, math.nan)
    mean, sigma = robust_mean_sigma(tail)
    if not sigma > 0.0:
        return NoiseFloor(False, 0.0, math.nan)
    # Flatness: compare the drift between the two halves with its expected scatter.  The scatter
    # uses the residual SD around a straight line (a trend inflates a plain MAD and would hide
    # itself) and the *empirical* correlation of the tail, because strongly correlated receiver
    # noise (long pulses) makes the half medians wander much more than white noise would.
    x = np.arange(tail.size, dtype=float)
    slope, icpt = np.polyfit(x, tail, 1)
    resid = tail - (icpt + slope * x)
    sig_res = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
    if not sig_res > 0.0:
        return NoiseFloor(False, 0.0, math.nan)
    r = (resid - resid.mean()) / sig_res
    vif = 1.0
    for lag in range(1, max(2, min(80, tail.size // 8))):
        rho = float((r[:-lag] * r[lag:]).mean()) / max(float((r * r).mean()), 1e-12)
        if rho < 0.05:
            break
        vif += 2.0 * rho
    half = tail.size // 2
    drift = abs(float(np.median(tail[:half])) - float(np.median(tail[half:])))
    flat = drift < 4.5 * 2.5 * sig_res * math.sqrt(vif / tail.size)
    return NoiseFloor(bool(flat), mean if flat else 0.0, sigma if flat else math.nan)


# --------------------------------------------------------------------------
# Local noise level and correlation (variance-inflation factor)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LocalNoise:
    """Per-sample noise SD (dB domain), autocorrelation and variance-inflation factor."""

    sigma: np.ndarray
    rho: np.ndarray  # rho[0] == 1
    vif: float
    block: int


def _second_diff(y: np.ndarray, valid: np.ndarray, k: int) -> np.ndarray:
    """``y[i+k] - 2 y[i] + y[i-k]`` (NaN where any of the three samples is invalid)."""
    n = y.size
    out = np.full(n, np.nan)
    if n > 2 * k:
        v = y[2 * k :] - 2.0 * y[k : n - k] + y[: n - 2 * k]
        ok = valid[2 * k :] & valid[k : n - k] & valid[: n - 2 * k]
        out[k : n - k] = np.where(ok, v, np.nan)
    return out


def estimate_local_noise(y: np.ndarray, valid: np.ndarray, lag_k: int, foot: int) -> LocalNoise:
    """Estimate ``sigma(z)``, the noise autocorrelation and the variance-inflation factor.

    Everything is derived from robust statistics of second differences
    ``d_k = y[i+k] - 2 y[i] + y[i-k]``, which cancel any local straight line and are
    touched by events only over a short footprint:

    * ``sigma(z)``: a low percentile (40 %) of ``|d_K|`` per block of at least twice the
      event ``foot`` print, median-filtered over neighbouring blocks; ``K`` lies beyond the
      correlation length so ``Var(d_K) = 6 sigma^2``.
    * ``rho(k)``: ``Var(d_k) = 2 sigma^2 (3 - 4 rho_k + rho_2k)``; with the robust ratio
      ``Var(d_k) / Var(d_K)`` this is solved by back-substitution from ``k = K`` downwards.
      Unlike block-residual estimates it carries no small-sample bias.
    """
    n = y.size
    kmax = int(max(2, lag_k))
    if n < 8 * kmax + 64:
        raise ValueError("trace too short for noise estimation")
    a_k = np.abs(_second_diff(y, valid, kmax))
    fin = np.isfinite(a_k)
    if int(fin.sum()) < 64:
        raise ValueError("fewer than 64 usable second differences for noise estimation")
    bm = int(min(max(32, 2 * foot), n // 2))
    nbm = max(n // bm, 1)
    blocks = a_k[: nbm * bm].reshape(nbm, bm)
    counts = np.isfinite(blocks).sum(axis=1)
    q40 = np.full(nbm, np.nan)
    for i in range(nbm):
        if counts[i] >= 12:  # blocks that are mostly outside the usable range carry no information
            q40[i] = np.percentile(blocks[i][np.isfinite(blocks[i])], 40.0) / 0.5244
    good = np.flatnonzero(np.isfinite(q40))
    if good.size == 0:
        raise ValueError("no block with enough usable samples for noise estimation")
    if good.size >= 3:
        q40[good] = median_filter(q40[good], size=5 if good.size >= 5 else 3, mode="mirror")
    centers = (np.arange(nbm) + 0.5) * bm - 0.5
    sd_loc = np.maximum(np.interp(np.arange(n), centers[good], q40[good]), 1e-12)

    ratio = np.ones(kmax + 1)
    for k in range(1, kmax):
        a = np.abs(_second_diff(y, valid, k))
        m = np.isfinite(a)
        if int(m.sum()) >= 64:
            ratio[k] = 1.4826 * float(np.median(a[m] / sd_loc[m]))
    rho = np.zeros(kmax + 1)
    rho[0] = 1.0
    for k in range(kmax - 1, 0, -1):
        r2k = rho[2 * k] if 2 * k <= kmax else 0.0
        rho[k] = float(np.clip((3.0 + r2k - 3.0 * ratio[k] ** 2) / 4.0, 0.0, 1.0))
    vif = 1.0
    for k in range(1, kmax + 1):
        if rho[k] < 0.02:
            break
        vif += 2.0 * rho[k]
    sigma = sd_loc / math.sqrt(6.0)
    return LocalNoise(sigma=sigma, rho=rho, vif=vif, block=bm)


# --------------------------------------------------------------------------
# Regression helpers
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LineFit:
    """Ordinary least-squares line ``y = ybar + slope * (x - xbar)``."""

    n: int
    xbar: float
    ybar: float
    slope: float
    sxx: float
    rms: float

    def predict(self, x):
        return self.ybar + self.slope * (np.asarray(x, dtype=float) - self.xbar)

    def h(self, x):
        """Prediction-variance factor: var(yhat(x)) = sigma^2 * h(x)."""
        return 1.0 / self.n + (np.asarray(x, dtype=float) - self.xbar) ** 2 / self.sxx


def fit_line(x: np.ndarray, y: np.ndarray) -> LineFit | None:
    """OLS fit; returns ``None`` when there are fewer than three finite points."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = x.size
    if n < 3:
        return None
    xbar, ybar = float(x.mean()), float(y.mean())
    dx = x - xbar
    sxx = float((dx * dx).sum())
    if sxx <= 0.0:
        return None
    slope = float((dx * (y - ybar)).sum() / sxx)
    res = y - (ybar + slope * dx)
    rms = math.sqrt(float((res * res).sum()) / max(n - 2, 1))
    return LineFit(n, xbar, ybar, slope, sxx, rms)


class PrefixRegression:
    """O(1) windowed line fits through prefix sums, vectorised over many windows.

    Samples with ``valid == False`` carry zero weight, so masked regions and the
    usable-range limit are handled naturally.  A global linear detrend is applied
    first to keep the sums well conditioned for very clean traces.
    """

    def __init__(self, y: np.ndarray, valid: np.ndarray):
        n = y.size
        self.n = n
        idx = np.arange(n, dtype=float)
        v = valid.astype(float)
        yf = np.where(valid, y, 0.0)
        wsum = v.sum()
        if wsum >= 3:
            sx, sy = (v * idx).sum(), (v * yf).sum()
            sxx = (v * idx * idx).sum() - sx * sx / wsum
            b0 = ((v * idx * yf).sum() - sx * sy / wsum) / sxx if sxx > 0 else 0.0
            a0 = (sy - b0 * sx) / wsum
        else:
            a0 = b0 = 0.0
        self.trend = (a0, b0)
        yd = np.where(valid, yf - (a0 + b0 * idx), 0.0)
        x = idx - n / 2.0
        self.xoff = n / 2.0

        def cs(a: np.ndarray) -> np.ndarray:
            out = np.zeros(n + 1)
            np.cumsum(a, out=out[1:])
            return out

        self._s0, self._sx, self._sxx = cs(v), cs(v * x), cs(v * x * x)
        self._sy, self._sxy, self._syy = cs(v * yd), cs(v * x * yd), cs(v * yd * yd)
        self.y_detrended = np.where(valid, yd, 0.0)

    def window(self, i0: np.ndarray, i1: np.ndarray):
        """Sums over ``[i0, i1)``.  Returns ``(n, xbar, ybar, sxx, sxy, syy)`` (index units)."""
        a = np.clip(i0, 0, self.n)
        b = np.clip(i1, 0, self.n)
        n = self._s0[b] - self._s0[a]
        sx, sy = self._sx[b] - self._sx[a], self._sy[b] - self._sy[a]
        sxx, sxy, syy = (
            self._sxx[b] - self._sxx[a],
            self._sxy[b] - self._sxy[a],
            self._syy[b] - self._syy[a],
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            xbar = sx / n
            ybar = sy / n
            cxx = sxx - sx * sx / n
            cxy = sxy - sx * sy / n
            cyy = syy - sy * sy / n
        return n, xbar + self.xoff, ybar, cxx, cxy, cyy
