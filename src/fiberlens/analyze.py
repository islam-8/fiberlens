"""Event-analysis engine: from a noisy OTDR trace to a statistically qualified event table.

Pipeline (see ``docs/THEORY.md`` for the derivations)
-----------------------------------------------------
1. **Noise floor** from the flat end of the trace; baseline subtraction; the usable
   range ends where the smoothed signal stays below ``snr_min`` sigma.
2. **Local noise**: per-sample SD and the noise autocorrelation (variance-inflation
   factor) from line-fit residuals of quiet blocks.
3. **Multi-scale scan** with prefix sums: for every sample ``k`` and several gap /
   window sizes, two least-squares lines are fitted left and right of ``k``.  The
   extrapolated step ``delta`` gives a z-score for *loss events*; the matched-filter
   amplitude of the pulse shape above *both* lines gives a z-score for *reflective
   events* (so a loss ramp can never be mistaken for a reflection).
4. **Grouping**: features closer than the minimum fit length are merged into a
   cluster ("unresolved: inside the dead zone").  After a reflection the *recovery
   point* is searched where the trace returns within ``recovery_tol_db`` of the line
   fitted further down the fibre (the attenuation dead zone).
5. **Measurement (LSA)**: loss = left line minus right line, both extrapolated to
   the event's leading edge, with an analytic 1-sigma that accounts for noise
   correlation.  Short sections use a slope fixed to the link's median attenuation.
   Reflectance follows from the matched-filter amplitude and the back-scatter
   coefficient.  Position comes from a ramp / half-height fit.
6. **End of fibre**, **ghosts** and **minimum-detectable-loss curve**.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from .constants import TYPICAL_BSC_1NS_DB, TYPICAL_GROUP_INDEX, nearest_typical, pulse_width_m
from .stats import (
    LineFit,
    LocalNoise,
    NoiseFloor,
    PrefixRegression,
    estimate_local_noise,
    estimate_noise_floor,
    fit_line,
    robust_mean_sigma,
    spike_response,
    step_response,
)
from .traceio import Trace

LN10 = math.log(10.0)
REL_PER_DB = LN10 / 5.0  # d(P)/P per dB in the 5-log display


class AnalysisError(ValueError):
    """Raised when a trace cannot be analysed (e.g. no usable back-scatter)."""


# --------------------------------------------------------------------------
# Public data structures
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class AnalysisConfig:
    """Tunable analysis parameters.  Defaults are validated by ``fiberlens validate``."""

    z_detect: float = 5.5
    z_confirm: float = 4.0
    snr_min: float = 6.0
    min_loss_db: float = 0.02
    min_reflection_db: float = 0.25
    rx_fraction: float = 0.15
    noise_floor_db: float = 0.001
    loss_floor_db: float = 0.001
    gap_multipliers: tuple[int, ...] = (1, 3, 8)
    window_multipliers: tuple[float, ...] = (0.5, 1, 2, 4, 8, 16)
    max_fit_samples: int = 800
    n_min_free: int = 40
    n_min_fixed: int = 6
    recovery_tol_db: float = 0.05
    slope_floor_db_km: float = 0.01
    index_uncertainty: float = 0.0007
    bsc_uncertainty_db: float = 1.0
    sat_reflectance_db: float | None = None
    ghost_tol_factor: float = 1.5
    end_snr_min: float = 10.0


@dataclass
class Event:
    """One row of the event table (all losses one-way, directional)."""

    index: int
    kind: str  # "reflective" | "non-reflective" | "cluster" | "end"
    position_m: float
    position_sigma_m: float
    loss_db: float | None = None
    loss_sigma_db: float | None = None
    reflectance_db: float | None = None
    reflectance_sigma_db: float | None = None
    section_attenuation_db_km: float | None = None
    section_attenuation_sigma_db_km: float | None = None
    section_length_m: float | None = None
    dead_zone_m: float | None = None
    snr_margin_db: float | None = None
    z_score: float = 0.0
    method: str = "none"
    flags: list[str] = field(default_factory=list)
    members_m: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AnalysisResult:
    """Event table plus link-level summary of one trace."""

    events: list[Event]
    spacing_m: float
    pulse_width_m: float
    n_samples: int
    noise_found: bool
    noise_sigma: float
    usable_end_m: float
    launch_dead_zone_m: float
    end_found: bool
    link_length_m: float | None
    span_loss_db: float | None
    span_loss_sigma_db: float | None
    mean_attenuation_db_km: float | None
    sections: list[dict[str, float]]
    warnings: list[str]
    mdl_position_m: list[float]
    mdl_loss_db: list[float]
    config: AnalysisConfig
    _ctx: Any = field(default=None, repr=False, compare=False)
    _extras: Any = field(default=None, repr=False, compare=False)

    @property
    def end_event(self) -> Event | None:
        return next((e for e in self.events if e.kind == "end"), None)

    @property
    def mid_events(self) -> list[Event]:
        return [e for e in self.events if e.kind != "end"]

    def mdl_at(self, position_m: float) -> float | None:
        """Minimum detectable loss (dB) near ``position_m`` or ``None`` if unusable."""
        if not self.mdl_position_m:
            return None
        pos = np.asarray(self.mdl_position_m)
        if position_m < pos[0] - 5 * self.spacing_m or position_m > pos[-1] + 5 * self.spacing_m:
            return None
        return float(np.interp(position_m, pos, np.asarray(self.mdl_loss_db)))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("_ctx", None)
        d.pop("_extras", None)
        d["events"] = [e.to_dict() for e in self.events]
        return d


# --------------------------------------------------------------------------
# Internal structures
# --------------------------------------------------------------------------
@dataclass
class _Ctx:
    cfg: AnalysisConfig
    dz: float
    n: int
    w_m: float
    w_s: float
    sr_s: float
    g0: int
    d_end: int
    bsc_tau_db: float
    sat_db: float | None
    nf: NoiseFloor
    pc: np.ndarray
    pcs: np.ndarray
    yc: np.ndarray
    valid: np.ndarray
    i_lo: int
    i_nb: int
    noise: LocalNoise
    idx: np.ndarray
    warnings: list[str]


@dataclass
class _Feature:
    kind: str  # "step" | "spike" | "end"
    k: int
    g: int
    z: float
    amp: float = 0.0
    end: bool = False


@dataclass
class _Group:
    members: list[_Feature]
    lo: int
    hi: int
    reflective: bool
    is_end: bool = False
    shadow_end: int | None = None
    flags: list[str] = field(default_factory=list)


@dataclass
class _Used:
    """A fitted line plus the information needed for its prediction variance."""

    line: LineFit
    fixed: bool
    slope_sigma: float  # per-sample units, only for fixed-slope fits

    def var(self, x: float, sigma: float, vif: float) -> float:
        s2 = sigma * sigma * vif
        if self.fixed:
            return s2 / self.line.n + (x - self.line.xbar) ** 2 * self.slope_sigma**2
        return s2 * float(self.line.h(x))


def _meta_float(meta: dict[str, Any], key: str, override: float | None) -> float | None:
    if override is not None:
        return float(override)
    value = meta.get(key)
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _first_sustained_below(arr: np.ndarray, thr: float, start: int, length: int) -> int:
    """First index >= ``start`` from which ``arr`` stays below ``thr`` for ``length`` samples."""
    n = arr.size
    if n - start < length:
        return n
    below = (arr < thr).astype(np.int64)
    cs = np.concatenate(([0], np.cumsum(below)))
    runs = (cs[length:] - cs[:-length]) == length
    runs[:start] = False
    hit = np.flatnonzero(runs)
    return int(hit[0]) if hit.size else n


def _runs(mask: np.ndarray, merge_gap: int) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    splits = np.flatnonzero(np.diff(idx) > merge_gap) + 1
    return [(int(grp[0]), int(grp[-1])) for grp in np.split(idx, splits)]


# --------------------------------------------------------------------------
# Stage 1: preparation
# --------------------------------------------------------------------------
def _prepare(
    trace: Trace,
    cfg: AnalysisConfig,
    pulse_width_ns: float | None,
    group_index: float | None,
    bsc_1ns_db: float | None,
) -> _Ctx:
    meta = trace.meta
    pulse_ns = _meta_float(meta, "pulse_width_ns", pulse_width_ns)
    if pulse_ns is None or not pulse_ns > 0:
        raise AnalysisError("pulse width unknown: provide 'pulse_width_ns' in the trace header or as an argument")
    wavelength = _meta_float(meta, "wavelength_nm", None) or 1550.0
    sat_db = cfg.sat_reflectance_db if cfg.sat_reflectance_db is not None else _meta_float(meta, "saturation_reflectance_db", None)
    n_idx = _meta_float(meta, "group_index", group_index) or nearest_typical(TYPICAL_GROUP_INDEX, wavelength)
    bsc_1ns = _meta_float(meta, "bsc_1ns_db", bsc_1ns_db)
    if bsc_1ns is None:
        bsc_1ns = nearest_typical(TYPICAL_BSC_1NS_DB, wavelength)
    n = trace.n
    dz = trace.spacing_m
    y = trace.y_db
    finite = np.isfinite(y)
    if finite.mean() < 0.9:
        raise AnalysisError("more than 10 % of the samples are NaN")
    warnings: list[str] = []
    p = np.full(n, np.nan)
    p[finite] = 10.0 ** (y[finite] / 5.0)

    w_m = pulse_width_m(pulse_ns, n_idx)
    w_s = w_m / dz
    sr_s = cfg.rx_fraction * w_s
    if w_s < 2.0:
        warnings.append(
            f"sample spacing {dz:g} m is coarser than half the pulse width ({w_m:.2f} m): "
            "reflectance and position accuracy degrade"
        )
    g0 = int(math.ceil(0.5 * w_s + 4.0 * sr_s)) + 2
    i_lo = int(math.ceil(w_s + 4.0 * sr_s)) + 2
    d_end = int(10 * (w_s + 4.0 * sr_s)) + 2 * g0
    smooth = max(5, int(round(w_s)))
    idx = np.arange(n)

    nf = estimate_noise_floor(p)
    i_nb = n
    med_len = max(3 * smooth, 15) | 1

    def smooth_signal(mean: float) -> tuple[np.ndarray, np.ndarray]:
        filled = np.nan_to_num(p - mean, nan=0.0)
        sm = uniform_filter1d(filled, size=smooth, mode="nearest")
        return sm, median_filter(sm, size=med_len, mode="nearest")

    pcs, pcm = smooth_signal(nf.mean)
    for _ in range(3):
        if not nf.found:
            break
        pcs, pcm = smooth_signal(nf.mean)
        i_nb = _first_sustained_below(pcm, cfg.snr_min * nf.sigma, i_lo, max(2 * smooth, 12))
        if i_nb < n - 64:
            start = min(n - 64, i_nb + int(4 * (w_s + 4.0 * sr_s)))
            mean2, sig2 = robust_mean_sigma(p[start:])
            nf = NoiseFloor(True, mean2, sig2)
        else:
            break
    if nf.found:
        pcs, pcm = smooth_signal(nf.mean)
        i_nb = _first_sustained_below(pcm, cfg.snr_min * nf.sigma, i_lo, max(2 * smooth, 12))
    else:
        warnings.append(
            "no flat noise floor at the end of the trace: SNR, usable range and end of fibre cannot be "
            "verified (set the OTDR range to at least 1.2x the link length)"
        )
    if i_nb - i_lo < 64:
        raise AnalysisError("usable back-scatter region shorter than 64 samples (signal never exceeds the noise floor)")

    pc = p - (nf.mean if nf.found else 0.0)
    valid = finite & (idx >= i_lo) & (idx < i_nb) & (pc > 0.0)
    if int(valid.sum()) < 64:
        raise AnalysisError("fewer than 64 valid samples after masking")
    yc = np.full(n, np.nan)
    yc[valid] = 5.0 * np.log10(pc[valid])
    yfill = np.interp(idx, idx[valid], yc[valid])

    lag_k = int(math.ceil(4.0 * sr_s)) + 1
    foot = int(w_s + 8.0 * sr_s + 2 * lag_k) + 8
    try:
        ln = estimate_local_noise(yfill, valid, lag_k, foot)
    except ValueError as exc:
        raise AnalysisError(f"noise estimation failed: {exc}") from exc
    sigma = np.sqrt(ln.sigma**2 + cfg.noise_floor_db**2)
    ln = LocalNoise(sigma=sigma, rho=ln.rho, vif=ln.vif, block=ln.block)

    return _Ctx(
        cfg=cfg, dz=dz, n=n, w_m=w_m, w_s=w_s, sr_s=sr_s, g0=g0, d_end=d_end,
        bsc_tau_db=float(bsc_1ns + 10.0 * math.log10(pulse_ns)), sat_db=sat_db,
        nf=nf, pc=pc, pcs=pcs, yc=yfill, valid=valid, i_lo=i_lo, i_nb=i_nb,
        noise=ln, idx=idx, warnings=warnings,
    )


# --------------------------------------------------------------------------
# Stage 2: multi-scale scan
# --------------------------------------------------------------------------
@dataclass
class _QPack:
    """Matched-filter constants for the reflection (spike) statistic."""

    qy: np.ndarray
    sq: float
    sqq: float
    sjq: float
    qrq: float
    bad: np.ndarray
    half: int


@dataclass
class _Scan:
    best_abs: np.ndarray
    best_delta: np.ndarray
    best_gap: np.ndarray
    best_zsp: np.ndarray
    best_amp: np.ndarray
    best_gsp: np.ndarray
    sd_min: np.ndarray
    small_abs: np.ndarray
    small_delta: np.ndarray
    small_zsp: np.ndarray
    small_amp: np.ndarray
    pre: PrefixRegression
    qp: _QPack
    gaps: list[int]
    scales: list[int]


def _combo(ctx: _Ctx, pre: PrefixRegression, qp: _QPack, ki: np.ndarray, g: int, nw: int):
    """Two-sided line-fit statistics for samples ``ki`` with gap ``g`` and window ``nw``."""
    cfg = ctx.cfg
    vif = ctx.noise.vif
    sig = ctx.noise.sigma[ki]
    k = ki.astype(float)
    end_zone = ki >= ctx.i_nb - ctx.d_end
    nl, xbl, ybl, sxxl, sxyl, syyl = pre.window(ki - g - nw, ki - g)
    nr, xbr, ybr, sxxr, sxyr, syyr = pre.window(ki + g + 1, ki + g + 1 + nw)
    with np.errstate(all="ignore"):
        okl = (nl >= 0.85 * nw) & (sxxl > 0)
        okr = (nr >= 0.85 * nw) & (sxxr > 0)
        bl, br = sxyl / sxxl, sxyr / sxxr
        rmsl = np.sqrt(np.maximum(syyl - bl * sxyl, 0.0) / np.maximum(nl - 2, 1))
        rmsr = np.sqrt(np.maximum(syyr - br * sxyr, 0.0) / np.maximum(nr - 2, 1))
        cl = 1.0 + 3.5 / np.sqrt(2.0 * np.maximum(nl / vif, 1.0))
        cr = 1.0 + 3.5 / np.sqrt(2.0 * np.maximum(nr / vif, 1.0))
        okl &= rmsl <= cl * sig
        okr &= rmsr <= cr * sig
        yl = ybl + bl * (k - xbl)
        yr = ybr + br * (k - xbr)
        hl = 1.0 / nl + (k - xbl) ** 2 / sxxl
        hr = 1.0 / nr + (k - xbr) ** 2 / sxxr
        delta = yr - yl
        sd = sig * np.sqrt(vif * (hl + hr))
        ok = okl & okr
        z = delta / sd
        qy = qp.qy[ki]
        al = (qy - (yl * qp.sq + bl * qp.sjq)) / qp.sqq
        ar = (qy - (yr * qp.sq + br * qp.sjq)) / qp.sqq
        sdl = sig * np.sqrt(qp.qrq / qp.sqq**2 + (qp.sq / qp.sqq) ** 2 * vif * hl)
        sdr = sig * np.sqrt(qp.qrq / qp.sqq**2 + (qp.sq / qp.sqq) ** 2 * vif * hr)
        zl, zr = al / sdl, ar / sdr
        zsp = np.where(ok, np.minimum(zl, zr), np.where(okl & end_zone, zl, -np.inf))
        asp = np.where(ok, np.minimum(al, ar), al)
        zsp = np.where(qp.bad[ki], -np.inf, zsp)
    return ok, delta, sd, z, zsp, asp


def _scan(ctx: _Ctx) -> _Scan:
    cfg, n = ctx.cfg, ctx.n
    pre = PrefixRegression(ctx.yc, ctx.valid)
    yd = pre.y_detrended
    ki = np.arange(n)

    half = int(math.ceil(0.5 * ctx.w_s + 4.0 * ctx.sr_s)) + 1
    j = np.arange(-half, half + 1, dtype=float)
    q = spike_response(j + 0.5 * ctx.w_s, ctx.w_s, ctx.sr_s)
    sq, sqq, sjq = float(q.sum()), float((q * q).sum()), float((j * q).sum())
    rho = ctx.noise.rho
    qrq = sqq
    for m in range(1, min(len(rho), q.size)):
        qrq += 2.0 * rho[m] * float((q[:-m] * q[m:]).sum())
    qp = _QPack(
        qy=np.correlate(yd, q, mode="same"), sq=sq, sqq=sqq, sjq=sjq, qrq=qrq,
        bad=np.correlate((~ctx.valid).astype(float), np.ones(2 * half + 1), mode="same") > 0.5,
        half=half,
    )

    n_valid = int(ctx.valid.sum())
    cap = max(16, n_valid // 6)
    base = max(24, ctx.g0)
    scales = sorted({int(base * m) for m in cfg.window_multipliers if base * m <= cap})
    if not scales:
        scales = [max(16, min(base, cap))]
    gaps = [int(ctx.g0 * m) for m in cfg.gap_multipliers]

    best_abs = np.zeros(n)
    best_delta = np.zeros(n)
    best_gap = np.full(n, ctx.g0, dtype=int)
    best_zsp = np.full(n, -np.inf)
    best_amp = np.zeros(n)
    best_gsp = np.full(n, ctx.g0, dtype=int)
    sd_min = np.full(n, np.inf)
    small_abs = np.zeros(n)
    small_delta = np.zeros(n)
    small_zsp = np.full(n, -np.inf)
    small_amp = np.zeros(n)

    for g in gaps:
        for nw in scales:
            if nw < g:
                continue  # extrapolating a short window across a long gap is ill-conditioned
            ok, delta, sd, z, zsp, asp = _combo(ctx, pre, qp, ki, g, nw)
            with np.errstate(all="ignore"):
                sd_min = np.minimum(sd_min, np.where(ok, sd, np.inf))
                upd = ok & (np.abs(z) > best_abs)
                best_abs = np.where(upd, np.abs(z), best_abs)
                best_delta = np.where(upd, delta, best_delta)
                best_gap = np.where(upd, g, best_gap)
                upd2 = zsp > best_zsp
                best_zsp = np.where(upd2, zsp, best_zsp)
                best_amp = np.where(upd2, asp, best_amp)
                best_gsp = np.where(upd2, g, best_gsp)
                if g == gaps[0]:
                    upd_s = ok & (np.abs(z) > small_abs)
                    small_abs = np.where(upd_s, np.abs(z), small_abs)
                    small_delta = np.where(upd_s, delta, small_delta)
                    upd_p = zsp > small_zsp
                    small_zsp = np.where(upd_p, zsp, small_zsp)
                    small_amp = np.where(upd_p, asp, small_amp)
    return _Scan(best_abs, best_delta, best_gap, best_zsp, best_amp, best_gsp, sd_min,
                 small_abs, small_delta, small_zsp, small_amp, pre, qp, gaps, scales)


def _reevaluate_steps(ctx: _Ctx, sc: _Scan, feats: list[_Feature]) -> list[_Feature]:
    """Re-test each step feature using only windows that do not contain stronger events.

    Windows that straddle another event are not homogeneous, and a gap that contains
    a stronger event merely re-detects it; both produce side lobes next to strong
    events.  Features are processed from strong to weak and must stay significant
    with the whole span (gap and both windows) free of stronger events.
    """
    cfg = ctx.cfg
    kept: list[_Feature] = []
    for f in sorted(feats, key=lambda x: -x.z):
        if f.kind != "step":
            kept.append(f)
            continue
        zones = [(o.k - o.g - 1, o.k + o.g + 1) for o in kept]
        ki = np.array([f.k])
        best_z, best_g = 0.0, f.g
        for g in sc.gaps:
            for nw in sc.scales:
                if nw < g:
                    continue
                span_lo, span_hi = f.k - g - nw, f.k + g + nw
                if any(not (zh < span_lo or zl > span_hi) for zl, zh in zones):
                    continue  # a stronger event lies in a window or in the gap
                ok, delta, _sd, z, _zsp, _asp = _combo(ctx, sc.pre, sc.qp, ki, g, nw)
                if bool(ok[0]) and abs(float(delta[0])) >= cfg.min_loss_db and abs(float(z[0])) > best_z:
                    best_z, best_g = abs(float(z[0])), g
        if best_z >= cfg.z_detect:
            kept.append(_Feature("step", f.k, min(f.g, best_g) if f.g == ctx.g0 else best_g, best_z))
    kept.sort(key=lambda x: x.k)
    return kept


def _centre(stat: np.ndarray, a: int, b: int) -> int:
    seg = stat[a : b + 1]
    top = np.flatnonzero(seg >= 0.9 * seg.max()) + a
    return int(np.median(top))


def _spike_centre(ctx: _Ctx, a: int, b: int, fallback: int) -> int:
    """Centre of a reflection from the half-height point of its *rising* edge.

    The matched-filter plateau of a saturating reflection extends into its recovery
    tail, which would shift a plateau-median centre late; the rising edge does not.
    """
    half = int(math.ceil(0.5 * ctx.w_s + 4.0 * ctx.sr_s)) + 3
    lo, hi = max(ctx.i_lo, a - 2 * half), min(ctx.n - 1, b + 2 * half)
    seg = np.where(ctx.valid[lo : hi + 1], ctx.pc[lo : hi + 1], 0.0)
    b0 = max(ctx.i_lo, lo - 4 * half)
    left = ctx.pc[b0:lo][ctx.valid[b0:lo]]
    base = float(np.median(left)) if left.size >= 5 else float(np.median(seg))
    e = seg - base
    ip = int(np.argmax(e))
    epk = float(e[ip])
    if not epk > 0:
        return fallback
    half_h = 0.5 * epk
    j = ip
    while j > 0 and e[j - 1] >= half_h:
        j -= 1
    lead = float(lo) if j == 0 else float(lo + j - 1) + (half_h - e[j - 1]) / (e[j] - e[j - 1])
    return int(min(max(round(lead + 0.5 * ctx.w_s), 0), ctx.n - 1))


def _extract_features(ctx: _Ctx, sc: _Scan) -> list[_Feature]:
    """Candidate events from the scan statistics.

    Level A uses the smallest gap (precise localisation).  Level B uses all gaps and
    only keeps features that level A cannot explain (e.g. events hidden behind the
    recovery tail of a strong reflection, where only wide gaps give clean windows).
    """
    cfg, g0 = ctx.cfg, ctx.g0
    k = np.arange(ctx.n)
    in_range = (k >= ctx.i_lo + g0) & (k < ctx.i_nb)
    a_steps: list[_Feature] = []
    a_spikes: list[_Feature] = []
    mask = in_range & (sc.small_abs >= cfg.z_detect) & (np.abs(sc.small_delta) >= cfg.min_loss_db)
    for a, b in _runs(mask, g0):
        kc = _centre(sc.small_abs, a, b)
        a_steps.append(_Feature("step", kc, g0, float(sc.small_abs[kc])))
    mask = in_range & (sc.small_zsp >= cfg.z_detect) & (sc.small_amp >= cfg.min_reflection_db)
    for a, b in _runs(mask, g0):
        kc0 = _centre(sc.small_zsp, a, b)
        kc = _spike_centre(ctx, a, b, kc0)
        a_spikes.append(_Feature("spike", kc, g0, float(sc.small_zsp[kc0]), float(sc.small_amp[kc0])))

    def explained(feats: list[_Feature], a: int, b: int, g: int) -> bool:
        """A wide-gap run is explained when a precisely localised feature lies where it could come from.

        A run of centres ``a..b`` seen with gap ``g`` can be caused by any event in ``[a-g, b+g]``.
        """
        return any(a - g <= f.k <= b + g for f in feats)

    b_spikes: list[_Feature] = []
    mask = in_range & (sc.best_zsp >= cfg.z_detect) & (sc.best_amp >= cfg.min_reflection_db)
    for a, b in _runs(mask, g0):
        kc0 = _centre(sc.best_zsp, a, b)
        if not explained(a_spikes, a, b, int(sc.best_gsp[kc0])):
            kc = _spike_centre(ctx, a, b, kc0)
            b_spikes.append(_Feature("spike", kc, int(sc.best_gsp[kc0]), float(sc.best_zsp[kc0]), float(sc.best_amp[kc0])))
    b_steps: list[_Feature] = []
    mask = in_range & (sc.best_abs >= cfg.z_detect) & (np.abs(sc.best_delta) >= cfg.min_loss_db)
    for a, b in _runs(mask, g0):
        kc = _centre(sc.best_abs, a, b)
        if not explained(a_steps + a_spikes + b_spikes, a, b, int(sc.best_gap[kc])):
            b_steps.append(_Feature("step", kc, int(sc.best_gap[kc]), float(sc.best_abs[kc])))
    feats = _reevaluate_steps(ctx, sc, a_steps + a_spikes + b_spikes + b_steps)
    feats.sort(key=lambda f: f.k)
    return feats


# --------------------------------------------------------------------------
# Stage 3: end of fibre, grouping and dead-zone recovery
# --------------------------------------------------------------------------
def _find_nonreflective_end(ctx: _Ctx, feats: list[_Feature]) -> _Feature | None:
    """Locate a non-reflective end (or fibre break): the line drops to the noise floor."""
    cfg = ctx.cfg
    if feats:
        last = feats[-1]
        start = last.k + ctx.g0 + 2 if last.kind != "spike" else last.k + last.g + int(3 * ctx.w_s)
    else:
        start = ctx.i_lo
    stop = ctx.i_nb - int(2.0 * ctx.w_s + 4.0 * ctx.sr_s) - 1
    if stop - start < 12:
        return None
    sel = ctx.valid[start:stop]
    fit = fit_line(ctx.idx[start:stop][sel].astype(float), ctx.yc[start:stop][sel])
    if fit is None:
        return None
    j = np.arange(stop, min(ctx.n, ctx.i_nb + 2 * max(5, int(round(ctx.w_s)))))
    pred = 10.0 ** (fit.predict(j) / 5.0)
    below = np.flatnonzero(ctx.pcs[j] < 0.5 * pred)
    if below.size == 0:
        return None
    b = int(below[0])
    if b == 0:
        return None
    # linear interpolation of the 50 % crossing between sample b-1 and b
    r0 = ctx.pcs[j[b - 1]] / pred[b - 1] - 0.5
    r1 = ctx.pcs[j[b]] / pred[b] - 0.5
    frac = r0 / (r0 - r1) if r0 != r1 else 0.0
    c50 = float(j[b - 1]) + frac
    snr_end = float(pred[b - 1]) / ctx.nf.sigma
    return _Feature("end", int(round(c50)), ctx.g0, snr_end, amp=c50, end=True)


def _backscatter_like(ctx: _Ctx, a: int, b: int) -> bool:
    """True if ``[a, b]`` looks like fibre back-scatter: straight, shallow and above the floor."""
    cfg = ctx.cfg
    if b - a + 1 < cfg.n_min_fixed or not ctx.nf.found:
        return False
    sel = ctx.valid[a : b + 1]
    if int(sel.sum()) < cfg.n_min_fixed:
        return False
    fit = fit_line(ctx.idx[a : b + 1][sel].astype(float), ctx.yc[a : b + 1][sel])
    if fit is None:
        return False
    sig = float(ctx.noise.sigma[a])
    slope_db_km = abs(fit.slope) / ctx.dz * 1000.0
    slope_sigma = sig * math.sqrt(ctx.noise.vif / fit.sxx) / ctx.dz * 1000.0
    cres = 1.0 + 3.5 / math.sqrt(2.0 * max(fit.n / ctx.noise.vif, 1.0))
    mean_power = float(np.mean(ctx.pc[a : b + 1][sel]))
    return (
        slope_db_km <= 3.0 + 3.0 * slope_sigma
        and fit.rms <= max(cres * sig, cfg.recovery_tol_db / 3.0)
        and mean_power >= 2.0 * cfg.snr_min * ctx.nf.sigma
    )


def _locate_end_feature(ctx: _Ctx, feats: list[_Feature]) -> int | None:
    """Index of the feature after which no back-scatter exists (the fibre end).

    Features beyond it (ghosts of the far-end reflection, recovery-tail artefacts)
    are not real events.  Back-scatter presence is tested on every section between
    the features that follow (tight event zones) and on the second half of each, so
    the recovery tail right after a reflection cannot hide it.
    """
    tight = ctx.g0 + 2
    last_ok = ctx.i_nb - 1 - int(2.0 * ctx.w_s + 4.0 * ctx.sr_s)  # the end ramp is not back-scatter
    for e, f in enumerate(feats):
        if ctx.i_nb - f.k > ctx.d_end:
            continue
        edges = [f.k + tight] + [x for o in feats[e + 1 :] for x in (o.k - tight, o.k + tight)] + [last_ok]
        found = False
        for s0, s1 in zip(edges[0::2], edges[1::2]):
            if _backscatter_like(ctx, s0, s1) or _backscatter_like(ctx, s0 + (s1 - s0) // 2, s1):
                found = True
                break
        if not found:
            return e
    return None


def _recover(ctx: _Ctx, e0: int, limit: int, vif: float) -> tuple[int, LineFit] | None:
    """Find where the trace has returned to the far-side line after a reflection.

    Scans forward for the first far window that is consistent with a straight line,
    then walks backward to the last sample still above the line by ``tol``.
    """
    cfg = ctx.cfg
    n_far = int(min(max(24, 3 * ctx.w_s), 200))
    step = max(2, int(math.ceil(0.25 * ctx.w_s)))
    tol = max(cfg.recovery_tol_db, 3.0 * float(ctx.noise.sigma[min(e0, ctx.n - 1)]))
    d = e0
    while d + 12 <= limit:
        hi = min(d + n_far, limit + 1)
        sel = ctx.valid[d:hi]
        if int(sel.sum()) >= 12:
            fit = fit_line(ctx.idx[d:hi][sel].astype(float), ctx.yc[d:hi][sel])
            if fit is not None:
                sig = float(ctx.noise.sigma[d])
                cres = 1.0 + 3.5 / math.sqrt(2.0 * max(fit.n / vif, 1.0))
                if fit.rms <= max(cres * sig, tol / 3.0):
                    resid = ctx.yc[e0:d] - fit.predict(ctx.idx[e0:d].astype(float))
                    bad = np.flatnonzero(resid >= tol)
                    shadow_end = e0 + (int(bad[-1]) + 1 if bad.size else 0)
                    return shadow_end, fit
        d += step
    return None


_PRIORITY = {"spike": 2, "end": 1, "step": 0}


def _consolidate(feats: list[_Feature]) -> list[_Feature]:
    """Merge features that are the same physical event seen by different statistics."""
    out: list[_Feature] = []
    for f in sorted(feats, key=lambda x: x.k):
        if out and f.k - out[-1].k <= max(f.g, out[-1].g):
            a = out[-1]
            keep = f if _PRIORITY[f.kind] > _PRIORITY[a.kind] else a
            out[-1] = _Feature(keep.kind, keep.k, max(a.g, f.g), max(a.z, f.z), keep.amp, a.end or f.end)
        else:
            out.append(f)
    return out


def _build_groups(ctx: _Ctx, feats: list[_Feature]) -> list[_Group]:
    cfg = ctx.cfg
    vif = ctx.noise.vif
    groups: list[_Group] = []
    for f in _consolidate(feats):
        lo = f.k - (ctx.g0 + 2 if f.kind == "spike" else f.g)
        hi = f.k + f.g
        if groups and lo - groups[-1].hi - 1 < cfg.n_min_fixed:
            grp = groups[-1]
            grp.members.append(f)
            grp.hi = max(grp.hi, hi)
            grp.reflective = grp.reflective or f.kind == "spike"
            grp.is_end = grp.is_end or f.end
        else:
            groups.append(_Group([f], lo, hi, f.kind == "spike", f.end))
    gi = 0
    while gi < len(groups):
        grp = groups[gi]
        if grp.reflective and not grp.is_end:
            while True:
                nxt = groups[gi + 1] if gi + 1 < len(groups) else None
                limit = (nxt.lo - 2) if nxt is not None else ctx.i_nb - 1
                res = _recover(ctx, grp.hi, limit, vif)
                if res is not None:
                    grp.shadow_end = res[0]
                    grp.hi = max(grp.hi, res[0])
                    if nxt is not None and nxt.lo - grp.hi - 1 < cfg.n_min_fixed:
                        _absorb(grp, groups.pop(gi + 1))
                        if grp.is_end:
                            break
                        continue
                    break
                if nxt is not None:
                    _absorb(grp, groups.pop(gi + 1))
                    if grp.is_end:
                        break
                    continue
                if not grp.is_end:
                    grp.flags.append("no_recovery")
                break
        gi += 1
    return groups


def _absorb(grp: _Group, other: _Group) -> None:
    grp.members.extend(other.members)
    grp.hi = max(grp.hi, other.hi)
    grp.reflective = grp.reflective or other.reflective
    grp.is_end = grp.is_end or other.is_end
    grp.flags.extend(other.flags)


# --------------------------------------------------------------------------
# Stage 4: section fits and event measurement
# --------------------------------------------------------------------------
def _fit_edge(ctx: _Ctx, a: int, b: int, side: str, g_slope: float | None, g_sigma: float) -> _Used | None:
    cfg = ctx.cfg
    if b - a + 1 < 3:
        return None
    n_use = min(b - a + 1, cfg.max_fit_samples)
    lo, hi = (a, a + n_use - 1) if side == "right" else (b - n_use + 1, b)
    sel = ctx.valid[lo : hi + 1]
    cnt = int(sel.sum())
    x = ctx.idx[lo : hi + 1][sel].astype(float)
    y = ctx.yc[lo : hi + 1][sel]
    if cnt >= cfg.n_min_free:
        fit = fit_line(x, y)
        return None if fit is None else _Used(fit, False, 0.0)
    if cnt >= cfg.n_min_fixed and g_slope is not None:
        xbar, ybar = float(x.mean()), float(y.mean())
        res = y - (ybar + g_slope * (x - xbar))
        rms = math.sqrt(float((res * res).sum()) / max(cnt - 1, 1))
        return _Used(LineFit(cnt, xbar, ybar, g_slope, math.inf, rms), True, g_sigma)
    return None


def _sigma_for(ctx: _Ctx, used: _Used, x: float) -> float:
    s = float(ctx.noise.sigma[int(min(max(round(x), 0), ctx.n - 1))])
    return used.line.rms if used.line.rms > 1.5 * s else s


def _ramp_lead(ctx: _Ctx, k: int, g: int, left: _Used, right: _Used) -> tuple[float, float, bool]:
    """Leading edge of a non-reflective step by fitting the pulse-smoothed ramp."""
    w, s = ctx.w_s, ctx.sr_s
    lo, hi = max(ctx.i_lo, k - g - 3), min(ctx.n - 1, k + g + 3)
    i = np.arange(lo, hi + 1, dtype=float)
    ok = ctx.valid[lo : hi + 1]
    pl = 10.0 ** (left.line.predict(i) / 5.0)
    pr = 10.0 ** (right.line.predict(i) / 5.0)
    yobs = ctx.yc[lo : hi + 1]
    sig = float(ctx.noise.sigma[k])
    cands = np.arange(k - g - 3, k + g - w + 3 + 1e-9, 0.25)
    if cands.size < 3:
        return k - 0.5 * w, 0.5 * ctx.sr_s + 0.5, False
    cost = np.empty(cands.size)
    for m, z0 in enumerate(cands):
        c = step_response(i - z0, w, s)
        ym = 5.0 * np.log10(np.maximum(pl * (1.0 - c) + pr * c, 1e-300))
        cost[m] = float((((yobs - ym) / sig) ** 2)[ok].sum())
    m0 = int(np.argmin(cost))
    lead = float(cands[m0])
    sigma_pos = 1.0
    if 0 < m0 < cands.size - 1:
        h = 0.25
        curv = (cost[m0 + 1] - 2.0 * cost[m0] + cost[m0 - 1]) / (h * h)
        den = cost[m0 + 1] - 2.0 * cost[m0] + cost[m0 - 1]
        if den > 0:
            lead += 0.5 * h * (cost[m0 - 1] - cost[m0 + 1]) / den
        if curv > 0:
            sigma_pos = math.sqrt(2.0 * ctx.noise.vif / curv)
    n_ok = max(float(ok.sum()), 1.0)
    # E[sum r^2/sigma^2] = n for any correlation; its spread grows with the variance-inflation factor
    poor = float(cost[m0]) > n_ok * (1.0 + 4.0 * math.sqrt(2.0 * ctx.noise.vif / n_ok))
    return lead, max(sigma_pos, 0.05), poor


def _spike_props(ctx: _Ctx, k: int, left: _Used | None, right: _Used | None = None) -> dict[str, float | None]:
    """Leading edge, amplitude and reflectance of a reflection centred near ``k``.

    The back-scatter underneath the pulse changes from the pre-event to the post-event
    level while the pulse crosses a loss; with both section lines available that step
    is modelled, otherwise a weak reflection on a lossy event would be under-estimated.
    """
    w, s = ctx.w_s, ctx.sr_s
    k = int(min(max(k, 0), ctx.n - 1))
    half = int(math.ceil(0.5 * w + 4.0 * s)) + 3
    lo, hi = max(ctx.i_lo, k - half), min(ctx.n - 1, k + half)
    i = np.arange(lo, hi + 1, dtype=float)
    pc = np.where(ctx.valid[lo : hi + 1], ctx.pc[lo : hi + 1], 0.0)
    if left is not None:
        base_l = 10.0 ** (left.line.predict(i) / 5.0)
    else:
        base_l = np.full(i.size, float(np.median(10.0 ** (ctx.yc[lo : hi + 1] / 5.0))))
    base_r = 10.0 ** (right.line.predict(i) / 5.0) if (left is not None and right is not None) else None

    def locate(base: np.ndarray) -> tuple[float, float, np.ndarray] | None:
        e = pc - base
        ip = int(np.argmax(e))
        epk = float(e[ip])
        if not epk > 0:
            return None
        half_h = 0.5 * epk
        j = ip
        while j > 0 and e[j - 1] >= half_h:
            j -= 1
        lead_ = float(lo) if j == 0 else float(lo + j - 1) + (half_h - e[j - 1]) / (e[j] - e[j - 1])
        sel_ = (i >= lead_ - 2.0) & (i <= lead_ + w + 3.0)
        q_ = spike_response(i[sel_] - lead_, w, s)
        amp_ = float((q_ * e[sel_]).sum() / max((q_ * q_).sum(), 1e-12))
        return lead_, amp_, q_

    found = locate(base_l)
    if found is None:
        return {"lead": float(k - 0.5 * w), "ratio": None, "amp": 0.0, "refl": None, "refl_sigma": None}
    lead, amp, q = found
    if base_r is not None:
        for _ in range(2):
            c = step_response(i - lead, w, s)
            refined = locate(base_l * (1.0 - c) + base_r * c)
            if refined is None:
                break
            lead, amp, q = refined
    p_base = float(10.0 ** (left.line.predict(lead) / 5.0)) if left is not None else float(np.median(base_l))
    ratio = amp / p_base if p_base > 0 else 0.0
    if ratio <= 0:
        return {"lead": lead, "ratio": None, "amp": amp, "refl": None, "refl_sigma": None}
    refl = ctx.bsc_tau_db + 10.0 * math.log10(ratio)
    rel_noise = float(ctx.noise.sigma[k]) * REL_PER_DB
    sq2 = max(float((q * q).sum()), 1e-12)
    rel_a = rel_noise * math.sqrt(ctx.noise.vif / sq2) / ratio
    rel_b = rel_noise * math.sqrt(ctx.noise.vif * float(left.line.h(lead))) if left is not None else 0.0
    random_db = (10.0 / LN10) * math.sqrt(rel_a**2 + rel_b**2)
    total = math.sqrt(random_db**2 + ctx.cfg.bsc_uncertainty_db**2)
    return {"lead": lead, "ratio": ratio, "amp": amp, "refl": refl, "refl_sigma": total}


def _measure(ctx: _Ctx, groups: list[_Group]) -> tuple[list[Event], dict[str, Any]]:
    cfg, dz = ctx.cfg, ctx.dz
    vif = ctx.noise.vif
    m = len(groups)
    has_end = m > 0 and groups[-1].is_end
    n_sec = m if has_end else m + 1
    secs: list[tuple[int, int]] = []
    ramp = int(2.0 * ctx.w_s + 4.0 * ctx.sr_s) if ctx.nf.found else 0
    for s in range(n_sec):
        a = groups[s - 1].hi + 2 if s > 0 else ctx.i_lo
        b = groups[s].lo - 2 if s < m else ctx.i_nb - 1 - ramp
        secs.append((a, b))

    # global attenuation slope from long sections
    slopes, weights, sec_full = [], [], {}
    for s, (a, b) in enumerate(secs):
        if b - a + 1 < 3:
            continue
        sel = ctx.valid[a : b + 1]
        cnt = int(sel.sum())
        if cnt >= cfg.n_min_free:
            fit = fit_line(ctx.idx[a : b + 1][sel].astype(float), ctx.yc[a : b + 1][sel])
            if fit is not None:
                sec_full[s] = fit
                if cnt >= 3 * cfg.n_min_free:
                    slopes.append(fit.slope)
                    weights.append(cnt)
    g_slope: float | None = None
    g_sigma = cfg.slope_floor_db_km * ctx.dz / 1000.0
    if slopes:
        sl, wt = np.asarray(slopes), np.asarray(weights, dtype=float)
        order = np.argsort(sl)
        cw = np.cumsum(wt[order])
        g_slope = float(sl[order][np.searchsorted(cw, 0.5 * cw[-1])])
        if len(slopes) > 1:
            g_sigma = max(g_sigma, 1.4826 * float(np.median(np.abs(sl - np.median(sl)))))
    left_fit: list[_Used | None] = []
    right_fit: list[_Used | None] = []
    for s, (a, b) in enumerate(secs):
        left_fit.append(_fit_edge(ctx, a, b, "left", g_slope, g_sigma))
        right_fit.append(_fit_edge(ctx, a, b, "right", g_slope, g_sigma))

    events: list[Event] = []
    leads: list[float] = []
    zones: list[tuple[int, int]] = []
    ev_group: list[int | None] = []
    for j, grp in enumerate(groups):
        lf = left_fit[j] if j < n_sec else None
        rf = right_fit[j + 1] if (j + 1 < n_sec and not grp.is_end) else None
        flags = list(grp.flags)
        if grp.is_end:
            prim = next((f for f in reversed(grp.members) if f.end), grp.members[-1])
            for f in grp.members:
                if f is prim:
                    continue
                # a feature too close to the far end to have a section of its own
                if f.kind == "spike":
                    pr = _spike_props(ctx, f.k, lf)
                    lead_f, refl_f, refl_sig_f = float(pr["lead"]), pr["refl"], pr["refl_sigma"]  # type: ignore[arg-type]
                else:
                    lead_f, refl_f, refl_sig_f = float(f.k - 0.5 * ctx.w_s), None, None
                events.append(Event(
                    index=0, kind="reflective" if f.kind == "spike" else "non-reflective",
                    position_m=float(lead_f * dz),
                    position_sigma_m=float(math.hypot(max(0.5, 0.25 * ctx.sr_s) * dz, cfg.index_uncertainty * lead_f * dz)),
                    reflectance_db=refl_f, reflectance_sigma_db=refl_sig_f, z_score=float(f.z),
                    flags=["loss_unavailable", "too_close_to_far_end"],
                ))
                leads.append(lead_f)
                zones.append((f.k - ctx.g0 - 2, f.k + ctx.g0 + 2))
                ev_group.append(None)
        else:
            prim = grp.members[0]
        sigma_pos_s = max(0.5, 0.25 * ctx.sr_s)
        refl = refl_sigma = dead = None
        if prim.kind == "spike":
            props = _spike_props(ctx, prim.k, lf, rf)
            lead = float(props["lead"])  # type: ignore[arg-type]
            refl, refl_sigma = props["refl"], props["refl_sigma"]
            if grp.shadow_end is not None:
                dead = (grp.shadow_end - lead) * dz
                if dead > 2.5 * ctx.w_m:
                    flags.append("extended_dead_zone(events_inside_cannot_be_resolved)")
            if ctx.sat_db is not None and refl is not None and refl >= ctx.sat_db - 1.0:
                flags.append("reflectance_saturated(lower_bound)")
        elif prim.kind == "end":
            lead = float(prim.amp) - 0.5 * ctx.w_s
        elif lf is not None and rf is not None:
            lead, sigma_pos_s, poor = _ramp_lead(ctx, prim.k, prim.g, lf, rf)
            if poor:
                flags.append("poor_step_fit(multiple_events_possible)")
        else:
            lead = float(prim.k - 0.5 * ctx.w_s)
        if grp.is_end:
            kind = "end"
            if len(grp.members) > 1:
                flags.append("merged_with_preceding_event")
        elif len(grp.members) > 1:
            kind = "cluster"
            flags.append("unresolved_cluster")
        elif prim.kind == "spike":
            kind = "reflective"
        else:
            kind = "non-reflective"

        loss = loss_sigma = None
        method = "none"
        if not grp.is_end:
            if lf is not None and rf is not None:
                loss = float(lf.line.predict(lead) - rf.line.predict(lead))
                var = lf.var(lead, _sigma_for(ctx, lf, lead), vif) + rf.var(lead, _sigma_for(ctx, rf, lead), vif)
                loss_sigma = math.sqrt(var + cfg.loss_floor_db**2)
                method = "LSA-fixed-slope" if (lf.fixed or rf.fixed) else "LSA"
                if lf.fixed or rf.fixed:
                    flags.append("fixed_slope")
                if loss < -2.0 * loss_sigma:
                    flags.append("gainer")
            else:
                flags.append("loss_unavailable")
        snr = None
        if ctx.nf.found and lf is not None:
            snr = 5.0 * math.log10(max(10.0 ** (float(lf.line.predict(lead)) / 5.0), 1e-300) / ctx.nf.sigma)
            if snr < 6.0:
                flags.append("low_snr")
        z = max(f.z for f in grp.members)
        pos_sigma_m = math.sqrt((sigma_pos_s * dz) ** 2 + (cfg.index_uncertainty * lead * dz) ** 2)
        ev = Event(
            index=0, kind=kind, position_m=float(lead * dz), position_sigma_m=float(pos_sigma_m),
            loss_db=loss, loss_sigma_db=loss_sigma, reflectance_db=refl, reflectance_sigma_db=refl_sigma,
            dead_zone_m=dead, snr_margin_db=snr, z_score=float(z), method=method, flags=flags,
            members_m=[float((f.k - 0.5 * ctx.w_s) * dz) for f in grp.members] if kind == "cluster" else [],
        )
        if grp.is_end and snr is not None and 10.0 ** (snr / 5.0) < cfg.end_snr_min:
            ev.flags.append("end_uncertain")
        events.append(ev)
        leads.append(lead)
        zones.append((grp.lo, grp.hi))
        ev_group.append(j)

    # section attenuation following each event and section lengths
    all_alpha, all_cnt = [], []
    for s, fit in sec_full.items():
        all_alpha.append(-fit.slope / dz * 1000.0)
        all_cnt.append(fit.n)
    for j, ev in enumerate(events):
        if ev.kind == "end" or ev_group[j] is None:
            continue
        s = int(ev_group[j]) + 1  # type: ignore[arg-type]
        if s >= n_sec:
            continue
        nxt_lead = leads[j + 1] if j + 1 < len(leads) else None
        if nxt_lead is not None:
            ev.section_length_m = float((nxt_lead - leads[j]) * dz)
        if s in sec_full:
            fit = sec_full[s]
            sig = float(np.median(ctx.noise.sigma[secs[s][0] : secs[s][1] + 1]))
            ev.section_attenuation_db_km = float(-fit.slope / dz * 1000.0)
            ev.section_attenuation_sigma_db_km = float(sig * math.sqrt(vif / fit.sxx) / dz * 1000.0)

    extras: dict[str, Any] = {"secs": secs, "left_fit": left_fit, "right_fit": right_fit, "leads": leads,
                              "sec_full": sec_full, "alphas": all_alpha, "counts": all_cnt, "n_sec": n_sec,
                              "g_slope": g_slope, "g_sigma": g_sigma,
                              "zones": zones, "ev_group": ev_group}
    return events, extras


# --------------------------------------------------------------------------
# Stage 5: ghosts, summary
# --------------------------------------------------------------------------
def _flag_ghosts(ctx: _Ctx, events: list[Event]) -> None:
    cfg = ctx.cfg
    sr_m = ctx.sr_s * ctx.dz
    refl = [e for e in events if e.reflectance_db is not None]
    for g in refl:
        if g.kind == "end":
            continue
        if g.loss_db is not None and abs(g.loss_db) > max(3.0 * (g.loss_sigma_db or 0.0), 2.0 * cfg.min_loss_db):
            continue
        tol = cfg.ghost_tol_factor * (ctx.w_m + 4.0 * sr_m) + cfg.index_uncertainty * g.position_m
        parents_j = [e for e in refl if e is not g and e.position_m < g.position_m]
        for pj in parents_j:
            if not (g.reflectance_db is not None and pj.reflectance_db is not None and g.reflectance_db < pj.reflectance_db):
                continue
            firsts = [0.0] + [e.position_m for e in refl if e.position_m < pj.position_m]
            for pi in firsts:
                if abs(g.position_m - (2.0 * pj.position_m - pi)) <= tol:
                    g.flags.append(f"ghost_suspected(of {pj.position_m:.0f} m)")
                    break
            else:
                continue
            break


def analyze(
    trace: Trace,
    config: AnalysisConfig | None = None,
    *,
    pulse_width_ns: float | None = None,
    group_index: float | None = None,
    bsc_1ns_db: float | None = None,
) -> AnalysisResult:
    """Analyse one trace and return its event table.

    The pulse width is read from the trace header (``pulse_width_ns``) unless
    overridden.  ``group_index`` and ``bsc_1ns_db`` default to typical G.652 values.
    """
    cfg = config or AnalysisConfig()
    ctx = _prepare(trace, cfg, pulse_width_ns, group_index, bsc_1ns_db)
    sc = _scan(ctx)
    feats = _extract_features(ctx, sc)

    n_beyond = 0
    if ctx.nf.found and ctx.i_nb < ctx.n:
        e_idx = _locate_end_feature(ctx, feats)
        if e_idx is not None:
            feats[e_idx].end = True  # no back-scatter after this feature: it is the far end
            n_beyond = len(feats) - e_idx - 1
            del feats[e_idx + 1 :]
        else:
            end_feat = _find_nonreflective_end(ctx, feats)
            if end_feat is not None:
                feats.append(end_feat)
                feats.sort(key=lambda f: f.k)
    groups = _build_groups(ctx, feats)
    events, ex = _measure(ctx, groups)
    for _ in range(3):
        rejects = [
            j for j, ev in enumerate(events)
            if ev.kind == "non-reflective" and ev.loss_db is not None and ev.loss_sigma_db
            and (abs(ev.loss_db) < cfg.min_loss_db or abs(ev.loss_db) < cfg.z_confirm * ev.loss_sigma_db)
        ]
        if not rejects:
            break
        drop = [(m.k, m.g) for j in rejects if ex["ev_group"][j] is not None for m in groups[ex["ev_group"][j]].members]
        feats = [f for f in feats if not any(abs(f.k - k0) <= max(f.g, g0) and f.kind == "step" and not f.end for k0, g0 in drop)]
        groups = _build_groups(ctx, feats)
        events, ex = _measure(ctx, groups)
    for i, ev in enumerate(events):
        ev.index = i + 1
    _flag_ghosts(ctx, events)

    end_ev = next((e for e in events if e.kind == "end"), None)
    if end_ev is not None and n_beyond:
        end_ev.flags.append(f"{n_beyond}_feature(s)_beyond_end_ignored(ghost/tail)")
    end_found = end_ev is not None and "end_uncertain" not in end_ev.flags
    if end_ev is None:
        ctx.warnings.append("end of fibre not found: the link may extend beyond the dynamic range")
    elif "end_uncertain" in end_ev.flags:
        ctx.warnings.append("far end detected near the noise floor: it may be a dynamic-range limit rather than the true end")

    span = span_sigma = None
    secs, left_fit = ex["secs"], ex["left_fit"]
    n_sec = ex["n_sec"]
    if end_ev is not None and n_sec >= 1 and left_fit[n_sec - 1] is not None:
        first_idx = events[0].position_m / ctx.dz if events and events[0].kind != "end" else float(ctx.i_lo)
        f0 = left_fit[0]
        fl = left_fit[n_sec - 1]
        if f0 is not None:
            end_idx = end_ev.position_m / ctx.dz
            span = float(f0.line.predict(first_idx) - fl.line.predict(end_idx))
            var = f0.var(first_idx, _sigma_for(ctx, f0, first_idx), ctx.noise.vif) + fl.var(
                end_idx, _sigma_for(ctx, fl, end_idx), ctx.noise.vif
            )
            span_sigma = math.sqrt(var)
    mean_alpha = None
    if ex["alphas"]:
        mean_alpha = float(np.average(ex["alphas"], weights=ex["counts"]))

    sections: list[dict[str, float]] = []
    for s, (sa, sb) in enumerate(ex["secs"]):
        fit = ex["sec_full"].get(s)
        if fit is None:
            continue
        sig = float(np.median(ctx.noise.sigma[sa : sb + 1]))
        sections.append(
            {
                "start_m": float(sa * ctx.dz),
                "stop_m": float(sb * ctx.dz),
                "attenuation_db_km": float(-fit.slope / ctx.dz * 1000.0),
                "sigma_db_km": float(sig * math.sqrt(ctx.noise.vif / fit.sxx) / ctx.dz * 1000.0),
                "samples": float(fit.n),
            }
        )

    step = max(1, ctx.n // 400)
    ks = np.arange(ctx.i_lo, ctx.i_nb, step)
    sd = sc.sd_min[ks]
    ok = np.isfinite(sd)
    mdl_pos = (ks[ok] * ctx.dz).tolist()
    mdl_val = (cfg.z_detect * sd[ok]).tolist()

    return AnalysisResult(
        events=events,
        spacing_m=ctx.dz,
        pulse_width_m=ctx.w_m,
        n_samples=ctx.n,
        noise_found=ctx.nf.found,
        noise_sigma=float(ctx.nf.sigma) if ctx.nf.found else math.nan,
        usable_end_m=float(ctx.i_nb * ctx.dz),
        launch_dead_zone_m=float(ctx.i_lo * ctx.dz),
        end_found=bool(end_found),
        link_length_m=float(end_ev.position_m) if end_ev is not None else None,
        span_loss_db=span,
        span_loss_sigma_db=span_sigma,
        mean_attenuation_db_km=mean_alpha,
        sections=sections,
        warnings=ctx.warnings,
        mdl_position_m=mdl_pos,
        mdl_loss_db=mdl_val,
        config=cfg,
        _ctx=ctx,
        _extras=ex,
    )


def forced_loss(res: AnalysisResult, position_m: float) -> tuple[float, float] | None:
    """Guided LSA loss at a given position, even where no event was detected.

    Used for bidirectional averaging: an event detected in only one direction still
    has a loss in the other direction (often tiny, hidden by the back-scatter step).
    Returns ``(loss_db, sigma_db)`` or ``None`` if the neighbouring sections are
    unusable (position inside another event's dead zone, too close to the ends, ...).
    """
    ctx, ex = res._ctx, res._extras
    if ctx is None or ex is None:
        return None
    k = position_m / ctx.dz
    pad = int(math.ceil(4.0 * ctx.sr_s)) + 2
    lo, hi = int(math.floor(k)) - pad, int(math.ceil(k + ctx.w_s)) + pad
    a, b = ctx.i_lo, ctx.i_nb - 1
    for (zlo, zhi), ev in zip(ex["zones"], res.events):
        if zhi < lo:
            a = max(a, zhi + 2)
        elif zlo > hi:
            b = min(b, zlo - 2)
            break
        else:
            return None  # an existing event overlaps this position
    left = _fit_edge(ctx, a, lo - 2, "left", ex["g_slope"], ex["g_sigma"])
    right = _fit_edge(ctx, hi + 2, b, "right", ex["g_slope"], ex["g_sigma"])
    if left is None or right is None:
        return None
    loss = float(left.line.predict(k) - right.line.predict(k))
    var = left.var(k, _sigma_for(ctx, left, k), ctx.noise.vif) + right.var(k, _sigma_for(ctx, right, k), ctx.noise.vif)
    return loss, math.sqrt(var + ctx.cfg.loss_floor_db**2)
