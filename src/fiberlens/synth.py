"""Physics-based OTDR trace synthesiser (the "digital twin").

Signal chain, evaluated on a fine grid and then sampled like an instrument ADC:

1. **Plateau profile** ``p(z)``: Rayleigh back-scatter of an infinitely short
   probe, ``BSC(tau) * 10**(Y(z)/5)`` with ``Y(z) = -(attenuation + sum(loss_i +
   delta_i))``.  ``delta_i`` is the back-scatter-capture step that makes splice
   loss direction dependent.  The profile is zero beyond the fibre end.
2. **Reflections**: every reflective event adds a delta of area
   ``R * T^2 * W`` where ``T^2`` is the round-trip transmission to the event.
   **Ghosts** (double reflections between two reflective features, appearing at
   ``2 z_j - z_i``) are added with amplitude ``R_j^2 R_i T_j^2 T_ij^2``.
3. **Pulse**: a normalised moving average over the spatial pulse width ``W``.
4. **Receiver**: hard saturation at ``saturation_reflectance_db`` with an
   exponential recovery tail of the clipped excess, then Gaussian band-limiting.
5. **Noise**: zero-mean Gaussian, *coloured by the same receiver response*, with a
   signal-dependent variance ``sigma_n^2 + nu * sigma_n * P`` and a positive
   baseline offset (``baseline_sigma * sigma_n``) that the analyser must remove.
6. **Sampling and log conversion**: ``y = 5 log10(P)``.

The dynamic range follows ``DR = DR_ref + 5 log10(tau/tau_ref) + 2.5
log10(t/t_ref)`` which fixes the RMS noise ``sigma_n``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

from .constants import C_VACUUM_M_S
from .model import Acquisition, Link
from .traceio import Trace


def _gauss_norm(sigma_f: float) -> float:
    """sqrt(sum(k^2)) of the truncated, unit-sum Gaussian kernel used by scipy."""
    if sigma_f < 1e-6:
        return 1.0
    radius = int(4.0 * sigma_f + 0.5)
    x = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-0.5 * (x / sigma_f) ** 2)
    k /= k.sum()
    return float(math.sqrt(float((k * k).sum())))


def noise_sigma(link: Link, acq: Acquisition) -> float:
    """RMS noise (linear power relative to the launched peak power)."""
    bsc_ref = 10.0 ** ((link.bsc_1ns_db + 10.0 * math.log10(acq.dr_ref_pulse_ns)) / 10.0)
    sigma_ref = bsc_ref / 10.0 ** (acq.dr_ref_db / 5.0)
    return sigma_ref * math.sqrt(acq.dr_ref_averaging_s / acq.averaging_s)


def synthesize(
    link: Link,
    acq: Acquisition,
    rng: np.random.Generator | None = None,
    *,
    noise: bool = True,
    direction: str = "A->B",
) -> Trace:
    """Synthesise one OTDR trace of ``link`` measured with ``acq``.

    With ``noise=False`` the result is the ideal, noise-free and baseline-free
    trace, which the physics tests compare against closed-form expectations.
    """
    rng = np.random.default_rng() if rng is None else rng
    n_true = link.group_index
    dz_set = acq.sample_spacing_m
    dz_true = dz_set * acq.group_index_set / n_true
    w_unit = C_VACUUM_M_S / (2.0 * n_true)
    w_true = w_unit * acq.pulse_width_ns * 1e-9
    oversample = int(min(64, max(4, math.ceil(8.0 * dz_true / w_true))))
    dz_f = dz_true / oversample
    n_w = w_true / dz_f  # pulse width in fine-grid cells (fractional: the width is exact)
    n_samples = acq.n_samples
    m = n_samples * oversample
    z_f = np.arange(m) * dz_f
    bsc_lin = 10.0 ** ((link.bsc_1ns_db + 10.0 * math.log10(acq.pulse_width_ns)) / 10.0)

    # --- attenuation -----------------------------------------------------
    alpha = np.empty(m)
    for start, stop, a in link.partition():
        mask = z_f >= start
        if stop < link.length_m:
            mask &= z_f < stop
        alpha[mask] = a
    atten_cum = np.concatenate(([0.0], np.cumsum(alpha[:-1] * dz_f / 1000.0)))

    # --- events ----------------------------------------------------------
    d_true = np.zeros(m + 1)  # one-way true loss steps (dB)
    d_app = np.zeros(m + 1)  # apparent (loss + delta) steps (dB)
    placed = []  # (index, event)
    for ev in link.events:
        i = int(round(ev.position_m / dz_f))
        if i >= m:
            continue
        d_true[i] += ev.loss_db
        d_app[i] += ev.loss_db + ev.bsc_step_db
        placed.append((i, ev))
    cum_true = np.cumsum(d_true)[:m]
    cum_app = np.cumsum(d_app)[:m]
    t_db = -(atten_cum + cum_true)  # true one-way transmission (dB)
    y_bs = -(atten_cum + cum_app)  # back-scatter display level (5 log dB)
    i_end = min(m, int(round(link.length_m / dz_f)))
    p = bsc_lin * 10.0 ** (y_bs / 5.0)
    p[i_end:] = 0.0

    sigma_n = noise_sigma(link, acq)

    # reflective features: (index, position, R_db, Tb, Ta, label)
    reflective: list[tuple[int, float, float, float, float, str]] = []
    for i, ev in placed:
        if ev.reflectance_db is not None:
            tb = -(atten_cum[i] + (cum_true[i] - ev.loss_db))
            reflective.append((i, i * dz_f, ev.reflectance_db, tb, tb - ev.loss_db, ev.label or ev.kind))
    ie = min(i_end, m - 1)
    end_tb = -(atten_cum[ie] + cum_true[ie])
    level_before_end = p[max(i_end - 1, 0)] if i_end > 0 else 0.0
    if link.end.reflectance_db is not None and i_end < m:
        reflective.append((i_end, i_end * dz_f, link.end.reflectance_db, end_tb, end_tb, "far end"))

    truth_events: list[dict[str, Any]] = []
    scale = n_true / acq.group_index_set
    for i, ev in placed:
        lvl = p[max(i - 1, 0)]
        truth_events.append(
            {
                "kind": ev.kind,
                "label": ev.label or ev.kind,
                "position_m": ev.position_m * scale,
                "loss_db": ev.loss_db,
                "bsc_step_db": ev.bsc_step_db,
                "apparent_loss_db": ev.loss_db + ev.bsc_step_db,
                "reflectance_db": ev.reflectance_db,
                "snr_margin_db": 5.0 * math.log10(max(lvl, 1e-300) / sigma_n),
            }
        )

    for i, _z, r_db, tb, _ta, _label in reflective:
        p[i] += 10.0 ** (r_db / 10.0) * 10.0 ** (2.0 * tb / 10.0) * n_w

    ghosts: list[dict[str, Any]] = []
    if acq.ghosts:
        sources = [(0, 0.0, acq.port_reflectance_db, 0.0, 0.0, "OTDR port")] + reflective
        for a in range(len(sources)):
            for b in range(a + 1, len(sources)):
                _ia, za, ra, _tba, taa, la = sources[a]
                _ib, zb, rb, tbb, _tab, lb = sources[b]
                z_g = 2.0 * zb - za
                i_g = int(round(z_g / dz_f))
                if i_g >= m:
                    continue
                amp_db = 2.0 * rb + ra + 2.0 * tbb + 2.0 * (tbb - taa)
                amp = 10.0 ** (amp_db / 10.0)
                visible = amp > max(0.02 * p[min(i_g, m - 1)], 0.5 * sigma_n)
                if visible:
                    p[i_g] += amp * n_w
                ghosts.append(
                    {
                        "position_m": z_g * scale,
                        "amplitude_db": amp_db,
                        "parents": [la, lb],
                        "visible": bool(visible),
                    }
                )

    # --- pulse, saturation, recovery, receiver ----------------------------------
    # normalised moving average over exactly ``n_w`` cells (fractional width by linear interpolation
    # of the cumulative sum, so that the pulse width is not quantised to the fine grid)
    cs = np.cumsum(p)
    k_int = int(math.floor(n_w))
    frac = n_w - k_int

    def shifted(k: int) -> np.ndarray:
        out = np.zeros_like(cs)
        if k < cs.size:
            out[k:] = cs[: cs.size - k]
        return out

    x = (cs - ((1.0 - frac) * shifted(k_int) + frac * shifted(k_int + 1))) / n_w
    p_sat = 10.0 ** (acq.saturation_reflectance_db / 10.0)
    excess = np.maximum(x - p_sat, 0.0)
    total = np.minimum(x, p_sat)
    if acq.recovery_fraction > 0.0 and excess.any():
        a_rec = math.exp(-dz_f / (acq.recovery_length_pulses * w_true))
        total = total + acq.recovery_fraction * lfilter([1.0 - a_rec], [1.0, -a_rec], excess)
    sigma_f = acq.rx_fraction * w_true / dz_f
    x_s = gaussian_filter1d(total, sigma_f, mode="constant", cval=0.0) if sigma_f > 1e-6 else total

    if noise:
        white = rng.standard_normal(m)
        u = gaussian_filter1d(white, sigma_f, mode="wrap") if sigma_f > 1e-6 else white
        u = u / _gauss_norm(sigma_f)
        sd = np.sqrt(sigma_n**2 + acq.shot_noise_factor * sigma_n * np.maximum(x_s, 0.0))
        baseline = acq.baseline_sigma * sigma_n
        p_meas = x_s + sd * u + baseline
        floor = 0.01 * sigma_n
    else:
        baseline = 0.0
        p_meas = x_s
        floor = 1e-300
    p_s = p_meas[::oversample][:n_samples]
    y = 5.0 * np.log10(np.maximum(p_s, floor))

    meta = {
        "wavelength_nm": acq.wavelength_nm,
        "pulse_width_ns": acq.pulse_width_ns,
        "sample_spacing_m": dz_set,
        "group_index": acq.group_index_set,
        "averaging_s": acq.averaging_s,
        "bsc_1ns_db": link.bsc_1ns_db,
        "saturation_reflectance_db": acq.saturation_reflectance_db,
        "direction": direction,
        "link": link.name,
        "source": "synthetic (fiberlens.synth)",
    }
    truth = {
        "events": truth_events,
        "end": {
            "position_m": link.length_m * scale,
            "reflectance_db": link.end.reflectance_db,
            "snr_margin_db": 5.0 * math.log10(max(level_before_end, 1e-300) / sigma_n),
        },
        "ghosts": ghosts,
        "sigma_n": sigma_n,
        "baseline": baseline,
        "pulse_width_m": acq.pulse_width_m,
        "dynamic_range_db": acq.dynamic_range_db,
        "bsc_tau_db": link.bsc_1ns_db + 10.0 * math.log10(acq.pulse_width_ns),
        "attenuation_db_km": link.attenuation_db_km,
        "length_m": link.length_m * scale,
    }
    return Trace(y, dz_set, meta, truth)
