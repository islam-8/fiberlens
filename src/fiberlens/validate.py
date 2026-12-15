"""Monte-Carlo validation harness.

Every experiment synthesises traces from randomly drawn links whose ground truth is
known, runs the *unmodified* analysis / verification code on them and compares the
output with the truth.  Results are written as JSON; :func:`build_report` evaluates
them against ``requirements.yaml`` (pass/fail thresholds) and renders a Markdown
report plus figures.  All randomness flows from a single integer seed.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from .analyze import AnalysisResult, Event, analyze
from .bidir import combine
from .budget import design_from_dict, verify
from .constants import pulse_width_m
from .model import Acquisition, Link
from .synth import synthesize

_NICE_SPACINGS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
REQUIREMENTS_PATH = Path(__file__).with_name("requirements.yaml")


# --------------------------------------------------------------------------
# Random scenario generation
# --------------------------------------------------------------------------
def _spacing(w_m: float, range_m: float) -> float:
    target = max(w_m / 8.0, range_m / 40000.0)
    return next((s for s in _NICE_SPACINGS if s >= target), _NICE_SPACINGS[-1])


def pulse_choices(length_m: float) -> tuple[float, ...]:
    """Pulse widths (ns) that an operator would use for a link of this length."""
    if length_m < 5e3:
        return (30.0, 100.0)
    if length_m < 15e3:
        return (100.0, 300.0)
    if length_m < 40e3:
        return (300.0, 1000.0)
    return (1000.0, 3000.0)


def pick_acquisition(
    rng: np.random.Generator, link: Link, margin_db: float, *, pulse_ns: float | None = None
) -> Acquisition:
    """Choose pulse width, spacing and averaging so that ~``margin_db`` of dynamic range remains at the far end."""
    length = link.length_m
    if pulse_ns is None:
        pulse_ns = float(rng.choice(pulse_choices(length)))
    total = link.attenuation_db_km * length / 1000.0 + sum(e.loss_db + max(e.bsc_step_db, 0.0) for e in link.events)
    base = Acquisition(pulse_width_ns=pulse_ns)
    need = total + margin_db
    t = base.dr_ref_averaging_s * 10.0 ** ((need - base.dr_ref_db - 5.0 * math.log10(pulse_ns / base.dr_ref_pulse_ns)) / 2.5)
    t = float(np.clip(t, 1.0, 7200.0))
    range_m = 1.25 * length
    w = pulse_width_m(pulse_ns, link.group_index)
    return Acquisition(
        pulse_width_ns=pulse_ns, sample_spacing_m=_spacing(w, range_m), range_m=range_m,
        averaging_s=t, group_index_set=link.group_index,
    )


def rand_positions(rng: np.random.Generator, n: int, lo: float, hi: float, min_sep: float) -> list[float]:
    """``n`` sorted positions in ``[lo, hi]`` that are at least ``min_sep`` apart."""
    free = hi - lo - (n - 1) * min_sep
    if free <= 0:
        raise ValueError("not enough room for the requested events")
    pieces = rng.dirichlet(np.ones(n + 1)) * free
    return [float(p) for p in lo + np.cumsum(pieces[:n]) + np.arange(n) * min_sep]


def random_events(rng: np.random.Generator, positions: list[float], *, mix: tuple[float, float, float] = (0.6, 0.25, 0.15)) -> list[dict[str, Any]]:
    events = []
    for i, pos in enumerate(positions):
        r = rng.random()
        if r < mix[0]:
            loss = float(np.clip(rng.lognormal(math.log(0.08), 0.9), 0.015, 0.6))
            events.append({"kind": "splice", "position_m": pos, "loss_db": loss, "bsc_step_db": float(rng.normal(0, 0.05)), "label": f"S{i}"})
        elif r < mix[0] + mix[1]:
            events.append({"kind": "connector", "position_m": pos, "loss_db": float(rng.uniform(0.1, 0.7)),
                           "reflectance_db": float(rng.uniform(-58.0, -38.0)), "label": f"C{i}"})
        else:
            events.append({"kind": "bend", "position_m": pos, "loss_db": float(rng.uniform(0.1, 1.0)), "label": f"B{i}"})
    return events


def random_link(rng: np.random.Generator, *, length_m: float, n_events: int, pulse_ns: float | None = None,
                events: list[dict[str, Any]] | None = None, end_reflective: bool | None = None) -> tuple[Link, float]:
    """Random link; returns it with the pulse width (ns) that was used to space the events."""
    alpha = float(rng.uniform(0.19, 0.26))
    ns = pulse_ns if pulse_ns is not None else float(rng.choice(pulse_choices(length_m)))
    w = pulse_width_m(ns, 1.4682)
    if events is None:
        lo = max(300.0, 10.0 * w)
        hi = length_m - max(500.0, 10.0 * w)
        sep = max(800.0, 20.0 * w)
        n = min(n_events, max(int((hi - lo) / sep) + 1, 0))
        pos = rand_positions(rng, n, lo, hi, sep) if n else []
        events = random_events(rng, pos)
    refl = bool(rng.random() < 0.6) if end_reflective is None else end_reflective
    end: dict[str, Any] = {"position_m": length_m}
    if not refl:
        end["reflectance_db"] = None
    link = Link.from_dict({"name": "random", "attenuation_db_km": alpha, "end": end, "events": events})
    return link, ns


# --------------------------------------------------------------------------
# Matching truth <-> analysis
# --------------------------------------------------------------------------
def event_positions(ev: Any) -> list[float]:
    return [ev.position_m] + list(getattr(ev, "members_m", []) or [])


def match_events(truth_pos: list[float], events: list[Any], tol: float) -> dict[int, int]:
    """One-to-one assignment truth index -> reported-event index (distance <= ``tol``)."""
    if not truth_pos or not events:
        return {}
    big = 1e12
    cost = np.full((len(truth_pos), len(events)), big)
    for i, tp in enumerate(truth_pos):
        for j, ev in enumerate(events):
            d = min(abs(p - tp) for p in event_positions(ev))
            if d <= tol:
                cost[i, j] = d
    rows, cols = linear_sum_assignment(cost)
    return {int(i): int(j) for i, j in zip(rows, cols) if cost[i, j] < big}


def _tol(res: AnalysisResult) -> float:
    return max(1.5 * res.pulse_width_m, 3.0 * res.spacing_m, 5.0)


def _q(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q)) if values else float("nan")


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def exp_false_alarm(rng: np.random.Generator, trials: int) -> dict[str, Any]:
    """Event-free links: any reported mid-span event is a false alarm."""
    total_km = 0.0
    false_events = 0
    traces_with_false = 0
    end_found = 0
    end_eligible = 0
    kinds: dict[str, int] = {}
    for _ in range(trials):
        length = float(rng.uniform(3e3, 80e3))
        link, ns = random_link(rng, length_m=length, n_events=0)
        margin = float(rng.uniform(5.0, 24.0))
        acq = pick_acquisition(rng, link, margin, pulse_ns=ns)
        res = analyze(synthesize(link, acq, rng))
        mids = res.mid_events
        total_km += length / 1000.0
        false_events += len(mids)
        traces_with_false += 1 if mids else 0
        for e in mids:
            kinds[e.kind] = kinds.get(e.kind, 0) + 1
        if margin >= 8.0:
            end_eligible += 1
            end_found += 1 if (res.end_found and res.end_event is not None and abs(res.end_event.position_m - length) <= max(2 * res.pulse_width_m, 3 * res.spacing_m)) else 0
    return {
        "metrics": {
            "false_events_per_100km": 100.0 * false_events / total_km,
            "traces_with_false_event_fraction": traces_with_false / trials,
            "end_found_fraction_margin_ge_8db": end_found / max(end_eligible, 1),
            "fibre_km_simulated": total_km,
        },
        "details": {"false_event_kinds": kinds},
    }


def exp_detection(rng: np.random.Generator, trials: int) -> dict[str, Any]:
    """Random links with known events: detection, accuracy and uncertainty calibration."""
    records: list[dict[str, Any]] = []
    end_err_w: list[float] = []
    span_err: list[float] = []
    alpha_err: list[float] = []
    false_events = 0
    total_km = 0.0
    for _ in range(trials):
        length = float(rng.uniform(5e3, 60e3))
        link, ns = random_link(rng, length_m=length, n_events=int(rng.integers(3, 9)))
        margin = float(rng.uniform(8.0, 24.0))
        acq = pick_acquisition(rng, link, margin, pulse_ns=ns)
        tr = synthesize(link, acq, rng)
        res = analyze(tr)
        truth = tr.truth or {}
        t_events = truth["events"]
        tol = _tol(res)
        mids = res.mid_events
        assign = match_events([t["position_m"] for t in t_events], mids, tol)
        total_km += length / 1000.0
        false_events += len(mids) - len(assign)
        for i, t in enumerate(t_events):
            rec: dict[str, Any] = {
                "kind": t["kind"], "loss": t["loss_db"], "apparent": t["apparent_loss_db"], "snr": t["snr_margin_db"],
                "refl_true": t["reflectance_db"], "w": res.pulse_width_m, "detected": i in assign,
            }
            if i in assign:
                e: Event = mids[assign[i]]
                rec.update(
                    kind_found=e.kind, pos_err=e.position_m - t["position_m"], loss=t["apparent_loss_db"],
                    loss_meas=e.loss_db, loss_sigma=e.loss_sigma_db, refl_meas=e.reflectance_db,
                    saturated=any(f.startswith("reflectance_saturated") for f in e.flags),
                )
            records.append(rec)
        end = res.end_event
        if end is not None and res.end_found:
            end_err_w.append(abs(end.position_m - truth["end"]["position_m"]) / res.pulse_width_m)
        if res.span_loss_db is not None and res.end_found and mids:
            z0 = mids[0].position_m  # the span starts at the first reported event
            sp = link.attenuation_db_km * (length - z0) / 1000.0
            sp += sum(t["apparent_loss_db"] for t in t_events if t["position_m"] >= z0 - tol)
            span_err.append(res.span_loss_db - sp)
        if res.mean_attenuation_db_km is not None:
            alpha_err.append(res.mean_attenuation_db_km - link.attenuation_db_km)

    def pd(cond: Callable[[dict[str, Any]], bool]) -> float:
        sel = [r for r in records if cond(r)]
        return sum(r["detected"] for r in sel) / len(sel) if sel else float("nan")

    ok = [r for r in records if r["detected"] and r.get("loss_meas") is not None and r.get("loss_sigma") and r["snr"] >= 8.0]
    err = np.array([r["loss_meas"] - r["loss"] for r in ok])
    zs = np.array([(r["loss_meas"] - r["loss"]) / r["loss_sigma"] for r in ok])
    refl = [r for r in records if r["detected"] and r["refl_true"] is not None and r.get("refl_meas") is not None
            and not r.get("saturated") and r["refl_true"] < -38.0]
    refl_err = [abs(r["refl_meas"] - r["refl_true"]) for r in refl]
    pos_err = [abs(r["pos_err"]) / r["w"] for r in records if r["detected"]]
    metrics = {
        "events_total": float(len(records)),
        "pd_loss_ge_0p15_snr_ge_8": pd(lambda r: r["apparent"] >= 0.15 and r["snr"] >= 8.0),
        "pd_loss_ge_0p50": pd(lambda r: r["apparent"] >= 0.5),
        "pd_loss_0p05_to_0p15": pd(lambda r: 0.05 <= r["apparent"] < 0.15 and r["snr"] >= 8.0),
        "pd_connector_refl_ge_minus55": pd(lambda r: r["kind"] == "connector" and r["refl_true"] is not None and r["refl_true"] >= -55.0 and r["snr"] >= 8.0),
        "false_events_per_100km": 100.0 * false_events / total_km,
        "loss_bias_db": float(err.mean()) if err.size else float("nan"),
        "loss_rmse_db": float(math.sqrt((err**2).mean())) if err.size else float("nan"),
        "loss_abs_err_p95_db": _q(list(np.abs(err)), 95),
        "coverage_1sigma": float((np.abs(zs) <= 1.0).mean()) if zs.size else float("nan"),
        "coverage_2sigma": float((np.abs(zs) <= 2.0).mean()) if zs.size else float("nan"),
        "coverage_3sigma": float((np.abs(zs) <= 3.0).mean()) if zs.size else float("nan"),
        "z_std": float(zs.std()) if zs.size else float("nan"),
        "position_error_p95_over_W": _q(pos_err, 95),
        "reflectance_abs_err_p95_db": _q(refl_err, 95),
        "reflectance_abs_err_median_db": _q(refl_err, 50),
        "end_position_error_p95_over_W": _q(end_err_w, 95),
        "end_detected_fraction": len(end_err_w) / trials,
        "span_loss_error_p95_db": _q([abs(x) for x in span_err], 95),
        "attenuation_error_p95_db_km": _q([abs(x) for x in alpha_err], 95),
    }
    return {"metrics": metrics, "records": records}


def exp_bidirectional(rng: np.random.Generator, trials: int) -> dict[str, Any]:
    """Splices with large back-scatter steps: unidirectional vs bidirectional loss error."""
    uni: list[float] = []
    bi: list[float] = []
    dstep: list[float] = []
    missing = 0
    total = 0
    for _ in range(trials):
        length = float(rng.uniform(5e3, 40e3))
        ns = float(rng.choice(pulse_choices(length)))
        w = pulse_width_m(ns, 1.4682)
        lo_p, hi_p, sep_p = max(300.0, 10 * w), length - max(500.0, 10 * w), max(800.0, 20 * w)
        n = min(int(rng.integers(3, 8)), int((hi_p - lo_p) / sep_p) + 1)
        pos = rand_positions(rng, n, lo_p, hi_p, sep_p)
        events = [
            {"kind": "splice", "position_m": p, "loss_db": float(rng.uniform(0.02, 0.15)),
             "bsc_step_db": float(rng.normal(0, 0.08)), "label": f"S{i}"}
            for i, p in enumerate(pos)
        ]
        link, _ = random_link(rng, length_m=length, n_events=n, events=events, end_reflective=True)
        acq = pick_acquisition(rng, link, float(rng.uniform(10.0, 22.0)), pulse_ns=ns)
        tr_f = synthesize(link, acq, rng)
        tr_r = synthesize(link.reversed(), acq, rng)
        res_f, res_r = analyze(tr_f), analyze(tr_r)
        try:
            out = combine(res_f, res_r)
        except ValueError:
            missing += n
            total += n
            continue
        tol = _tol(res_f)
        assign = match_events([e["position_m"] for e in events], out.events, tol)
        fwd_assign = match_events([e["position_m"] for e in events], res_f.mid_events, tol)
        total += n
        for i, e in enumerate(events):
            if i in assign:
                be = out.events[assign[i]]
                if be.loss_db is not None and be.loss_sigma_db is not None and "unidirectional_only" not in be.flags:
                    bi.append(be.loss_db - e["loss_db"])
                    if be.backscatter_step_db is not None:
                        dstep.append(be.backscatter_step_db - e["bsc_step_db"])
                    if i in fwd_assign and res_f.mid_events[fwd_assign[i]].loss_db is not None:
                        uni.append(res_f.mid_events[fwd_assign[i]].loss_db - e["loss_db"])
                    else:
                        uni.append(e["bsc_step_db"] * 0.0 + (be.loss_ab_db - e["loss_db"] if be.loss_ab_db is not None else 0.0))
            else:
                missing += 1
    u, b = np.asarray(uni), np.asarray(bi)
    rmse_u = float(math.sqrt((u**2).mean())) if u.size else float("nan")
    rmse_b = float(math.sqrt((b**2).mean())) if b.size else float("nan")
    return {
        "metrics": {
            "splices_total": float(total),
            "bidirectional_found_fraction": 1.0 - missing / max(total, 1),
            "unidirectional_rmse_db": rmse_u,
            "bidirectional_rmse_db": rmse_b,
            "bidirectional_bias_db": float(b.mean()) if b.size else float("nan"),
            "improvement_factor": rmse_u / rmse_b if rmse_b > 0 else float("nan"),
            "backscatter_step_rmse_db": float(math.sqrt((np.asarray(dstep) ** 2).mean())) if dstep else float("nan"),
        },
        "records": [{"uni": float(x), "bi": float(y)} for x, y in zip(uni, bi)],
    }


def _pair_trial(rng: np.random.Generator, ratio: float, kind: str, pulse_ns: float, debug: list | None = None) -> tuple[bool, bool]:
    """One two-event trial.  Returns ``(resolved, silent_error)``.

    ``resolved``: both events reported separately with their loss within 0.1 dB.
    ``silent_error``: not resolved *and* nothing in the event table warns about it.
    """
    w = pulse_width_m(pulse_ns, 1.4682)
    p1 = 4000.0
    if kind == "splice":
        e1 = {"kind": "splice", "position_m": p1, "loss_db": 0.3, "label": "a"}
        e2 = {"kind": "splice", "position_m": p1 + ratio * w, "loss_db": 0.3, "label": "b"}
    elif kind == "connector":
        e1 = {"kind": "connector", "position_m": p1, "loss_db": 0.3, "reflectance_db": -45.0, "label": "a"}
        e2 = {"kind": "connector", "position_m": p1 + ratio * w, "loss_db": 0.3, "reflectance_db": -45.0, "label": "b"}
    else:  # strong (saturating) reflection followed by a splice: dead-zone test
        e1 = {"kind": "connector", "position_m": p1, "loss_db": 0.3, "reflectance_db": -30.0, "label": "a"}
        e2 = {"kind": "splice", "position_m": p1 + ratio * w, "loss_db": 0.3, "label": "b"}
    link, _ = random_link(rng, length_m=8000.0, n_events=2, events=[e1, e2], end_reflective=True)
    acq = pick_acquisition(rng, link, 18.0, pulse_ns=pulse_ns)
    tr = synthesize(link, acq, rng)
    res = analyze(tr)
    t_events = (tr.truth or {})["events"]
    mids = res.mid_events
    warned = any(
        e.kind == "cluster"
        or any(("poor_step_fit" in f) or ("unresolved" in f) or ("no_recovery" in f) or ("loss_unavailable" in f)
               or ("extended_dead_zone" in f) for f in e.flags)
        for e in mids
    )
    plain = [e for e in mids if e.kind != "cluster"]
    assign = match_events([t["position_m"] for t in t_events], plain, _tol(res) * 0.9 if ratio < 4 else _tol(res))
    resolved = len(assign) == 2
    if debug is not None:
        debug.extend([tr, res])
    if resolved:
        for i, t in enumerate(t_events):
            e = plain[assign[i]]
            if e.loss_db is None or abs(e.loss_db - t["apparent_loss_db"]) > 0.1:
                resolved = False
    return resolved, (not resolved) and (not warned)


def exp_resolution(rng: np.random.Generator, trials: int) -> dict[str, Any]:
    """Two events at spacing = ratio x pulse width: how close can they be resolved?

    ``silent_error_fraction`` counts, for spacings of at least 3 pulse widths, the trials in
    which the pair was not measured correctly and the event table carried no warning flag.
    """
    ratios = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0]
    table: dict[str, dict[str, float]] = {}
    silent = 0
    total = 0
    for kind in ("splice", "connector", "dead_zone"):
        table[kind] = {}
        for r in ratios:
            ok = 0
            for _ in range(trials):
                resolved, silent_err = _pair_trial(rng, r, kind, float(rng.choice([100.0, 300.0])))
                ok += int(resolved)
                if r >= 3.0:  # closer than ~2 pulse widths two events are one physical event
                    silent += int(silent_err)
                    total += 1
            table[kind][f"{r:g}"] = ok / trials

    def worst(kind: str, lo: float) -> float:
        return min(table[kind][f"{r:g}"] for r in ratios if r >= lo)

    metrics = {
        "splice_resolved_ge_8W": worst("splice", 8.0),
        "splice_resolved_ge_12W": worst("splice", 12.0),
        "connector_resolved_ge_8W": worst("connector", 8.0),
        "dead_zone_resolved_ge_16W": worst("dead_zone", 16.0),
        "silent_error_fraction": silent / max(total, 1),
    }
    return {"metrics": metrics, "table": table}


def exp_ghosts(rng: np.random.Generator, trials: int) -> dict[str, Any]:
    """Strong reflections create in-fibre ghosts; none may be reported as a real event."""
    visible = 0
    flagged = 0
    unflagged = 0
    traces_with_ghost = 0
    traces_bad = 0
    far_end_found = 0
    for _ in range(trials):
        length = float(rng.uniform(4e3, 12e3))
        w = pulse_width_m(300.0, 1.4682)
        p = rand_positions(rng, 2, 600.0, length * 0.55, 600.0)
        events = [
            {"kind": "connector", "position_m": p[0], "loss_db": 0.5, "reflectance_db": float(rng.uniform(-24.0, -15.0)), "label": "R1"},
            {"kind": "connector", "position_m": p[1], "loss_db": 0.5, "reflectance_db": float(rng.uniform(-24.0, -15.0)), "label": "R2"},
        ]
        link, _ = random_link(rng, length_m=length, n_events=2, events=events, end_reflective=True)
        acq = pick_acquisition(rng, link, 20.0, pulse_ns=300.0)
        tr = synthesize(link, acq, rng)
        res = analyze(tr)
        truth = tr.truth or {}
        end_pos = truth["end"]["position_m"]
        ghosts = [g for g in truth["ghosts"] if g["visible"] and g["position_m"] < end_pos - 2 * w]
        far_end_found += 1 if res.end_found else 0
        if not ghosts:
            continue
        traces_with_ghost += 1
        real = [t["position_m"] for t in truth["events"]]
        bad = False
        for g in ghosts:
            visible += 1
            hits = [e for e in res.mid_events if min(abs(q - g["position_m"]) for q in event_positions(e)) <= _tol(res)]
            hits = [e for e in hits if min(abs(g["position_m"] - r) for r in real) > _tol(res)]
            if not hits:
                continue
            if any(any(f.startswith("ghost_suspected") for f in e.flags) for e in hits):
                flagged += 1
            else:
                unflagged += 1
                bad = True
        traces_bad += 1 if bad else 0
    return {
        "metrics": {
            "traces_with_in_fibre_ghost": float(traces_with_ghost),
            "ghost_events_reported": float(flagged + unflagged),
            "ghost_events_flagged_fraction": flagged / max(flagged + unflagged, 1),
            "traces_with_unflagged_ghost_fraction": traces_bad / max(traces_with_ghost, 1),
            "far_end_found_fraction": far_end_found / trials,
        }
    }


def _design_for(link: Link, w: float, limits: dict[str, float]) -> dict[str, Any]:
    tol = max(40.0, 4.0 * w)
    events = []
    for i, e in enumerate(link.events):
        events.append({"id": f"E{i + 1}", "kind": e.kind, "position_m": e.position_m, "tolerance_m": tol})
    span_budget = link.attenuation_db_km * link.length_m / 1000.0 + sum(e.loss_db for e in link.events) + 1.0
    return {
        "name": "random design", "length_m": link.length_m, "length_tolerance_m": max(60.0, 6.0 * w),
        "criteria": {
            "max_splice_loss_db": limits["splice"], "max_connector_loss_db": limits["connector"],
            "max_connector_reflectance_db": limits["reflectance"], "max_fiber_attenuation_db_km": 0.30,
            "max_span_loss_db": span_budget + 1.5, "unexpected_loss_db": 0.15, "unexpected_reflectance_db": -45.0,
            "position_tolerance_m": tol,
        },
        "events": events,
    }


def exp_verdicts(rng: np.random.Generator, trials: int) -> dict[str, Any]:
    """End-to-end accept/reject decisions on healthy and defective links (bidirectional)."""
    limits = {"splice": 0.10, "connector": 0.50, "reflectance": -45.0}
    healthy = {"PASS": 0, "INCONCLUSIVE": 0, "FAIL": 0}
    caught: dict[str, list[int]] = {}
    inconclusive_reasons: dict[str, int] = {}

    def run_one(link: Link, ns: float, design_d: dict[str, Any]) -> str:
        acq = pick_acquisition(rng, link, float(rng.uniform(12.0, 22.0)), pulse_ns=ns)
        fwd = analyze(synthesize(link, acq, rng))
        rev = analyze(synthesize(link.reversed(), acq, rng))
        rep = verify(design_from_dict(design_d), fwd, rev)
        if rep.verdict == "INCONCLUSIVE":
            for c in rep.checks:
                if c.status in ("MARGINAL", "UNVERIFIED"):
                    key = c.id.split(" ", 1)[-1] if c.category == "event" else c.id
                    inconclusive_reasons[key] = inconclusive_reasons.get(key, 0) + 1
        return rep.verdict

    for _ in range(trials):
        length = float(rng.uniform(8e3, 50e3))
        ns = float(rng.choice(pulse_choices(length)))
        w = pulse_width_m(ns, 1.4682)
        lo_p, hi_p, sep_p = max(400.0, 10 * w), length - max(600.0, 10 * w), max(1000.0, 20 * w)
        n = min(int(rng.integers(4, 8)), int((hi_p - lo_p) / sep_p) + 1)
        pos = rand_positions(rng, n, lo_p, hi_p, sep_p)
        events: list[dict[str, Any]] = []
        for i, p in enumerate(pos):
            if rng.random() < 0.3:
                events.append({"kind": "connector", "position_m": p, "loss_db": float(rng.uniform(0.1, 0.35)),
                               "reflectance_db": float(rng.uniform(-58.0, -48.0)), "label": f"C{i}"})
            else:
                events.append({"kind": "splice", "position_m": p, "loss_db": float(rng.uniform(0.01, 0.07)),
                               "bsc_step_db": float(rng.normal(0, 0.05)), "label": f"S{i}"})
        end_refl = bool(rng.random() < 0.6)
        link, _ = random_link(rng, length_m=length, n_events=n, events=events, end_reflective=end_refl)
        design_d = _design_for(link, w, limits)
        healthy[run_one(link, ns, design_d)] += 1

        defect = str(rng.choice(["bad_splice", "bad_connector", "dirty_connector", "unexpected_bend", "fibre_cut"]))
        ev2 = [dict(e) for e in events]
        splices = [i for i, e in enumerate(ev2) if e["kind"] == "splice"]
        conns = [i for i, e in enumerate(ev2) if e["kind"] == "connector"]
        end2: dict[str, Any] = {"position_m": length}
        if not end_refl:
            end2["reflectance_db"] = None
        if defect == "bad_splice" and splices:
            ev2[int(rng.choice(splices))]["loss_db"] = float(rng.uniform(0.25, 0.6))
        elif defect == "bad_connector" and conns:
            ev2[int(rng.choice(conns))]["loss_db"] = float(rng.uniform(0.8, 1.5))
        elif defect == "dirty_connector" and conns:
            ev2[int(rng.choice(conns))]["reflectance_db"] = float(rng.uniform(-40.0, -26.0))
        elif defect == "unexpected_bend":
            free = None
            for _try in range(60):
                p = float(rng.uniform(lo_p, hi_p))
                if all(abs(p - q) > max(6 * w + 300, 800.0) for q in pos):
                    free = p
                    break
            if free is None:
                continue
            ev2.append({"kind": "bend", "position_m": free, "loss_db": float(rng.uniform(0.3, 1.0)), "label": "bend"})
            ev2.sort(key=lambda e: e["position_m"])
        elif defect == "fibre_cut":
            cut = float(rng.uniform(0.4, 0.9)) * length
            ev2 = [e for e in ev2 if e["position_m"] < cut - 10 * w - 300]
            end2 = {"position_m": cut, "reflectance_db": float(rng.uniform(-35.0, -20.0))}
        else:
            continue
        link2 = Link.from_dict({"name": "defective", "attenuation_db_km": link.attenuation_db_km, "end": end2, "events": ev2})
        verdict = run_one(link2, ns, design_d)
        caught.setdefault(defect, []).append(1 if verdict == "FAIL" else 0)
    n_h = sum(healthy.values())
    all_c = [x for v in caught.values() for x in v]
    metrics: dict[str, float] = {
        "healthy_links": float(n_h),
        "healthy_false_fail_rate": healthy["FAIL"] / max(n_h, 1),
        "healthy_pass_rate": healthy["PASS"] / max(n_h, 1),
        "healthy_inconclusive_rate": healthy["INCONCLUSIVE"] / max(n_h, 1),
        "defective_links": float(len(all_c)),
        "defect_catch_rate": sum(all_c) / max(len(all_c), 1),
    }
    for k, v in caught.items():
        metrics[f"catch_rate_{k}"] = sum(v) / len(v)
    return {"metrics": metrics, "details": {"healthy": healthy, "inconclusive_reasons": inconclusive_reasons}}


EXPERIMENTS: dict[str, Callable[[np.random.Generator, int], dict[str, Any]]] = {
    "false_alarm": exp_false_alarm,
    "detection": exp_detection,
    "bidirectional": exp_bidirectional,
    "resolution": exp_resolution,
    "ghosts": exp_ghosts,
    "verdicts": exp_verdicts,
}
DEFAULT_TRIALS = {"false_alarm": 1500, "detection": 1000, "bidirectional": 400, "resolution": 40, "ghosts": 300, "verdicts": 300}
QUICK_TRIALS = {"false_alarm": 20, "detection": 20, "bidirectional": 12, "resolution": 3, "ghosts": 10, "verdicts": 10}


def run_experiments(names: list[str], *, quick: bool, outdir: Path, seed: int, trials: int | None = None) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for name in names:
        if name not in EXPERIMENTS:
            raise ValueError(f"unknown experiment '{name}', choose from {sorted(EXPERIMENTS)}")
        n = trials or (QUICK_TRIALS if quick else DEFAULT_TRIALS)[name]
        rng = np.random.default_rng([seed, sorted(EXPERIMENTS).index(name)])
        t0 = time.time()
        out = EXPERIMENTS[name](rng, n)
        out.update({"experiment": name, "trials": n, "seed": seed, "elapsed_s": round(time.time() - t0, 1), "quick": quick})
        (outdir / f"{name}.json").write_text(json.dumps(_clean(out), indent=1, allow_nan=False) + "\n", encoding="utf-8")
        print(f"[{name}] {n} trials in {out['elapsed_s']} s")


def _environment() -> dict[str, str]:
    import platform
    import sys

    import scipy

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
    }


def _clean(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else round(obj, 6)
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return _clean(obj.item())
    return obj


# --------------------------------------------------------------------------
# Requirement evaluation and reporting
# --------------------------------------------------------------------------
def load_requirements(path: Path | None = None) -> list[dict[str, Any]]:
    with open(path or REQUIREMENTS_PATH, "r", encoding="utf-8") as fh:
        return list(yaml.safe_load(fh)["requirements"])


def _compare(value: float, op: str, limit: Any) -> bool:
    if op == "<=":
        return value <= limit
    if op == ">=":
        return value >= limit
    if op == "between":
        return limit[0] <= value <= limit[1]
    if op == "abs<=":
        return abs(value) <= limit
    raise ValueError(f"unknown comparator {op}")


def evaluate(outdir: Path, requirements: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    reqs = requirements or load_requirements()
    cache: dict[str, dict[str, Any]] = {}
    rows = []
    for r in reqs:
        exp = r["experiment"]
        if exp not in cache:
            p = outdir / f"{exp}.json"
            cache[exp] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        data = cache[exp]
        value = (data.get("metrics") or {}).get(r["metric"])
        if value is None:
            status = "NOT RUN" if not data else "NO DATA"
        else:
            status = "PASS" if _compare(float(value), r["op"], r["value"]) else "FAIL"
        rows.append({**r, "observed": value, "status": status, "trials": data.get("trials"), "quick": data.get("quick")})
    return rows


def build_report(outdir: Path, *, plots: bool = True) -> tuple[bool, str]:
    rows = evaluate(outdir)
    lines = ["# FiberLens validation report", "", "| id | requirement | observed | limit | status |", "|---|---|---|---|---|"]
    for r in rows:
        obs = "-" if r["observed"] is None else f"{r['observed']:.4g}"
        lim = f"{r['op']} {r['value']}"
        lines.append(f"| {r['id']} | {r['text']} | {obs} | {lim} | {r['status']} |")
    ok = all(r["status"] == "PASS" for r in rows)
    ran = sorted({r["experiment"] for r in rows if r["status"] != "NOT RUN"})
    lines += ["", f"experiments run: {', '.join(ran) or 'none'}", f"**Overall: {'PASS' if ok else 'FAIL'}**"]
    text = "\n".join(lines) + "\n"
    (outdir / "validation_report.md").write_text(text, encoding="utf-8")
    (outdir / "requirements_status.json").write_text(json.dumps(_clean(rows), indent=1) + "\n", encoding="utf-8")
    summary: dict[str, Any] = {"environment": _environment(), "experiments": {}, "requirements": rows, "overall": "PASS" if ok else "FAIL"}
    for name in EXPERIMENTS:
        p = outdir / f"{name}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            summary["experiments"][name] = {k: d[k] for k in ("trials", "seed", "quick", "elapsed_s", "metrics", "table", "details") if k in d}
    (outdir / "summary.json").write_text(json.dumps(_clean(summary), indent=1) + "\n", encoding="utf-8")
    if plots:
        try:
            _plots(outdir)
        except ImportError:
            text += "\n(matplotlib not installed: figures skipped)\n"
    return ok, text


def _plots(outdir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = outdir / "figures"
    fig_dir.mkdir(exist_ok=True)

    def load(name: str) -> dict[str, Any]:
        p = outdir / f"{name}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    det = load("detection")
    recs = det.get("records") or []
    if recs:
        edges = np.array([0.0, 0.03, 0.05, 0.08, 0.12, 0.2, 0.35, 0.6, 1.2])
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for lo_snr, hi_snr, label in ((8.0, 14.0, "SNR margin 8-14 dB"), (14.0, 30.0, "SNR margin > 14 dB")):
            pd, ctr = [], []
            for a, b in zip(edges[:-1], edges[1:]):
                sel = [r for r in recs if a <= r["apparent"] < b and lo_snr <= r["snr"] < hi_snr and r["kind"] != "connector"]
                if len(sel) >= 3:
                    pd.append(sum(r["detected"] for r in sel) / len(sel))
                    ctr.append(0.5 * (a + b))
            ax[0].plot(ctr, pd, "o-", label=label)
        ax[0].set_xscale("log")
        ax[0].set_xlabel("apparent loss (dB)")
        ax[0].set_ylabel("detection probability")
        ax[0].set_title("Detection of non-reflective events")
        ax[0].grid(alpha=0.3)
        ax[0].legend()
        zs = [(r["loss_meas"] - r["loss"]) / r["loss_sigma"] for r in recs if r["detected"] and r.get("loss_sigma") and r["snr"] >= 8.0]
        ax[1].hist(zs, bins=np.linspace(-5, 5, 41), density=True, alpha=0.7, label="measured")
        x = np.linspace(-5, 5, 200)
        ax[1].plot(x, np.exp(-x**2 / 2) / math.sqrt(2 * math.pi), "k-", label="N(0,1)")
        ax[1].set_xlabel("(measured - true) / reported sigma")
        ax[1].set_title("Loss-uncertainty calibration")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "detection_and_calibration.png", dpi=130)
        plt.close(fig)

    bid = load("bidirectional")
    if bid.get("records"):
        u = [r["uni"] for r in bid["records"]]
        b = [r["bi"] for r in bid["records"]]
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.hist(u, bins=np.linspace(-0.4, 0.4, 41), alpha=0.6, label="unidirectional")
        ax.hist(b, bins=np.linspace(-0.4, 0.4, 41), alpha=0.6, label="bidirectional")
        ax.set_xlabel("splice-loss error (dB)")
        ax.set_ylabel("count")
        ax.legend()
        ax.set_title("Bidirectional averaging cancels back-scatter steps")
        fig.tight_layout()
        fig.savefig(fig_dir / "bidirectional.png", dpi=130)
        plt.close(fig)

    res = load("resolution")
    if res.get("table"):
        fig, ax = plt.subplots(figsize=(6, 4))
        labels = {"splice": "two splices", "connector": "two reflective connectors", "dead_zone": "strong reflection + splice"}
        for kind, row in res["table"].items():
            xs = sorted(float(k) for k in row)
            ax.plot(xs, [row[f"{x:g}"] for x in xs], "o-", label=labels.get(kind, kind))
        ax.set_xscale("log")
        ax.set_xlabel("event spacing / pulse width")
        ax.set_ylabel("probability both events resolved and measured")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "resolution.png", dpi=130)
        plt.close(fig)
